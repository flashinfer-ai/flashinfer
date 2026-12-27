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

"""K1 decode samplers outside the K2 scorer template, and the threshold proposals.

The ``max_ctas`` sampler (DecodeSamplerMaxCtas, SamplePipelineMaxCtas) is a
hand-scheduled K1 kernel that does not derive from the K2 scorer. The proposal
kernels (ParallelSampleProposal and its variants, StandaloneSampleProposal,
DecodeProposalPipeline) turn a sampler's score plane into the per-row threshold
that K2 reads. This module also validates sampler tactics and sizes their work
items.

attn_score_sample_kernel.py holds the other K1 implementation: the ``pipeline``
sampler and the prefill sampler, built from the K2 scorer template.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cuda.bindings import driver as cuda_driver
from cutlass import Float32, Int32
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.resources import PipelineConfig
from cutlass.experimental.task_scheduling.memory import (
    SmemAllocation,
    SmemAllocator,
    TmemAllocation,
    TmemAllocator,
)

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.native_lowp_math import (
    e4m3x4_shift9,
    scale_fp16_weights,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.proposal_parallel import (
    _increment_histogram,
    _proposal_bucket,
    propose,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_policy import (
    proposal_rank,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.selection import (
    key_score,
    score_key,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.subset_barrier import (
    subset_barrier,
)

from flashinfer.prims_ts.pdl_resources import launch_dependents, wait_for_predecessor
from .. import attn_score_decode_binding as sampler_binding
from ..attn_score_compile_cache import TensorSignature
from ..attn_score_config import (
    AttnScoreArchitectures,
    TacticRejected,
)
from ..attn_score_decode import (
    publish_decode_tile_bounds,
)
from ..attn_score_graph import (
    CaptureKernelSpec,
)
from ..attn_score_kernel import (
    _ProductionTaskManager,
)
from ..attn_score_math import ATTN_SCORE_TILING, stage_sample_relu_weight
from ..attn_score_utils import smem_tensor
from ..gmem_meta_resources import (
    decode_row_end,
    decode_sample_bounds,
    decode_draw_budget,
    decode_sample_count,
)
from .attn_score_config import (
    _PROPOSAL_CACHED_SCORES_PER_THREAD,
    decode_sample_capacity,
    ParallelSampleConfigMaxCtas,
    ParallelSampleExtremaConfigMaxCtas,
    SampleConfigMaxCtas,
    _sample_fields,
    _validate_max_ctas_options,
)
from .attn_score_tasks import (
    sample_tasks,
)
from .gmem_out_resources import (
    _SAMPLE_HISTOGRAM_WORDS,
    _SAMPLE_UPPER_HIGH_INDEX,
    ThresholdOutLayout,
)
from .smem_proposal_resources import SmemProposalResource, run_row_proposal
from .smem_k_resources import (
    SmemPagedGatheredKResource,
    decode_sample_key,
    make_sample_gather4,
)
from .smem_sf_k_resources import (
    scale_index,
    scale_slot,
)
from .tmem_acc_resources import (
    TmemSampleAccResource,
)


_CACHED_HISTOGRAM_DRAWS_PER_BIN = 2
_PAGED_SAMPLE_ITEM_TILES = 4
_PAGED_HISTOGRAM_DRAWS_PER_PART = 4 * ThresholdOutLayout.histogram_bins
_DRIVER_SHARED_MEMORY_PER_BLOCK = 1024


def _validate_decode_sampler_geometry(tactic, abi, rows, keys, num_sms):
    from .attn_score_sample_kernel import prims_decode_sample_scorer

    arch = AttnScoreArchitectures.targets.get(
        abi["arch"], AttnScoreArchitectures.default
    )
    sms = num_sms if type(num_sms) is int and num_sms > 0 else arch.num_sms
    capacity = decode_sample_capacity(keys, abi["top_k"])
    prims_decode_sample_scorer(
        rows=rows,
        capacity=capacity,
        heads=abi["num_heads"],
        page_size=abi["page_size"],
        next_n=abi["next_n"],
        top_k=abi["top_k"],
        math_mode=abi["math_mode"],
        sms=sms,
        arch=arch,
        tactic=tactic,
        pdl=True,
        balanced=abi["balanced"],
    )


def max_ctas_owns_decode_bounds(tactic, candidate_cfg):
    """Inline bounds when the candidate scheduler can read live lengths itself."""
    if tactic is None or tactic.implementation != "max_ctas":
        return False
    eligible = candidate_cfg.global_pooled and (
        candidate_cfg.inline_balanced or candidate_cfg.cta_shards is not None
    )
    if tactic.sched_mode == "inline_balanced" and not eligible:
        raise TacticRejected(
            "inline sampler metadata needs an inline or sharded K2 schedule"
        )
    return eligible and tactic.sched_mode in (None, "inline_balanced")


@cute.jit
def _publish_inline_sample_bounds(starts, ends, next_n: cutlass.Constexpr[int]):
    if cutlass.const_expr(isinstance(starts, tuple)):
        # ``publish`` is zero in a step's later layers, which read the bounds
        # its first layer published.
        row_starts, seq_lens, tile_ends, tile_meta, publish = starts
        first_tile = cute.arch.block_idx()[0] * WARP_SIZE
        if first_tile < tile_ends.shape[0]:
            tile_q = (tile_meta.shape[1] - 4) // 2
            tiles_per_request = (next_n + tile_q - 1) // tile_q
            tid = cute.arch.thread_idx()[0]
            if tid < WARP_SIZE:
                if cutlass.Int32(publish[0]) != 0:
                    for tile in cutlass.range(
                        first_tile + tid,
                        tile_ends.shape[0],
                        cute.arch.grid_dim()[0] * WARP_SIZE,
                    ):
                        publish_decode_tile_bounds(
                            cutlass.Int32(seq_lens[tile // tiles_per_request]),
                            row_starts,
                            ends,
                            tile_ends,
                            tile_meta,
                            tile,
                            cutlass.Int32(0),
                            1,
                            next_n,
                            tile_q,
                        )


class DecodeSamplerMaxCtas:
    def __init__(self, cfg):
        self.cfg = cfg
        self.acc_dtype = (
            cutlass.Float16 if cfg.fp16_rescale is not None else cutlass.Float32
        )
        self.key_resource = SmemPagedGatheredKResource
        self.scale_index = scale_index
        self.scale_slot = scale_slot
        self.reference_propose = propose
        self.reference_draw = decode_sample_key
        self.heads, self.page_size, self.next_n = (
            cfg.heads,
            cfg.page_size,
            cfg.next_n,
        )
        self.fast = cfg.math_mode == "relu_fast"
        mma_n = cfg.mma_n
        self.tile = (128, mma_n, cfg.head_dim)
        self.drain_columns = cfg.query_columns if cfg.request_aligned else mma_n
        self.query_groups = cfg.groups_per_request
        self.overlap_query_groups = cfg.query_group_stride != cfg.tile_q
        self.threads = cfg.threads
        self.variant_name = cfg.variant_name
        self.stages = cfg.num_umma_stages
        self.columns = cfg.num_tmem_cols
        self._score_key_stages = cfg.num_kv_stages
        self.tmem_bar = 1
        self.ptxas_max_registers = cfg.scorer_register_cap
        self.ptxas_override_directives = self.ptxas_max_registers is not None

    def __repr__(self):
        return self.variant_name

    @property
    def compile_spec(self):
        fields = _sample_fields(self.cfg)
        del fields["score_slots"], fields["scorer_register_cap"]
        return tuple(sorted(fields.items()))

    @cute.jit
    def request_draw(self, position, request, start, end, samples):
        width = end - start
        key = min(end - 1, start + position)
        if width > samples:
            # Paged score planes and their clipped draw counts are powers of two.
            key = self.reference_draw(position, request, start, end, samples, 1)
            # Repair only draws that cannot be used by the oldest live row.
            common_end = max(start + 1, end - self.next_n + 1)
            if key >= common_end:
                key = self.reference_draw(
                    position, request, start, common_end, samples, 1
                )
        return key

    @cute.jit
    def __call__(
        self,
        pages,
        query,
        weights,
        block_table,
        starts,
        ends,
        values,
        upper,
        thresholds,
        cursors,
        grid_ctas: Int32,
        stream: cuda_driver.CUstream,
    ):
        self.launch_score(
            pages,
            query,
            weights,
            block_table,
            starts,
            ends,
            values,
            upper,
            thresholds,
            cursors,
            grid_ctas,
            stream,
        )
        row_starts = starts
        if cutlass.const_expr(isinstance(starts, tuple)):
            row_starts = starts[0]
        self.primsts_indexer_samp_proposal(
            row_starts, ends, values, upper, thresholds, cursors
        ).launch(
            grid=(row_starts.shape[0], 1, 1),
            block=(self.cfg.proposal_warps * WARP_SIZE, 1, 1),
            stream=stream,
            use_pdl=cursors is not None,
        )

    @cute.jit
    def launch_score(
        self,
        pages,
        query,
        weights,
        block_table,
        starts,
        ends,
        values,
        upper,
        thresholds,
        cursors,
        grid_ctas: Int32,
        stream: cuda_driver.CUstream,
    ):
        self._launch_score(
            pages,
            query,
            weights,
            block_table,
            starts,
            ends,
            values,
            upper,
            thresholds,
            cursors,
            grid_ctas,
            stream,
        )

    @cute.jit
    def with_extrema(
        self,
        pages,
        query,
        weights,
        block_table,
        starts,
        ends,
        values,
        upper,
        thresholds,
        cursors,
        grid_ctas: Int32,
        extrema,
        stream: cuda_driver.CUstream,
    ):
        self._launch_score(
            pages,
            query,
            weights,
            block_table,
            starts,
            ends,
            values,
            upper,
            thresholds,
            cursors,
            grid_ctas,
            stream,
            extrema,
        )

    @cute.jit
    def _launch_score(
        self,
        pages,
        query,
        weights,
        block_table,
        starts,
        ends,
        values,
        upper,
        thresholds,
        cursors,
        grid_ctas: Int32,
        stream: cuda_driver.CUstream,
        extrema=None,
    ):
        dtype = cutlass.Float8E4M3FN
        major = cute.nvgpu.OperandMajorMode.K
        mma = sm100_utils.make_trivial_tiled_mma(
            dtype,
            dtype,
            major,
            major,
            self.acc_dtype,
            tcgen05.CtaGroup.ONE,
            self.tile[:2],
        )
        key_layout = sm100_utils.make_smem_layout_a(
            mma, self.tile, dtype, self._score_key_stages
        )
        query_layout = sm100_utils.make_smem_layout_b(
            mma, self.tile, dtype, self.query_groups
        )
        if cutlass.const_expr(self.overlap_query_groups):
            outer = query_layout.outer
            # Whole query rows preserve the SW128 address phase. Both MMA
            # operands view one staged copy of the rows shared by the groups.
            group_stride = (
                self.cfg.query_group_stride * self.drain_columns * self.tile[2]
            )
            query_layout = cute.make_composed_layout(
                query_layout.inner,
                0,
                cute.make_layout(
                    outer.shape, stride=(*outer.stride[:-1], group_stride)
                ),
            )
        gather = None
        if cutlass.const_expr(self.cfg.tma_gather):
            gather = make_sample_gather4(pages, block_table, self.tile[2])
        aligned_parts = None
        if cutlass.const_expr(self.cfg.row_aligned or self.cfg.request_aligned):
            score_rows = ends.shape[0]
            if cutlass.const_expr(self.cfg.request_aligned):
                score_rows //= self.next_n
            # NCU shows reciprocal and correction instructions in the aligned
            # scorer's prologue when its grid and row count are runtime.
            aligned_parts = cute.fast_divmod_create_divisor_v2(grid_ctas // score_rows)
        self.primsts(
            mma,
            key_layout,
            query_layout,
            pages,
            query,
            weights,
            block_table,
            starts,
            ends,
            values,
            upper,
            cursors is not None,
            extrema,
            gather,
            aligned_parts,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=cursors is not None,
        )

    @cute.kernel
    def primsts_indexer_samp_proposal(
        self, starts, ends, values, upper, thresholds, cursors
    ):
        thread = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]
        if cutlass.const_expr(cursors is not None):
            if cutlass.const_expr(self.cfg.pdl_trigger != "proposal_complete"):
                launch_dependents()
            wait_for_predecessor()
            if thread == 0:
                cursors[row, 1] = cutlass.Int32(0)
        width = ends[row] - starts[row]
        if width <= 0:
            if thread == 0:
                thresholds[row] = cutlass.Float32(float("-inf"))
                upper[row, 258] = cutlass.Float32(float("nan"))
        else:
            samples = decode_draw_budget(
                width, self.cfg.top_k, values.shape[1], self.cfg.sample_limit
            )
            rank = proposal_rank(
                width, samples, self.cfg.top_k, 6.0, self.cfg.sample_rank_sigma
            )
            run_row_proposal(
                SmemProposalResource(
                    name="proposal",
                    body=self._propose_row,
                    arguments=(row, thread, values, thresholds, samples, rank, upper),
                    histogram_words=_SAMPLE_HISTOGRAM_WORDS,
                ),
                warps=WARPS_PER_WARPGROUP,
            )

        if cutlass.const_expr(
            cursors is not None and self.cfg.pdl_trigger == "proposal_complete"
        ):
            launch_dependents()

    @cute.jit
    def _propose_row(
        self, row, thread, scores, thresholds, samples, rank, upper, hist, scalars
    ):
        self.reference_propose(
            row,
            thread,
            scores,
            hist,
            scalars,
            thresholds,
            samples,
            rank,
            2,
            Int32(1),
            upper,
            cache_samples=scores.shape[1] if self.cfg.cache_proposal_scores else 0,
        )

    @cute.jit
    def _common_sample_window(self, starts, ends, row, start, end, samples, capacity):
        # Runtime sample count is monotone in width. Matching both extremes
        # makes the shared draw position valid for every row in the intersection.
        lower, upper = start, end
        shortest, longest = end - start, end - start
        for offset in cutlass.range_constexpr(self.next_n):
            if cutlass.const_expr(isinstance(starts, tuple)):
                lo, hi = start, decode_row_end(end, offset, self.next_n)
            else:
                lo, hi = starts[row + offset], ends[row + offset]
            lower, upper = max(lower, lo), min(upper, hi)
            width = hi - lo
            shortest, longest = min(shortest, width), max(longest, width)
        same_draw_count = (
            decode_draw_budget(
                shortest, self.cfg.top_k, capacity, self.cfg.sample_limit
            )
            == samples
        ) & (
            decode_draw_budget(longest, self.cfg.top_k, capacity, self.cfg.sample_limit)
            == samples
        )
        if (end - start <= samples) | (shortest <= 0) | ~same_draw_count:
            upper = lower
        return lower, upper

    @cute.jit
    def row_span(self, starts, ends, values, row, span):
        """Bounds, draw count and owned sample tiles of one row.

        ``span`` is (part, parts) for request-aligned parts, or (begin, finish,
        capacity tiles) for the CTA's slice of the flat tile plane.
        """
        bound_row = row
        if cutlass.const_expr(self.cfg.request_aligned):
            bound_row = row + self.next_n - 1
        start, end = decode_sample_bounds(starts, ends, bound_row, self.next_n)
        width = end - start
        samples = decode_draw_budget(
            width, self.cfg.top_k, values.shape[1], self.cfg.sample_limit
        )
        tiles = samples // self.tile[0]
        if cutlass.const_expr(self.cfg.sample_limit is not None):
            tiles = (samples + self.tile[0] - 1) // self.tile[0]
        if cutlass.const_expr(len(span) == 2):
            part, parts = span
            if cutlass.const_expr(self.cfg.request_aligned):
                if width <= samples:
                    tiles = (max(0, width) + self.tile[0] - 1) // self.tile[0]
            tile_begin = cutlass.Int32((tiles * part) // parts)
            tile_end = cutlass.Int32((tiles * (part + 1)) // parts)
        else:
            begin, finish, capacity_tiles = span
            tile_begin = cutlass.Int32(
                max(0, begin - cutlass.Int64(row) * capacity_tiles)
            )
            tile_end = cutlass.Int32(
                min(
                    tiles,
                    finish - cutlass.Int64(row) * capacity_tiles,
                )
            )
        tile_end = max(tile_begin, tile_end)
        if width <= 0:
            tile_end = tile_begin
        return (
            row,
            start,
            end,
            width,
            samples,
            row // self.next_n,
            tile_begin,
            tile_end,
        )

    @cute.jit
    def stage_row_query(
        self,
        thread,
        row,
        ordinal,
        query_fp8,
        weights,
        shared_query,
        shared_weights,
        copy,
        prefetched: cutlass.Constexpr[bool],
        stage: cutlass.Constexpr[bool],
    ):
        """Stage the row's query and weights; every thread joins the barrier.

        The gather warps (``stage``) copy the query; when FP16 rescaling is
        active, the MMA warp stages the packed weights in parallel before the
        barrier.
        """
        if cutlass.const_expr(not prefetched) or ordinal != 0:
            if cutlass.const_expr(stage):
                self._stage_query(
                    thread,
                    row,
                    query_fp8,
                    weights,
                    shared_query,
                    shared_weights,
                    copy,
                    stage_weights=False,
                )
            else:
                # Explicit fp16_rescale only (see _stage_query MMA-warp weight offload).
                if cutlass.const_expr(
                    self.cfg.fp16_rescale is True and not self.cfg.uniform_query_weight
                ):
                    self._stage_fp16_weights(
                        thread - WARPS_PER_WARPGROUP * WARP_SIZE,
                        row,
                        weights,
                        shared_weights,
                    )
                cute.arch.barrier()

    @cute.jit
    def _stage_fp16_weights(self, lane, row, weights, shared_weights):
        # Pack once per query, with K2's scale and half rounding.
        stride = (
            self.drain_columns
            if cutlass.const_expr(self.cfg.request_aligned)
            else self.heads
        )
        rows = self.next_n if cutlass.const_expr(self.cfg.request_aligned) else 1
        pairs_per_row = self.heads // 2
        total_pairs = rows * pairs_per_row
        passes = (total_pairs + WARP_SIZE - 1) // WARP_SIZE
        packed = cute.make_tensor(
            cute.recast_ptr(weights.iterator, dtype=cutlass.Uint32),
            cute.make_layout(
                (weights.shape[0], pairs_per_row),
                stride=(pairs_per_row, 1),
            ),
        )
        if cutlass.const_expr(self.cfg.request_aligned and passes <= 8):
            coords = []
            vals = []
            for p in cutlass.range_constexpr(passes):
                pair = lane + p * WARP_SIZE
                full = p * WARP_SIZE + WARP_SIZE <= total_pairs
                safe = (
                    pair
                    if cutlass.const_expr(full)
                    else (pair if pair < total_pairs else cutlass.Int32(0))
                )
                local = safe // pairs_per_row
                half_head = safe % pairs_per_row
                coords.append((pair, full, local, half_head))
                vals.append(packed[row + local, half_head])
            for p in cutlass.range_constexpr(passes):
                pair, full, local, half_head = coords[p]
                dst_idx = local * (stride // 2) + half_head
                if cutlass.const_expr(full):
                    shared_weights[dst_idx, 0] = scale_fp16_weights(vals[p])
                else:
                    if pair < total_pairs:
                        shared_weights[dst_idx, 0] = scale_fp16_weights(vals[p])
        else:
            for pair in cutlass.range(lane, total_pairs, WARP_SIZE):
                local = pair // pairs_per_row
                half_head = pair % pairs_per_row
                shared_weights[local * (stride // 2) + half_head, 0] = (
                    scale_fp16_weights(packed[row + local, half_head])
                )

    @cute.jit
    def finish_row(self):
        """Join the row's drain before the next row replaces its query."""
        cute.arch.barrier()

    @cute.jit
    def _stage_query_chunk(self, index, row, query_fp8, shared_query, copy):
        column, chunk = index // 8, index % 8
        group = cutlass.Int32(0)
        query_row, head = row, column
        if cutlass.const_expr(self.overlap_query_groups):
            group = cutlass.Int32(column >= self.tile[1])
            query_row += column // self.drain_columns
            head = column % self.drain_columns
            column -= group * self.cfg.query_group_stride * self.drain_columns
        elif cutlass.const_expr(self.cfg.request_aligned):
            group = column // self.tile[1]
            column %= self.tile[1]
            query_row += group * self.cfg.tile_q + column // self.drain_columns
            head = column % self.drain_columns
        dst = cute.local_tile(
            cute.slice_(shared_query, ((column, None), 0, chunk // 2, group)),
            (16,),
            (chunk % 2,),
        )
        valid = head < self.heads
        if cutlass.const_expr(
            self.cfg.request_aligned and not self.overlap_query_groups
        ):
            valid &= query_row < row + self.next_n
        if valid:
            src = cute.local_tile(query_fp8[query_row, head, None], (16,), (chunk,))
            if cutlass.const_expr(self.cfg.fp16_rescale is True):
                # Match K2's E4M3 query rounding before MMA.
                data = cute.make_rmem_tensor((16,), cutlass.Float8E4M3FN)
                cute.autovec_copy(src, data)
                self._store_rescaled_chunk(data, dst)
            else:
                cute.copy(copy, src, dst)
        else:
            self._store_zero_chunk(dst)

    def _rescaled_chunk_geom(self, base_col):
        assert self.cfg.request_aligned
        if self.overlap_query_groups:
            group = 1 if base_col >= self.tile[1] else 0
            row_off = base_col // self.drain_columns
            head_base = base_col % self.drain_columns
            dst_base = (
                base_col - group * self.cfg.query_group_stride * self.drain_columns
            )
            always_valid = (head_base + 15) < self.heads
            always_invalid = head_base >= self.heads
        else:
            group = base_col // self.tile[1]
            local_base = base_col % self.tile[1]
            row_off = group * self.cfg.tile_q + local_base // self.drain_columns
            head_base = local_base % self.drain_columns
            dst_base = local_base
            always_valid = (row_off < self.next_n) and ((head_base + 15) < self.heads)
            always_invalid = (row_off >= self.next_n) or (head_base >= self.heads)
        return group, row_off, head_base, dst_base, always_valid, always_invalid

    @cute.jit
    def _store_rescaled_chunk(self, data, dst):
        words = cute.recast_tensor(data, cutlass.Uint32)
        for j in cutlass.range_constexpr(4):
            words[j] = e4m3x4_shift9(words[j])
        cute.autovec_copy(data, dst)

    @cute.jit
    def _store_zero_chunk(self, dst):
        zero = cute.make_rmem_tensor((16,), cutlass.Float8E4M3FN)
        zero.fill(0)
        cute.autovec_copy(zero, dst)

    @cute.jit
    def _stage_rescaled_query(
        self, thread, row, query_fp8, shared_query, copy, load_columns
    ):
        n_passes = load_columns // 16
        if cutlass.const_expr(self.drain_columns % 16 == 0 and self.tile[1] % 16 == 0):
            col_off = thread // 8
            chunk = thread % 8
            batch = 5
            n_batches = (n_passes + batch - 1) // batch
            for bi in cutlass.range_constexpr(n_batches):
                b0 = bi * batch
                b1 = min(b0 + batch, n_passes)
                bufs = []
                dsts = []
                flags = []
                for k in cutlass.range_constexpr(b1 - b0):
                    (
                        group,
                        row_off,
                        head_base,
                        dst_base,
                        always_valid,
                        always_invalid,
                    ) = self._rescaled_chunk_geom((b0 + k) * 16)
                    dst = cute.local_tile(
                        cute.slice_(
                            shared_query,
                            ((dst_base + col_off, None), 0, chunk // 2, group),
                        ),
                        (16,),
                        (chunk % 2,),
                    )
                    dsts.append(dst)
                    flags.append((always_valid, always_invalid, head_base))
                    if cutlass.const_expr(always_valid):
                        src = cute.local_tile(
                            query_fp8[row + row_off, head_base + col_off, None],
                            (16,),
                            (chunk,),
                        )
                        data = cute.make_rmem_tensor((16,), cutlass.Float8E4M3FN)
                        cute.autovec_copy(src, data)
                        bufs.append(data)
                    elif cutlass.const_expr(always_invalid):
                        bufs.append(None)
                    else:
                        data = cute.make_rmem_tensor((16,), cutlass.Float8E4M3FN)
                        head = head_base + col_off
                        if head < self.heads:
                            src = cute.local_tile(
                                query_fp8[row + row_off, head, None], (16,), (chunk,)
                            )
                            cute.autovec_copy(src, data)
                        bufs.append(data)
                for k in cutlass.range_constexpr(b1 - b0):
                    always_valid, always_invalid, head_base = flags[k]
                    if cutlass.const_expr(always_valid):
                        self._store_rescaled_chunk(bufs[k], dsts[k])
                    elif cutlass.const_expr(always_invalid):
                        self._store_zero_chunk(dsts[k])
                    elif head_base + col_off < self.heads:
                        self._store_rescaled_chunk(bufs[k], dsts[k])
                    else:
                        self._store_zero_chunk(dsts[k])
        else:
            for i in cutlass.range_constexpr(n_passes):
                self._stage_query_chunk(
                    thread + i * 128, row, query_fp8, shared_query, copy
                )
        if cutlass.const_expr(load_columns % 16 != 0):
            if thread < (load_columns % 16) * 8:
                self._stage_query_chunk(
                    thread + n_passes * 128,
                    row,
                    query_fp8,
                    shared_query,
                    copy,
                )

    @cute.jit
    def _stage_query(
        self,
        thread,
        row,
        query_fp8,
        weights,
        shared_query,
        shared_weights,
        copy,
        stage_weights: cutlass.Constexpr[bool] = True,
    ):
        if thread < 128:
            load_columns = self.tile[1] * self.query_groups
            if cutlass.const_expr(self.overlap_query_groups):
                load_columns = self.next_n * self.drain_columns
            if cutlass.const_expr(
                self.cfg.fp16_rescale is True and self.cfg.request_aligned
            ):
                # Resolve chunk validity at compile time and batch loads before
                # E4M3 rescaling so request-aligned passes do not serialize.
                self._stage_rescaled_query(
                    thread, row, query_fp8, shared_query, copy, load_columns
                )
            else:
                # Expose independent loads across the CTA width. Each pass covers
                # 128 lanes of 16 bytes, or 16 query columns.
                for i in cutlass.range_constexpr(load_columns // 16):
                    self._stage_query_chunk(
                        thread + i * 128, row, query_fp8, shared_query, copy
                    )
                if cutlass.const_expr(load_columns % 16 != 0):
                    if thread < (load_columns % 16) * 8:
                        self._stage_query_chunk(
                            thread + (load_columns // 16) * 128,
                            row,
                            query_fp8,
                            shared_query,
                            copy,
                        )
            if cutlass.const_expr(
                not self.cfg.uniform_query_weight and self.cfg.fp16_rescale is not True
            ):
                if cutlass.const_expr(self.cfg.request_aligned):
                    for column in cutlass.range(
                        thread, self.next_n * self.drain_columns, 128
                    ):
                        query_row = row + column // self.drain_columns
                        head = column % self.drain_columns
                        weight = cutlass.Float32(0)
                        if head < self.heads:
                            weight = weights[query_row, head]
                        shared_weights[column, 0] = stage_sample_relu_weight(
                            weight, head, self.cfg
                        )
                else:
                    if thread < self.heads:
                        shared_weights[thread, 0] = stage_sample_relu_weight(
                            weights[row, thread], thread, self.cfg
                        )
            if cutlass.const_expr(self.cfg.fp16_rescale is not True):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
        # Explicit fp16_rescale only: overlaps weight packing with synchronous Q
        # rescaling; unit-scale has no weight array and FP32 uses cp.async.
        elif cutlass.const_expr(
            stage_weights
            and self.cfg.fp16_rescale is True
            and not self.cfg.uniform_query_weight
        ):
            self._stage_fp16_weights(
                thread - WARPS_PER_WARPGROUP * WARP_SIZE,
                row,
                weights,
                shared_weights,
            )
        cute.arch.barrier()

    @cute.jit
    def _acquire_input_dependency(self, starts, ends, pdl: cutlass.Constexpr[bool]):
        if cutlass.const_expr(pdl):
            # On a grouped replay, acquire the preceding call before rewriting bounds.
            # A later layer's K2 reads the bounds the step's first layer published
            # before its own wait; this wait ahead of the trigger keeps that
            # publication complete.
            wait_for_predecessor()
        _publish_inline_sample_bounds(starts, ends, self.next_n)
        if cutlass.const_expr(pdl and self.cfg.pdl_trigger == "early"):
            launch_dependents()

    @cute.kernel
    def primsts(
        self,
        mma,
        key_layout,
        query_layout,
        pages,
        query,
        weights,
        block_table,
        starts,
        ends,
        values,
        upper,
        pdl: cutlass.Constexpr = False,
        extrema=None,
        gather=None,
        aligned_parts=None,
    ):
        thread = cute.arch.thread_idx()[0]
        prefetch_query = cutlass.const_expr(pdl and self.cfg.pdl_prologue)
        inline_metadata = cutlass.const_expr(isinstance(starts, tuple))
        if cutlass.const_expr((pdl or inline_metadata) and not prefetch_query):
            self._acquire_input_dependency(starts, ends, pdl)
        cta = cute.arch.block_idx()[0]
        if cutlass.const_expr(aligned_parts is not None):
            group, part = divmod(cta, aligned_parts)
            first_row = cutlass.Int32(group)
            if cutlass.const_expr(self.cfg.request_aligned):
                first_row *= self.next_n
            last_row = first_row + 1
        else:
            slots = cute.arch.grid_dim()[0]
            capacity_tiles = values.shape[1] // self.tile[0]
            total_tiles = cutlass.Int64(ends.shape[0]) * capacity_tiles
            # Unsigned because begin and finish are never negative; signed division spilled its low half.
            begin = cutlass.Int64(
                cutlass.Uint64(total_tiles * cta) // cutlass.Uint64(slots)
            )
            finish = cutlass.Int64(
                cutlass.Uint64(total_tiles * (cta + 1)) // cutlass.Uint64(slots)
            )
            first_row = cutlass.Int32(begin // capacity_tiles)
            last_row = cutlass.Int32((finish + capacity_tiles - 1) // capacity_tiles)

        cta_layout = cute.make_layout((1, 1, 1, 1))
        single_thread = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        warpgroup = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, WARPS_PER_WARPGROUP * WARP_SIZE
        )
        stage_scales = self.cfg.can_stage_scales and (
            not self.cfg.needs_scale_cap or self.cfg.scorer_register_cap is not None
        )
        key_ring = self.key_resource.sample_ring(
            layout=key_layout,
            pipeline_config=self.key_resource.ring_config(
                self._score_key_stages,
                WARPS_PER_WARPGROUP
                if self.cfg.tma_gather
                else WARPS_PER_WARPGROUP * WARP_SIZE,
                single_thread,
                cta_layout,
                "tma" if self.cfg.tma_gather else self.cfg.gather_completion,
            ),
            scale_rows=self.tile[0] if cutlass.const_expr(stage_scales) else 0,
            scale_slots=self.cfg.gather_lookahead + 1,
        )
        acc_ring = TmemSampleAccResource(
            name="sample_acc",
            pipeline_config=PipelineConfig.create_umma_async_pipeline_cfg(
                num_stages=self.stages,
                producer_group=single_thread,
                consumer_group=warpgroup,
                cta_layout_vmnk=cta_layout,
            ),
            _alloc=TmemAllocation("sample_acc", num_columns=self.columns),
        )
        weight_rows = (
            self.next_n * self.drain_columns if self.cfg.request_aligned else self.heads
        )
        weight_dtype = (
            cutlass.Uint32
            if cutlass.const_expr(self.cfg.fp16_rescale is True)
            else cutlass.Float32
        )
        if cutlass.const_expr(self.cfg.fp16_rescale is True):
            weight_rows = weight_rows // 2
        smem = SmemAllocator()
        # The framework sorts allocations by alignment, so a 128-aligned slot
        # declared first keeps the key ring off SMEM offset 0. SASS of the
        # B32/H32/Q5 score kernel showed the ring at offset 0 making the tile
        # loop recompute sample counts and row bounds (UIADD3 5 -> 46, 82 -> 58
        # registers); at offset 128 the loop matches the hand-written layout.
        tmem_ptr_alloc = smem.add_tmem_ptr(
            SmemAllocation(
                "tmem_ptr_i32", size_bytes=8, dtype=Int32, count=1, alignment=128
            )
        )
        smem.add_resource(key_ring)
        smem.add_resource(acc_ring)
        query_alloc = smem.add(
            SmemAllocation(
                "sample_query",
                size_bytes=cute.cosize(query_layout.outer)
                * cutlass.Float8E4M3FN.width
                // 8,
                alignment=128,
            )
        )
        weights_alloc = None
        if cutlass.const_expr(not self.cfg.uniform_query_weight):
            weights_alloc = smem.add(
                SmemAllocation(
                    "sample_weights",
                    dtype=weight_dtype,
                    count=weight_rows,
                    alignment=16,
                )
            )
        row_stop_alloc = None
        if cutlass.const_expr(not self.cfg.row_aligned):
            row_stop_alloc = smem.add(
                SmemAllocation("sample_row_stop", dtype=Int32, count=1, alignment=4)
            )
        smem.compute_layout()
        tmem_layout = TmemAllocator()
        tmem_layout.add_resource(acc_ring)
        tmem_layout.compute_layout()
        if cutlass.const_expr(tmem_layout.total_tmem_columns > self.columns):
            raise TacticRejected(
                f"TMEM layout needs {tmem_layout.total_tmem_columns} columns, "
                f"more than the {self.columns} the sampler allocates"
            )
        smem_base = smem.allocate()
        block = cute.make_ptr(cutlass.Uint8, smem_base.data_ptr(), assumed_align=128)
        # Warp 0 allocates the accumulator columns before any mbarrier init;
        # every thread then reads the published address.
        tmem_address = cute.make_ptr(
            Int32, smem.get(tmem_ptr_alloc).data_ptr(), cutlass.AddressSpace.smem
        )
        allocator_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 0
        if allocator_warp:
            cute.arch.alloc_tmem(self.columns, tmem_address)
        prims.barrier_cta_sync(barrier_id=self.tmem_bar, thread_count=self.threads)
        tmem_base = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_address)
        if allocator_warp:
            cute.arch.relinquish_tmem_alloc_permit()
        smem.assign_barrier_ptrs()
        key_ring.create()
        acc_ring.create()
        key_pipeline, acc_pipeline = key_ring.pipeline, acc_ring.pipeline
        if cutlass.const_expr(not self.cfg.row_aligned):
            row_stop = smem.get(row_stop_alloc)
            if thread == 0:
                row_stop[0] = last_row
            cute.arch.barrier()
        shared_key = key_ring.ring_operand(block, key_layout)
        if cutlass.const_expr(self.cfg.tma_gather):
            # CUDA Programming Guide, "The Swizzle Modes": TMA requires
            # 128-byte destinations. CuTe's UMMA matrix start address preserves
            # the ring's offset, which can be 128 bytes into the SW128 period.
            assert key_ring._alloc.offset % 128 == 0
            assert key_layout.outer.stride[-1] % 128 == 0
        shared_query = smem_tensor(
            block,
            query_alloc,
            cutlass.Float8E4M3FN,
            query_layout.outer,
            query_layout.inner,
        )
        shared_weights = None
        if cutlass.const_expr(not self.cfg.uniform_query_weight):
            shared_weights = smem_tensor(
                block,
                weights_alloc,
                weight_dtype,
                cute.make_layout((weight_rows, 1)),
            )
        shared_scales = key_ring.staged_scales(
            block, self.tile[0], self.cfg.gather_lookahead + 1
        )
        accumulator = cute.make_tensor(
            tmem_base,
            mma.make_fragment_C(
                cute.append(mma.partition_shape_C(self.tile[:2]), self.stages)
            ).layout,
        )
        fragment_key = mma.make_fragment_A(shared_key)
        fragment_query = mma.make_fragment_B(shared_query)
        pipeline.pipeline_init_arrive(cta_layout, is_relaxed=True)
        pipeline.pipeline_init_wait(cta_layout)

        query_fp8 = cute.make_tensor(
            cute.recast_ptr(query.iterator, dtype=cutlass.Float8E4M3FN),
            cute.make_layout(
                (query.shape[0] // self.heads, self.heads, 128),
                stride=(self.heads * 128, 128, 1),
            ),
        )
        copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=128,
        )
        if cutlass.const_expr(self.cfg.tma_gather):
            key_copy = gather
        else:
            key_copy = cute.make_copy_atom(
                cpasync.CopyG2SOp(),
                cutlass.Float8E4M3FN,
                num_bits_per_copy=self.cfg.gather_bytes * 8,
            )
        flat_pages = cute.make_tensor(
            cute.recast_ptr(pages.iterator, dtype=cutlass.Float8E4M3FN),
            cute.make_layout(cutlass.Int64(2**40)),
        )
        scale_pages = cute.make_tensor(
            cute.recast_ptr(pages.iterator, dtype=cutlass.Float32),
            cute.make_layout(cutlass.Int64(2**38)),
        )
        page_bytes = self.page_size * (128 + 4)
        drain_shape = (self.tile[0], self.drain_columns)
        if cutlass.const_expr(self.acc_dtype == cutlass.Float16):
            # Match K2's packed drain: one low half per TMEM column.
            resident = cute.make_layout(drain_shape, stride=(1 << 16, 2))
            load_op = tcgen05.Ld32x32bOp(
                tcgen05.Repetition(self.drain_columns // 2),
                tcgen05.Pack.PACK_16b_IN_32b,
            )
        else:
            resident = cute.make_layout(drain_shape, stride=(1 << 16, 1))
            load_op = tcgen05.Ld32x32bOp(
                tcgen05.Repetition(self.drain_columns), tcgen05.Pack.NONE
            )
        load_atom = cute.make_copy_atom(load_op, self.acc_dtype)
        tmem_copy = tcgen05.make_tmem_copy(
            load_atom,
            cute.make_tensor(tmem_base, resident),
        )
        thread_copy = tmem_copy.get_slice(thread % 128)
        registers = cute.make_fragment_like(
            thread_copy.partition_D(cute.make_identity_tensor(drain_shape)),
            self.acc_dtype,
        )
        # Each CTA owns a contiguous range of the sample tile plane.
        # Drain the row before its query operand and shared weights are replaced.
        if cutlass.const_expr(self.cfg.row_aligned):
            row_count = 1
        else:
            row_count = row_stop[0] - first_row
        if cutlass.const_expr(prefetch_query):
            # Launch geometry, Q and weights do not depend on the row bounds.
            # The first K gather and every bounds read still follow the acquire.
            if row_count > 0:
                self._stage_query(
                    thread,
                    first_row,
                    query_fp8,
                    weights,
                    shared_query,
                    shared_weights,
                    copy,
                )
            self._acquire_input_dependency(starts, ends, pdl)
        if cutlass.const_expr(aligned_parts is not None):
            span = (part, aligned_parts)
        else:
            span = (begin, finish, capacity_tiles)
        single_row_span = None
        if cutlass.const_expr(self.cfg.row_aligned):
            # Keep one bounds block in SASS before the gather and MMA roles split.
            single_row_span = self.row_span(starts, ends, values, first_row, span)
        keys = SmemPagedGatheredKResource.from_ring(
            shared_scales=shared_scales,
            owner=self,
            coordinates=(thread,),
            operands=(
                mma,
                shared_key,
                fragment_key,
                fragment_query,
                accumulator,
                flat_pages,
                scale_pages,
                shared_weights,
                values,
                upper,
                block_table,
                page_bytes,
                tmem_base,
                resident,
                tmem_copy,
                thread_copy,
                registers,
                key_copy,
            ),
            participants=(key_pipeline, acc_pipeline),
        )
        state = TmemSampleAccResource(
            bounds=(starts, ends),
            extrema=extrema,
            keys=keys,
            name="sample_state",
            query_copy=copy,
            query_prefetched=prefetch_query,
            query_stage=(query_fp8, weights, shared_query, shared_weights),
            row_bounds=(starts, ends)
            if cutlass.const_expr(self.cfg.request_aligned and not inline_metadata)
            else None,
            rows=(first_row, row_count, span),
            single_row_span=single_row_span,
            top_k=self.cfg.top_k,
            sample_limit=self.cfg.sample_limit,
        )
        # One task manager runs the CTA's rows: the gather warps and the MMA
        # warp each loop over them and meet at the same per-row barriers.
        manager = _ProductionTaskManager(
            tasks=sample_tasks(state),
            resource_dependency_graph={state: []},
            verbose=False,
        )
        manager.setup_resources_and_tasks()
        manager.run()
        if allocator_warp:
            cute.arch.dealloc_tmem(tmem_base, self.columns)
        if cutlass.const_expr(pdl and self.cfg.pdl_trigger != "early"):
            launch_dependents()


def _sample_rows_signature(tensor, *, fixed_rows=False):
    if isinstance(tensor, tuple):
        return tuple(
            _sample_rows_signature(item, fixed_rows=fixed_rows) for item in tensor
        )
    if isinstance(tensor, float):
        return 1.0
    if not isinstance(tensor, torch.Tensor):
        return tensor
    return TensorSignature.bind(tensor, axes=() if fixed_rows else (0,))


@dataclass
class SamplePipelineMaxCtas:
    """Own the compiled score/proposal pair without sampler-local schedule state."""

    function: object
    cfg: SampleConfigMaxCtas
    grid_ctas: int
    variant_name: str
    local_metadata: tuple[torch.Tensor, ...] | None = None

    @property
    def score(self):
        return self

    @property
    def partials(self):
        return getattr(self.function, "partials", None)

    @property
    def extrema(self):
        return getattr(self.function, "extrema", None)

    def _arguments(self, arguments):
        if isinstance(self.function, DecodeProposalPipeline):
            return arguments
        return (
            *_inline_bounds_arguments(arguments, self.local_metadata),
            self.grid_ctas,
        )

    def stages(self, arguments):
        return (("K1", self.function, self._arguments(arguments)),)

    def __call__(self, *arguments):
        return self.function(*self._arguments(arguments))


_PIPELINE_SCORER_CTAS_PER_SM = 2


def decode_sample_overlap(sampler, tactic, values, num_sms) -> CaptureKernelSpec | None:
    """Identify a short scorer and the graph nodes after it in its launch call."""
    score = sampler.score
    if not isinstance(sampler, SamplePipelineMaxCtas):
        # The pipeline scorer's two-slot grid keeps at most two CTAs per SM
        # on average, limiting displacement when K2 enters.
        if score.grid_ctas > _PIPELINE_SCORER_CTAS_PER_SM * num_sms:
            return None
        return CaptureKernelSpec(
            symbol=f"kernel_cutlass_primsts_{score.variant_name}",
            tmem_columns=score.cfg.num_tmem_cols,
            grid_ctas=score.grid_ctas,
        )

    cfg = score.cfg
    score_rows = (
        values.shape[0] // cfg.next_n if cfg.request_aligned else values.shape[0]
    )
    sample_tiles = values.shape[1] // ATTN_SCORE_TILING.mma_m
    if score.grid_ctas < score_rows * sample_tiles:
        # A multi-tile scorer loses throughput when K2 takes slots and
        # bandwidth from its live gather loop.
        return None
    # A split histogram has separate partial and merge launches. Other
    # proposals publish thresholds in one launch after the scorer.
    split_histogram = (
        tactic.proposal == "parallel_histogram" and not tactic.proposal_cluster_size
    )
    return CaptureKernelSpec(
        symbol=f"kernel_cutlass_primsts_{score.variant_name}",
        tmem_columns=cfg.num_tmem_cols,
        followers=2 if split_histogram else 1,
        grid_ctas=score.grid_ctas,
    )


def validate_max_ctas_tactic(tactic):
    """The gather/drain warpgroup shares the reference 128-key sample tile."""
    if tactic.allow_serial_accumulator:
        raise TacticRejected(
            "max_ctas sampling uses its own scoring grid and accumulator ring"
        )
    if tactic.proposal == "standalone":
        raise TacticRejected(
            "max_ctas sampling uses reference or parallel_histogram proposal"
        )
    for name, value in (
        ("num_epi_wg", 1),
        ("num_q_stages", 1),
        ("tile_kv", 128),
        ("kv_per_work_item", 128),
        ("samples_per_stage", None),
        ("stage_unroll", None),
    ):
        if getattr(tactic, name) not in (None, value):
            raise TacticRejected(f"max_ctas sampler requires {name}={value}")
    if tactic.proposal == "parallel_histogram" and tactic.pdl_trigger not in (
        None,
        "early",
    ):
        raise TacticRejected("max_ctas parallel proposal requires early PDL")
    _validate_max_ctas_options(tactic, allow_unset=True)


_REFERENCE_PROPOSAL_THREADS = WARP_SIZE * WARPS_PER_WARPGROUP
_REFERENCE_PROPOSAL_SCORE_VECTOR = 4
# Round the register cache and bin arithmetic up to 40 registers per thread.
_WIDE_REFERENCE_PROPOSAL_REGISTER_CAP = 40


def _validate_sample_plane(width, name):
    if width < 512 or width & (width - 1):
        raise TacticRejected(
            f"{name} sampler needs a power-of-two sample plane of at least 512"
        )


def resolve_max_ctas_sample_scorer(
    *,
    rows,
    capacity,
    heads,
    page_size,
    next_n,
    top_k,
    math_mode,
    sms,
    smem_capacity,
    tactic,
    balanced,
    arch,
    pdl=False,
    inline_metadata=False,
    uniform_query_weight=False,
    sample_limit=None,
    sample_rank_sigma=None,
    fp16_rescale=None,
):
    validate_max_ctas_tactic(tactic)
    _validate_sample_plane(capacity, "max_ctas")
    request_aligned = sampler_binding.share_draws(tactic, next_n)
    score_rows = rows
    tile_q = None
    if request_aligned:
        if rows % next_n:
            raise TacticRejected("shared sample draws need complete multi-row requests")
        tile_q = sampler_binding.max_ctas_query_tile(
            tactic, heads, next_n, smem_capacity
        )
        request_aligned = tile_q is not None
        if request_aligned:
            score_rows = rows // next_n
    elif tactic.tile_q is not None:
        raise TacticRejected("sampler tile_q requires aligned multi-row scoring")
    options, slots, umma, keys = sampler_binding.max_ctas_slots(
        rows,
        score_rows,
        capacity=capacity,
        sms=sms,
        tactic=tactic,
        balanced=balanced,
        request_aligned=request_aligned,
    )
    if isinstance(arch, str):
        arch = AttnScoreArchitectures.targets.get(arch, AttnScoreArchitectures.default)
    shared_sample_bounds = tactic.shared_sample_bounds
    if shared_sample_bounds is None:
        shared_sample_bounds = sampler_binding.shared_sample_bounds(
            tactic,
            capacity,
            arch=arch.name,
            math_mode=math_mode,
            next_n=next_n,
            rows=rows,
            score_rows=score_rows,
            slots=slots,
            sms=sms,
            request_aligned=request_aligned,
        )
    config_type, extra = SampleConfigMaxCtas, {}
    if tactic.proposal == "parallel_histogram":
        config_type = (
            ParallelSampleExtremaConfigMaxCtas
            if tactic.score_tile_extrema
            else ParallelSampleConfigMaxCtas
        )
        extra["proposal_ctas"] = tactic.proposal_ctas or DEFAULT_PROPOSAL_CTAS
    cfg = config_type(
        uniform_query_weight=uniform_query_weight,
        fp16_rescale=fp16_rescale,
        heads=heads,
        page_size=page_size,
        next_n=next_n,
        top_k=top_k,
        math_mode=math_mode,
        score_slots=slots,
        arch=arch,
        smem_capacity=smem_capacity,
        num_kv_stages=keys,
        num_umma_stages=umma,
        # An explicit per-row split gives every CTA one row, so it needs no
        # shared row bound or cross-row pipeline state.
        row_aligned=(
            options["_score_slots"] is None
            or tactic.row_aligned
            # A prefetched per-row grid with one CTA per capacity tile has
            # a static query row before the bounds become available.
            or (
                tactic.pdl_prologue is not None and tactic.cta_shards == capacity // 128
            )
        ),
        tile_q=tile_q,
        pdl_prologue=tactic.pdl_prologue is not None,
        tma_gather=bool(tactic.tma_gather),
        gather_bytes=tactic.gather_bytes or 16,
        gather_lookahead=tactic.gather_lookahead
        if tactic.gather_lookahead is not None
        else 0,
        gather_warps=tactic.gather_warps or WARPS_PER_WARPGROUP,
        proposal_warps=sampler_binding.max_ctas_proposal_warps(tactic, capacity),
        relu_alu_count=(tactic.relu_alu_count or 0) if fp16_rescale is None else 0,
        relu_alu_period=(tactic.relu_alu_period or 0) if fp16_rescale is None else 0,
        pdl_trigger=tactic.pdl_trigger
        or ("score_complete" if shared_sample_bounds else "early"),
        gather_completion=tactic.gather_completion or "wait_group",
        shared_sample_bounds=shared_sample_bounds,
        cache_proposal_scores=sampler_binding.cache_reference_proposal(
            tactic, rows, sms, capacity
        ),
        pdl=pdl,
        sample_metadata="inline" if inline_metadata else "sep",
        sample_limit=sample_limit,
        sample_rank_sigma=sample_rank_sigma,
        proposal_cluster_size=tactic.proposal_cluster_size,
        **extra,
    )
    return DecodeSamplerMaxCtas(cfg), slots


def _sample_extrema(values):
    rows, samples = values.shape
    return torch.empty(
        (rows, samples // WARP_SIZE, 2), dtype=torch.int32, device=values.device
    )


def _compile_decode_proposal(proposal, arguments, compile_stage, cfg):
    # Bound methods (with_extrema) share the proposal owner's cache identity.
    owner = getattr(proposal, "__self__", proposal)
    if cfg.sample_rank_sigma is not None:
        owner.sample_rank_sigma = cfg.sample_rank_sigma
    if cfg.sample_limit is not None:
        owner.sample_limit = cfg.sample_limit
    return compile_stage(
        proposal,
        arguments,
        registers=isinstance(proposal, WideReferenceProposal),
        persistent=True,
        signature=_sample_rows_signature(arguments),
    )


def compile_max_ctas_sampler(
    kernel, slots, sample_args, compile_stage, *, local_metadata=None
):
    values = sample_args[6]
    _validate_sample_plane(values.shape[1], "lean")
    cfg = kernel.cfg
    inline = cfg.sample_metadata == "inline"
    if (local_metadata is not None) != inline or (cfg.pdl and sample_args[-1] is None):
        raise RuntimeError("max_ctas sampler was resolved for a different launch")
    args = (*sample_args[:-1], sample_args[-1] if cfg.pdl else None)
    parallel = isinstance(cfg, ParallelSampleConfigMaxCtas)
    separate = parallel or cfg.proposal_warps > WARPS_PER_WARPGROUP
    extrema = None
    if separate:
        threads = cfg.proposal_warps * WARP_SIZE
        if parallel:
            with_extrema = isinstance(cfg, ParallelSampleExtremaConfigMaxCtas)
            proposal, partials = build_histogram_proposal(
                top_k=cfg.top_k,
                parts=cfg.proposal_ctas,
                rows=values.shape[0],
                device=values.device,
                pdl=cfg.pdl,
                cluster_size=cfg.proposal_cluster_size,
                threads=threads,
                extrema_tile_size=WARP_SIZE if with_extrema else 0,
            )
            if with_extrema:
                extrema = _sample_extrema(values)
                proposal = proposal.with_extrema
        else:
            partials = None
            proposal = WideReferenceProposal(
                top_k=cfg.top_k, threads=threads, plane_width=values.shape[1]
            )
        runner = DecodeProposalPipeline(
            None,
            None,
            partials,
            extrema,
            local_metadata,
            cluster_proposal=parallel and cfg.proposal_cluster_size is not None,
            score_launch=(slots,),
        )
        score_args = runner.score_arguments(args)
    else:
        score_args = (*_inline_bounds_arguments(args, local_metadata), slots)

    def score_entry(scorer):
        if not separate:
            return scorer
        return scorer.launch_score if extrema is None else scorer.with_extrema

    signature = _sample_rows_signature(score_args)
    if cfg.scorer_register_cap is None:
        score = compile_stage(
            score_entry(kernel), score_args, persistent=True, signature=signature
        )
    else:
        uncapped = DecodeSamplerMaxCtas(cfg.with_scorer_spill_check(False))
        score, spill_free = compile_stage(
            score_entry(kernel),
            score_args,
            persistent=True,
            signature=signature,
            fallback_stage=score_entry(uncapped),
        )
        if not spill_free:
            cfg = uncapped.cfg
    if separate:
        runner.score = score
        runner.proposal = _compile_decode_proposal(
            proposal,
            runner.proposal_arguments(args),
            compile_stage,
            cfg,
        )
    else:
        runner = score
    return SamplePipelineMaxCtas(
        runner, cfg, slots, kernel.variant_name, local_metadata
    )


DEFAULT_PROPOSAL_CTAS = 8


@cute.jit
def _proposal_histogram_range(minimum, maximum):
    """Resolve numeric bucket scaling and the ordered-key fallback."""
    span = maximum - minimum
    low = key_score(maximum)
    high = key_score(minimum)
    scale = cutlass.Float32(0)
    if (high > low) & (high < float("inf")) & (low > float("-inf")):
        scale = cutlass.Float32(255.0) / (high - low)
    shift = cutlass.Int32(0)
    if span > 0:
        shift = max(0, 24 - cutlass.Int32(cute.arch.clz(span)))
    return low, high, scale, shift


class _ProposalMargin:
    sample_rank_sigma = None
    sample_limit = None

    @property
    def _margin_suffix(self):
        settings = (self.sample_rank_sigma, self.sample_limit)
        if settings == (None, None):
            return ""
        digest = hashlib.sha256(str(settings).encode()).hexdigest()
        return f"_s{digest[:16]}"


class ParallelSampleProposal(_ProposalMargin):
    """Each partial CTA reads the common range and owns disjoint sample indices.

    An ordered merge launch reads the completed partial histograms.
    """

    def __init__(
        self, *, top_k, parts=DEFAULT_PROPOSAL_CTAS, threads=256, extrema_tile_size=0
    ):
        if (
            parts < 1
            or parts > 32
            or parts & (parts - 1)
            or threads not in (128, 256, 512)
        ):
            raise TacticRejected(
                "parts must be a power of two at most 32; threads must be 128/256/512"
            )
        self.top_k = top_k
        self.parts = parts
        self.threads = threads
        self.barrier = 1
        if extrema_tile_size:
            self.extrema_tile_size = extrema_tile_size

    def __repr__(self):
        digest = hashlib.sha256(
            json.dumps(vars(self), sort_keys=True).encode()
        ).hexdigest()[:8]
        return f"p{self.parts}_t{self.threads}_k{self.top_k}_c{digest}"

    @cute.jit
    def __call__(
        self,
        starts,
        ends,
        values,
        upper,
        thresholds,
        partials,
        cursors,
        stream: cuda_driver.CUstream,
    ):
        self.launch(starts, ends, values, upper, thresholds, partials, cursors, stream)

    @cute.jit
    def launch(
        self,
        starts,
        ends,
        values,
        upper,
        thresholds,
        partials,
        cursors,
        stream: cuda_driver.CUstream,
        extrema=None,
    ):
        self.primsts_indexer_samp_hist(
            starts,
            ends,
            values,
            partials,
            cursors is not None,
            extrema,
        ).launch(
            grid=(self.parts, starts.shape[0], 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=cursors is not None,
        )
        self.primsts_indexer_samp_merge(
            starts, ends, values, upper, thresholds, partials, cursors
        ).launch(
            grid=(starts.shape[0], 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=cursors is not None,
        )

    @cute.jit
    def with_extrema(
        self,
        starts,
        ends,
        values,
        upper,
        thresholds,
        partials,
        cursors,
        extrema,
        stream: cuda_driver.CUstream,
    ):
        self.launch(
            starts,
            ends,
            values,
            upper,
            thresholds,
            partials,
            cursors,
            stream,
            extrema,
        )

    @cute.kernel
    def primsts_indexer_samp_hist(
        self,
        starts,
        ends,
        values,
        partials,
        pdl: cutlass.Constexpr,
        extrema=None,
    ):
        tid = cute.arch.thread_idx()[0]
        part, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(pdl):
            launch_dependents()
            wait_for_predecessor()
        run_row_proposal(
            SmemProposalResource(
                name="partial_histogram",
                body=self.publish_partial,
                arguments=(starts, ends, values, partials, extrema, tid, part, row),
                histogram_words=max(
                    _SAMPLE_HISTOGRAM_WORDS, 2 * (self.threads // WARP_SIZE)
                ),
                scalar_words=0,
            ),
            warps=self.threads // WARP_SIZE,
        )

    @cute.jit
    def publish_partial(
        self, starts, ends, values, partials, extrema, tid, part, row, hist, scalars
    ):
        minimum, maximum = self.build_histogram(
            starts, ends, values, extrema, tid, part, row, hist
        )
        subset_barrier(barrier_id=self.barrier, number_of_threads=self.threads)
        for b in cutlass.range(tid, 256, self.threads):
            partials[row, part, b] = hist[b]
        if tid == 0:
            partials[row, part, 256] = cutlass.Int32(minimum)
            partials[row, part, 257] = cutlass.Int32(maximum)

    @cute.jit
    def build_histogram(self, starts, ends, values, extrema, tid, part, row, hist):
        samples = cutlass.Int32(0)
        if ends[row] > starts[row]:
            samples = decode_draw_budget(
                ends[row] - starts[row], self.top_k, values.shape[1], self.sample_limit
            )
        minimum = cutlass.Uint32(0xFFFFFFFF)
        maximum = cutlass.Uint32(0)
        if cutlass.const_expr(extrema is not None):
            # Each extrema record covers the host-bound scorer tile. The
            # arena quotient otherwise lowers to two integer divides in SASS.
            for tile in cutlass.range(
                tid, samples // self.extrema_tile_size, self.threads
            ):
                minimum = min(minimum, cutlass.Uint32(extrema[row, tile, 0]))
                maximum = max(maximum, cutlass.Uint32(extrema[row, tile, 1]))
        else:
            for i in cutlass.range(tid, samples, self.threads):
                value = cutlass.Float32(values[row, i])
                key = score_key(value)
                if value != float("-inf"):
                    minimum = min(minimum, key)
                    maximum = max(maximum, key)
        minimum = cute.arch.warp_redux_sync(minimum, "umin")
        maximum = cute.arch.warp_redux_sync(maximum, "umax")
        if cute.arch.lane_idx() == 0:
            hist[2 * (tid // WARP_SIZE)] = cutlass.Int32(minimum)
            hist[2 * (tid // WARP_SIZE) + 1] = cutlass.Int32(maximum)
        subset_barrier(barrier_id=self.barrier, number_of_threads=self.threads)
        lane = cute.arch.lane_idx()
        minimum = cutlass.Uint32(0xFFFFFFFF)
        maximum = cutlass.Uint32(0)
        if lane < self.threads // WARP_SIZE:
            minimum = cutlass.Uint32(hist[2 * lane])
            maximum = cutlass.Uint32(hist[2 * lane + 1])
        minimum = cute.arch.warp_redux_sync(minimum, "umin")
        maximum = cute.arch.warp_redux_sync(maximum, "umax")
        if minimum > maximum:
            minimum = score_key(cutlass.Float32(float("-inf")))
            maximum = minimum
        _, high, scale, shift = _proposal_histogram_range(minimum, maximum)
        subset_barrier(barrier_id=self.barrier, number_of_threads=self.threads)
        for b in cutlass.range(tid, 256, self.threads):
            hist[b] = 0
        subset_barrier(barrier_id=self.barrier, number_of_threads=self.threads)
        for i in cutlass.range(
            part * self.threads + tid, samples, self.parts * self.threads
        ):
            value = cutlass.Float32(values[row, i])
            key = score_key(value)
            bucket = min(255, cutlass.Int32((key - minimum) >> shift))
            if scale > 0:
                bucket = cutlass.Int32(
                    min(
                        cutlass.Float32(255),
                        max(cutlass.Float32(0), (high - value) * scale),
                    )
                )
            if (value == float("-inf")) | (value != value):
                bucket = cutlass.Int32(255)
            cute.arch.atomic_add(
                (hist.iterator + bucket).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
        return minimum, maximum

    @cute.kernel
    def primsts_indexer_samp_merge(
        self,
        starts,
        ends,
        values,
        sample_info,
        thresholds,
        partials,
        cursors,
    ):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]
        if cutlass.const_expr(cursors is not None):
            launch_dependents()
            wait_for_predecessor()
            if tid == 0:
                cursors[row, 1] = cutlass.Int32(0)
        run_row_proposal(
            SmemProposalResource(
                name="merge",
                body=self.finish_proposal,
                arguments=(
                    row,
                    tid,
                    starts,
                    ends,
                    values,
                    sample_info,
                    thresholds,
                    partials,
                ),
                histogram_words=_SAMPLE_HISTOGRAM_WORDS,
            ),
            warps=WARPS_PER_WARPGROUP,
        )

    @cute.jit
    def finish_proposal(
        self,
        row,
        tid,
        starts,
        ends,
        values,
        sample_info,
        thresholds,
        partials,
        hist,
        scalars,
        cluster_range=None,
        audit_bins=None,
    ):
        width = ends[row] - starts[row]
        samples = decode_draw_budget(
            width, self.top_k, values.shape[1], self.sample_limit
        )
        rank = proposal_rank(width, samples, self.top_k, 6.0, self.sample_rank_sigma)
        high_rank = cutlass.Int32(1)
        if cutlass.const_expr(audit_bins is not None):
            if width <= 0:
                audit_bins[row, 0, tid] = cutlass.Int32(0)
                audit_bins[row, 0, tid + 128] = cutlass.Int32(0)
        if width <= 0:
            if tid == 0:
                thresholds[row] = cutlass.Float32(float("-inf"))
                sample_info[row, 258] = cutlass.Float32(float("nan"))
        elif samples <= 256:
            propose(
                row,
                tid,
                values,
                hist,
                scalars,
                thresholds,
                samples,
                rank,
                self.barrier,
                high_rank,
                sample_info,
            )
        else:
            self.merge_histograms(
                row,
                tid,
                sample_info,
                thresholds,
                partials,
                hist,
                rank,
                cluster_range,
                audit_bins,
            )

    @cute.jit
    def merge_histograms(
        self,
        row,
        tid,
        sample_info,
        thresholds,
        partials,
        hist,
        rank,
        cluster_range=None,
        audit_bins=None,
    ):
        if cutlass.const_expr(cluster_range is None):
            minimum = cutlass.Uint32(partials[row, 0, 256])
            maximum = cutlass.Uint32(partials[row, 0, 257])
        else:
            minimum, maximum = cluster_range
        low, high, scale, shift = _proposal_histogram_range(minimum, maximum)
        n0 = cutlass.Int32(0)
        n1 = cutlass.Int32(0)
        for part in cutlass.range_constexpr(self.parts):
            if cutlass.const_expr(cluster_range is None):
                n0 += partials[row, part, tid]
                n1 += partials[row, part, tid + 128]
            else:
                n0 += self.load_peer(hist.iterator + tid, part)
                n1 += self.load_peer(hist.iterator + tid + 128, part)
        if cutlass.const_expr(audit_bins is not None):
            audit_bins[row, 0, tid] = n0
            audit_bins[row, 0, tid + 128] = n1
        scratch = cute.make_tensor(hist.iterator + 256, cute.make_layout(8))
        bucket = self.select_cutoff(tid, (n0, n1), scratch, rank, 2)
        if bucket >= 0:
            self.publish_cutoff(
                row,
                sample_info,
                thresholds,
                bucket,
                minimum,
                maximum,
                low,
                high,
                scale,
                shift,
            )

    @cute.jit
    def select_cutoff(
        self, tid, counts, scratch, rank, bins_per_thread: cutlass.Constexpr
    ):
        threads = 256 // bins_per_thread
        warps = threads // WARP_SIZE
        lane = cute.arch.lane_idx()
        warp = tid // WARP_SIZE
        totals = (cute.arch.warp_redux_sync(counts[0], "add"),)
        if cutlass.const_expr(bins_per_thread == 2):
            totals += (cute.arch.warp_redux_sync(counts[1], "add"),)
        if lane == 0:
            for group in cutlass.range_constexpr(bins_per_thread):
                scratch[group * warps + warp] = totals[group]
        subset_barrier(barrier_id=self.barrier, number_of_threads=threads)

        # Proposal rank is clamped to [1, draws]. Each live draw adds
        # one count, so exactly one bin crosses the rank.
        bucket = cutlass.Int32(-1)
        for group in cutlass.range_constexpr(bins_per_thread):
            segment = group * warps + warp
            earlier = cutlass.Int32(0)
            if lane < segment:
                earlier = scratch[lane]
            prior = cute.arch.warp_redux_sync(earlier, "add")
            if (prior < rank) & (rank <= prior + totals[group]):
                count = counts[group]
                prefix = count
                for step in cutlass.range_constexpr(int(math.log2(WARP_SIZE))):
                    delta = 1 << step
                    other = cute.arch.shuffle_sync_up(
                        prefix, delta, mask=-1, mask_and_clamp=0
                    )
                    if lane >= delta:
                        prefix += other
                cumulative = prior + prefix
                if (cumulative >= rank) & (cumulative - count < rank):
                    bucket = group * threads + tid
        return bucket

    @cute.jit
    def publish_cutoff(
        self,
        row,
        sample_info,
        thresholds,
        bucket,
        minimum,
        maximum,
        low,
        high,
        scale,
        shift,
    ):
        edge = cutlass.Uint64(minimum) + ((cutlass.Uint64(bucket) + 1) << shift) - 1
        upper = cutlass.Uint32(min(edge, cutlass.Uint64(maximum)))
        threshold = key_score(upper)
        if scale > 0:
            threshold = max(low, high - (cutlass.Float32(bucket) + 1.0) / scale)
        thresholds[row] = threshold
        sample_info[row, 256 + 0] = sample_info.element_type(high)
        sample_info[row, 256 + 1] = sample_info.element_type(threshold)
        sample_info[row, 256 + 2] = sample_info.element_type(high)


class WideReferenceProposal(ParallelSampleProposal):
    """Keep a long draw plane in registers across the extrema reduction."""

    ptxas_max_registers = _WIDE_REFERENCE_PROPOSAL_REGISTER_CAP

    def __init__(self, *, top_k, threads, plane_width):
        if threads < 256:
            raise TacticRejected(
                "wide reference proposal requires at least 256 threads"
            )
        super().__init__(
            top_k=top_k, threads=threads, parts=threads // _REFERENCE_PROPOSAL_THREADS
        )
        vector = _REFERENCE_PROPOSAL_SCORE_VECTOR
        rounds, remainder = divmod(plane_width, threads * vector)
        if remainder or not 1 <= rounds <= _PROPOSAL_CACHED_SCORES_PER_THREAD // vector:
            raise TacticRejected("wide reference proposal requires whole score vectors")
        # NCU and SASS show extra coverage and address instructions when a
        # two-vector row uses the four-vector resource fit.
        self.score_vectors = rounds

    def __repr__(self):
        return f"wide_p{self.parts}_t{self.threads}_k{self.top_k}_v{self.score_vectors}{self._margin_suffix}"

    @cute.jit
    def __call__(self, starts, ends, values, upper, thresholds, cursors, stream):
        self.primsts_indexer_samp_proposal(
            starts,
            ends,
            values,
            upper,
            thresholds,
            cursors,
        ).launch(
            grid=(starts.shape[0], 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=cursors is not None,
        )

    @cute.kernel
    def primsts_indexer_samp_proposal(
        self, starts, ends, values, upper, thresholds, cursors
    ):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]
        if cutlass.const_expr(cursors is not None):
            launch_dependents()
            wait_for_predecessor()
            if tid == 0:
                cursors[row, 1] = 0
        width = ends[row] - starts[row]
        if width <= 0:
            if tid == 0:
                thresholds[row] = cutlass.Float32(float("-inf"))
                upper[row, 258] = cutlass.Float32(float("nan"))
        else:
            samples = decode_draw_budget(
                width, self.top_k, values.shape[1], self.sample_limit
            )
            rank = proposal_rank(
                width, samples, self.top_k, 6.0, self.sample_rank_sigma
            )
            run_row_proposal(
                SmemProposalResource(
                    name="wide_proposal",
                    body=self.propose_wide,
                    arguments=(row, tid, values, upper, thresholds, samples, rank),
                    histogram_words=max(_SAMPLE_HISTOGRAM_WORDS, self.parts * 256),
                    scalar_words=2 * (self.threads // WARP_SIZE),
                ),
                warps=self.threads // WARP_SIZE,
            )

    @cute.jit
    def propose_wide(
        self, row, tid, values, upper, thresholds, samples, rank, hist, scratch
    ):
        minimum = cutlass.Uint32(0xFFFFFFFF)
        maximum = cutlass.Uint32(0)
        vector = _REFERENCE_PROPOSAL_SCORE_VECTOR
        round_size = self.threads * vector
        rounds = self.score_vectors
        row_pointer = values.iterator + cutlass.Int64(row) * values.stride[0]
        cached = cute.make_rmem_tensor((rounds, vector), cutlass.Float32)
        # Issue independent vector loads before the range reduction uses them.
        for step in cutlass.range_constexpr(rounds):
            base = step * round_size + tid * vector
            if base < samples:
                scores = cute.make_tensor(
                    (row_pointer + base).align(16),
                    cute.make_layout(vector),
                ).load()
                for element in cutlass.range_constexpr(vector):
                    cached[step, element] = scores[element]
        for step in cutlass.range_constexpr(rounds):
            base = step * round_size + tid * vector
            if base < samples:
                for element in cutlass.range_constexpr(vector):
                    if base + element < samples:
                        value = cached[step, element]
                        if value != float("-inf"):
                            key = score_key(value)
                            minimum = min(minimum, key)
                            maximum = max(maximum, key)
        minimum = cute.arch.warp_redux_sync(minimum, "umin")
        maximum = cute.arch.warp_redux_sync(maximum, "umax")
        lane = cute.arch.lane_idx()
        if lane == 0:
            scratch[2 * (tid // WARP_SIZE)] = Int32(minimum)
            scratch[2 * (tid // WARP_SIZE) + 1] = Int32(maximum)
        # Private warpgroup bins reduce contention at popular scores.
        group = tid // _REFERENCE_PROPOSAL_THREADS
        lane_in_group = tid % _REFERENCE_PROPOSAL_THREADS
        row_hist = cute.make_tensor(hist.iterator + group * 256, cute.make_layout(256))
        row_hist[lane_in_group] = 0
        row_hist[lane_in_group + _REFERENCE_PROPOSAL_THREADS] = 0
        cute.arch.barrier()
        minimum = cutlass.Uint32(0xFFFFFFFF)
        maximum = cutlass.Uint32(0)
        if lane < self.threads // WARP_SIZE:
            minimum = cutlass.Uint32(scratch[2 * lane])
            maximum = cutlass.Uint32(scratch[2 * lane + 1])
        minimum = cute.arch.warp_redux_sync(minimum, "umin")
        maximum = cute.arch.warp_redux_sync(maximum, "umax")
        if minimum > maximum:
            minimum = score_key(cutlass.Float32(float("-inf")))
            maximum = minimum
        low, high, scale, shift = _proposal_histogram_range(minimum, maximum)
        for step in cutlass.range_constexpr(rounds):
            base = step * round_size + tid * vector
            if base < samples:
                for element in cutlass.range_constexpr(vector):
                    if base + element < samples:
                        bucket = _proposal_bucket(
                            cached[step, element],
                            minimum,
                            high,
                            scale,
                            shift,
                            False,
                        )
                        _increment_histogram(row_hist, bucket)
        cute.arch.barrier()
        if tid < 256:
            count = cutlass.Int32(0)
            for part in cutlass.range_constexpr(self.parts):
                count += hist[part * 256 + tid]

            bucket = self.select_cutoff(tid, (count,), scratch, rank, 1)
            if bucket >= 0:
                self.publish_cutoff(
                    row,
                    upper,
                    thresholds,
                    bucket,
                    minimum,
                    maximum,
                    low,
                    high,
                    scale,
                    shift,
                )


class ClusteredSampleProposal(ParallelSampleProposal):
    """Merge a row's histogram in cluster shared memory."""

    @cute.jit
    def launch(
        self,
        starts,
        ends,
        values,
        upper,
        thresholds,
        audit_bins,
        cursors,
        stream: cuda_driver.CUstream,
        extrema=None,
    ):
        self.primsts_indexer_samp_hist_cluster(
            starts, ends, values, upper, thresholds, audit_bins, cursors, extrema
        ).launch(
            grid=(self.parts, starts.shape[0], 1),
            block=(self.threads, 1, 1),
            cluster=(self.parts, 1, 1),
            stream=stream,
            use_pdl=cursors is not None,
        )

    @cute.jit
    def load_peer(self, pointer, part):
        peer = prims.cvta_to(prims.mapa(pointer, part), prims.CvtaSpace.SHARED)
        return prims.load_ext(peer, shared_space=prims.SharedSpace.shared_cluster)

    @cute.kernel
    def primsts_indexer_samp_hist_cluster(
        self,
        starts,
        ends,
        values,
        upper,
        thresholds,
        audit_bins,
        cursors,
        extrema,
    ):
        tid = cute.arch.thread_idx()[0]
        part, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(cursors is not None):
            launch_dependents()
            wait_for_predecessor()
        run_row_proposal(
            SmemProposalResource(
                name="cluster_histogram",
                body=self.propose_cluster,
                arguments=(
                    starts,
                    ends,
                    values,
                    upper,
                    thresholds,
                    audit_bins,
                    cursors,
                    extrema,
                    tid,
                    part,
                    row,
                ),
                histogram_words=_SAMPLE_HISTOGRAM_WORDS,
            ),
            warps=self.threads // WARP_SIZE,
        )

    @cute.jit
    def propose_cluster(
        self,
        starts,
        ends,
        values,
        upper,
        thresholds,
        audit_bins,
        cursors,
        extrema,
        tid,
        part,
        row,
        hist,
        scalars,
    ):
        minimum, maximum = self.build_histogram(
            starts, ends, values, extrema, tid, part, row, hist
        )
        cute.arch.cluster_arrive(aligned=True)
        cute.arch.cluster_wait()
        if (part == 0) & (tid < 128):
            if cutlass.const_expr(cursors is not None):
                if tid == 0:
                    cursors[row, 1] = cutlass.Int32(0)
            self.finish_proposal(
                row,
                tid,
                starts,
                ends,
                values,
                upper,
                thresholds,
                None,
                hist,
                scalars,
                (minimum, maximum),
                audit_bins,
            )
        # The other CTAs must keep their shared bins live while the leader reads.
        cute.arch.cluster_arrive(aligned=True)
        cute.arch.cluster_wait()


def build_histogram_proposal(
    *,
    top_k,
    parts,
    rows,
    device,
    pdl,
    cluster_size=None,
    threads=256,
    extrema_tile_size=0,
):
    if cluster_size is None:
        return (
            ParallelSampleProposal(
                top_k=top_k,
                parts=parts,
                threads=threads,
                extrema_tile_size=extrema_tile_size,
            ),
            torch.empty((rows, parts, 258), dtype=torch.int32, device=device),
        )
    # Only isolated correctness runs need to read back the reduced bins.
    audit_bins = (
        None if pdl else torch.empty((rows, 1, 256), dtype=torch.int32, device=device)
    )
    return (
        ClusteredSampleProposal(
            top_k=top_k,
            parts=cluster_size,
            threads=threads,
            extrema_tile_size=extrema_tile_size,
        ),
        audit_bins,
    )


def _inline_bounds_arguments(arguments, local_metadata):
    if local_metadata is None:
        return arguments
    return (*arguments[:4], (arguments[4], *local_metadata), *arguments[5:])


def _decode_proposal_arguments(arguments, partials, extrema, *, cluster_proposal):
    scratch = (partials,) if cluster_proposal or partials is not None else ()
    args = (*arguments[4:9], *scratch, arguments[-1])
    return args if extrema is None else (*args, extrema)


@dataclass
class DecodeProposalPipeline:
    """Own proposal scratch and preserve the existing sampler argument ABI."""

    score: object
    proposal: object
    partials: torch.Tensor | None
    extrema: torch.Tensor | None = None
    local_metadata: tuple[torch.Tensor, ...] | None = None
    cluster_proposal: bool = False
    score_launch: tuple = ()

    def score_arguments(self, arguments):
        arguments = (
            *_inline_bounds_arguments(arguments, self.local_metadata),
            *self.score_launch,
        )
        return arguments if self.extrema is None else (*arguments, self.extrema)

    def proposal_arguments(self, arguments):
        return _decode_proposal_arguments(
            arguments,
            self.partials,
            self.extrema,
            cluster_proposal=self.cluster_proposal,
        )

    def __call__(self, *arguments):
        self.score(*self.score_arguments(arguments))
        self.proposal(*self.proposal_arguments(arguments))


def validate_prims_decode_tactic(tactic):
    """Validate role ownership before the scorer resolves hardware budgets."""
    if tactic.implementation == "max_ctas":
        validate_max_ctas_tactic(tactic)
        return
    if tactic.mode != "auto":
        raise TacticRejected(
            "PrimsTS paged sampling distributes work through metadata; mode must be auto"
        )
    if tactic.num_epi_wg not in (None, 1):
        raise TacticRejected(
            "PrimsTS paged proposal scratch has one math warpgroup owner"
        )
    if tactic.allow_serial_accumulator and (tactic.num_q_stages or 1) != 1:
        raise TacticRejected("serial sampled accumulators require one Q stage")
    if tactic.gather_warps is not None:
        warps = tactic.gather_warps
        if warps < WARPS_PER_WARPGROUP or warps & (warps - 1):
            raise TacticRejected(
                "PrimsTS gather_warps must be a power of two of at least four"
            )
        if (2 * WARPS_PER_WARPGROUP + warps) * WARP_SIZE > 1024:
            raise TacticRejected(
                "PrimsTS gather roles exceed the 1024-thread CTA limit: "
                "32 gather warps already use 1024 threads before math/MMA roles"
            )
    if (
        tactic.num_umma_stages == 1
        and (
            (
                tactic.kv_per_work_item
                or (tactic.samples_per_stage or tactic.tile_kv or 128)
                * sample_stage_unroll(tactic)
            )
            != (tactic.samples_per_stage or tactic.tile_kv or 128)
            or (tactic.num_q_stages or 1) != 1
        )
        and not tactic.allow_serial_accumulator
    ):
        raise TacticRejected(
            "one sampler accumulator stage requires a one-tile work item"
        )


def decode_sample_work_item_ladder(samples, num_sms, *, largest=512):
    """Power-of-two intervals down to one item per SM's share of a sample row."""
    keys_per_sm = (samples + num_sms - 1) // num_sms
    lower = max(0, keys_per_sm - 1).bit_length()
    return tuple(1 << exponent for exponent in range(lower, largest.bit_length()))


def sample_stage_unroll(tactic):
    if tactic.stage_unroll is not None:
        return tactic.stage_unroll
    if tactic.samples_per_stage is not None:
        return 1
    tile = ATTN_SCORE_TILING.mma_m
    return max(1, _PAGED_SAMPLE_ITEM_TILES * tile // (tactic.tile_kv or tile))


def _sample_stage_width(tactic, capacity, sms, tile_kv):
    width = tactic.samples_per_stage
    if width is None:
        return tile_kv
    if (
        tile_kv != ATTN_SCORE_TILING.mma_m
        or width > tile_kv
        or width not in decode_sample_work_item_ladder(capacity, sms)
    ):
        raise TacticRejected(
            "partial sampler stages require one MMA tile and a power-of-two "
            "size at or above the per-SM share of sample capacity"
        )
    if width < tile_kv and sample_stage_unroll(tactic) != 1:
        raise TacticRejected("partial sampler stages require stage_unroll=1")
    if tactic.score_tile_extrema and width < WARP_SIZE:
        raise TacticRejected(
            "sampler score extrema require at least one warp of draws per stage"
        )
    return width


def sample_work_item_length(tactic, *, stage_draws, stage_unroll):
    quantum = stage_draws * stage_unroll
    width = tactic.kv_per_work_item or quantum
    if width % quantum or width >= 1 << 31:
        raise TacticRejected(
            f"sampler kv_per_work_item must be a signed positive multiple of {quantum}"
        )
    return width


_STANDALONE_PROPOSAL_BARRIER = 1


class StandaloneSampleProposal(_ProposalMargin):
    """One row CTA consumes the score plane after the scorer's dependency edge."""

    def __init__(self, *, top_k):
        self.top_k = top_k

    def __repr__(self):
        # CuTe includes the callable representation in its compiled symbol.
        return f"standalone_k{self.top_k}{self._margin_suffix}"

    @cute.jit
    def __call__(
        self,
        starts,
        ends,
        values,
        upper,
        thresholds,
        cursors,
        stream: cuda_driver.CUstream,
    ):
        self.primsts_indexer_samp_proposal(
            starts, ends, values, upper, thresholds, cursors
        ).launch(
            grid=(starts.shape[0], 1, 1),
            block=(WARPS_PER_WARPGROUP * WARP_SIZE, 1, 1),
            stream=stream,
            use_pdl=cursors is not None,
        )

    @cute.kernel
    def primsts_indexer_samp_proposal(
        self, starts, ends, values, upper, thresholds, cursors
    ):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]
        if cutlass.const_expr(cursors is not None):
            # K2 may prepare independent inputs while this CTA waits for scores.
            launch_dependents()
            wait_for_predecessor()
            if tid == 0:
                cursors[row, 1] = Int32(0)
        width = ends[row] - starts[row]
        if width <= 0:
            if tid == 0:
                thresholds[row] = Float32(float("-inf"))
                upper[row, _SAMPLE_UPPER_HIGH_INDEX] = Float32(float("nan"))
        else:
            samples = decode_sample_count(
                width, self.top_k, values.shape[1], self.sample_limit
            )
            rank = proposal_rank(
                width, samples, self.top_k, 6.0, self.sample_rank_sigma
            )
            run_row_proposal(
                SmemProposalResource(
                    name="proposal",
                    body=self.propose_row,
                    arguments=(row, tid, values, thresholds, samples, rank, upper),
                    histogram_words=_SAMPLE_HISTOGRAM_WORDS,
                ),
                warps=WARPS_PER_WARPGROUP,
            )

    @cute.jit
    def propose_row(
        self, row, tid, scores, thresholds, samples, rank, upper, hist, scalars
    ):
        propose(
            row,
            tid,
            scores,
            hist,
            scalars,
            thresholds,
            samples,
            rank,
            _STANDALONE_PROPOSAL_BARRIER,
            Int32(1),
            upper,
        )
