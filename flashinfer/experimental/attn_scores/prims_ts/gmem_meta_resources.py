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

"""GMEM metadata: tile metadata and the block table."""

from dataclasses import dataclass
from math import gcd
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cute.arch import WARP_SIZE
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    TaskLocalVariable,
    WorkTileInfo,
    consumer_work,
)

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import (
    sampler_upper_fp8 as sample_reference,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.selection import (
    runtime_samples,
)

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.policy_q4_128 import (
    runtime_samples as growing_samples,
)

from .attn_score_config import AttnScoreConfig


@cute.jit
def decode_request_length(lengths: cute.Tensor, request: Int32) -> Int32:
    if cutlass.const_expr(cute.rank(lengths.shape) == 2):
        return Int32(lengths[(request, 0)])
    return Int32(lengths[request])


@cute.jit
def decode_row_end(length: Int32, query: Int32, next_n: Constexpr[int]) -> Int32:
    return cutlass.max(Int32(0), length - next_n + query + 1)


@cute.jit
def decode_sample_bounds(starts, ends, row: Int32, next_n: Constexpr[int]):
    if cutlass.const_expr(isinstance(starts, tuple)):
        seq_lens = starts[1]
        return Int32(0), decode_row_end(
            Int32(seq_lens[row // next_n]), row % next_n, next_n
        )
    return Int32(starts[row]), Int32(ends[row])


@cute.jit
def _visible_power_of_two(width):
    length = max(Int32(1), width)
    shift = 31 - Int32(cute.arch.clz(cutlass.Uint32(length)))
    return min(max(Int32(0), width), Int32(1) << shift)


@cute.jit
def decode_draw_budget(
    width, top_k: Constexpr[int], capacity, sample_limit: Constexpr = None
):
    count = min(runtime_samples(width, top_k), Int32(capacity))
    if cutlass.const_expr(sample_limit is not None):
        count = min(count, _visible_power_of_two(width))
    return count


@cute.jit
def decode_sample_count(
    width,
    top_k: Constexpr[int],
    capacity: Constexpr[int],
    sample_limit: Constexpr = None,
):
    result = decode_draw_budget(width, top_k, capacity, sample_limit)
    if width <= 0:
        result = Int32(0)
    return result


@cute.jit
def prefill_sample_count(cfg: Constexpr, end):
    count = Int32(cfg.sample_fixed)
    if cutlass.const_expr(cfg.sample_fixed == 0):
        count = sample_reference.runtime_samples(
            end,
            cfg.sample_top_k,
            heads=cfg.num_heads,
            coverage=cfg.sample_coverage,
            dsv4=cfg.sample_dsv4,
        )
    if cutlass.const_expr(cfg.sample_limit is not None):
        # The short-window policies reduce draws below 1024. Replace only
        # the ceiling on the growing part of the curve.
        if cutlass.const_expr(cfg.sample_limit > 1024):
            if count >= 1024:
                count = growing_samples(end, cfg.sample_top_k, cfg.sample_limit)
        count = min(min(count, Int32(cfg.sample_limit)), _visible_power_of_two(end))
    return count


@cute.jit
def decode_item_query_coords(cfg: Constexpr[AttnScoreConfig], tile: Int32):
    """First logical query row and request of a decode K2 or pipeline K1 item."""
    if cutlass.const_expr(cfg.next_n is not None):
        tiles_per_request = cute.ceil_div(cfg.next_n, cfg.tile_q)
        request = tile // Int32(tiles_per_request)
        row = request * Int32(cfg.next_n) + (tile % Int32(tiles_per_request)) * Int32(
            cfg.tile_q
        )
        return row, request
    return tile, tile


@cute.jit
def decode_tile_rows(tile: Int32, next_n: Constexpr[int], tile_q: Constexpr[int]):
    tiles_per_request = (next_n + tile_q - 1) // tile_q
    first = (tile % tiles_per_request) * tile_q
    return tile // tiles_per_request, first, cutlass.min(tile_q, next_n - first)


@cute.jit
def live_tile_end(
    lengths: cute.Tensor,
    tile: Int32,
    num_tiles: Int32,
    tile_q: Constexpr[int],
    next_n: Constexpr[int],
) -> Int32:
    """Read the last live query's causal end in a paged query tile."""
    end = Int32(0)
    if tile < num_tiles:
        request, first, rows = decode_tile_rows(tile, next_n, tile_q)
        end = decode_row_end(
            decode_request_length(lengths, request),
            first + rows - 1,
            next_n,
        )
    return end


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


@cute.jit
def packed_tile_origin(
    starts: cute.Tensor, tile: Int32, cfg: Constexpr[AttnScoreConfig]
) -> Int32:
    """First stage of a packed tile, in pool coordinates.

    PackedScoreWindows emits monotone starts, including inactive rows at the
    pool end, so the first row gives the minimum. Whole stages preserve the
    16-byte TMA coordinate alignment for FP32 key scales.
    """
    return Int32(starts[tile * cfg.tile_q]) // cfg.tile_kv


@dataclass(kw_only=True)
class GmemMetaResource(MemoryResource):
    """Request metadata and page table read by the load task (source node)."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Physical KV page indices for each request.
    block_table: Any = None
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # Per-request or per-query live KV ends.
    context_lens: Any = None
    # First-item tile, pending flag, context, query row and request across initialization.
    first_item: Any = None
    # Packed first-item row and request, consumed after the CTA init barrier.
    first_row_request: Any = None
    # Contiguous or paged KV input storage.
    kv_pool: Any = None
    # Task-local current physical page.
    page: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Page-table cache used while mapping KV blocks.
    page_cache: Any = None
    # Task-local physical pages of the current KV block.
    pages: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Task-local first query row of the current tile.
    query_start: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Raw request lengths for inline balanced page bounds.
    request_lengths: Any = None
    # Task-local result of the KV bounds check for one store work item.
    store_full: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Intersection of the current query tile's row ranges, in store-task registers.
    store_limits: Any = None
    # Query-tile request indices and causal bounds.
    tile_meta: Any = None
    # Compile-time CLC queue reference; hooks use its task registers and static barriers.
    work_queue: Constexpr[Any] = None

    def __init__(
        self,
        cfg,
        tile_meta,
        block_table,
        context_lens,
        kv_pool=None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.cfg = cfg
        self.tile_meta = tile_meta
        self.block_table = block_table
        self.context_lens = context_lens
        # A block's page (its first token for contiguous KV), or its
        # pages_per_block pages in order for pages smaller than the block.
        per_block = cfg.pages_per_block
        if per_block == 1:
            self.page = TaskLocalVariable(dtype=Int32, default=Int32(0))
        else:
            self.page = TaskLocalVariable(
                dtype=Int32,
                default_factory=lambda: cutlass.vector.full([per_block], 0, Int32),
            )
        blocks = cfg.blocks_per_unit * per_block
        self.pages = TaskLocalVariable(
            dtype=Int32,
            default_factory=lambda: cutlass.vector.full([blocks], 0, Int32),
        )
        self.query_start = TaskLocalVariable(dtype=Int32, default=Int32(0))
        self.store_full = TaskLocalVariable(
            dtype=cutlass.Boolean, default=cutlass.Boolean(False)
        )
        if cfg.buffered_store and not cfg.precompute_store_bounds:
            self.store_limits = cutlass.Array(Int32, 2, space=cutlass.AddressSpace.rmem)
        # Load-warp page cache: lane i holds page (base + i) of the current
        # request row, so 32 consecutive blocks cost one coalesced load;
        # then the base, and (pages smaller than a block) the page count.
        self.page_cache = cutlass.Array(Int32, 3, space=cutlass.AddressSpace.rmem)
        self.first_item = cutlass.Array(Int32, 5, space=cutlass.AddressSpace.rmem)
        self.first_row_request = cutlass.Array(
            Int64, 1, space=cutlass.AddressSpace.rmem
        )

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def prepare_store_limits(self, stage_info: StageInfo) -> None:
        # SASS feeds lane-level key predicates into every admission VOTE.
        # Intersect the rows once so full work items can omit those predicates.
        cfg = self.cfg
        q = Int32(stage_info.work_tile.tile_idx[0])
        if cutlass.const_expr(
            cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
        ):
            first_row = q * cfg.tile_q
            live = cutlass.min(
                Int32(cfg.tile_q), Int32(self.tile_meta.shape[0]) - first_row
            )
        else:
            first_row = Int32(self.tile_meta[q, 0])
            live = Int32(self.tile_meta[q, 2])
        latest = Int32(0)
        earliest = Int32(0x7FFFFFFF)
        if cutlass.const_expr(cfg.causal_bounds):
            earliest = Int32(self.tile_meta[q, 3]) + 1
        else:
            lane = Int32(cute.arch.lane_idx())
            for group in cutlass.range_constexpr(
                (cfg.tile_q + WARP_SIZE - 1) // WARP_SIZE
            ):
                local = lane + group * WARP_SIZE
                if local < live:
                    if cutlass.const_expr(
                        cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
                    ):
                        start = Int32(self.tile_meta[first_row + local])
                        end = Int32(self.context_lens[first_row + local])
                    else:
                        start = Int32(self.tile_meta[q, 4 + local])
                        end = Int32(self.tile_meta[q, 4 + cfg.tile_q + local])
                    latest = cutlass.max(latest, start)
                    earliest = cutlass.min(earliest, cutlass.max(end, Int32(0)))
            latest = cute.arch.warp_redux_sync(latest, "umax")
            earliest = cute.arch.warp_redux_sync(earliest, "umin")
        # Rebase the common bounds once per item so the score probe can
        # overlap a check based only on the stage loop offset.
        origin = Int32(stage_info.work_tile.tile_idx[1]) * cfg.tile_kv
        self.store_limits[0] = latest - origin
        # A short final query tile also needs the per-row validity predicate.
        self.store_limits[1] = (earliest if live == cfg.tile_q else Int32(0)) - origin

    @consumer_work(returns=(store_full,), work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def full_store_item(self, stage_info: StageInfo) -> cutlass.Boolean:
        cfg = self.cfg
        key = Int32(stage_info.loop_offset) * cfg.tile_kv
        return cfg.store_item_fits_bounds(
            key, self.store_limits[0], self.store_limits[1]
        )

    @consumer_work(returns=(query_start,))
    @cute.jit
    def item_query_start(self, stage_info: StageInfo) -> Int32:
        if cutlass.const_expr(self.cfg.next_n is not None):
            return self._query_coords(Int32(stage_info.work_tile.tile_idx[0]))[0]
        if cutlass.const_expr(self.prefetches_item_pages()):
            query = self.first_item[3]
            if self.first_item[1] == Int32(0):
                query = Int32(
                    self.tile_meta[(Int32(stage_info.work_tile.tile_idx[0]), 0)]
                )
            return query
        if cutlass.const_expr(
            self.cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
        ):
            return Int32(stage_info.work_tile.tile_idx[0]) * Int32(self.cfg.tile_q)
        return Int32(self.tile_meta[(Int32(stage_info.work_tile.tile_idx[0]), 0)])

    @cute.jit
    def _query_coords(self, tile: Int32):
        return decode_item_query_coords(self.cfg, tile)

    @cute.jit
    def _request(self, tile: Int32) -> Int32:
        if cutlass.const_expr(self.cfg.next_n is not None):
            return self._query_coords(tile)[1]
        return Int32(self.tile_meta[(tile, 1)])

    @cute.jit
    def _context_length(self, tile: Int32) -> Int32:
        if cutlass.const_expr(self.request_lengths is not None):
            cfg = self.cfg
            request, first, rows = decode_tile_rows(tile, cfg.next_n, cfg.tile_q)
            return decode_row_end(
                decode_request_length(self.request_lengths, request),
                first + rows - 1,
                cfg.next_n,
            )
        else:
            return Int32(self.context_lens[tile])

    def prefetches_item_pages(self) -> bool:
        return (
            self.cfg.global_pooled
            and self.cfg.sched == "balanced"
            and self.cfg.epi_wg_kv == 1
            and self.cfg.tile_q == 1
            and self.cfg.pages_per_block > 1
        )

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def prefetch_item_pages(self, stage_info: StageInfo) -> None:
        """Read the load task's item pages before waiting for its Q/W stage."""
        if cutlass.const_expr(self.prefetches_item_pages()):
            tile = stage_info.work_tile.tile_idx
            if Int32(tile[1]) < Int32(tile[2]):
                q = Int32(tile[0])
                column = Int32(tile[1]) * Int32(
                    self.cfg.blocks_per_unit * self.cfg.pages_per_block
                )
                base = column & Int32(-cute.arch.WARP_SIZE)
                lane_column = cutlass.min(
                    base + cute.arch.lane_idx(), Int32(self.block_table.shape[1] - 1)
                )
                request = self.first_item[4]
                context = self.first_item[2]
                if cutlass.const_expr(self.cfg.next_n is not None):
                    if self.first_item[1] == Int32(0):
                        request = self._request(q)
                        context = self._context_length(q)
                        self.page_cache[0] = Int32(
                            self.block_table[(request, lane_column)]
                        )
                        self.page_cache[2] = (
                            context + Int32(self.cfg.page_size - 1)
                        ) // Int32(self.cfg.page_size)
                else:
                    if self.first_item[1] == Int32(0):
                        request = Int32(self.tile_meta[(q, 1)])
                        context = Int32(self.context_lens[q])
                    self.page_cache[0] = Int32(self.block_table[(request, lane_column)])
                    self.page_cache[2] = (
                        context + Int32(self.cfg.page_size - 1)
                    ) // Int32(self.cfg.page_size)
            self.first_item[1] = Int32(0)

    @cute.jit
    def clear_first_item_prefetch(self) -> None:
        self.first_item[1] = Int32(0)
        self.first_item[2] = Int32(0)
        self.first_item[4] = Int32(0)

    @cute.jit
    def prefetch_first_item(self, item: WorkTileInfo, context=None) -> None:
        """Prefetch affine pages or explicit metadata before initialization."""
        self.first_item[0] = Int32(item.tile_idx[0])
        self.first_item[1] = Int32(1)
        self.first_item[2] = Int32(0)
        self.first_row_request[0] = Int64(0)
        if cutlass.const_expr(self.cfg.next_n is not None):
            self.page_cache[0] = Int32(0)
            if cutlass.const_expr(self.cfg.pages_per_block <= 1):
                self.page_cache[1] = Int32(0)
            self.first_item[2] = context
            if item.is_valid_tile:
                request = self._request(Int32(item.tile_idx[0]))
                column = Int32(item.tile_idx[1]) * Int32(
                    self.cfg.tile_kv // self.cfg.page_size
                )
                base = column & Int32(-cute.arch.WARP_SIZE)
                lane_column = cutlass.min(
                    base + cute.arch.lane_idx(), Int32(self.block_table.shape[1] - 1)
                )
                self.page_cache[0] = Int32(self.block_table[(request, lane_column)])
                if cutlass.const_expr(self.cfg.pages_per_block <= 1):
                    self.page_cache[1] = base
        else:
            # Lane 0 must load: matching clc_ring[0] makes the SHFL index zero.
            # elect_one() could choose a different lane and would not suffice.
            if item.is_valid_tile & (cute.arch.lane_idx() == Int32(0)):
                q = Int32(item.tile_idx[0])
                self.first_row_request[0] = cute.recast_tensor(self.tile_meta, Int64)[
                    (q, 0)
                ]
                self.first_item[2] = Int32(self.context_lens[q])

    @cute.jit
    def consume_first_item(self, published_row: Int32) -> None:
        """Consume prefetched values after the shared first item is published."""
        # SASS: the SHFL index depends on the post-BAR shared row, keeping
        # metadata return waits after init. Equal tile indices select lane zero.
        delta = published_row ^ self.first_item[0]
        if cutlass.const_expr(self.cfg.next_n is not None):
            # Keep the page return behind the init BAR, as with metadata above.
            self.page_cache[0] = cute.arch.shuffle_sync(
                self.page_cache[0], cute.arch.lane_idx() ^ delta
            )
            context = cute.arch.shuffle_sync(self.first_item[2], delta)
            self.page_cache[2] = (context + Int32(self.cfg.page_size - 1)) // Int32(
                self.cfg.page_size
            )
            row, request = self._query_coords(published_row)
            self.first_item[3] = row
            self.first_item[4] = request
            self.first_item[2] = context
        else:
            row_request = self.first_row_request[0]
            row = cute.arch.shuffle_sync(Int32(row_request), delta)
            request = cute.arch.shuffle_sync(Int32(row_request >> Int64(32)), delta)
            context = cute.arch.shuffle_sync(self.first_item[2], delta)
            self.first_item[3] = row ^ delta
            self.first_item[4] = request ^ delta
            self.first_item[2] = context ^ delta

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def clc_issue(self, stage_info: StageInfo) -> None:
        """Load task, the item's last KV iteration (peeled), before its KV
        loads: the work queue issues the claim for the next item."""
        if cutlass.const_expr(self.cfg.clc_queue):
            self.work_queue.clc_issue_at(stage_info)

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def clc_harvest(self, stage_info: StageInfo) -> None:
        """Load task, the item's last KV iteration (peeled), after its KV
        loads: the work queue harvests the claim and publishes the item."""
        if cutlass.const_expr(self.cfg.clc_queue):
            self.work_queue.clc_harvest_at(stage_info)

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def clc_claim_empty(self, stage_info: StageInfo) -> None:
        """Load task, item prologue: the work queue's claim for an item
        without a KV unit."""
        if cutlass.const_expr(self.cfg.clc_queue):
            self.work_queue.clc_claim_empty_at(stage_info)

    @consumer_work(returns=(page,))
    @cute.jit
    def block_page(
        self,
        stage_info: StageInfo,
        *,
        stream: Constexpr[int] = 0,
        prefetched: Constexpr[bool] = False,
    ):
        if cutlass.const_expr(self.cfg.contiguous_kv):
            return self._block_token(stage_info, stream)
        if cutlass.const_expr(self.cfg.pages_per_block == 1):
            return self._page(stage_info, stream)
        return cutlass.Vector.from_elements(
            self._small_pages(stage_info, stream, prefetched=prefetched), Int32
        )

    @cute.jit
    def _block_index(self, stage_info: StageInfo, stream: Constexpr[int]) -> Int32:
        return Int32(self.cfg.blocks_per_unit) * (
            Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
        ) + Int32(stream)

    @cute.jit
    def _block_token(self, stage_info: StageInfo, stream: Constexpr[int]) -> Int32:
        """Read the pool row of a contiguous KV block.

        Rank-one bounds already carry pool coordinates in the work tile.
        Rank-two bounds add the request offset from block-table column zero.
        Padded blocks cannot publish scores outside the request.
        """
        block = self._block_index(stage_info, stream)
        if cutlass.const_expr(cute.rank(self.tile_meta.shape) == 1):
            return block * Int32(self.cfg.mma_m)
        first = (Int32(stage_info.loop_offset) == 0) & (Int32(stream) == 0)
        if first:
            q = Int32(stage_info.work_tile.tile_idx[0])
            self.page_cache[0] = Int32(
                self.block_table[(Int32(self.tile_meta[(q, 1)]), 0)]
            )
        return self.page_cache[0] + block * Int32(self.cfg.mma_m)

    @cute.jit
    def _small_pages(
        self,
        stage_info: StageInfo,
        stream: Constexpr[int],
        *,
        prefetched: Constexpr[bool] = False,
    ):
        """Pages smaller than the block: block b covers block-table columns
        b * k .. b * k + k - 1 (k = pages_per_block), as _page caches them.
        Columns past the request's pages read page 0 (address-safe; the
        epilogue never publishes their keys), as the hand-scheduled kernel."""
        k = self.cfg.pages_per_block
        page_size = self.cfg.page_size
        q = Int32(stage_info.work_tile.tile_idx[0])
        column = self._block_index(stage_info, stream) * Int32(k)
        refill_stride = gcd(
            self.cfg.stage_unroll * self.cfg.blocks_per_unit, WARP_SIZE // k
        )
        # Work items and loop iterations start on group boundaries. SASS
        # needs a refill predicate only on stages that can start a cache line.
        if cutlass.const_expr(stream % refill_stride == 0):
            first = (Int32(stage_info.loop_offset) == 0) & (Int32(stream) == 0)
            refill = first | ((column & Int32(WARP_SIZE - 1)) == 0)
            if cutlass.const_expr(prefetched):
                refill = ~first & ((column & Int32(WARP_SIZE - 1)) == 0)
            if refill:
                base = column & Int32(-WARP_SIZE)
                last_column = Int32(self.block_table.shape[1] - 1)
                lane_column = cutlass.min(base + cute.arch.lane_idx(), last_column)
                self.page_cache[0] = Int32(
                    self.block_table[(self._request(q), lane_column)]
                )
                self.page_cache[2] = (
                    self._context_length(q) + Int32(page_size - 1)
                ) // Int32(page_size)
        num_pages = self.page_cache[2]
        # A KV block never straddles two cache lines. The lane within the
        # line depends only on the low column bits, even after a runtime cut.
        lane = column & Int32(WARP_SIZE - 1)
        pages = []
        for j in cutlass.range_constexpr(k):
            cached = cute.arch.shuffle_sync(self.page_cache[0], lane + Int32(j))
            page = Int32(0)
            if column + Int32(j) < num_pages:
                page = cached
            pages.append(page)
        return tuple(pages)

    @cute.jit
    def _page(self, stage_info: StageInfo, stream: Constexpr[int]) -> Int32:
        tile = stage_info.work_tile.tile_idx
        q = Int32(tile[0])
        block = Int32(self.cfg.blocks_per_unit) * (
            Int32(tile[1]) + Int32(stage_info.loop_offset)
        ) + Int32(stream)
        num_blocks = (self._context_length(q) + Int32(self.cfg.mma_m - 1)) // Int32(
            self.cfg.mma_m
        )
        # Refill at the item's first block and at every 32-block boundary;
        # lanes past the table read its last column, which no live block uses.
        first = (Int32(stage_info.loop_offset) == 0) & (Int32(stream) == 0)
        if first | ((block & Int32(31)) == 0):
            base = block & Int32(~31)
            last_column = Int32(self.block_table.shape[1] - 1)
            column = cutlass.min(base + cute.arch.lane_idx(), last_column)
            self.page_cache[0] = Int32(self.block_table[(self._request(q), column)])
            self.page_cache[1] = base
        cached = cute.arch.shuffle_sync(self.page_cache[0], block - self.page_cache[1])
        page = Int32(0)
        # The odd block of a final partial pair is scored on an address-safe
        # page; its scores are never published.
        if block < num_blocks:
            page = cached
        return page
