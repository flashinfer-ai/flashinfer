# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Device metadata and boundary scores for the paged PrimsTS selective scorer."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cute.arch import WARP_SIZE
from cutlass.cutlass_dsl import Constexpr
from cutlass.memory import SmemAllocator

from flashinfer.prims_ts.pdl_resources import launch_dependents, wait_for_predecessor
from .attn_score_config import (
    TacticRejected,
    decode_load_bounded_work_unit,
    decode_request_work_unit,
    decode_work_units_differ,
)

# NOTE: Do NOT add global constants here.


@cute.jit
def _preload_boundary_q(inputs, row, tid):
    num_heads = 4
    head_dim = 128
    q_words_per_head = head_dim // 4
    q_words = num_heads * q_words_per_head
    raw_q, _, _ = inputs
    word = cutlass.Int32(0)
    if tid < q_words:
        q_i32 = cute.make_tensor(
            cute.recast_ptr(raw_q.iterator, dtype=cutlass.Int32),
            cute.make_layout(
                (raw_q.shape[0], q_words_per_head),
                stride=(raw_q.stride[0] // 4, 1),
            ),
        )
        word = cutlass.Int32(
            q_i32[row * num_heads + (tid // WARP_SIZE), tid % WARP_SIZE]
        )
    return word


@cute.jit
def _store_boundary_q(word, tid, q_smem):
    q_words = 4 * (128 // 4)
    if tid < q_words:
        q_smem[tid] = word


@cute.jit
def decode_boundary_scores(
    inputs,
    row,
    indices,
    size,
    scratch,
    threads: Constexpr,
    q_smem=None,
):
    # Rank only exact K2 ties; this secondary key never replaces a score.
    num_heads = 4
    head_dim = 128
    page_row_bytes = head_dim + 4
    parts_per_head = head_dim // WARP_SIZE
    raw_q, raw_pages, binding = inputs
    table, weight = binding
    page_size = raw_pages.shape[1] // page_row_bytes
    next_n = raw_q.shape[0] // (num_heads * table.shape[0])
    q = (
        cute.make_tensor(
            cute.recast_ptr(q_smem.iterator, dtype=cutlass.Float8E4M3FN),
            cute.make_layout((num_heads, head_dim), stride=(head_dim, 1)),
        )
        if cutlass.const_expr(q_smem is not None)
        else cute.recast_tensor(raw_q, cutlass.Float8E4M3FN)
    )
    pages = cute.recast_tensor(raw_pages, cutlass.Float8E4M3FN)
    lane = cute.arch.lane_idx()
    warp = cute.arch.thread_idx()[0] // WARP_SIZE
    for item in cutlass.range(warp, size, threads // WARP_SIZE):
        token = indices[item]
        u_tok = cutlass.Uint32(token)
        u_ps = cutlass.Uint32(page_size)
        page = table[row // next_n, Int32(u_tok // u_ps)]
        offset = Int32(u_tok % u_ps) * head_dim
        p64 = Int64(page)
        k0 = cutlass.Float32(pages[p64, offset + lane])
        k1 = cutlass.Float32(pages[p64, offset + WARP_SIZE + lane])
        k2 = cutlass.Float32(pages[p64, offset + 2 * WARP_SIZE + lane])
        k3 = cutlass.Float32(pages[p64, offset + 3 * WARP_SIZE + lane])
        ks = (k0, k1, k2, k3)
        score = cutlass.Float32(0)
        for head in cutlass.range_constexpr(num_heads):
            dot = cutlass.Float32(0)
            for part in cutlass.range_constexpr(parts_per_head):
                d = part * WARP_SIZE + lane
                qv = (
                    q[head, d]
                    if cutlass.const_expr(q_smem is not None)
                    else q[row * num_heads + head, d, 0]
                )
                dot += cutlass.Float32(qv) * ks[part]
            for step in cutlass.range_constexpr(5):
                dot += cute.arch.shuffle_sync_bfly(dot, 1 << step)
            score += max(cutlass.Float32(0), dot)
        if lane == 0:
            if weight >= 0:
                scratch[item] = score.bitcast(Int32)
            else:
                scratch[item] = -score.bitcast(Int32)


decode_boundary_scores.preload_q = _preload_boundary_q
decode_boundary_scores.store_q = _store_boundary_q


def inline_candidate_schedule(lengths, *, l2_raster):
    """Use a singleton column to identify request-group raster cuts."""
    return lengths[:, None] if l2_raster else lengths


def make_candidate_schedule(
    num_tiles,
    num_sms,
    device,
    *,
    prepared_first_item=False,
    query_tiles_per_request=1,
    l2_raster=False,
):
    """Prepare boundaries and optional aligned storage for the first resolved item.

    Columns 0:2 hold boundary (query tile, unit offset) pairs. BALANCE writes
    the first (query tile, begin, stage end, valid) tuple in columns 4:8
    and its unit end in column 2 and context end in column 3 when present.
    The valid word packs the mixed-unit item width above the validity bit.
    """
    import torch

    raster = l2_raster and query_tiles_per_request > 1
    if raster and (not prepared_first_item or num_sms % query_tiles_per_request):
        raise TacticRejected(
            "query raster requires prepared items and whole CTA groups"
        )
    columns = (
        10 + query_tiles_per_request if raster else (8 if prepared_first_item else 2)
    )
    schedule = torch.zeros(
        (num_sms + 1, columns),
        device=device,
        dtype=torch.int32,
    )
    schedule[:, 0].copy_(
        torch.arange(num_sms + 1, device=device, dtype=torch.int32)
        * num_tiles
        // num_sms
    )
    return schedule


@cute.jit
def publish_decode_tile_bounds(
    length,
    row_starts,
    row_ends,
    tile_ends,
    tile_meta,
    tile,
    tid,
    lanes,
    next_n: Constexpr[int],
    tile_q: Constexpr[int],
):
    tiles_per_request = (next_n + tile_q - 1) // tile_q
    request = tile // tiles_per_request
    within = tile % tiles_per_request
    first_in_request = within * tile_q
    first = request * next_n + first_in_request
    valid = cutlass.min(tile_q, next_n - first_in_request)
    if tid == 0:
        tile_meta[(tile, 0)] = first
        tile_meta[(tile, 1)] = request
        tile_meta[(tile, 2)] = valid
        tile_meta[(tile, 3)] = cutlass.max(0, length - next_n + first_in_request)
        tile_ends[tile] = cutlass.max(0, length - next_n + first_in_request + valid)
    for offset in cutlass.range(tid, tile_q, lanes):
        end = cutlass.Int32(0)
        if offset < valid:
            end = cutlass.max(0, length - next_n + first_in_request + offset + 1)
            row_starts[first + offset] = cutlass.Int32(0)
            row_ends[first + offset] = end
        tile_meta[(tile, 4 + offset)] = cutlass.Int32(0)
        tile_meta[(tile, 4 + tile_q + offset)] = end


class DecodeMetadata:
    """Build request-local bounds and query-tile metadata from paged lengths.

    ``seq_lens`` contains key counts after compression, including the keys for
    the current decode step. Query ``t`` of request ``b`` sees keys before
    ``max(0, seq_lens[b] - next_n + t + 1)``. Lengths in ``[0, max_keys]`` and
    live ``block_table`` page ids in ``[0, num_pages)`` are unchecked caller
    preconditions; out-of-range values may return indices past capacity or
    trigger an illegal memory access that faults the CUDA context. Each launch
    overwrites the metadata buffers, including during CUDA graph replay.
    """

    pdl = False
    trigger_dependents_early = False

    def __init__(
        self,
        *,
        next_n: int,
        tile_q: int,
        max_keys: int,
    ):
        if next_n < 1 or tile_q < 1 or max_keys < 1:
            raise TacticRejected("invalid paged decode metadata geometry")
        self.next_n = next_n
        self.tile_q = tile_q
        self.max_keys = max_keys
        self.tiles_per_request = (next_n + tile_q - 1) // tile_q

    @property
    def compile_spec(self):
        return self.next_n, self.tile_q, self.trigger_dependents_early

    @cute.jit
    def _publish_tile(
        self,
        length,
        row_starts,
        row_ends,
        tile_ends,
        tile_meta,
        tile,
    ):
        tid = cute.arch.thread_idx()[0]
        publish_decode_tile_bounds(
            length,
            row_starts,
            row_ends,
            tile_ends,
            tile_meta,
            tile,
            tid,
            128,
            self.next_n,
            self.tile_q,
        )

    @cute.kernel
    def _kernel(
        self,
        seq_lens,
        row_starts,
        row_ends,
        tile_ends,
        tile_meta,
    ):
        if cutlass.const_expr(self.pdl):
            wait_for_predecessor()
            if cutlass.const_expr(self.trigger_dependents_early):
                launch_dependents()
        request = cute.arch.block_idx()[0]
        length = cutlass.Int32(seq_lens[request])
        for within in cutlass.range(self.tiles_per_request):
            self._publish_tile(
                length,
                row_starts,
                row_ends,
                tile_ends,
                tile_meta,
                request * self.tiles_per_request + within,
            )

    @cute.jit
    def __call__(
        self,
        seq_lens,
        row_starts,
        row_ends,
        tile_ends,
        tile_meta,
        stream: cuda.CUstream,
    ):
        self._kernel(
            seq_lens,
            row_starts,
            row_ends,
            tile_ends,
            tile_meta,
        ).launch(
            grid=(seq_lens.shape[0], 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )


class PdlDecodeMetadata(DecodeMetadata):
    """Wait for the preceding call before publishing new causal bounds."""

    pdl = True

    def __init__(self, *, next_n, tile_q, max_keys, trigger_sampler_early=False):
        super().__init__(next_n=next_n, tile_q=tile_q, max_keys=max_keys)
        self.trigger_dependents_early = trigger_sampler_early


@cute.jit
def _prefix_scratch(rows, scratch_bytes):
    # Joined builders reserve their completion flag before the scan planes.
    pointer = cute.arch.get_dyn_smem(Int64, alignment=16) + scratch_bytes // 8
    return cute.make_tensor(
        pointer, cute.make_layout((rows + 1, 2), stride=(1, rows + 1))
    )


@cute.jit
def _scan_prefix_planes(shared, rows, thread, num_threads):
    plane = Int32(0)
    for level in cutlass.range(32 - Int32(cute.arch.clz(cutlass.Uint32(rows)))):
        offset = 1 << level
        for index in cutlass.range(thread, rows + 1, num_threads):
            value = shared[index, plane]
            if index >= offset:
                value += shared[index - offset, plane]
            shared[index, 1 - plane] = value
        cute.arch.barrier()
        plane = 1 - plane
    return plane


class BalancedCandidateSchedule:
    """Partition live KV work tiles evenly across persistent CTAs.

    Metadata precedes sampling on the caller stream; an Int64 prefix avoids
    narrowing the total work across independent requests. Each boundary is a
    query tile plus its local KV-tile offset. The launch supplies the unit used
    by the scorer. Empty rows own no work.
    """

    trigger_dependents_early = True

    def __init__(self, *, tile_kv, num_sms, query_tiles_per_request=1, l2_raster=False):
        if tile_kv < 1 or num_sms < 1:
            raise TacticRejected("invalid balanced candidate schedule")
        self.tile_kv = tile_kv
        self.num_sms = num_sms
        if type(l2_raster) is not bool or query_tiles_per_request < 1:
            raise TacticRejected("invalid query-tile raster geometry")
        self.query_tiles_per_request = query_tiles_per_request
        self.l2_raster = l2_raster and query_tiles_per_request > 1
        if self.l2_raster and num_sms % query_tiles_per_request:
            raise TacticRejected("query raster requires whole CTA groups")

    def bound_shape(self, ends):
        return ends.shape

    @cute.jit
    def context_length(self, ends, index):
        return ends[index]

    @staticmethod
    def prefix_smem_bytes(tiles):
        return 16 * (tiles + 1)

    @staticmethod
    def smem_bytes(tiles, *, num_threads=128):
        return BalancedCandidateSchedule.prefix_smem_bytes(tiles) + (
            (num_threads // WARP_SIZE) * (cutlass.Int32.width // 8)
        )

    @cute.jit
    def __call__(
        self, ends, prefix, schedule, kv_per_work_item: Int32, stream: cuda.CUstream
    ):
        kernel = self.raster_kernel if self.l2_raster else self.kernel
        kernel(ends, prefix, schedule, kv_per_work_item).launch(
            grid=(1, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            smem=self.smem_bytes(self.bound_shape(ends)[0]),
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, ends, prefix, schedule, kv_per_work_item: Int32):
        # K1 waits before reading the schedule. An early-reading K2 needs
        # a waiting predecessor in between, or a launch without PDL.
        if cutlass.const_expr(self.trigger_dependents_early):
            launch_dependents()
        wait_for_predecessor()
        self.build_schedule(ends, prefix, schedule, kv_per_work_item)

    @cute.jit
    def _scan_prefix(
        self,
        ends,
        prefix,
        shared,
        num_threads,
    ):
        thread = cute.arch.thread_idx()[0]
        rows = cutlass.Int32(self.bound_shape(ends)[0])
        plane = _scan_prefix_planes(shared, rows, thread, num_threads)
        for index in cutlass.range(thread, rows + 1, num_threads):
            prefix[index] = shared[index, plane]
        return plane

    @cute.jit
    def _find_cut(self, shared, plane, target, rows):
        lo, hi = cutlass.Int32(0), rows + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if shared[mid, plane] <= target:
                lo = mid + 1
            else:
                hi = mid
        row = lo - 1
        begin = cutlass.Int32(target - shared[row, plane])
        return row, begin

    @cute.jit
    def build_schedule(
        self,
        ends,
        prefix,
        schedule,
        kv_per_work_item: Int32,
        num_threads=128,
        scratch_bytes=0,
    ):
        thread = cute.arch.thread_idx()[0]
        rows = cutlass.Int32(self.bound_shape(ends)[0])
        shared = _prefix_scratch(rows, scratch_bytes)
        unit_masks = cute.make_tensor(
            cute.recast_ptr(shared.iterator + 2 * (rows + 1), dtype=Int32),
            cute.make_layout(num_threads // WARP_SIZE),
        )
        local_units = cutlass.Int32(0)
        for index in cutlass.range(thread, rows + 1, num_threads):
            value = cutlass.Int64(0)
            if index > 0:
                length = cutlass.Int64(max(self.context_length(ends, index - 1), 0))
                value = (length + kv_per_work_item - 1) // kv_per_work_item
                local_units |= decode_request_work_unit(
                    length,
                    self.bound_shape(ends)[0],
                    self.num_sms,
                    self.tile_kv,
                    min_work_unit=kv_per_work_item,
                    index_type=cutlass.Int32,
                )
            shared[index, 0] = value
        mask = cute.arch.warp_redux_sync(local_units, "or")
        if cute.arch.lane_idx() == 0:
            unit_masks[thread // WARP_SIZE] = mask
        cute.arch.barrier()
        mask = cutlass.Int32(0)
        if cutlass.const_expr(isinstance(num_threads, int)):
            for warp in cutlass.range_constexpr(num_threads // WARP_SIZE):
                mask |= unit_masks[warp]
        else:
            for warp in cutlass.range(num_threads // WARP_SIZE):
                mask |= unit_masks[warp]
        mixed_units = decode_work_units_differ(mask)
        plane = self._scan_prefix(ends, prefix, shared, num_threads)
        total = shared[rows, plane]
        base, extra = total // self.num_sms, total % self.num_sms
        for cta in cutlass.range(thread, self.num_sms + 1, num_threads):
            target = base * cta + min(cutlass.Int64(cta), extra)
            row, begin = self._find_cut(shared, plane, target, rows)
            limit = cutlass.Int32(0)
            if row < rows:
                limit = cutlass.Int32(shared[row + 1, plane] - shared[row, plane])
            remaining = base * (cta + 1) + min(cutlass.Int64(cta + 1), extra) - target
            limit = cutlass.Int32(min(cutlass.Int64(limit), begin + remaining))
            unit = cutlass.Int32(kv_per_work_item)
            if mixed_units & (row < rows):
                unit = decode_load_bounded_work_unit(
                    cutlass.Int64(max(self.context_length(ends, row), 0)),
                    self.bound_shape(ends)[0],
                    self.num_sms,
                    self.tile_kv,
                    kv_per_work_item,
                    shared[row, plane],
                    shared[row + 1, plane],
                    total,
                    index_type=cutlass.Int32,
                )
            # Align boundaries to the runtime quantum used by K2's page gather.
            stride = unit // kv_per_work_item
            begin = begin & -stride
            if row < rows:
                row_units = cutlass.Int32(shared[row + 1, plane] - shared[row, plane])
                if limit < row_units:
                    limit = limit & -stride
            schedule[cta, 0] = row
            schedule[cta, 1] = begin
            if cutlass.const_expr(schedule.shape[1] == 8):
                schedule[cta, 2] = limit
                context_end = cutlass.Int32(0)
                if row < rows:
                    context_end = cutlass.Int32(self.context_length(ends, row))
                schedule[cta, 3] = context_end
                schedule[cta, 4] = row
                schedule[cta, 5] = begin
                stage_end = cutlass.Int32(0)
                if row < rows:
                    stage_end = cutlass.Int32(
                        (
                            cutlass.Int64(max(self.context_length(ends, row), 0))
                            + self.tile_kv
                            - 1
                        )
                        // self.tile_kv
                    )
                limit = min(limit * (kv_per_work_item // self.tile_kv), stage_end)
                schedule[cta, 6] = limit
                # Low bit is validity. The same CTA readers use the selected
                # width for each item in this range when units are mixed.
                schedule[cta, 7] = cutlass.Int32((row < rows) & (remaining > 0)) | (
                    cutlass.Int32(mixed_units) * stride << 1
                )

    @cute.jit
    def build_single_tile_schedule(
        self, length, prefix, schedule, kv_per_work_item: Int32
    ):
        thread = cute.arch.thread_idx()[0]
        # One query tile uses the launch unit. Every boundary is in tile
        # zero or at the end.
        total = (cutlass.Int64(length) + kv_per_work_item - 1) // kv_per_work_item
        grid_ctas = schedule.shape[0] - 1
        base, extra = total // grid_ctas, total % grid_ctas
        if thread == 0:
            prefix[0] = cutlass.Int64(0)
            prefix[1] = total
        for cta in cutlass.range(thread, grid_ctas + 1, 128):
            target = base * cta + min(cutlass.Int64(cta), extra)
            row = cutlass.Int32(target == total)
            begin = cutlass.Int32(0)
            limit = cutlass.Int32(0)
            context_end = cutlass.Int32(0)
            if row == 0:
                begin = cutlass.Int32(target)
                limit = cutlass.Int32(
                    base * (cta + 1) + min(cutlass.Int64(cta + 1), extra)
                )
                context_end = length
            schedule[cta, 0] = row
            schedule[cta, 1] = begin
            if cutlass.const_expr(schedule.shape[1] == 8):
                schedule[cta, 2] = limit
                schedule[cta, 3] = context_end
                schedule[cta, 4] = row
                schedule[cta, 5] = begin
                stage_end = min(
                    limit * (kv_per_work_item // self.tile_kv),
                    (cutlass.Int64(context_end) + self.tile_kv - 1) // self.tile_kv,
                )
                schedule[cta, 6] = cutlass.Int32(stage_end)
                schedule[cta, 7] = cutlass.Int32(row == 0)

    @cute.kernel
    def raster_kernel(self, ends, prefix, schedule, kv_per_work_item: Int32):
        """Balance request spans, then give each query tile its own CTA lane."""
        if cutlass.const_expr(self.trigger_dependents_early):
            launch_dependents()
        wait_for_predecessor()
        self.build_raster_schedule(ends, prefix, schedule, kv_per_work_item)

    @cute.jit
    def _raster_cut(
        self, ends, shared, plane, target, total, mixed_units, kv_per_work_item: Int32
    ):
        tiles = self.query_tiles_per_request
        groups = self.num_sms // tiles
        requests = self.bound_shape(ends)[0] // tiles
        request, begin = self._find_cut(shared, plane, target, cutlass.Int32(requests))
        item_units = Int32(0)
        if mixed_units & (request < requests):
            length = cutlass.Int64(
                max(self.context_length(ends, (request + 1) * tiles - 1), 0)
            )
            unit = decode_load_bounded_work_unit(
                length,
                requests,
                groups,
                self.tile_kv,
                kv_per_work_item,
                shared[request, plane],
                shared[request + 1, plane],
                total,
                index_type=cutlass.Int32,
            )
            item_units = unit // kv_per_work_item
            begin &= -item_units
        return request, begin, item_units

    @cute.jit
    def build_raster_schedule(
        self, ends, prefix, schedule, kv_per_work_item: Int32, scratch_bytes=0
    ):
        tid = cute.arch.thread_idx()[0]
        tiles = self.query_tiles_per_request
        groups = self.num_sms // tiles
        requests = self.bound_shape(ends)[0] // tiles
        shared = _prefix_scratch(requests, scratch_bytes)
        unit_masks = cute.make_tensor(
            cute.recast_ptr(shared.iterator + 2 * (requests + 1), dtype=Int32),
            cute.make_layout(128 // WARP_SIZE),
        )
        local_units = cutlass.Int32(0)
        for index in cutlass.range(tid, requests + 1, 128):
            value = cutlass.Int64(0)
            if index > 0:
                # The last tile has the request's greatest causal end.
                length = cutlass.Int64(
                    max(self.context_length(ends, index * tiles - 1), 0)
                )
                value = (length + kv_per_work_item - 1) // kv_per_work_item
                local_units |= decode_request_work_unit(
                    length,
                    requests,
                    groups,
                    self.tile_kv,
                    min_work_unit=kv_per_work_item,
                    index_type=cutlass.Int32,
                )
            shared[index, 0] = value
        mask = cute.arch.warp_redux_sync(local_units, "or")
        if cute.arch.lane_idx() == 0:
            unit_masks[tid // WARP_SIZE] = mask
        cute.arch.barrier()
        mask = cutlass.Int32(0)
        for warp in cutlass.range_constexpr(128 // WARP_SIZE):
            mask |= unit_masks[warp]
        mixed_units = decode_work_units_differ(mask)

        plane = _scan_prefix_planes(shared, requests, tid, 128)
        for index in cutlass.range(tid, self.bound_shape(ends)[0] + 1, 128):
            value = cutlass.Int64(0)
            if index <= requests:
                value = shared[index, plane]
            prefix[index] = value

        total = shared[requests, plane]
        base, extra = total // groups, total % groups
        for group in cutlass.range(tid, groups, 128):
            target = base * group + min(cutlass.Int64(group), extra)
            finish = base * (group + 1) + min(cutlass.Int64(group + 1), extra)
            request, begin, item_units = self._raster_cut(
                ends, shared, plane, target, total, mixed_units, kv_per_work_item
            )
            last, last_begin, _ = self._raster_cut(
                ends, shared, plane, finish, total, mixed_units, kv_per_work_item
            )
            limit = cutlass.Int32(0)
            if request < requests:
                limit = cutlass.Int32(
                    shared[request + 1, plane] - shared[request, plane]
                )
            if request == last:
                limit = last_begin
            valid = (request < requests) & ((request < last) | (begin < last_begin))
            # Adjacent CTAs share aligned K boundaries. Each query tile clips the
            # final stage to its own causal end.
            for lane in cutlass.range(tiles):
                cta = group * tiles + lane
                q = request * tiles + lane
                context_end = cutlass.Int32(0)
                if request < requests:
                    context_end = cutlass.Int32(self.context_length(ends, q))
                stage_end = min(
                    limit * (kv_per_work_item // self.tile_kv),
                    (max(context_end, 0) + self.tile_kv - 1) // self.tile_kv,
                )
                schedule[cta, 0] = q
                schedule[cta, 1] = begin
                schedule[cta, 2] = limit
                schedule[cta, 3] = context_end
                schedule[cta, 4] = q
                schedule[cta, 5] = begin
                schedule[cta, 6] = stage_end
                schedule[cta, 7] = cutlass.Int32(valid) | (item_units << 1)
                schedule[cta, 8] = last * tiles + lane
                schedule[cta, 9] = last_begin
                for padding in cutlass.range_constexpr(10, 10 + tiles):
                    schedule[cta, padding] = cutlass.Int32(0)
        if tid == 0:
            for field in cutlass.range_constexpr(10 + tiles):
                schedule[self.num_sms, field] = cutlass.Int32(0)
            schedule[self.num_sms, 0] = cutlass.Int32(self.bound_shape(ends)[0])


class DecodeMetadataSchedule:
    """Publish request metadata and the balanced schedule.

    A single request with one query tile can write the schedule directly.
    Other bindings join one ticket per CTA before the last CTA writes the
    schedule. Each replay waits before reusing the metadata or counter.
    """

    trigger_dependents_early = False

    def __init__(self, metadata, balance, *, trigger_sampler_early=False):
        self.metadata = metadata
        self.balance = balance
        if trigger_sampler_early:
            self.trigger_dependents_early = True

    @property
    def compile_spec(self):
        """Snapshot both nested stages without process-local object addresses."""
        balance = (
            tuple(sorted(vars(self.balance).items()))
            if self.balance is not None
            else ()
        )
        return (
            self.metadata.compile_spec,
            balance,
            self.trigger_dependents_early,
        )

    @staticmethod
    def required_smem(tiles):
        # One completion flag, followed by 16-byte scan alignment.
        return 16 + BalancedCandidateSchedule.smem_bytes(tiles)

    @classmethod
    def fits(cls, tiles, *, smem_capacity):
        # Every metadata CTA reserves prefix scratch, although only the last uses it.
        return tiles <= 1024 and cls.required_smem(tiles) <= smem_capacity

    @classmethod
    def stage_names(cls, tiles, *, balanced, **options):
        return (
            ("METADATA", "BALANCE")
            if balanced and not cls.fits(tiles, **options)
            else ("METADATA",)
        )

    def smem_bytes(self, tiles, rows=None):
        return self.required_smem(tiles)

    @cute.jit
    def _build_schedules(
        self,
        row_starts,
        row_ends,
        tile_ends,
        prefix,
        schedule,
        kv_per_work_item,
        scratch_bytes=0,
    ):
        if cutlass.const_expr(self.balance.l2_raster):
            self.balance.build_raster_schedule(
                tile_ends, prefix, schedule, kv_per_work_item, scratch_bytes
            )
        else:
            self.balance.build_schedule(
                tile_ends,
                prefix,
                schedule,
                kv_per_work_item,
                scratch_bytes=scratch_bytes,
            )

    def _supports_single_tile_schedule(self, prefix):
        return not isinstance(prefix, tuple)

    @cute.jit
    def _build_single_tile_schedules(self, length, prefix, schedule, kv_per_work_item):
        self.balance.build_single_tile_schedule(
            length, prefix, schedule, kv_per_work_item
        )

    def launch_arguments(self, arguments):
        single_tile = (
            arguments[0].shape[0] == 1
            and self.metadata.tiles_per_request == 1
            and (self.balance is None or not self.balance.l2_raster)
            and self._supports_single_tile_schedule(arguments[5])
        )
        return (*arguments, int(single_tile))

    @cute.jit
    def __call__(
        self,
        seq_lens,
        row_starts,
        row_ends,
        tile_ends,
        tile_meta,
        prefix,
        schedule,
        completed,
        kv_per_work_item,
        single_tile,
        stream: cuda.CUstream,
    ):
        args = (
            seq_lens,
            row_starts,
            row_ends,
            tile_ends,
            tile_meta,
            prefix,
            schedule,
            completed,
            kv_per_work_item,
        )
        self.kernel(*args, single_tile).launch(
            grid=(seq_lens.shape[0], 1, 1),
            block=(128, 1, 1),
            stream=stream,
            smem=self.smem_bytes(tile_ends.shape[0], row_ends.shape[0]),
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        seq_lens,
        row_starts,
        row_ends,
        tile_ends,
        tile_meta,
        prefix,
        schedule,
        completed,
        kv_per_work_item,
        single_tile: Int32,
    ):
        wait_for_predecessor()
        if cutlass.const_expr(self.trigger_dependents_early):
            launch_dependents()
        if single_tile != 0:
            length = cutlass.Int32(seq_lens[0])
            self.metadata._publish_tile(
                length,
                row_starts,
                row_ends,
                tile_ends,
                tile_meta,
                cutlass.Int32(0),
            )
            self._build_single_tile_schedules(
                length, prefix, schedule, kv_per_work_item
            )
            # Publish the direct schedule with a CTA join and GPU release.
            # Any late trigger must order these stores for K2.
            cute.arch.barrier()
            if cute.arch.thread_idx()[0] == 0:
                cute.arch.fence_acq_rel_gpu()
                if cutlass.const_expr(not self.trigger_dependents_early):
                    launch_dependents()
        else:
            tid = cute.arch.thread_idx()[0]
            request = cute.arch.block_idx()[0]
            length = cutlass.Int32(seq_lens[request])
            for within in cutlass.range_constexpr(self.metadata.tiles_per_request):
                self.metadata._publish_tile(
                    length,
                    row_starts,
                    row_ends,
                    tile_ends,
                    tile_meta,
                    request * self.metadata.tiles_per_request + within,
                )
            # Every writer releases its stores; the CTA joins before its one ticket.
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier()
            allocator = SmemAllocator()
            last = allocator.allocate_tensor(
                cutlass.Int32, cute.make_layout(1), byte_alignment=4
            )
            if tid == 0:
                prior = cute.arch.atomic_add(
                    completed.iterator.llvm_ptr,
                    cutlass.Int32(1),
                    sem="acq_rel",
                    scope="gpu",
                )
                last[0] = cutlass.Int32(prior == seq_lens.shape[0] - 1)
            cute.arch.barrier()
            # memref_alloca regions do not alias the builder's scratch allocation.
            if last[0] != 0:
                # Share the last ticket's acquire with every prefix-scan participant.
                cute.arch.fence_acq_rel_gpu()
                self._build_schedules(
                    row_starts,
                    row_ends,
                    tile_ends,
                    prefix,
                    schedule,
                    kv_per_work_item,
                    scratch_bytes=16,
                )
                cute.arch.barrier()
                if tid == 0:
                    completed[0] = cutlass.Int32(0)
            if cutlass.const_expr(not self.trigger_dependents_early):
                launch_dependents()


def fused_metadata_schedule(balance, *, query_tiles, smem_capacity):
    """Whether METADATA runs as one DecodeMetadataSchedule launch.

    A BALANCE stage fuses when its prefix fits in shared memory; otherwise it
    launches after METADATA.
    """
    return balance is not None and DecodeMetadataSchedule.fits(
        query_tiles, smem_capacity=smem_capacity
    )


def build_decode_metadata_stages(
    metadata,
    arguments,
    *,
    balance=None,
    prefix=None,
    schedule=None,
    kv_per_work_item=None,
    smem_capacity,
    compile_stage,
    trigger_sampler_early=False,
):
    """Build the production metadata/schedule sequence and its launch arguments.

    ``compile_stage(name, kernel, args)`` returns the compiled callable. The
    launch tuples own the fused completion counter for caller-graph lifetime.
    Early sampled release requires a scorer that acquires METADATA before
    reading its outputs or releasing the candidate scorer.
    """

    def stage(name, kernel, args):
        return name, compile_stage(name, kernel, args), args

    if balance is not None and kv_per_work_item is None:
        raise TacticRejected("BALANCE needs the scorer's runtime KV work item")
    if balance is None:
        return (stage("METADATA", metadata, arguments),)
    if fused_metadata_schedule(
        balance,
        query_tiles=arguments[3].shape[0],
        smem_capacity=smem_capacity,
    ):
        import torch

        completed = torch.zeros(1, device=arguments[0].device, dtype=torch.int32)
        args = (*arguments, prefix, schedule, completed, kv_per_work_item)
        fused = DecodeMetadataSchedule(
            metadata,
            balance,
            trigger_sampler_early=trigger_sampler_early,
        )
        return (stage("METADATA", fused, fused.launch_arguments(args)),)
    return (
        stage("METADATA", metadata, arguments),
        stage(
            "BALANCE",
            balance,
            (arguments[3], prefix, schedule, kv_per_work_item),
        ),
    )
