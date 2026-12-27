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

"""Reference-style coarse histogram, exact crossing-bin refinement, radix fallback."""

from .. import memory as indexer_memory
from ...._compile_cache import disk_cached_compile
from ..pdl import pdl_prologue
from .short_domain import candidate_bounds
from .boundary_extremes import select_extreme
from .small_crossing import refine_quantized
import functools
from .candidate_streaming import pooled_bank_count, pooled_total, select_stream
from .deterministic import (
    CROSSING_PENDING,
    floor_may_hide_ties,
    rank_crossing,
    emit_staged,
    radix_ids,
    rescue_ties,
    recovery_row_group,
)
from .half_bucket_uniform import uniform_half_bucket
from .decode_queue_recovery import (
    enqueue_failed_row,
    enqueue_request,
    request_recovery_arguments,
)
from .bank_local_index import bank_index, bank_start, emit_selected_scores, scored_output_layout, selection_index
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
import cuda.bindings.driver as cuda
from ..api import DTYPES
from .selection import (
    score_key,
    candidate_score,
    bits32,
    float32,
)


@cute.jit
def bucket_for(key, tau_key, shift: cutlass.Constexpr):
    delta = cutlass.Uint32(0)
    if key < tau_key:
        delta = tau_key - key
    return cutlass.Int32(1023 - min(cutlass.Uint32(1023), delta >> shift))


@cute.jit
def numeric_bucket(score, lower, inverse_span, bins: cutlass.Constexpr = 1024):
    # FP32 subtraction and scaling are monotone; clipping only merges buckets.
    # Exact original keys are retained for crossing-bin selection/recovery.
    bucket = cutlass.Int32(0)
    # Callers use -1 for invalid spans; a finite positive span implies finite
    # lower and a positive reciprocal (bins >= 512 prevents underflow to zero).
    if inverse_span >= 0.0:
        normalized = (score - lower) * inverse_span
        normalized = min(
            cutlass.Float32(bins - 1), max(cutlass.Float32(0.0), normalized)
        )
        bucket = (bins - 1) - cutlass.Int32(normalized)
    if score != score:
        bucket = cutlass.Int32(bins - 1)
    return bucket


class Crossing:
    def __init__(
        self,
        k,
        dtype,
        shift=15,
        qblock=2,
        precounted=False,
        wide_cache=False,
        candidate_cols=0,
        offsets32=False,
        compact=False,
        packed=False,
        pro_short=False,
        exact_ties=False,
        glm_short=False,
        boundary_extremes=False,
        cache_twelve=False,
        pdl=False,
        exhaustive=False,
        native_bf16=False,
        wide_indices=False,
        bank_local=False,
        narrow_cache=False,
        det_capacity=0,
        sort=True,
        with_scores=False,
        pooled_segments=0,
        recover_failed_row=False,
        header_slots=8,
        raster_tile=0,
    ):
        self.with_scores = with_scores
        self.bank_local = bool(bank_local)
        assert not bank_local or (packed and dtype == cutlass.BFloat16 and k == 512)
        self.sort = sort
        self.det_words = (det_capacity + 8191) // 8192
        assert not pooled_segments or not (narrow_cache or bank_local)
        self.pooled_segments = pooled_segments
        self.pdl = bool(pdl)
        if recover_failed_row and (exhaustive or pooled_segments != 1 or qblock != 1):
            raise ValueError("local recovery requires sampled single-prefix rows")
        self.recover_failed_row = recover_failed_row
        self.exhaustive = exhaustive
        self.k, self.dtype, self.shift = k, dtype, shift
        self.boundary_extremes = boundary_extremes
        self.packed = packed
        # The compact four-query packed layout benefits from straight global
        # loads in the streaming tail. Keep other compiled layouts unchanged.
        self.direct_stream = compact and packed and qblock == 4 and k == 512
        self.exact_ties = exact_ties
        self.entry_type = cutlass.Int32 if packed else cutlass.Int64
        self.qblock = qblock
        self.offsets32 = offsets32
        self.ds_meta = wide_indices or (
            native_bf16
            and dtype == cutlass.BFloat16
            and qblock == 2
            and k == 2048
            and not exact_ties
        )
        self.barrier_id = 0 if qblock > 4 or compact or self.ds_meta else 13
        self.precounted = precounted
        self.threads = (
            256
            if (qblock > 4 or compact)
            and (k == 512 or pro_short or glm_short)
            and not wide_cache
            else 512
        )
        self.bins = self.threads * 2
        self.minblocks = (1536 if compact and not wide_cache else 2048) // self.threads
        self.early_metadata = (
            (compact or bool(raster_tile)) and precounted and not wide_cache
        )
        # Give each pooled prefix the cooperative lanes and cache of its cursor segment.
        self.header_slots = header_slots
        self.raster_tile = raster_tile
        self.banks = pooled_segments or header_slots
        self.bank_threads = self.threads // self.banks
        self.cache_items = 16 if glm_short else 12 if cache_twelve else 8
        if narrow_cache:
            self.threads = 256
            self.bins = 512
            self.bank_threads = 32
            self.cache_items = 8
            self.minblocks = 6
        self.bank_cache = self.bank_threads * self.cache_items

        if self.det_words:
            cache_words = self.threads * self.cache_items * self.entry_type.width // 32
            self.det_bitmap = self.det_words <= 8 or (
                self.det_words <= 32 and self.det_words * 256 <= cache_words
            )
            self.det_row_group = recovery_row_group(self.det_words, self.k)

    @cute.jit
    def __call__(
        self,
        candidates,
        counts,
        starts,
        ends,
        out,
        thresholds,
        samples,
        recovery_queue,
        stream: cuda.CUstream,
    ):
        scores, score_ready = None, None
        if cutlass.const_expr(self.with_scores):
            out, scores, score_ready = out
        self.kernel(
            candidates, counts, starts, ends, out, thresholds, samples,
            recovery_queue, scores, score_ready,
        ).launch(
            grid=(out.shape[0], 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.minblocks,
            use_pdl=self.pdl,
        )
        if cutlass.const_expr(self.det_words):
            rescue_ties(
                candidates,
                counts,
                out,
                self.k,
                8,
                self.dtype,
                self.bank_local,
                self.det_words,
                self.sort,
            ).launch(
                grid=(
                    cute.ceil_div(out.shape[0], self.det_row_group),
                    1,
                    1,
                ),
                block=(256, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, candidates, counts, starts, ends, out, thresholds, samples, recovery_queue, scores, score_ready
    ):
        request_marks, request_queue, request_rows = None, None, None
        if cutlass.const_expr(isinstance(recovery_queue, tuple)):
            recovery_queue, request_marks, request_queue, request_rows = recovery_queue
        boundary_inputs = None
        if cutlass.const_expr(isinstance(samples, tuple)):
            samples, q, pages, table = samples
            boundary_inputs = (q, pages, table)
        q_word = None
        preload_q = None
        if cutlass.const_expr(boundary_inputs is not None):
            preload_q = getattr(self.boundary_scores, "preload_q", None)
            if cutlass.const_expr(preload_q is not None):
                # Q is a read-only chain input that no predecessor kernel writes,
                # so preloading it before pdl_prologue overlaps GMEM latency safely.
                row = cute.arch.block_idx()[0]
                tid = cute.arch.thread_idx()[0]
                q_word = preload_q(boundary_inputs, row, tid)
        pdl_prologue(self.pdl)
        pooled_cursors = None
        if cutlass.const_expr(self.pooled_segments):
            counts, pooled_cursors = counts
        if cutlass.const_expr(preload_q is None):
            row = cute.arch.block_idx()[0]
            tid = cute.arch.thread_idx()[0]
        offsets = None
        if cutlass.const_expr(self.raster_tile):
            counts, boundaries = counts
            offsets = boundaries[row // self.raster_tile, None]
        if cutlass.const_expr(
            self.raster_tile
            and self.banks > 4
            and not self.pooled_segments
            and not self.with_scores
            and not self.bank_local
        ):
            unsplit = cute.arch.make_warp_uniform(
                offsets[4] == offsets[self.banks]
            )
            four_shift = (self.threads // 4).bit_length() - 1
            full_shift = self.bank_threads.bit_length() - 1
            bank_shift = cute.arch.make_warp_uniform(
                cutlass.Int32(four_shift) if unsplit else cutlass.Int32(full_shift)
            )
            bank_threads = cute.arch.make_warp_uniform(
                cutlass.Int32(1) << bank_shift
            )
            bank_cache = cute.arch.make_warp_uniform(
                bank_threads * cutlass.Int32(self.cache_items)
            )
            bank = tid >> bank_shift
            local = tid & (bank_threads - cutlass.Int32(1))
        else:
            bank_threads = self.bank_threads
            bank_cache = self.bank_cache
            bank = tid // self.bank_threads
            local = tid % self.bank_threads
        row_scored = cutlass.Int32(0)
        lane = cute.arch.lane_idx()
        warp = tid // 32
        if cutlass.const_expr(self.early_metadata):
            if cutlass.const_expr(self.pooled_segments):
                early_n = pooled_total(candidates, pooled_cursors, row)
            else:
                early_n = counts[row]
            early_required = min(self.k, ends[row] - starts[row])
            early_tau = thresholds[row]
            early_upper = cutlass.Float32(samples[row, samples.shape[1] - 30])
            if cutlass.const_expr(self.pooled_segments):
                early_count = pooled_bank_count(
                    candidates, pooled_cursors, row, bank, self.banks
                )
            else:
                # Empty-row bank headers may be stale. This prefetch is used
                # only when the visible length exceeds k; keep the short-row
                # output and recovery decisions independent of its value.
                early_count = cutlass.Int32(candidates[row, bank])
            early_raster_start = (
                offsets[bank] if cutlass.const_expr(self.raster_tile) else None
            )

        if cutlass.const_expr(self.qblock > 4):
            if row % self.qblock == 0 and tid < 32:
                task_row = row + lane
                needs = False
                if task_row < out.shape[0] and lane < self.qblock:
                    if cutlass.const_expr(self.pooled_segments):
                        amount = pooled_total(candidates, pooled_cursors, task_row)
                    else:
                        amount = counts[task_row]
                    needs = (ends[task_row] - starts[task_row] > self.k) & (
                        amount < self.k
                    )
                    if cutlass.const_expr(self.det_words):
                        visible = ends[task_row] - starts[task_row]
                        needs |= (visible > self.k) & floor_may_hide_ties(
                            amount, visible, thresholds[task_row]
                        )
                mask = cute.arch.vote_ballot_sync(needs)
                if lane == 0 and mask != 0:
                    position = cute.arch.atomic_add(
                        recovery_queue.iterator.llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                    recovery_queue[position + 1] = row // self.qblock
                    if cutlass.const_expr(request_queue is not None):
                        enqueue_request(
                            row // self.qblock, request_rows, request_marks, request_queue,
                        )
        elif cutlass.const_expr(not self.recover_failed_row):
            if row % self.qblock == 0 and tid < 32:
                task_row = row + lane // 8
                valid = (lane // 8 < self.qblock) & (task_row < out.shape[0])
                amount = cutlass.Int32(0)
                required_row = cutlass.Int32(0)
                visible_row = cutlass.Int32(0)
                if cutlass.const_expr(self.precounted):
                    if valid and lane % 8 == 0:
                        if cutlass.const_expr(self.pooled_segments):
                            amount = pooled_total(candidates, pooled_cursors, task_row)
                        else:
                            amount = counts[task_row]
                        visible_row = ends[task_row] - starts[task_row]
                        required_row = min(self.k, visible_row)
                else:
                    if valid:
                        amount = cutlass.Int32(candidates[task_row, lane % 8])
                        visible_row = ends[task_row] - starts[task_row]
                        required_row = min(self.k, visible_row)
                    for step in cutlass.range_constexpr(3):
                        amount += cute.arch.shuffle_sync_bfly(amount, 1 << step)
                needs = (
                    valid
                    & (lane % 8 == 0)
                    & (visible_row > self.k)
                    & (amount < required_row)
                )
                if cutlass.const_expr(self.det_words):
                    if valid and lane % 8 == 0:
                        needs |= (visible_row > self.k) & floor_may_hide_ties(
                            amount, visible_row, thresholds[task_row]
                        )
                mask = cute.arch.vote_ballot_sync(needs)
                if lane == 0 and mask != 0:
                    position = cute.arch.atomic_add(
                        recovery_queue.iterator.llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                    recovery_queue[position + 1] = row // self.qblock
                    if cutlass.const_expr(request_queue is not None):
                        enqueue_request(
                            row // self.qblock, request_rows, request_marks, request_queue,
                        )
        mem = indexer_memory.SmemAllocator()
        cached = mem.allocate_tensor(
            self.entry_type,
            cute.make_layout(self.threads * self.cache_items),
            byte_alignment=128,
        )
        hist = mem.allocate_tensor(
            cutlass.Int32, cute.make_layout(2048), byte_alignment=128
        )
        ck = cute.make_tensor(
            cute.recast_ptr(hist.iterator + 1024, dtype=cutlass.Uint32),
            cute.make_layout(128),
        )
        ci = cute.make_tensor(hist.iterator + 1152, cute.make_layout(128))
        state = cute.make_tensor(hist.iterator + 1280, cute.make_layout(8))
        _scalars = cute.make_tensor(hist.iterator + 1290, cute.make_layout(2))
        q_smem = cute.make_tensor(hist.iterator + 1408, cute.make_layout(128))
        tie_ci = cute.make_tensor(hist.iterator + 1536, cute.make_layout(128))
        tie_orig = cute.make_tensor(hist.iterator + 1664, cute.make_layout(128))
        if cutlass.const_expr(self.det_words):
            if cutlass.const_expr(self.det_bitmap):
                # The winner bitmap is populated after the last candidate-cache read.
                det_bits = cute.make_tensor(
                    cute.recast_ptr(cached.iterator, dtype=cutlass.Uint32),
                    cute.make_layout(self.det_words * 256),
                )
        staged = mem.allocate_tensor(
            cutlass.Int32, cute.make_layout(self.k), byte_alignment=128
        )
        if cutlass.const_expr(self.pooled_segments):
            pooled_n = pooled_total(candidates, pooled_cursors, row)
            if tid == 0:
                counts[row] = pooled_n
        elif cutlass.const_expr(not self.precounted):
            if tid == 0:
                total = cutlass.Int32(0)
                for bank in cutlass.range_constexpr(8):
                    total += cutlass.Int32(candidates[row, bank])
                counts[row] = total
            cute.arch.barrier(
                barrier_id=self.barrier_id, number_of_threads=self.threads
            )
        if cutlass.const_expr(self.pooled_segments):
            n = pooled_n
            required = min(self.k, ends[row] - starts[row])
        elif cutlass.const_expr(self.early_metadata):
            n = early_n
            required = early_required
        else:
            n = counts[row]
            required = min(self.k, ends[row] - starts[row])
        if cutlass.const_expr(self.det_words):
            visible = ends[row] - starts[row]
            if (
                (visible > self.k)
                & (n >= self.k)
                & floor_may_hide_ties(n, visible, thresholds[row])
            ):
                n = cutlass.Int32(0)
                if tid == 0:
                    counts[row] = 0
        if ends[row] - starts[row] <= self.k:
            # Every visible key belongs to the result; scores and sampling are
            # irrelevant. Output order is unspecified by the TopK contract.
            for i in cutlass.range(tid, self.k, self.threads):
                value = cutlass.Int32(-1)
                if i < required:
                    value = starts[row] + i
                out[row, i] = value
        elif n >= required:
            if cutlass.const_expr(self.early_metadata):
                bank_count = early_count
                threshold_value = early_tau
                raster_start = early_raster_start
            else:
                if cutlass.const_expr(self.pooled_segments):
                    bank_count = pooled_bank_count(
                        candidates, pooled_cursors, row, bank, self.banks
                    )
                else:
                    bank_count = cutlass.Int32(candidates[row, bank])
                threshold_value = thresholds[row]
                raster_start = (
                    offsets[bank] if cutlass.const_expr(self.raster_tile) else None
                )
            span = (candidates.shape[1] - self.header_slots) // self.banks
            # Each lane copies adjacent entries in a 128-bit transaction.
            # Entries beyond the cache are read from global memory.
            # The last pair may include one unused entry, but stays in its bank.
            if cutlass.const_expr(self.packed):
                copy_atom = cute.make_copy_atom(
                    cpasync.CopyG2SOp(), self.entry_type, num_bits_per_copy=128
                )
                copy_entries = 4 if cutlass.const_expr(self.packed) else 2
                for group in cutlass.range_constexpr(self.cache_items // copy_entries):
                    offset = (
                        group * (bank_threads * copy_entries)
                        + local * copy_entries
                    )
                    if offset < bank_count:
                        src = cute.make_tensor(
                            (
                                candidates.iterator
                                + (
                                    cutlass.Int32(row)
                                    * cutlass.Int32(candidates.stride[0])
                                    if cutlass.const_expr(self.offsets32)
                                    else cutlass.Int64(row) * candidates.stride[0]
                                )
                                + self.header_slots
                                + bank_start(bank, span, raster_start)
                                + offset
                            ).align(16),
                            cute.make_layout(copy_entries),
                        )
                        dst = cute.make_tensor(
                            (cached.iterator + bank * bank_cache + offset).align(
                                16
                            ),
                            cute.make_layout(copy_entries),
                        )
                        cute.copy(copy_atom, src, dst)
            else:
                copy_atom = cute.make_copy_atom(
                    cpasync.CopyG2SOp(), cutlass.Int64, num_bits_per_copy=128
                )
                for group in cutlass.range_constexpr(self.cache_items // 2):
                    offset = group * (bank_threads * 2) + local * 2
                    if offset < bank_count:
                        src = cute.make_tensor(
                            (
                                candidates.iterator
                                + (
                                    cutlass.Int32(row)
                                    * cutlass.Int32(candidates.stride[0])
                                    if cutlass.const_expr(self.offsets32)
                                    else cutlass.Int64(row) * candidates.stride[0]
                                )
                                + self.header_slots
                                + bank_start(bank, span, raster_start)
                                + offset
                            ).align(16),
                            cute.make_layout(2),
                        )
                        dst = cute.make_tensor(
                            (cached.iterator + bank * bank_cache + offset).align(
                                16
                            ),
                            cute.make_layout(2),
                        )
                        cute.copy(copy_atom, src, dst)
            cute.arch.cp_async_commit_group()

            # K1 also proposes a quantile upper bound for this histogram only.
            # NaN keys sort before numerics in K1; preserve K3's ignore-NaN max.
            if cutlass.const_expr(self.early_metadata):
                upper = early_upper
            else:
                upper = cutlass.Float32(samples[row, samples.shape[1] - 32 + 2])
            if upper != upper:
                upper = cutlass.Float32(float("-inf"))
                for col in cutlass.range(tid, 256, self.threads):
                    score = cutlass.Float32(samples[row, col])
                    if score == score:
                        upper = max(upper, score)
                for step in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_bfly(upper, 1 << step)
                    upper = max(upper, other)
                if lane == 0:
                    hist[warp] = cutlass.Int32(bits32(upper))
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                upper = cutlass.Float32(float("-inf"))
                if lane < self.threads // 32:
                    upper = float32(cutlass.Uint32(hist[lane]))
                for step in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_bfly(upper, 1 << step)
                    upper = max(upper, other)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
            if cutlass.const_expr(self.exhaustive):
                threshold_value, upper = candidate_bounds(
                    candidates,
                    row,
                    bank,
                    local,
                    bank_count,
                    span,
                    hist,
                    self.dtype,
                    self.packed,
                    self.threads,
                    bank_threads,
                    self.barrier_id,
                )
            span_value = upper - threshold_value
            inverse_span = cutlass.Float32(-1.0)
            if (span_value > 0.0) & (span_value < float("inf")):
                inverse_span = cutlass.Float32(self.bins - 1) / span_value
            cute.arch.cp_async_wait_group(0)
            stream_start = bank_cache
            hist[tid * 2] = 0
            hist[tid * 2 + 1] = 0
            if cutlass.const_expr(q_word is not None):
                self.boundary_scores.store_q(q_word, tid, q_smem)
            cute.arch.barrier(
                barrier_id=self.barrier_id, number_of_threads=self.threads
            )
            prefix_meta = cute.make_rmem_tensor(
                (self.cache_items // 2 if self.ds_meta else self.cache_items,),
                cutlass.Uint32,
            )
            if cutlass.const_expr(self.ds_meta):
                prefix_meta.fill(0)
            for j in cutlass.range_constexpr(self.cache_items):
                offset = j * bank_threads + local
                if cutlass.const_expr(not self.ds_meta):
                    prefix_meta[j] = cutlass.Uint32(0)
                if offset < bank_count:
                    entry = cached[bank * bank_cache + offset]
                    cache_bucket = numeric_bucket(
                        candidate_score(entry, self.dtype, self.packed),
                        threshold_value,
                        inverse_span,
                        self.bins,
                    )
                    if cutlass.const_expr(self.ds_meta):
                        prefix_meta[j // 2] = prefix_meta[j // 2] | (
                            cutlass.Uint32(cache_bucket) << (16 * (j % 2))
                        )
                    elif cutlass.const_expr(self.with_scores):
                        prefix_meta[j] = cutlass.Uint32(cache_bucket) << 20
                    else:
                        prefix_meta[j] = (
                            cutlass.Uint32(cache_bucket) << 20
                        ) | cutlass.Uint32(
                            bank_index(entry, self.packed, bank, self.bank_local)
                        )
                    cute.arch.atomic_add(
                        (hist.iterator + cache_bucket).llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
            entry_buffer = cute.make_rmem_tensor((4,), self.entry_type)
            for base in cutlass.range(
                stream_start, bank_count, bank_threads * 4
            ):
                for j in cutlass.range_constexpr(4):
                    offset = base + j * bank_threads + local
                    entry_buffer[j] = self.entry_type(0)
                    if offset < bank_count:
                        if cutlass.const_expr(self.direct_stream):
                            # Streaming starts at bank_cache; this access cannot hit the cache.
                            entry_buffer[j] = candidates[
                                row, self.header_slots + bank_start(bank, span, raster_start) + offset
                            ]
                        else:
                            if offset < bank_cache:
                                entry_buffer[j] = cached[
                                    bank * bank_cache + offset
                                ]
                            else:
                                entry_buffer[j] = candidates[
                                    row, self.header_slots + bank_start(bank, span, raster_start) + offset
                                ]
                for j in cutlass.range_constexpr(4):
                    offset = base + j * bank_threads + local
                    if offset < bank_count:
                        entry = entry_buffer[j]
                        key = score_key(candidate_score(entry, self.dtype, self.packed))
                        stream_bucket = numeric_bucket(
                            candidate_score(entry, self.dtype, self.packed),
                            threshold_value,
                            inverse_span,
                            self.bins,
                        )
                        cute.arch.atomic_add(
                            (hist.iterator + stream_bucket).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
            cute.arch.barrier(
                barrier_id=self.barrier_id, number_of_threads=self.threads
            )
            bins_per_lane = cutlass.const_expr(self.bins // self.threads)
            first_bin = tid * bins_per_lane
            count0 = hist[first_bin]
            count1 = cutlass.Int32(0)
            if cutlass.const_expr(bins_per_lane == 2):
                count1 = hist[first_bin + 1]
            count = count0 + count1
            prefix = count
            for step in cutlass.range_constexpr(5):
                delta = 1 << step
                other = cute.arch.shuffle_sync_up(
                    prefix, delta, mask=-1, mask_and_clamp=0
                )
                if lane >= delta:
                    prefix += other
            # Warp totals live past the histogram, crossing keys and state.
            # One CTA barrier publishes all warp totals and completes
            # every original histogram read before in-place prefix writes.
            if lane == 31:
                hist[1312 + warp] = prefix
            cute.arch.barrier(
                barrier_id=self.barrier_id, number_of_threads=self.threads
            )
            prior = cutlass.Int32(0)
            if lane < warp:
                prior = hist[1312 + lane]
            prior = cute.arch.warp_redux_sync(prior, "add")
            cumulative = prior + prefix
            hist[first_bin] = cumulative - count
            if cutlass.const_expr(bins_per_lane == 2):
                hist[first_bin + 1] = cumulative - count1
            if (cumulative - count1 >= required) & (cumulative - count < required):
                state[0] = first_bin
                state[1] = cumulative - count
                state[2] = count0
                if cutlass.const_expr(self.ds_meta and self.dtype == cutlass.BFloat16):
                    # The unique crossing owner reuses the existing publication barrier.
                    proof = False
                    if (count0 > 32) & (count0 != required - (cumulative - count)):
                        proof = uniform_half_bucket(
                            tid * 2,
                            threshold_value,
                            inverse_span,
                            self.bins,
                            self.dtype,
                        )
                    state[4] = cutlass.Int32(proof)
            if (cumulative >= required) & (cumulative - count1 < required):
                state[0] = first_bin + 1
                state[1] = cumulative - count1
                state[2] = count1
                if cutlass.const_expr(self.ds_meta and self.dtype == cutlass.BFloat16):
                    # The unique crossing owner reuses the existing publication barrier.
                    proof = False
                    if (count1 > 32) & (count1 != required - (cumulative - count1)):
                        proof = uniform_half_bucket(
                            tid * 2 + 1,
                            threshold_value,
                            inverse_span,
                            self.bins,
                            self.dtype,
                        )
                    state[4] = cutlass.Int32(proof)
            if tid == 0:
                state[3] = 0
                if cutlass.const_expr(boundary_inputs is not None):
                    state[5] = 0
                    state[6] = 0
            cute.arch.barrier(
                barrier_id=self.barrier_id, number_of_threads=self.threads
            )
            crossing = state[0]
            above = state[1]
            m = state[2]
            need = required - above
            whole = m == need
            uniform_boundary = False
            if cutlass.const_expr(
                self.dtype == cutlass.BFloat16
                and self.k == 2048
                and not self.exact_ties
            ):
                if cutlass.const_expr(self.ds_meta):
                    uniform_boundary = state[4] != 0
                elif (m > 32) & (not whole):
                    uniform_boundary = uniform_half_bucket(
                        crossing, threshold_value, inverse_span, self.bins, self.dtype
                    )
            if cutlass.const_expr(self.exact_ties):
                if (m > 32) & (not whole):
                    uniform_boundary = uniform_half_bucket(
                        crossing, threshold_value, inverse_span, self.bins, self.dtype
                    )
                if (m > 128) & (not whole) & (not uniform_boundary):
                    lo = cutlass.Uint32(0xFFFFFFFF)
                    hi = cutlass.Uint32(0)
                    for j in cutlass.range_constexpr(self.cache_items):
                        offset = j * bank_threads + local
                        if offset < bank_count:
                            if cutlass.Int32(prefix_meta[j] >> 20) == crossing:
                                entry = cached[bank * bank_cache + offset]
                                key = score_key(
                                    candidate_score(entry, self.dtype, self.packed)
                                )
                                lo = min(lo, key)
                                hi = max(hi, key)
                    for offset in cutlass.range(
                        stream_start + local, bank_count, bank_threads
                    ):
                        entry = candidates[
                            row, self.header_slots + bank_start(bank, span, raster_start) + offset
                        ]
                        score = candidate_score(entry, self.dtype, self.packed)
                        if (
                            numeric_bucket(
                                score, threshold_value, inverse_span, self.bins
                            )
                            == crossing
                        ):
                            key = score_key(score)
                            lo = min(lo, key)
                            hi = max(hi, key)
                    lo = cute.arch.warp_redux_sync(lo, "umin")
                    hi = cute.arch.warp_redux_sync(hi, "umax")
                    if lane == 0:
                        hist[1344 + warp] = cutlass.Int32(lo)
                        hist[1376 + warp] = cutlass.Int32(hi)
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )
                    lo = cutlass.Uint32(0xFFFFFFFF)
                    hi = cutlass.Uint32(0)
                    if lane < self.threads // 32:
                        lo = cutlass.Uint32(hist[1344 + lane])
                        hi = cutlass.Uint32(hist[1376 + lane])
                    lo = cute.arch.warp_redux_sync(lo, "umin")
                    hi = cute.arch.warp_redux_sync(hi, "umax")
                    uniform_boundary = lo == hi
            if cutlass.const_expr(self.det_words):
                uniform_boundary = cutlass.Boolean(False)
            if (m <= 128) | whole | uniform_boundary:
                for i in cutlass.range(required + tid, self.k, self.threads):
                    out[row, i] = -1
                for j in cutlass.range_constexpr(self.cache_items):
                    offset = j * bank_threads + local
                    if offset < bank_count:
                        if cutlass.const_expr(self.ds_meta):
                            meta_entry = cached[bank * bank_cache + offset]
                            prefix_index = bank_index(
                                meta_entry, self.packed, bank, self.bank_local
                            )
                            prefix_bucket = cutlass.Int32(
                                (prefix_meta[j // 2] >> (16 * (j % 2)))
                                & cutlass.Uint32(0xFFFF)
                            )
                        else:
                            prefix_word = prefix_meta[j]
                            prefix_index = cutlass.Int32(prefix_word & cutlass.Uint32(0xFFFFF))
                            prefix_bucket = cutlass.Int32(prefix_word >> 20)
                        # Keep record slots until the epilogue has read both
                        # the score and the key. Pooled segment counts vary.
                        if cutlass.const_expr(self.with_scores):
                            prefix_index = offset * self.banks + bank
                        if (prefix_bucket < crossing) | (whole & (prefix_bucket == crossing)):
                            prefix_pos = cute.arch.atomic_add(
                                (hist.iterator + prefix_bucket).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                            staged[prefix_pos] = prefix_index
                        elif prefix_bucket == crossing:
                            prefix_entry = cached[bank * bank_cache + offset]
                            prefix_key = score_key(
                                candidate_score(prefix_entry, self.dtype, self.packed)
                            )
                            prefix_pos = cute.arch.atomic_add(
                                (state.iterator + 3).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                            if uniform_boundary:
                                if prefix_pos < need:
                                    staged[above + prefix_pos] = prefix_index
                            else:
                                ck[prefix_pos] = prefix_key
                                ci[prefix_pos] = prefix_index
                entry_buffer = cute.make_rmem_tensor((4,), self.entry_type)
                for base in cutlass.range(
                    stream_start, bank_count, bank_threads * 4
                ):
                    for j in cutlass.range_constexpr(4):
                        offset = base + j * bank_threads + local
                        entry_buffer[j] = self.entry_type(0)
                        if offset < bank_count:
                            if cutlass.const_expr(self.direct_stream):
                                # Streaming starts at bank_cache; this access cannot hit the cache.
                                entry_buffer[j] = candidates[
                                    row, self.header_slots + bank_start(bank, span, raster_start) + offset
                                ]
                            else:
                                if offset < bank_cache:
                                    entry_buffer[j] = cached[
                                        bank * bank_cache + offset
                                    ]
                                else:
                                    entry_buffer[j] = candidates[
                                        row, self.header_slots + bank_start(bank, span, raster_start) + offset
                                    ]
                    for j in cutlass.range_constexpr(4):
                        offset = base + j * bank_threads + local
                        if offset < bank_count:
                            emit_entry = entry_buffer[j]
                            emit_index = selection_index(
                                emit_entry,
                                self.packed,
                                bank,
                                offset,
                                self.banks,
                                self.bank_local,
                                self.with_scores,
                            )
                            emit_key = score_key(
                                candidate_score(emit_entry, self.dtype, self.packed)
                            )
                            emit_bucket = numeric_bucket(
                                candidate_score(emit_entry, self.dtype, self.packed),
                                threshold_value,
                                inverse_span,
                                self.bins,
                            )
                            if (emit_bucket < crossing) | (whole & (emit_bucket == crossing)):
                                emit_pos = cute.arch.atomic_add(
                                    (hist.iterator + emit_bucket).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                                staged[emit_pos] = emit_index
                            elif emit_bucket == crossing:
                                emit_pos = cute.arch.atomic_add(
                                    (state.iterator + 3).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                                if uniform_boundary:
                                    if emit_pos < need:
                                        staged[above + emit_pos] = emit_index
                                else:
                                    ck[emit_pos] = emit_key
                                    ci[emit_pos] = emit_index
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                if cutlass.const_expr(self.det_words):
                    if not whole:
                        rank_crossing(ck, ci, m, need, above, tid, staged, self.threads)
                elif cutlass.const_expr(self.dtype == cutlass.BFloat16):
                    if (not whole) & (not uniform_boundary):
                        refine_quantized(
                            ck, ci, m, need, above, tid, staged, self.threads
                        )
                elif cutlass.const_expr(self.boundary_extremes):
                    if (not whole) & (not uniform_boundary):
                        if (need == 1) | (need == m - 1):
                            if warp == 0:
                                select_extreme(ck, ci, staged, m, need, above)
                        else:
                            # One warp ranks one candidate using parallel comparisons.
                            # Original ck order breaks ties, so ranks remain unique.
                            for item in cutlass.range(warp, m, self.threads // 32):
                                key = cutlass.Uint32(ck[item])
                                rank = cutlass.Int32(0)
                                for base in cutlass.range(0, m, 32):
                                    j = base + lane
                                    other_key = cutlass.Uint32(0xFFFFFFFF)
                                    if j < m:
                                        other_key = cutlass.Uint32(ck[j])
                                    less = (j < m) & (
                                        (other_key < key)
                                        | ((other_key == key) & (j < item))
                                    )
                                    rank += cutlass.Int32(
                                        cute.arch.popc(cute.arch.vote_ballot_sync(less))
                                    )
                                if lane == 0 and rank < need:
                                    staged[above + rank] = ci[item]
                else:
                    if (not whole) & (not uniform_boundary):
                        # One warp ranks one candidate using parallel comparisons.
                        # Original ck order breaks ties, so ranks remain unique.
                        if cutlass.const_expr(boundary_inputs is not None):
                            for item in cutlass.range(warp, m, self.threads // 32):
                                key = cutlass.Uint32(ck[item])
                                strict = cutlass.Int32(0)
                                equal = cutlass.Int32(0)
                                eq_before = cutlass.Int32(0)
                                for base in cutlass.range(0, m, 32):
                                    j = base + lane
                                    valid = j < m
                                    other_key = cutlass.Uint32(0xFFFFFFFF)
                                    if valid:
                                        other_key = cutlass.Uint32(ck[j])
                                    strict += cutlass.Int32(
                                        cute.arch.popc(
                                            cute.arch.vote_ballot_sync(
                                                valid & (other_key < key)
                                            )
                                        )
                                    )
                                    is_eq = valid & (other_key == key)
                                    equal += cutlass.Int32(
                                        cute.arch.popc(
                                            cute.arch.vote_ballot_sync(is_eq)
                                        )
                                    )
                                    eq_before += cutlass.Int32(
                                        cute.arch.popc(
                                            cute.arch.vote_ballot_sync(
                                                is_eq & (j < item)
                                            )
                                        )
                                    )
                                if lane == 0:
                                    if strict + equal <= need:
                                        staged[above + strict + eq_before] = ci[item]
                                    elif strict < need:
                                        pos = cute.arch.atomic_add(
                                            (state.iterator + 5).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        tie_ci[pos] = ci[item]
                                        tie_orig[pos] = item
                                        state[6] = strict
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            tie_count = state[5]
                            if tie_count > 0:
                                # The staging barrier retires the histogram; its first
                                # 128 bins can now hold the secondary keys.
                                if cutlass.const_expr(preload_q is not None):
                                    self.boundary_scores(
                                        boundary_inputs,
                                        row,
                                        tie_ci,
                                        tie_count,
                                        hist,
                                        self.threads,
                                        q_smem=q_smem,
                                    )
                                else:
                                    self.boundary_scores(
                                        boundary_inputs,
                                        row,
                                        tie_ci,
                                        tie_count,
                                        hist,
                                        self.threads,
                                    )
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                tie_strict = state[6]
                                tie_need = need - tie_strict
                                for item in cutlass.range(
                                    warp, tie_count, self.threads // 32
                                ):
                                    my_sec = hist[item]
                                    my_orig = tie_orig[item]
                                    rank = cutlass.Int32(0)
                                    for base in cutlass.range(0, tie_count, 32):
                                        j = base + lane
                                        valid = j < tie_count
                                        precedes = cutlass.Boolean(False)
                                        if valid:
                                            other_sec = hist[j]
                                            precedes = (other_sec > my_sec) | (
                                                (other_sec == my_sec)
                                                & (tie_orig[j] < my_orig)
                                            )
                                        rank += cutlass.Int32(
                                            cute.arch.popc(
                                                cute.arch.vote_ballot_sync(
                                                    valid & precedes
                                                )
                                            )
                                        )
                                    if lane == 0 and rank < tie_need:
                                        staged[above + tie_strict + rank] = tie_ci[item]
                        else:
                            for item in cutlass.range(warp, m, self.threads // 32):
                                key = cutlass.Uint32(ck[item])
                                rank = cutlass.Int32(0)
                                for base in cutlass.range(0, m, 32):
                                    j = base + lane
                                    other_key = cutlass.Uint32(0xFFFFFFFF)
                                    if j < m:
                                        other_key = cutlass.Uint32(ck[j])
                                    less = (j < m) & (
                                        (other_key < key)
                                        | ((other_key == key) & (j < item))
                                    )
                                    rank += cutlass.Int32(
                                        cute.arch.popc(cute.arch.vote_ballot_sync(less))
                                    )
                                if lane == 0 and rank < need:
                                    staged[above + rank] = ci[item]
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                if cutlass.const_expr(self.det_words and self.sort):
                    if cutlass.const_expr(self.det_bitmap):
                        emit_staged(
                            row,
                            tid,
                            staged,
                            det_bits,
                            hist,
                            self.det_words,
                            self.threads,
                            out,
                            self.k,
                        )
                    else:
                        radix_ids(
                            staged,
                            row,
                            tid,
                            hist,
                            state,
                            self.threads,
                            self.k,
                            self.det_words * 8192,
                            out,
                        )
                elif cutlass.const_expr(self.with_scores):
                    emit_selected_scores(
                        row,
                        tid,
                        required,
                        staged,
                        candidates,
                        cached,
                        self.bank_cache,
                        span,
                        out,
                        scores,
                        hist,
                        self.k,
                        self.barrier_id,
                        self.dtype,
                        self.packed,
                        self.banks,
                        self.bank_local,
                        self.threads,
                        self.header_slots,
                        offsets,
                    )
                    row_scored = cutlass.Int32(1)
                else:
                    write_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        cutlass.Int32,
                        num_bits_per_copy=128,
                    )
                    for col in cutlass.range(tid * 4, required, self.threads * 4):
                        if col + 3 < required:
                            src = cute.make_tensor(
                                (staged.iterator + col).align(16), cute.make_layout(4)
                            )
                            dst = cute.make_tensor(
                                (
                                    out.iterator
                                    + cutlass.Int64(row) * out.stride[0]
                                    + col
                                ).align(16),
                                cute.make_layout(4),
                            )
                            cute.copy(write_atom, src, dst)
                        else:
                            for j in cutlass.range_constexpr(4):
                                if col + j < required:
                                    out[row, col + j] = staged[col + j]
            else:
                if cutlass.const_expr(self.det_words or boundary_inputs is not None):
                    if tid == 0:
                        if cutlass.const_expr(self.pooled_segments and self.recover_failed_row):
                            # K4 rescans the request when its pooled crossing bin
                            # exceeds the selector's tie-refinement scratch.
                            counts[row] = 0
                            enqueue_failed_row(
                                row, recovery_queue, request_queue,
                                request_marks, request_rows,
                            )
                        else:
                            counts[row] = CROSSING_PENDING + n
                else:
                    select_stream(
                        row,
                        tid,
                        candidates,
                        n,
                        required,
                        hist,
                        out,
                        self.k,
                        self.dtype,
                        self.threads,
                        self.barrier_id,
                        banks=self.banks,
                        bank_local=self.bank_local,
                        header_slots=self.header_slots,
                        warp_uniform_counts=self.bank_threads < 32,
                        pooled_cursors=pooled_cursors,
                        scores=scores,
                        offsets=offsets,
                    )
                    if cutlass.const_expr(self.with_scores):
                        row_scored = cutlass.Int32(1)
        else:
            if cutlass.const_expr(self.recover_failed_row):
                # This CTA owns the row and already classified its prefix.
                if tid == 0:
                    enqueue_failed_row(
                        row, recovery_queue, request_queue, request_marks, request_rows,
                    )


        if cutlass.const_expr(self.with_scores):
            if tid == 0:
                score_ready[row] = row_scored


@functools.lru_cache(maxsize=128)
@disk_cached_compile("selector_precounted_mxfp4", omit_defaults=("arena_cols", "header_slots", "raster_tile"))
def compile_selector(
    k,
    dtype,
    shift,
    signature,
    qblock=2,
    precounted=False,
    wide_cache=False,
    candidate_cols=0,
    offsets32=False,
    compact=False,
    pro_short=False,
    exact_ties=False,
    glm_short=False,
    boundary_extremes=False,
    cache_twelve=False,
    pdl=False,
    exhaustive=False,
    native_bf16=False,
    wide_indices=False,
    bank_local=False,
    narrow_cache=False,
    det_capacity=0,
    sort=True,
    score_dtype=None,
    request_recovery=False,
    arena_cols=0,
    header_slots=8,
    raster_tile=0,
):
    if request_recovery and qblock != 1:
        raise ValueError("request recovery requires one query row per selector CTA")
    tensors = []
    for i, (d, ndim) in enumerate(signature):
        dims = tuple(cute.sym_int() for _ in range(ndim))
        if arena_cols and i == 4:
            dims = (dims[0], k)
        if i == 0:
            columns = arena_cols or candidate_cols
            t = cute.runtime.make_fake_tensor(
                DTYPES[d],
                (dims[0], columns) if columns else dims,
                stride=(columns or cute.sym_int64(), 1),
                assumed_align=16,
            )
        else:
            t = cute.runtime.make_fake_compact_tensor(
                DTYPES[d],
                dims,
                stride_order=tuple(reversed(range(ndim))),
                assumed_align=16,
            )
        tensors.append(t)
    if score_dtype is not None:
        tensors[4] = scored_output_layout(tensors[4], tensors[1], DTYPES[score_dtype])
    if raster_tile:
        boundaries = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(), header_slots + 1),
            stride_order=(1, 0), assumed_align=16,
        )
        tensors[1] = (tensors[1], boundaries)
    if request_recovery:
        tensors[-1] = request_recovery_arguments(tensors[-1])
    return cute.compile(
        Crossing(
            k,
            dtype,
            shift,
            qblock,
            precounted,
            wide_cache,
            candidate_cols,
            offsets32,
            compact,
            DTYPES[signature[0][0]] == cutlass.Int32,
            pro_short,
            exact_ties,
            glm_short,
            boundary_extremes,
            cache_twelve,
            with_scores=score_dtype is not None,
            pdl=pdl,
            exhaustive=exhaustive,
            native_bf16=native_bf16,
            wide_indices=wide_indices,
            bank_local=bank_local,
            narrow_cache=narrow_cache,
            det_capacity=det_capacity,
            sort=sort,
            header_slots=header_slots,
            raster_tile=raster_tile,
        ),
        *tensors,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
