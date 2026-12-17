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
"""Resolve the cutoff in score order and publish winners in logical index order."""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from ..pdl import pdl_prologue
from .bank_local_index import bank_index, store_row_vectors
from .candidate_readiness import exchange_count, load_count
from .selection import candidate_score, histogram_add, key_score, score_key
from .subset_barrier import subset_barrier
from ...._compile_cache import disk_cached_compile


CROSSING_PENDING = 1 << 29


@cute.jit
def sync():
    # Recovery shares a CTA with producer warps that do not participate in selection.
    subset_barrier(barrier_id=13, number_of_threads=256)


@cute.jit
def floor_may_hide_ties(count, visible, threshold):
    # A >= filter can retain -inf while dropping NaNs with the same ranking key.
    return (count < visible) & ((threshold == float("-inf")) | (threshold != threshold))


@cute.jit
def finite_retry_bound(threshold):
    # Leave NaN and -inf in the dense row when their shared rank reaches TopK.
    return max(threshold, cutlass.Float32(-3.4028234663852886e38))


@cute.jit
def prefix_sum(value, tid, scratch):
    lane = tid % 32
    inclusive = value
    for bit in cutlass.range_constexpr(5):
        step = 1 << bit
        other = cute.arch.shuffle_sync_up(inclusive, step, mask=-1, mask_and_clamp=0)
        if lane >= step:
            inclusive += other
    if lane == 31:
        scratch[tid // 32] = inclusive
    sync()
    prior = inclusive - value
    for warp in cutlass.range_constexpr(8):
        if warp < tid // 32:
            prior += scratch[warp]
    sync()
    return prior


@cute.jit
def entry_key(source, row, col, dtype: cutlass.Constexpr, dense: cutlass.Constexpr):
    if cutlass.const_expr(dense):
        value = cutlass.Float32(source[cutlass.Int64(row), col])
    else:
        value = candidate_score(
            source[cutlass.Int64(row), col], dtype, source.element_type == cutlass.Int32
        )
    return score_key(value)


@cute.jit
def cutoff(
    source,
    row,
    tid,
    base,
    end,
    lane,
    stride: cutlass.Constexpr,
    rank,
    scratch,
    dtype: cutlass.Constexpr,
    dense: cutlass.Constexpr,
):
    extent = end - base
    if cutlass.const_expr(stride == 16):
        # Two packed banks share a warp. All lanes must execute match.sync.
        extent = max(extent, cute.arch.shuffle_sync_bfly(extent, 16))
    cached = cutlass.const_expr(0 if dense else 16)
    if cutlass.const_expr(not dense):
        keys = cute.make_rmem_tensor((cached,), cutlass.Uint32)
        for j in cutlass.range_constexpr(cached):
            cached_col = base + lane + j * stride
            keys[j] = cutlass.Uint32(0)
            if cached_col < end:
                keys[j] = entry_key(source, row, cached_col, dtype, dense)
    prefix = cute.make_tensor(scratch.iterator + 256, cute.make_layout(8))
    key = cutlass.Uint32(0)
    need = rank
    equal = cutlass.Int32(0)
    complete = cutlass.Boolean(False)
    levels = cutlass.const_expr(
        2 if dtype == cutlass.BFloat16 else 3 if dtype == cutlass.Float16 else 4
    )
    for level in cutlass.range_constexpr(levels):
        shift = cutlass.const_expr(24 - level * 8)
        if not complete:
            scratch[tid] = 0
            sync()
            if cutlass.const_expr(not dense):
                for j in cutlass.range_constexpr(cached):
                    if j * stride < extent:
                        histogram_add(
                            keys[j], base + lane + j * stride < end, key, shift, scratch
                        )
            for offset in cutlass.range(cached * stride, extent, stride):
                col = base + offset + lane
                v = cutlass.Uint32(0)
                if col < end:
                    v = entry_key(source, row, col, dtype, dense)
                histogram_add(v, col < end, key, shift, scratch)
            sync()
            count = scratch[tid]
            prior = prefix_sum(count, tid, prefix)
            if prior < need and need <= prior + count:
                scratch[0] = tid
                scratch[1] = need - prior
                scratch[2] = count
            sync()
            key |= cutlass.Uint32(scratch[0]) << shift
            need = scratch[1]
            equal = scratch[2]
            sync()
            if need == equal:
                # Every member of this radix bucket fits. Accept its entire suffix.
                key |= cutlass.Uint32((1 << shift) - 1)
                need = rank
                equal = cutlass.Int32(0)
                complete = cutlass.Boolean(True)
    if cutlass.const_expr(levels < 4):
        if not complete and (key >> 31) == 0:
            key |= cutlass.Uint32((1 << (32 - levels * 8)) - 1)
    return key, need, equal


@cute.jit
def select_dense(row, tid, source, start, end, rank, scratch, out):
    lane = tid % 32
    warp = tid // 32
    span = cute.ceil_div(end - start, 256) * 32
    base = start + warp * span
    limit = min(base + span, end)
    dtype = source.element_type
    pivot, need, _ = cutoff(
        source, row, tid, base, limit, lane, 32, rank, scratch, dtype, True
    )
    greater = cutlass.Int32(0)
    equal = cutlass.Int32(0)
    for offset in cutlass.range(base, limit, 32):
        col = offset + lane
        key = cutlass.Uint32(0xFFFFFFFF)
        if col < limit:
            key = entry_key(source, row, col, dtype, True)
        greater += cutlass.Int32(
            cute.arch.popc(cute.arch.vote_ballot_sync(key < pivot))
        )
        equal += cutlass.Int32(
            cute.arch.popc(cute.arch.vote_ballot_sync((col < limit) & (key == pivot)))
        )
    if lane == 0:
        scratch[warp] = greater
        scratch[warp + 8] = equal
    sync()
    before = cutlass.Int32(0)
    tie_before = cutlass.Int32(0)
    for w in cutlass.range_constexpr(8):
        if w < warp:
            before += scratch[w]
            tie_before += scratch[w + 8]
    pos = before + min(need, tie_before)
    lower = (cutlass.Uint32(1) << lane) - 1
    for offset in cutlass.range(base, limit, 32):
        col = offset + lane
        key = cutlass.Uint32(0xFFFFFFFF)
        if col < limit:
            key = entry_key(source, row, col, dtype, True)
        ties = cute.arch.vote_ballot_sync((col < limit) & (key == pivot))
        keep = (key < pivot) | (
            (col < limit)
            & (key == pivot)
            & (tie_before + cutlass.Int32(cute.arch.popc(ties & lower)) < need)
        )
        mask = cute.arch.vote_ballot_sync(keep)
        if keep:
            out[row, pos + cutlass.Int32(cute.arch.popc(mask & lower))] = col
        tie_before += cutlass.Int32(cute.arch.popc(ties))
        pos += cutlass.Int32(cute.arch.popc(mask))
    sync()


@cute.jit
def select_entries(
    source,
    row,
    tid,
    base,
    end,
    lane,
    stride: cutlass.Constexpr,
    bank,
    rank,
    scratch,
    bits,
    out,
    dtype: cutlass.Constexpr,
    bank_local: cutlass.Constexpr,
    words,
    dynamic: cutlass.Constexpr = False,
    sort: cutlass.Constexpr = True,
    index_base=0,
):
    packed = cutlass.const_expr(source.element_type == cutlass.Int32)
    pivot, need, equal = cutoff(
        source, row, tid, base, end, lane, stride, rank, scratch, dtype, False
    )
    tie_limit = cutlass.Int32(0x7FFFFFFF)
    for pass_id in cutlass.range_constexpr(2):
        if cutlass.const_expr(pass_id == 1 and not sort):
            if tid == 0:
                scratch[0] = 0
            sync()
            for col in cutlass.range(base + lane, end, stride):
                entry = source[cutlass.Int64(row), col]
                key = score_key(candidate_score(entry, dtype, packed))
                idx = bank_index(entry, packed, bank, bank_local)
                if key < pivot or (key == pivot and idx <= tie_limit):
                    pos = cute.arch.atomic_add(
                        scratch.iterator.llvm_ptr, cutlass.Int32(1), sem="relaxed", scope="cta"
                    )
                    out[row, pos] = idx
            sync()
        elif pass_id == 1 or equal > need:
            for w in cutlass.range(
                words,
                unroll=1
                if cutlass.const_expr(dynamic)
                else (1 if words > 8 else words),
            ):
                bits[tid + w * 256] = cutlass.Uint32(0)
            sync()
            for col in cutlass.range(base + lane, end, stride):
                entry = source[cutlass.Int64(row), col]
                key = score_key(candidate_score(entry, dtype, packed))
                idx = bank_index(entry, packed, bank, bank_local)
                keep = key == pivot
                if cutlass.const_expr(pass_id == 1):
                    keep = (key < pivot) | (keep & (idx <= tie_limit))
                if keep:
                    idx -= index_base
                    cute.arch.atomic_or(
                        (bits.iterator + idx // 32).llvm_ptr,
                        cutlass.Uint32(1) << (idx % 32),
                        sem="relaxed",
                        scope="cta",
                    )
            sync()
            count = cutlass.Int32(0)
            for w in cutlass.range(
                words,
                unroll=1
                if cutlass.const_expr(dynamic)
                else (1 if words > 8 else words),
            ):
                count += cutlass.Int32(cute.arch.popc(bits[tid * words + w]))
            pos = prefix_sum(count, tid, scratch)
            if cutlass.const_expr(pass_id == 1):
                for w in cutlass.range(
                    words,
                    unroll=1
                    if cutlass.const_expr(dynamic)
                    else (1 if words > 8 else words),
                ):
                    wi = tid * words + w
                    word = bits[wi]
                    while word != 0:
                        low = word & (~word + cutlass.Uint32(1))
                        out[row, pos] = (
                            index_base
                            + wi * 32
                            + cutlass.Int32(cute.arch.popc(low - 1))
                        )
                        word &= word - 1
                        pos += 1
            else:
                if pos < need and need <= pos + count:
                    for w in cutlass.range(
                        words,
                        unroll=1
                        if cutlass.const_expr(dynamic)
                        else (1 if words > 8 else words),
                    ):
                        wi = tid * words + w
                        word = bits[wi]
                        size = cutlass.Int32(cute.arch.popc(word))
                        if pos < need and need <= pos + size:
                            for _ in cutlass.range(need - pos - 1):
                                word &= word - 1
                            low = word & (~word + cutlass.Uint32(1))
                            scratch[0] = (
                                index_base
                                + wi * 32
                                + cutlass.Int32(cute.arch.popc(low - 1))
                            )
                        pos += size
                sync()
                tie_limit = scratch[0]
            sync()


class CandidateSelector:
    def __init__(
        self,
        k,
        n,
        qtile,
        banks,
        dtype,
        bank_local,
        pdl,
        row_readiness=False,
        sort=True,
        local_bitmap=False,
        raster_tile=0,
    ):
        self.raster_tile = raster_tile
        self.local_bitmap = local_bitmap
        self.sort = sort
        self.row_readiness = row_readiness
        self.k = k
        self.words = (n + 8191) // 8192
        self.qtile = qtile
        self.banks = banks
        self.dtype = dtype
        self.bank_local = bank_local
        self.pdl = pdl

    @cute.jit
    def count(self, counts, row):
        if cutlass.const_expr(self.row_readiness):
            value = load_count(counts.iterator + row)
        else:
            value = counts[row]
        return value

    @cute.jit
    def __call__(
        self,
        entries,
        counts,
        starts,
        ends,
        out,
        thresholds,
        samples,
        queue,
        stream: cuda.CUstream,
    ):
        offsets = samples if cutlass.const_expr(self.raster_tile) else None
        self.kernel(entries, counts, starts, ends, out, thresholds, queue, offsets).launch(
            grid=(out.shape[0], 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, entries, counts, starts, ends, out, thresholds, queue, offsets):
        pdl_prologue(self.pdl)
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        mem = cutlass.utils.SmemAllocator()
        scratch = mem.allocate_tensor(cutlass.Int32, cute.make_layout(264))
        bits = mem.allocate_tensor(cutlass.Uint32, cute.make_layout(self.words * 256))
        if row % self.qtile == 0 and tid < 32:
            r = row + tid
            failed = cutlass.Boolean(False)
            if tid < self.qtile and r < out.shape[0]:
                visible = ends[r] - starts[r]
                count = self.count(counts, r)
                failed = (visible > self.k) & (
                    (count < self.k)
                    | floor_may_hide_ties(count, visible, thresholds[r])
                )
            mask = cute.arch.vote_ballot_sync(failed)
            if tid == 0 and mask != 0:
                slot = cute.arch.atomic_add(
                    queue.iterator.llvm_ptr,
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="gpu",
                )
                queue[slot + 1] = row // self.qtile
        length = ends[row] - starts[row]
        count = self.count(counts, row)
        if (
            (length > self.k)
            & (count >= self.k)
            & floor_may_hide_ties(count, length, thresholds[row])
        ):
            count = cutlass.Int32(0)
            if tid == 0:
                counts[row] = 0
        if length <= self.k:
            for i in cutlass.range(tid, self.k, 256):
                out[row, i] = starts[row] + i if i < length else -1
        elif count >= self.k:
            stride = cutlass.const_expr(256 // self.banks)
            bank = tid // stride
            header = cutlass.const_expr(max(8, self.banks))
            if cutlass.const_expr(self.raster_tile):
                base = header + offsets[row // self.raster_tile, bank]
            else:
                base = header + bank * ((entries.shape[1] - header) // self.banks)
            end = base + cutlass.Int32(entries[cutlass.Int64(row), bank])
            select_entries(
                entries,
                row,
                tid,
                base,
                end,
                tid % stride,
                stride,
                bank,
                self.k,
                scratch,
                bits,
                out,
                self.dtype,
                self.bank_local,
                self.words,
                sort=self.sort,
                index_base=starts[row] if cutlass.const_expr(self.local_bitmap) else 0,
            )

        if cutlass.const_expr(self.row_readiness):
            if tid == 0:
                exchange_count(counts.iterator + row, self.count(counts, row))


class BlockSelector:
    def __init__(self, columns=0):
        self.columns = columns

    @cute.jit
    def __call__(self, scores, ends, out, lengths, starts, stream: cuda.CUstream):
        self.kernel(scores, ends, out, lengths, starts).launch(
            grid=(out.shape[0], 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, scores, ends, out, lengths, starts):
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        mem = cutlass.utils.SmemAllocator()
        scratch = mem.allocate_tensor(cutlass.Int32, cute.make_layout(264))
        if cutlass.const_expr(self.columns):
            ordered = mem.allocate_tensor(
                cutlass.Int32, cute.make_layout(2048), byte_alignment=16
            )
        first = starts[row] // 8
        last = (ends[row] + 7) // 8 - 1
        count = (
            min(2048, last - first + 1) if ends[row] > starts[row] else cutlass.Int32(0)
        )
        if last - first + 1 > 2048 and count > 0:
            # Reserve the final slot for the most recent visible block, even on +inf ties.
            if cutlass.const_expr(self.columns):
                select_small_blocks(
                    row, tid, scores, first, last, scratch, ordered, out, self.columns
                )
            else:
                select_dense(row, tid, scores, first, last, 2047, scratch, out)
                if tid == 0:
                    out[row, 2047] = last
        else:
            for i in cutlass.range(tid, 2048, 256):
                out[row, i] = first + i if i < count else 2147483647
        if tid == 0:
            lengths[row] = count * 8 - ((8 - ends[row] % 8) % 8 if count > 0 else 0)


@cute.jit
def winner_offset(thread_count, tid, warp_totals):
    lane = tid % 32
    warp = tid // 32
    inclusive = thread_count
    for bit in cutlass.range_constexpr(5):
        distance = 1 << bit
        other = cute.arch.shuffle_sync_up(
            inclusive, distance, mask=-1, mask_and_clamp=0
        )
        if lane >= distance:
            inclusive += other
    if lane == 31:
        warp_totals[warp] = inclusive
    cute.arch.barrier()
    warp_count = warp_totals[lane] if lane < warp else cutlass.Int32(0)
    return inclusive - thread_count + cute.arch.warp_redux_sync(warp_count, "add")


@cute.jit
def copy_sorted_ids(
    staged, row, tid, threads: cutlass.Constexpr, k: cutlass.Constexpr, out, blocks=None
):
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128
    )
    for col in cutlass.range(tid * 4, k, threads * 4):
        source = cute.make_tensor(
            (staged.iterator + col).align(16), cute.make_layout(4)
        )
        destination = cute.make_tensor(
            (out.iterator + cutlass.Int64(row) * out.stride[0] + col).align(16),
            cute.make_layout(4),
        )
        if cutlass.const_expr(blocks is not None):
            slots = cute.make_rmem_tensor((4,), cutlass.Int32)
            mapped = cute.make_rmem_tensor((4,), cutlass.Int32)
            cute.copy(atom, source, slots)
            for item in cutlass.range_constexpr(4):
                index = slots[item]
                mapped[item] = blocks[row, index // 8] * 8 + index % 8
            cute.copy(atom, mapped, destination)
        else:
            cute.copy(atom, source, destination)


@cute.jit
def emit_staged(
    row,
    tid,
    staged,
    bits,
    offsets,
    words: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    out,
    k: cutlass.Constexpr,
    blocks=None,
):
    group_words = cutlass.const_expr(1 << max(0, (words - 1).bit_length() - 3))
    groups = cutlass.const_expr((words * 256 + group_words - 1) // group_words)
    groups_per_thread = cutlass.const_expr((groups + threads - 1) // threads)
    indices = cute.make_rmem_tensor((k // threads,), cutlass.Int32)
    for word_index in cutlass.range(tid, 256 * words, threads):
        bits[word_index] = cutlass.Uint32(0)
    cute.arch.barrier()
    for item in cutlass.range_constexpr(k // threads):
        index = staged[tid + item * threads]
        indices[item] = index
        set_index(bits, index)
    cute.arch.barrier()
    thread_count = cutlass.Int32(0)
    for item in cutlass.range_constexpr(groups_per_thread):
        group = tid * groups_per_thread + item
        if group < groups:
            offsets[group] = thread_count
            for w in cutlass.range_constexpr(group_words):
                thread_count += cutlass.Int32(
                    cute.arch.popc(bits[group * group_words + w])
                )
    thread_base = winner_offset(thread_count, tid, staged)
    for item in cutlass.range_constexpr(groups_per_thread):
        group = tid * groups_per_thread + item
        if group < groups:
            offsets[group] += thread_base
    cute.arch.barrier()
    for item in cutlass.range_constexpr(k // threads):
        index = indices[item]
        word_index = index // 32
        group = word_index // group_words
        offset = offsets[group] + cutlass.Int32(
            cute.arch.popc(bits[word_index] & ((cutlass.Uint32(1) << (index % 32)) - 1))
        )
        for w in cutlass.range_constexpr(group_words - 1):
            if w < word_index % group_words:
                offset += cutlass.Int32(cute.arch.popc(bits[group * group_words + w]))
        staged[offset] = index
    cute.arch.barrier()
    copy_sorted_ids(staged, row, tid, threads, k, out, blocks)


@cute.jit
def set_index(bits, idx):
    cute.arch.atomic_or(
        (bits.iterator + idx // 32).llvm_ptr,
        cutlass.Uint32(1) << (idx % 32),
        sem="relaxed",
        scope="cta",
    )


@cute.jit
def emit_bits(bits, row, tid, words: cutlass.Constexpr, scratch, out):
    count = cutlass.Int32(0)
    for w in cutlass.range(words, unroll=1 if words > 8 else words):
        count += cutlass.Int32(cute.arch.popc(bits[tid * words + w]))
    pos = prefix_sum(count, tid, scratch)
    for w in cutlass.range(words, unroll=1 if words > 8 else words):
        wi = tid * words + w
        word = bits[wi]
        while word != 0:
            low = word & (~word + cutlass.Uint32(1))
            out[row, pos] = wi * 32 + cutlass.Int32(cute.arch.popc(low - 1))
            word &= word - 1
            pos += 1


@cute.jit
def select_retained_blocks(
    logits,
    row,
    last,
    count,
    bucket,
    above,
    crossing,
    threshold,
    scale,
    histogram,
    entries,
    boundary,
    out,
    packed: cutlass.Constexpr,
):
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    dtype = logits.element_type
    for i in cutlass.range(tid, count, 256):
        entry = cutlass.Uint32(entries[i])
        score = cutlass.Float32(0)
        if cutlass.const_expr(packed):
            index = cutlass.Int32(entry & 65535)
            score = candidate_score(cutlass.Int32(entry), dtype, True)
            cell = cutlass.Int32(
                min(cutlass.Uint32(255), cutlass.Uint32((score - threshold) * scale))
            )
        else:
            index = cutlass.Int32(entry & 4194303)
            cell = cutlass.Int32(entry >> 22)
        if cell >= bucket:
            pos = cute.arch.atomic_add(
                (histogram.iterator + cell).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
            if cell > bucket:
                out[row, pos] = index
            else:
                if cutlass.const_expr(not packed):
                    score = cutlass.Float32(logits[cutlass.Int64(row), index])
                boundary[pos - above] = (
                    cutlass.Uint64(score_key(score)) << 32
                ) | cutlass.Uint64(cutlass.Uint32(index))
    cute.arch.barrier()
    need = 2047 - above
    if need > 0:
        for i in cutlass.range(tid // 32, crossing, 8):
            target = cutlass.Uint64(boundary[i])
            rank = cutlass.Int32(0)
            for j in cutlass.range(0, crossing, 32):
                pos = j + lane
                other = cutlass.Uint64(boundary[min(pos, crossing - 1)])
                rank += cutlass.Int32(
                    cute.arch.popc(
                        cute.arch.vote_ballot_sync((pos < crossing) & (other < target))
                    )
                )
            if lane == 0 and rank < need:
                out[row, above + rank] = cutlass.Int32(cutlass.Uint32(target))
    if tid == 0:
        out[row, 2047] = last
    cute.arch.barrier()


@cute.jit
def count_above(scores, row, tid, first, last, pivot, scratch):
    dtype = scores.element_type
    count = cutlass.Int32(0)
    if scores.stride[0] % 4 == 0:
        # Compare contiguously in vector loads; NaN never ranks above a numeric cutoff.
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=4 * dtype.width
        )
        vec_end = last // 4 * 4
        begin = cute.ceil_div(first, 4) * 4
        for group in cutlass.range(begin, vec_end, 4096, unroll=1):
            vec = cute.make_rmem_tensor((16,), dtype)
            for j in cutlass.range_constexpr(4):
                col = group + 4 * tid + 1024 * j
                if col < vec_end:
                    src = cute.make_tensor(
                        (
                            scores.iterator
                            + cutlass.Int64(row) * scores.stride[0]
                            + col
                        ).align(4 * dtype.width // 8),
                        cute.make_layout(4),
                    )
                    dst = cute.make_tensor(
                        (vec.iterator + 4 * j).align(4 * dtype.width // 8),
                        cute.make_layout(4),
                    )
                    cute.copy(atom, src, dst)
            for j in cutlass.range_constexpr(4):
                if group + 4 * tid + 1024 * j < vec_end:
                    for v in cutlass.range_constexpr(4):
                        count += cutlass.Int32(cutlass.Float32(vec[j * 4 + v]) > pivot)
        if first + tid < min(begin, last):
            count += cutlass.Int32(
                cutlass.Float32(scores[cutlass.Int64(row), first + tid]) > pivot
            )
        if max(vec_end, begin) + tid < last:
            count += cutlass.Int32(
                cutlass.Float32(scores[cutlass.Int64(row), max(vec_end, begin) + tid])
                > pivot
            )
    else:
        for col in cutlass.range(first + tid, last, 256):
            count += cutlass.Int32(
                cutlass.Float32(scores[cutlass.Int64(row), col]) > pivot
            )
    count = cute.arch.warp_redux_sync(count, "add")
    lane = tid % 32
    if lane == 0:
        scratch[tid // 32] = count
    sync()
    result = cute.arch.warp_redux_sync(
        scratch[lane % 8] if lane < 8 else cutlass.Int32(0), "add"
    )
    sync()
    return result


@cute.jit
def finish_blocks(
    scores, row, tid, out, first, last, scratch, bitmap, words: cutlass.Constexpr
):
    # Certify the provisional cutoff before filling its ties in logical order.
    lane = tid % 32
    warp = tid // 32
    ids = cute.make_rmem_tensor((8,), cutlass.Int32)
    keys = cute.make_rmem_tensor((8,), cutlass.Uint32)
    worst = cutlass.Uint32(0)
    for j in cutlass.range_constexpr(8):
        idx = out[row, tid + 256 * j]
        ids[j] = idx
        key = cutlass.Uint32(0xFFFFFFFF)
        if idx >= first and idx < last:
            key = score_key(cutlass.Float32(scores[cutlass.Int64(row), idx]))
            worst = max(worst, key)
        keys[j] = key
    worst = cute.arch.warp_redux_sync(worst, "umax")
    if lane == 0:
        scratch[warp] = cutlass.Int32(worst)
    for wi in cutlass.range(tid, words * 256, 256):
        bitmap[wi] = cutlass.Uint32(0)
    sync()
    worst = cutlass.Uint32(scratch[lane % 8])
    pivot = cute.arch.warp_redux_sync(worst, "umax")
    sync()
    above = cutlass.Int32(0)
    for j in cutlass.range_constexpr(8):
        if ids[j] >= first and ids[j] < last and keys[j] < pivot:
            idx = ids[j]
            mask = cutlass.Uint32(1) << (idx % 32)
            old = cute.arch.atomic_or(
                (bitmap.iterator + idx // 32).llvm_ptr,
                mask,
                sem="relaxed",
                scope="cta",
            )
            above += cutlass.Int32((old & mask) == 0)
    above = cute.arch.warp_redux_sync(above, "add")
    sync()
    if lane == 0:
        scratch[warp] = above
    if tid == 0:
        set_index(bitmap, last)
    sync()
    above = cute.arch.warp_redux_sync(
        scratch[lane % 8] if lane < 8 else cutlass.Int32(0), "add"
    )
    remaining = 2047 - above
    sync()
    row_count = count_above(scores, row, tid, first, last, key_score(pivot), scratch)
    valid = (row_count == above) & (remaining >= 0)
    tile = first
    while valid and remaining > 0 and tile < last:
        masks = cute.make_rmem_tensor((8,), cutlass.Uint32)
        hits = cutlass.Int32(0)
        for j in cutlass.range_constexpr(8):
            idx = tile + (warp * 8 + j) * 32 + lane
            hit = cutlass.Boolean(False)
            if idx < last:
                hit = (
                    score_key(cutlass.Float32(scores[cutlass.Int64(row), idx])) == pivot
                )
            masks[j] = cute.arch.vote_ballot_sync(hit)
            hits += cutlass.Int32(cute.arch.popc(masks[j]))
        if lane == 0:
            scratch[warp] = hits
        sync()
        count = scratch[lane % 8] if lane < 8 else cutlass.Int32(0)
        prior = cute.arch.warp_redux_sync(
            count if lane < warp else cutlass.Int32(0), "add"
        )
        total = cute.arch.warp_redux_sync(count, "add")
        for j in cutlass.range_constexpr(8):
            mask = masks[j]
            rank = prior + cutlass.Int32(
                cute.arch.popc(mask & ((cutlass.Uint32(1) << lane) - 1))
            )
            if rank < remaining and (mask & (cutlass.Uint32(1) << lane)) != 0:
                set_index(bitmap, tile + (warp * 8 + j) * 32 + lane)
            prior += cutlass.Int32(cute.arch.popc(mask))
        remaining -= total
        tile += 2048
        sync()
    if valid and remaining <= 0:
        emit_bits(bitmap, row, tid, words, scratch, out)
    else:
        select_dense(row, tid, scores, first, last, 2047, scratch, out)
        if tid == 0:
            out[row, 2047] = last


@cute.jit
def bitonic_output(
    staged,
    row,
    tid,
    threads: cutlass.Constexpr,
    k: cutlass.Constexpr,
    out,
    padding_last: cutlass.Constexpr = False,
    scores=None,
    scratch=None,
):
    items = cutlass.const_expr(k // threads)
    vals = cute.make_rmem_tensor((items,), cutlass.Int32)
    if cutlass.const_expr(scores is not None):
        payload = cute.make_rmem_tensor((items,), cutlass.Float32)
    for j in cutlass.range_constexpr(items):
        vals[j] = staged[tid + j * threads]
        if cutlass.const_expr(scores is not None):
            payload[j] = (
                cutlass.Float32(scores[row, tid + j * threads])
                if vals[j] != 0x7FFFFFFF
                else cutlass.Float32(-float("inf"))
            )
    for level in cutlass.range_constexpr(1, k.bit_length()):
        for step in cutlass.range_constexpr(level):
            bit = cutlass.const_expr(level - step - 1)
            mask = cutlass.const_expr(1 << bit)
            if cutlass.const_expr(mask >= threads):
                for j in cutlass.range_constexpr(items):
                    if cutlass.const_expr(j & (mask // threads) == 0):
                        other = cutlass.const_expr(j ^ (mask // threads))
                        v = vals[j]
                        u = vals[other]
                        if cutlass.const_expr(scores is not None):
                            swap = (
                                v > u
                                if cutlass.const_expr((j * threads) & (1 << level) == 0)
                                else v < u
                            )
                            if swap:
                                tmp = payload[j]
                                payload[j] = payload[other]
                                payload[other] = tmp
                        if cutlass.const_expr((j * threads) & (1 << level) == 0):
                            vals[j] = min(v, u)
                            vals[other] = max(v, u)
                        else:
                            vals[j] = max(v, u)
                            vals[other] = min(v, u)
            else:
                if cutlass.const_expr(mask >= 32):
                    cute.arch.barrier()
                    for j in cutlass.range_constexpr(items):
                        staged[j * threads + tid] = vals[j]
                        if cutlass.const_expr(scores is not None):
                            scratch[j * threads + tid] = scores.element_type(payload[j])
                    cute.arch.barrier()
                for j in cutlass.range_constexpr(items):
                    v = vals[j]
                    if cutlass.const_expr(mask < 32):
                        u = cute.arch.shuffle_sync_bfly(v, mask)
                    else:
                        u = staged[j * threads + (tid ^ mask)]
                    idx = j * threads + tid
                    if cutlass.const_expr(scores is not None):
                        if cutlass.const_expr(mask < 32):
                            partner = cute.arch.shuffle_sync_bfly(payload[j], mask)
                        else:
                            partner = cutlass.Float32(scratch[j * threads + (tid ^ mask)])
                        lower = (((idx >> bit) ^ (idx >> level)) & 1) == 0
                        if (lower and v > u) or (not lower and v < u):
                            payload[j] = partner
                    vals[j] = (
                        min(v, u)
                        if (((idx >> bit) ^ (idx >> level)) & 1) == 0
                        else max(v, u)
                    )
    for j in cutlass.range_constexpr(items):
        value = vals[j]
        if cutlass.const_expr(padding_last):
            value = -1 if value == 0x7FFFFFFF else value
        out[row, tid + j * threads] = value
        if cutlass.const_expr(scores is not None):
            scores[row, tid + j * threads] = scores.element_type(payload[j])


class OutputSort:
    def __init__(self, k, words_per_thread):
        self.k = k
        self.words_per_thread = words_per_thread

    @cute.jit
    def __call__(self, indices, stream: cuda.CUstream):
        self.kernel(indices, None).launch(
            grid=(indices.shape[0], 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, indices, scores):
        row = cutlass.Int64(cute.arch.block_idx()[0])
        tid = cute.arch.thread_idx()[0]
        mem = cutlass.utils.SmemAllocator()
        staged = mem.allocate_tensor(
            cutlass.Int32, cute.make_layout(self.k), byte_alignment=16
        )
        if cutlass.const_expr(scores is not None):
            staged_scores = mem.allocate_tensor(
                scores.element_type, cute.make_layout(self.k), byte_alignment=16
            )
        else:
            staged_scores = None
        if cutlass.const_expr(self.words_per_thread):
            size = cutlass.const_expr(256 * self.words_per_thread)
            bits = mem.allocate_tensor(cutlass.Uint32, cute.make_layout(size))
            offsets = mem.allocate_tensor(cutlass.Int32, cute.make_layout(size))
            totals = mem.allocate_tensor(cutlass.Int32, cute.make_layout(8))
            ids = cute.make_rmem_tensor((self.k // 256,), cutlass.Int32)
            for j in cutlass.range_constexpr(self.words_per_thread):
                bits[tid + j * 256] = cutlass.Uint32(0)
            cute.arch.barrier()
            for j in cutlass.range_constexpr(self.k // 256):
                col = tid + j * 256
                idx = indices[row, col]
                ids[j] = idx
                staged[col] = -1
                if cutlass.const_expr(scores is not None):
                    staged_scores[col] = scores.element_type(-float("inf"))
                if idx >= 0:
                    set_index(bits, idx)
            cute.arch.barrier()
            count = cutlass.Int32(0)
            prefixes = cute.make_rmem_tensor((self.words_per_thread,), cutlass.Int32)
            for j in cutlass.range_constexpr(self.words_per_thread):
                prefixes[j] = count
                word = tid * self.words_per_thread + j
                count += cutlass.Int32(cute.arch.popc(bits[word]))
            base = winner_offset(count, tid, totals)
            for j in cutlass.range_constexpr(self.words_per_thread):
                offsets[tid * self.words_per_thread + j] = base + prefixes[j]
            cute.arch.barrier()
            for j in cutlass.range_constexpr(self.k // 256):
                idx = ids[j]
                if idx >= 0:
                    word = idx // 32
                    lower = (cutlass.Uint32(1) << (idx % 32)) - 1
                    pos = offsets[word] + cutlass.Int32(
                        cute.arch.popc(bits[word] & lower)
                    )
                    staged[pos] = idx
                    if cutlass.const_expr(scores is not None):
                        staged_scores[pos] = scores[row, tid + j * 256]
            cute.arch.barrier()
            copy_sorted_ids(staged, row, tid, 256, self.k, indices)
            if cutlass.const_expr(scores is not None):
                store_row_vectors(staged_scores, scores, row, tid, self.k, 256)
        else:
            for i in cutlass.range_constexpr(self.k // 256):
                col = tid + i * 256
                value = indices[row, col]
                staged[col] = value if value >= 0 else cutlass.Int32(0x7FFFFFFF)
            cute.arch.barrier()
            bitonic_output(
                staged,
                row,
                tid,
                256,
                self.k,
                indices,
                padding_last=True,
                scores=scores,
                scratch=staged_scores,
            )


class ScoredOutputSort(OutputSort):
    @cute.jit
    def __call__(self, indices, scores, stream: cuda.CUstream):
        self.kernel(indices, scores).launch(
            grid=(indices.shape[0], 1, 1), block=(256, 1, 1), stream=stream
        )


@functools.lru_cache(maxsize=128)
@disk_cached_compile("output_sort")
def compile_output_sort(k, words_per_thread=0, score_dtype=None):
    indices = cute.runtime.make_fake_tensor(
        cutlass.Int32,
        (cute.sym_int(), k),
        stride=(cute.sym_int64(), 1),
        assumed_align=16,
    )
    scores = (
        None
        if score_dtype is None
        else cute.runtime.make_fake_tensor(
            score_dtype,
            (cute.sym_int(), k),
            stride=(cute.sym_int64(), 1),
            assumed_align=16,
        )
    )
    return cute.compile(
        (OutputSort if scores is None else ScoredOutputSort)(k, words_per_thread),
        indices,
        *((scores,) if scores is not None else ()),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute.jit
def select_sparse_ids(
    entries,
    row,
    tid,
    start,
    end,
    bank,
    banks: cutlass.Constexpr,
    k: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    bank_local: cutlass.Constexpr,
    scratch,
    staged,
    out,
    sort: cutlass.Constexpr = True,
):
    stride = cutlass.const_expr(256 // banks)
    lane = tid % stride
    packed = cutlass.const_expr(entries.element_type == cutlass.Int32)
    pivot, need, equal = cutoff(
        entries, row, tid, start, end, lane, stride, k, scratch, dtype, False
    )
    limit = cutlass.Uint32(0xFFFFFFFF)
    # Logical IDs fit in 24 bits. Refine only IDs tied at the score cutoff.
    if equal > need:
        prefix = cutlass.Uint32(0)
        for step in cutlass.range_constexpr(3):
            shift = cutlass.const_expr(16 - step * 8)
            scratch[tid] = 0
            sync()
            for col in cutlass.range(start + lane, end, stride):
                item = entries[cutlass.Int64(row), col]
                idx = cutlass.Uint32(bank_index(item, packed, bank, bank_local))
                key = score_key(candidate_score(item, dtype, packed))
                if key == pivot and ((idx ^ prefix) >> (shift + 8)) == 0:
                    cute.arch.atomic_add(
                        (
                            scratch.iterator + cutlass.Int32((idx >> shift) & 255)
                        ).llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
            sync()
            count = scratch[tid]
            temp = cute.make_tensor(scratch.iterator + 256, cute.make_layout(8))
            prior = prefix_sum(count, tid, temp)
            if prior < need and need <= prior + count:
                scratch[0] = tid
                scratch[1] = need - prior
            sync()
            prefix |= cutlass.Uint32(scratch[0]) << shift
            need = scratch[1]
            sync()
        limit = prefix
    if tid == 0:
        scratch[0] = 0
    sync()
    for col in cutlass.range(start + lane, end, stride):
        item = entries[cutlass.Int64(row), col]
        idx = bank_index(item, packed, bank, bank_local)
        key = score_key(candidate_score(item, dtype, packed))
        if key < pivot or (key == pivot and cutlass.Uint32(idx) <= limit):
            pos = cute.arch.atomic_add(
                scratch.iterator.llvm_ptr, cutlass.Int32(1), sem="relaxed", scope="cta"
            )
            staged[pos] = idx
    sync()
    if cutlass.const_expr(sort):
        bitonic_output(staged, row, tid, 256, k, out)
    else:
        copy_sorted_ids(staged, row, tid, 256, k, out)


def recovery_row_group(words, k):
    if words <= 8:
        return 16
    if words <= 16 or (words <= 32 and k >= 1024):
        return 4
    return 1


@cute.kernel
def rescue_ties(
    entries,
    counts,
    out,
    k: cutlass.Constexpr,
    banks: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    bank_local: cutlass.Constexpr,
    words: cutlass.Constexpr,
    sort: cutlass.Constexpr = True,
):
    tid = cute.arch.thread_idx()[0]
    group = cutlass.const_expr(recovery_row_group(words, k))
    base_row = cute.arch.block_idx()[0] * group
    mem = cutlass.utils.SmemAllocator()
    scratch = mem.allocate_tensor(cutlass.Int32, cute.make_layout(264))
    if cutlass.const_expr(words > 8):
        staged = mem.allocate_tensor(cutlass.Int32, cute.make_layout(k))
    else:
        bits = mem.allocate_tensor(cutlass.Uint32, cute.make_layout(words * 256))
    live = cutlass.Boolean(False)
    if tid % 32 < group and base_row + tid % 32 < out.shape[0]:
        live = counts[base_row + tid % 32] >= CROSSING_PENDING
    flags = cute.arch.vote_ballot_sync(live)
    cute.arch.barrier()
    while flags != 0:
        low = flags & (~flags + cutlass.Uint32(1))
        row = base_row + cutlass.Int32(cute.arch.popc(low - 1))
        bank = tid // (256 // banks)
        start = 8 + bank * ((entries.shape[1] - 8) // banks)
        end = start + cutlass.Int32(entries[cutlass.Int64(row), bank])
        if cutlass.const_expr(words > 8):
            select_sparse_ids(
                entries,
                row,
                tid,
                start,
                end,
                bank,
                banks,
                k,
                dtype,
                bank_local,
                scratch,
                staged,
                out,
                sort=sort,
            )
        else:
            select_entries(
                entries,
                row,
                tid,
                start,
                end,
                tid % (256 // banks),
                256 // banks,
                bank,
                k,
                scratch,
                bits,
                out,
                dtype,
                bank_local,
                words,
                sort=sort,
            )
        if tid == 0:
            counts[row] = counts[row] - CROSSING_PENDING
        flags &= flags - 1


@cute.jit
def rank_crossing(
    ck,
    ci,
    m,
    need,
    above,
    tid,
    staged,
    threads: cutlass.Constexpr,
    mark_indices: cutlass.Constexpr = False,
    width: cutlass.Constexpr = 4,
):
    lane = tid % 32
    for i in cutlass.range(tid // 32, m, threads // 32):
        key = cutlass.Uint32(ck[i])
        idx = ci[i]
        rank = cutlass.Int32(0)
        for j in cutlass.range(0, m, 32):
            slot = j + lane
            other_key = cutlass.Uint32(ck[min(slot, 127)])
            other_id = ci[min(slot, 127)]
            less = (slot < m) & (
                (other_key < key) | ((key == other_key) & (other_id < idx))
            )
            rank += cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(less)))
        if lane == 0 and rank < need:
            if cutlass.const_expr(mark_indices):
                mark_winner(staged, idx, width)
            else:
                staged[above + rank] = idx


@cute.jit
def mark_winner(storage, index, width: cutlass.Constexpr = 4):
    if cutlass.const_expr(width == 8):
        ptr = cute.recast_ptr(storage.iterator, dtype=cutlass.Uint32)
        cute.arch.atomic_or(
            (ptr + index // 8).llvm_ptr,
            cutlass.Uint32(1) << (index % 8),
            sem="relaxed",
            scope="cta",
        )
    else:
        # Each logical ID has one K2 record and owns its flag.
        flags = cute.make_tensor(
            cute.recast_ptr(storage.iterator, dtype=cutlass.Uint8),
            cute.make_layout(cute.size(storage) * 4),
        )
        flags[index] = cutlass.Uint8(1)


@cute.jit
def publish_marked(
    row,
    tid,
    storage,
    cache,
    warp_totals,
    threads: cutlass.Constexpr,
    k: cutlass.Constexpr,
    out,
    width: cutlass.Constexpr = 4,
):
    words_per_thread = cutlass.const_expr(k // threads)
    masks = cute.make_rmem_tensor((words_per_thread,), cutlass.Uint32)
    offsets = cute.make_rmem_tensor((words_per_thread,), cutlass.Int32)
    count = cutlass.Int32(0)
    for j in cutlass.range_constexpr(words_per_thread):
        word = cutlass.Uint32(storage[tid * words_per_thread + j])
        # Pack four 0/1 bytes into four bits in increasing logical ID order.
        mask = (
            ((word * cutlass.Uint32(0x01020408)) >> 24)
            if cutlass.const_expr(width == 4)
            else word
        )
        masks[j] = mask
        offsets[j] = count
        count += cutlass.Int32(cute.arch.popc(mask))
    base = winner_offset(count, tid, warp_totals)
    ordered = cute.make_tensor(
        cute.recast_ptr(cache.iterator, dtype=cutlass.Int32), cute.make_layout(k)
    )
    for j in cutlass.range_constexpr(words_per_thread):
        mask = masks[j]
        pos = base + offsets[j]
        first_id = (tid * words_per_thread + j) * width
        for bit in cutlass.range_constexpr(width):
            if ((mask >> bit) & 1) != 0:
                ordered[pos] = first_id + bit
                pos += 1
    cute.arch.barrier()
    copy_sorted_ids(ordered, row, tid, threads, k, out)


@cute.jit
def find_crossing(hist, state, tid, required, per_thread: cutlass.Constexpr):
    lane = tid % 32
    warp = tid // 32
    counts = cute.make_rmem_tensor((per_thread,), cutlass.Int32)
    local_count = cutlass.Int32(0)
    for j in cutlass.range_constexpr(per_thread):
        counts[j] = hist[tid * per_thread + j]
        local_count += counts[j]
    warp_count = cute.arch.warp_redux_sync(local_count, "add")
    if lane == 0:
        hist[1312 + warp] = warp_count
    cute.arch.barrier()
    before = cute.arch.warp_redux_sync(
        hist[1312 + lane] if lane < warp else cutlass.Int32(0), "add"
    )
    if (before < required) & (required <= before + warp_count):
        inclusive = local_count
        for bit in cutlass.range_constexpr(5):
            step = 1 << bit
            previous = cute.arch.shuffle_sync_up(
                inclusive, step, mask=-1, mask_and_clamp=0
            )
            if lane >= step:
                inclusive += previous
        above = before + inclusive - local_count
        for j in cutlass.range_constexpr(per_thread):
            if (above < required) & (required <= above + counts[j]):
                state[0] = tid * per_thread + j
                state[1] = above
                state[2] = counts[j]
            above += counts[j]


@cute.jit
def radix_ids(
    staged,
    row,
    tid,
    hist,
    state,
    threads: cutlass.Constexpr,
    k: cutlass.Constexpr,
    n: cutlass.Constexpr,
    out,
):
    shift = cutlass.const_expr(max(0, (n - 1).bit_length() - 8))
    items = cutlass.const_expr(k // threads)
    vals = cute.make_rmem_tensor((items,), cutlass.Int32)
    for j in cutlass.range_constexpr(items):
        vals[j] = staged[tid + j * threads]
    for b in cutlass.range(tid, 256, threads):
        hist[b] = 0
    cute.arch.barrier()
    for j in cutlass.range_constexpr(items):
        b = vals[j] >> shift
        cute.arch.atomic_add(
            (hist.iterator + b).llvm_ptr, cutlass.Int32(1), sem="relaxed", scope="cta"
        )
    cute.arch.barrier()
    if tid == 0:
        state[4] = 0
    cute.arch.barrier()
    lane = tid % 32
    for group in cutlass.range(tid // 32, 8, threads // 32):
        b = group * 32 + lane
        size = hist[b]
        if cute.arch.vote_ballot_sync(size > 48) and lane == 0:
            cute.arch.atomic_or(
                (state.iterator + 4).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
        inc = size
        for bit in cutlass.range_constexpr(5):
            off = 1 << bit
            other = cute.arch.shuffle_sync_up(inc, off, mask=-1, mask_and_clamp=0)
            if lane >= off:
                inc += other
        hist[256 + b] = inc - size
        if lane == 31:
            hist[512 + group] = inc
    cute.arch.barrier()
    if state[4]:
        bitonic_output(staged, row, tid, threads, k, out)
    else:
        for group in cutlass.range(tid // 32, 8, threads // 32):
            before = cutlass.Int32(0)
            for g in cutlass.range_constexpr(8):
                if g < group:
                    before += hist[512 + g]
            b = group * 32 + lane
            pos = hist[256 + b] + before
            hist[b] = pos
            hist[256 + b] = pos
        cute.arch.barrier()
        for j in cutlass.range_constexpr(items):
            v = vals[j]
            b = v >> shift
            pos = cute.arch.atomic_add(
                (hist.iterator + b).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
            staged[pos] = v
        cute.arch.barrier()
        for j in cutlass.range_constexpr(items):
            pos = tid + j * threads
            v = staged[pos]
            b = v >> shift
            start = hist[256 + b]
            stop = hist[b]
            rank = cutlass.Int32(0)
            for t in cutlass.range(start, stop):
                rank += cutlass.Int32(staged[t] < v)
            out[row, start + rank] = v


@cute.jit
def select_small_blocks(
    row, tid, scores, first, last, scratch, ordered, out, columns: cutlass.Constexpr
):
    items = cutlass.const_expr(((columns + 2047) // 2048) * 8)
    keys = cute.make_rmem_tensor((items,), cutlass.Uint32)
    copy = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
    )
    for j in cutlass.range_constexpr(items // 8):
        base = tid * items + 8 * j
        values = cute.make_rmem_tensor((8,), cutlass.BFloat16)
        if (base + 8 <= scores.shape[1]) & (scores.stride[0] % 8 == 0):
            src = cute.make_tensor(
                (scores.iterator + cutlass.Int64(row) * scores.stride[0] + base).align(
                    16
                ),
                cute.make_layout(8),
            )
            cute.copy(copy, src, values)
        else:
            for i in cutlass.range_constexpr(8):
                values[i] = cutlass.BFloat16(0)
                if base + i < scores.shape[1]:
                    values[i] = scores[cutlass.Int64(row), base + i]
        for i in cutlass.range_constexpr(8):
            keys[j * 8 + i] = (
                score_key(cutlass.Float32(values[i]))
                if first <= base + i and base + i < last
                else cutlass.Uint32(0xFFFFFFFF)
            )
    hist = cute.make_tensor(scratch.iterator, cute.make_layout(256))
    prefix = cute.make_tensor(scratch.iterator + 256, cute.make_layout(8))
    pivot = cutlass.Uint32(0)
    need = cutlass.Int32(2047)
    for stage in cutlass.range_constexpr(2):
        shift = cutlass.const_expr(24 - stage * 8)
        hist[tid] = 0
        sync()
        for j in cutlass.range_constexpr(items):
            key = keys[j]
            histogram_add(key, key != cutlass.Uint32(0xFFFFFFFF), pivot, shift, hist)
        sync()
        count = hist[tid]
        before = prefix_sum(count, tid, prefix)
        if before < need and need <= before + count:
            hist[0] = tid
            hist[1] = need - before
        sync()
        pivot |= cutlass.Uint32(hist[0]) << shift
        need = hist[1]
        sync()
    threshold = pivot >> 16
    packed = cutlass.Int32(0)
    for j in cutlass.range_constexpr(items):
        key = keys[j] >> 16
        packed += cutlass.Int32(key < threshold) + (
            cutlass.Int32(key == threshold) << 16
        )
    before = winner_offset(packed, tid, prefix)
    seen = before >> 16
    dest = (before & 65535) + min(need, seen)
    for j in cutlass.range_constexpr(items):
        key = keys[j] >> 16
        if key < threshold or (key == threshold and seen < need):
            ordered[dest] = tid * items + j
            dest += 1
        if key == threshold:
            seen += 1
    if tid == 0:
        ordered[2047] = last
    sync()
    copy_sorted_ids(ordered, row, tid, 256, 2048, out)
