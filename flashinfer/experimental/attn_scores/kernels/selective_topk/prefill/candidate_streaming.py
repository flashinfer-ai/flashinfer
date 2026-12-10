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

"""Exact radix fallback traversing physical candidate banks directly."""

import cutlass
import cutlass.cute as cute
from .selection import score_key, candidate_score, candidate_index
from .bank_local_index import bank_index


@cute.jit
def stream_key(entry, dtype: cutlass.Constexpr, packed: cutlass.Constexpr):
    key = score_key(candidate_score(entry, dtype, packed))
    # Expanded BF16 scores have no information in the low 16 FP32 bits.
    # Preserve ordering while avoiding radix passes over constant key tails.
    if cutlass.const_expr(dtype == cutlass.BFloat16):
        key = key >> 16
    return key


@cute.jit
def select_stream(
    row,
    tid,
    source,
    n,
    required,
    hist,
    out,
    k: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    threads: cutlass.Constexpr = 512,
    barrier_id: cutlass.Constexpr = 13,
    banks: cutlass.Constexpr = 8,
    bank_local: cutlass.Constexpr = False,
    header_slots: cutlass.Constexpr = 8,
    storage_banks: cutlass.Constexpr = 0,
    warp_uniform_counts: cutlass.Constexpr = False,
    emit_entries: cutlass.Constexpr = False,
    deterministic: cutlass.Constexpr = False,
):
    if cutlass.const_expr(storage_banks == 0):
        storage_banks = banks
    bank_threads = threads // banks
    # The radix width must match log2(threads); 128-thread callers use four banks.
    radix_bits = (
        7
        if cutlass.const_expr(threads == 128)
        else 8
        if cutlass.const_expr(threads == 256)
        else 9
    )
    lane = cute.arch.lane_idx()
    warp = tid // 32
    bank = tid // bank_threads
    local = tid % bank_threads
    # Logical bank ownership and physical payload spacing can differ.
    count = cutlass.Int32(source[row, bank])
    span = (source.shape[1] - header_slots) // storage_banks
    loop_count = count
    if cutlass.const_expr(warp_uniform_counts):
        loop_count = cute.arch.warp_redux_sync(count, "max")
    minimum = cutlass.Uint32(0xFFFFFFFF)
    maximum = cutlass.Uint32(0)
    for base in cutlass.range(0, loop_count, bank_threads):
        offset = base + local
        if offset < count:
            entry = source[row, header_slots + bank * span + offset]
            key = stream_key(entry, dtype, source.element_type == cutlass.Int32)
            minimum = min(minimum, key)
            maximum = max(maximum, key)
    for step in cutlass.range_constexpr(5):
        minimum = min(minimum, cute.arch.shuffle_sync_bfly(minimum, 1 << step))
        maximum = max(maximum, cute.arch.shuffle_sync_bfly(maximum, 1 << step))
    if lane == 0:
        hist[2 * warp] = cutlass.Int32(minimum)
        hist[2 * warp + 1] = cutlass.Int32(maximum)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
    minimum = cutlass.Uint32(0xFFFFFFFF)
    maximum = cutlass.Uint32(0)
    if lane < threads // 32:
        minimum = cutlass.Uint32(hist[2 * lane])
        maximum = cutlass.Uint32(hist[2 * lane + 1])
    for step in cutlass.range_constexpr(5):
        minimum = min(minimum, cute.arch.shuffle_sync_bfly(minimum, 1 << step))
        maximum = max(maximum, cute.arch.shuffle_sync_bfly(maximum, 1 << step))
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
    shift = max(
        cutlass.Int32(0),
        (32 - radix_bits) - cutlass.Int32(cute.arch.clz(minimum ^ maximum)),
    )
    known_shift = shift + radix_bits
    pivot = cutlass.Uint32((cutlass.Uint64(minimum) >> known_shift) << known_shift)
    above = cutlass.Int32(0)
    running = minimum != maximum
    if not running:
        pivot = minimum
    while running:
        hist[tid] = 0
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
        for base in cutlass.range(0, loop_count, bank_threads):
            offset = base + local
            bucket = cutlass.Int32(threads)
            if offset < count:
                entry = source[row, header_slots + bank * span + offset]
                key = stream_key(entry, dtype, source.element_type == cutlass.Int32)
                if (cutlass.Uint64(key) >> known_shift) == (
                    cutlass.Uint64(pivot) >> known_shift
                ):
                    bucket = cutlass.Int32((key >> shift) & (threads - 1))
            peers = cute.arch.match_sync(-1, bucket)
            lower = (cutlass.Uint32(1) << lane) - 1
            if (bucket < threads) & ((peers & lower) == 0):
                cute.arch.atomic_add(
                    (hist.iterator + bucket).llvm_ptr,
                    cutlass.Int32(cute.arch.popc(peers)),
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
        bin_count = hist[tid]
        prefix = bin_count
        for step in cutlass.range_constexpr(5):
            delta = 1 << step
            other = cute.arch.shuffle_sync_up(prefix, delta, mask=-1, mask_and_clamp=0)
            if lane >= delta:
                prefix += other
        hist[tid] = prefix
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
        warp_total = cutlass.Int32(0)
        if lane < threads // 32:
            warp_total = hist[lane * 32 + 31]
        for step in cutlass.range_constexpr(5):
            delta = 1 << step
            other = cute.arch.shuffle_sync_up(
                warp_total, delta, mask=-1, mask_and_clamp=0
            )
            if lane >= delta:
                warp_total += other
        prior = cute.arch.shuffle_sync(warp_total, max(0, warp - 1))
        if warp == 0:
            prior = cutlass.Int32(0)
        cumulative = prior + prefix
        if (cumulative >= required - above) & (
            cumulative - bin_count < required - above
        ):
            hist[threads] = tid
            hist[threads + 1] = cumulative - bin_count
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
        pivot |= cutlass.Uint32(hist[threads]) << shift
        above += hist[threads + 1]
        known_shift = shift
        running = shift > 0
        shift = max(cutlass.Int32(0), shift - radix_bits)
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
    id_pivot = cutlass.Uint32(0xFFFFFFFF)
    if cutlass.const_expr(deterministic and emit_entries):
        need_ties = required - above
        id_min = cutlass.Uint32(0xFFFFFFFF)
        id_max = cutlass.Uint32(0)
        tie_total = cutlass.Int32(0)
        for base in cutlass.range(0, loop_count, bank_threads):
            offset = base + local
            if offset < count:
                entry = source[row, header_slots + bank * span + offset]
                key = stream_key(entry, dtype, source.element_type == cutlass.Int32)
                if key == pivot:
                    kid = cutlass.Uint32(candidate_index(entry, False))
                    id_min = min(id_min, kid)
                    id_max = max(id_max, kid)
                    tie_total += cutlass.Int32(1)
        for step in cutlass.range_constexpr(5):
            id_min = min(id_min, cute.arch.shuffle_sync_bfly(id_min, 1 << step))
            id_max = max(id_max, cute.arch.shuffle_sync_bfly(id_max, 1 << step))
            tie_total += cute.arch.shuffle_sync_bfly(tie_total, 1 << step)
        if lane == 0:
            hist[3 * warp] = cutlass.Int32(id_min)
            hist[3 * warp + 1] = cutlass.Int32(id_max)
            hist[3 * warp + 2] = tie_total
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
        id_min = cutlass.Uint32(0xFFFFFFFF)
        id_max = cutlass.Uint32(0)
        tie_total = cutlass.Int32(0)
        if lane < threads // 32:
            id_min = cutlass.Uint32(hist[3 * lane])
            id_max = cutlass.Uint32(hist[3 * lane + 1])
            tie_total = hist[3 * lane + 2]
        for step in cutlass.range_constexpr(5):
            id_min = min(id_min, cute.arch.shuffle_sync_bfly(id_min, 1 << step))
            id_max = max(id_max, cute.arch.shuffle_sync_bfly(id_max, 1 << step))
            tie_total += cute.arch.shuffle_sync_bfly(tie_total, 1 << step)
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
        if (tie_total > need_ties) & (need_ties > 0):
            id_shift = max(
                cutlass.Int32(0),
                (32 - radix_bits) - cutlass.Int32(cute.arch.clz(id_min ^ id_max)),
            )
            id_known = id_shift + radix_bits
            id_pivot = cutlass.Uint32(
                (cutlass.Uint64(id_min) >> id_known) << id_known
            )
            tie_above = cutlass.Int32(0)
            id_running = id_min != id_max
            if not id_running:
                id_pivot = id_min
            while id_running:
                hist[tid] = 0
                cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
                for base in cutlass.range(0, loop_count, bank_threads):
                    offset = base + local
                    bucket = cutlass.Int32(threads)
                    if offset < count:
                        entry = source[row, header_slots + bank * span + offset]
                        key = stream_key(
                            entry, dtype, source.element_type == cutlass.Int32
                        )
                        if key == pivot:
                            kid = cutlass.Uint32(candidate_index(entry, False))
                            if (cutlass.Uint64(kid) >> id_known) == (
                                cutlass.Uint64(id_pivot) >> id_known
                            ):
                                bucket = cutlass.Int32(
                                    (kid >> id_shift) & (threads - 1)
                                )
                    peers = cute.arch.match_sync(-1, bucket)
                    lower = (cutlass.Uint32(1) << lane) - 1
                    if (bucket < threads) & ((peers & lower) == 0):
                        cute.arch.atomic_add(
                            (hist.iterator + bucket).llvm_ptr,
                            cutlass.Int32(cute.arch.popc(peers)),
                            sem="relaxed",
                            scope="cta",
                        )
                cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
                bin_count = hist[tid]
                prefix = bin_count
                for step in cutlass.range_constexpr(5):
                    delta = 1 << step
                    other = cute.arch.shuffle_sync_up(
                        prefix, delta, mask=-1, mask_and_clamp=0
                    )
                    if lane >= delta:
                        prefix += other
                hist[tid] = prefix
                cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
                warp_total = cutlass.Int32(0)
                if lane < threads // 32:
                    warp_total = hist[lane * 32 + 31]
                for step in cutlass.range_constexpr(5):
                    delta = 1 << step
                    other = cute.arch.shuffle_sync_up(
                        warp_total, delta, mask=-1, mask_and_clamp=0
                    )
                    if lane >= delta:
                        warp_total += other
                prior = cute.arch.shuffle_sync(warp_total, max(0, warp - 1))
                if warp == 0:
                    prior = cutlass.Int32(0)
                cumulative = prior + prefix
                if (cumulative >= need_ties - tie_above) & (
                    cumulative - bin_count < need_ties - tie_above
                ):
                    hist[threads] = tid
                    hist[threads + 1] = cumulative - bin_count
                cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
                id_pivot |= cutlass.Uint32(hist[threads]) << id_shift
                tie_above += hist[threads + 1]
                id_known = id_shift
                id_running = id_shift > 0
                id_shift = max(cutlass.Int32(0), id_shift - radix_bits)
                cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
    if tid == 0:
        hist[0] = 0
        hist[1] = above
    for i in cutlass.range(required + tid, k, threads):
        if cutlass.const_expr(emit_entries):
            out[i] = cutlass.Int64(0)
        else:
            out[row, i] = -1
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
    for base in cutlass.range(0, loop_count, bank_threads):
        offset = base + local
        entry = source.element_type(0)
        key = cutlass.Uint32(0xFFFFFFFF)
        if offset < count:
            entry = source[row, header_slots + bank * span + offset]
            key = stream_key(entry, dtype, source.element_type == cutlass.Int32)
        strict = (offset < count) & (key < pivot)
        tie = (offset < count) & (key == pivot)
        if cutlass.const_expr(deterministic and emit_entries):
            tie = tie & (cutlass.Uint32(candidate_index(entry, False)) <= id_pivot)
        ms = cute.arch.vote_ballot_sync(strict)
        mt = cute.arch.vote_ballot_sync(tie)
        lower = (cutlass.Uint32(1) << lane) - 1
        strict_base = cutlass.Int32(0)
        tie_base = cutlass.Int32(0)
        if (lane == 0) & (ms != 0):
            strict_base = cute.arch.atomic_add(
                hist.iterator.llvm_ptr,
                cutlass.Int32(cute.arch.popc(ms)),
                sem="relaxed",
                scope="cta",
            )
        if (lane == 0) & (mt != 0):
            tie_base = cute.arch.atomic_add(
                (hist.iterator + 1).llvm_ptr,
                cutlass.Int32(cute.arch.popc(mt)),
                sem="relaxed",
                scope="cta",
            )
        strict_base = cute.arch.shuffle_sync(strict_base, 0)
        tie_base = cute.arch.shuffle_sync(tie_base, 0)
        if strict:
            pos = strict_base + cutlass.Int32(cute.arch.popc(ms & lower))
            if cutlass.const_expr(emit_entries):
                out[pos] = entry
            else:
                out[row, pos] = bank_index(
                    entry, source.element_type == cutlass.Int32, bank, bank_local
                )
        if tie:
            pos = tie_base + cutlass.Int32(cute.arch.popc(mt & lower))
            if pos < required:
                if cutlass.const_expr(emit_entries):
                    out[pos] = entry
                else:
                    out[row, pos] = bank_index(
                        entry, source.element_type == cutlass.Int32, bank, bank_local
                    )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
