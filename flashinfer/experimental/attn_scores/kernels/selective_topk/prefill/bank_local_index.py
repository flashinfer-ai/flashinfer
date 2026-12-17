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

"""Address candidate records during token selection and score emission."""

import cutlass
import cutlass.cute as cute
from .selection import candidate_index, candidate_score


@cute.jit
def bank_start(bank, span, raster_start):
    # Hoisting the fixed-bank multiply changes eight-bank K3 SASS. Only the
    # raster layout needs a preloaded start shared across accesses.
    return bank * span if cutlass.const_expr(raster_start is None) else raster_start


@cute.jit
def bank_index(
    entry, packed: cutlass.Constexpr, bank, local: cutlass.Constexpr = False
):
    index = candidate_index(entry, packed)
    if cutlass.const_expr(local):
        index = ((index >> 5) << 8) | (bank << 5) | (index & 31)
    return index


def scored_output_layout(indices, row_flags, dtype):
    scores = cute.runtime.make_fake_compact_tensor(
        dtype, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    return indices, scores, row_flags


@cute.jit
def selection_index(
    entry,
    packed: cutlass.Constexpr,
    bank,
    offset,
    banks: cutlass.Constexpr,
    local: cutlass.Constexpr,
    with_scores: cutlass.Constexpr,
):
    if cutlass.const_expr(with_scores):
        result = offset * banks + bank
    else:
        result = bank_index(entry, packed, bank, local)
    return result


@cute.jit
def store_row_vectors(shared, out, row, tid, size, threads: cutlass.Constexpr):
    width = cutlass.const_expr(128 // out.element_type.width)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), out.element_type, num_bits_per_copy=128
    )
    base = out.iterator + cutlass.Int64(row) * out.stride[0]
    for col in cutlass.range(tid * width, size, threads * width):
        src = cute.make_tensor(
            (shared.iterator + col).align(16), cute.make_layout(width)
        )
        dst = cute.make_tensor((base + col).align(16), cute.make_layout(width))
        cute.copy(atom, src, dst)


@cute.jit
def emit_selected_scores(
    row,
    tid,
    required,
    staged,
    entries,
    cached,
    bank_cache: cutlass.Constexpr,
    span,
    out,
    scores,
    hist,
    k: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    packed: cutlass.Constexpr,
    banks: cutlass.Constexpr,
    local: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    header_slots: cutlass.Constexpr = 8,
    offsets=None,
):
    staged_scores = cute.make_tensor(
        cute.recast_ptr(hist.iterator, dtype=scores.element_type), cute.make_layout(k)
    )
    for pos in cutlass.range(tid, required, threads):
        slot = cutlass.Uint32(staged[pos])
        bank = cutlass.Int32(slot & (banks - 1))
        offset = cutlass.Int32(slot // cutlass.Uint32(banks))
        entry = entries.element_type(0)
        if offset < bank_cache:
            entry = cached[bank * bank_cache + offset]
        elif cutlass.const_expr(offsets is not None):
            entry = entries[cutlass.Int64(row), header_slots + offsets[bank] + offset]
        else:
            entry = entries[cutlass.Int64(row), header_slots + bank * span + offset]
        staged[pos] = bank_index(entry, packed, bank, local)
        value = candidate_score(entry, dtype, packed)
        staged_scores[pos] = scores.element_type(
            value if value == value else -float("inf")
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=threads)
    store_row_vectors(staged, out, row, tid, required, threads)
    store_row_vectors(staged_scores, scores, row, tid, required, threads)
