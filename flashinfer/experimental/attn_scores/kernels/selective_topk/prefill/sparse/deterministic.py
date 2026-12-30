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
"""Deterministic selection over packed candidate slots and their logical block IDs."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from ...pdl import pdl_prologue
from ..deterministic import CROSSING_PENDING, select_entries
from ..selection import bits32
from . import packed_helpers as gvr
from .packed_recovery import _half_code, _nan_to_negative_infinity, _ordered_key_pair


@cute.jit
def map_slots(row, tid, slots, blocks, out):
    cute.arch.barrier()
    for i in cutlass.range(tid, 512, 256):
        slot = slots[row, i]
        if slot >= 0:
            out[row, i] = blocks[row, slot // 8] * 8 + slot % 8


@cute.kernel
def recover_crossing(entries, counts, out, blocks, logical, sort: cutlass.Constexpr = True):
    tid = cute.arch.thread_idx()[0]
    base_row = cute.arch.block_idx()[0] * 8
    lane = tid % 32
    marked = cutlass.Boolean(False)
    if lane < 8 and base_row + lane < out.shape[0]:
        marked = counts[base_row + lane] >= CROSSING_PENDING
    flags = cute.arch.vote_ballot_sync(marked)
    cute.arch.barrier()
    mem = cutlass.utils.SmemAllocator()
    scratch = mem.allocate_tensor(cutlass.Int32, cute.make_layout(264))
    bits = mem.allocate_tensor(cutlass.Uint32, cute.make_layout(512))
    while flags != 0:
        low = flags & (~flags + cutlass.Uint32(1))
        row = base_row + cutlass.Int32(cute.arch.popc(low - 1))
        bank = tid // 16
        base = 32 + bank * 256
        select_entries(
            entries,
            row,
            tid,
            base,
            base + cutlass.Int32(entries[row, bank]),
            tid % 16,
            16,
            bank,
            512,
            scratch,
            bits,
            out,
            cutlass.BFloat16,
            False,
            2,
            sort=sort,
        )
        map_slots(row, tid, out, blocks, logical)
        if tid == 0:
            counts[row] = counts[row] - CROSSING_PENDING
        flags &= flags - 1


@cute.jit
def ordered_pair(pair):
    keys = _ordered_key_pair(_nan_to_negative_infinity(pair))
    if (keys & 0xFFFF) == 0x7FFF:
        keys += cutlass.Uint32(1)
    if (keys >> 16) == 0x7FFF:
        keys += cutlass.Uint32(1 << 16)
    return keys


@cute.jit
def scan_warp(value, lane):
    for bit in cutlass.range_constexpr(5):
        step = 1 << bit
        other = cute.arch.shuffle_sync_up(value, step, mask=-1, mask_and_clamp=0)
        if lane >= step:
            value += other
    return value


@cute.jit
def packed_cutoff(
    keys,
    length,
    tid,
    hist,
    work,
    result,
    target,
    base,
    mode: cutlass.Constexpr,
    full: cutlass.Constexpr,
):
    bins = cutlass.const_expr(1024 if mode == "window" else 256)
    for i in cutlass.range(tid, bins, 512):
        hist[i] = 0
    cute.arch.barrier()
    address = gvr._smem_addr_reg__reg(hist.iterator.toint())
    for group in cutlass.range_constexpr(8):
        first = (group * 512 + tid) * 4
        if cutlass.const_expr(full) or first < length:
            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(full) or first + j < length:
                    key = _half_code(keys[group][j // 2], j % 2 == 1, False)
                    if cutlass.const_expr(mode == "window"):
                        bucket = max(0, min(bins - 1, key - base))
                        gvr._red_shared_add1__reg(address + 4 * bucket)
                    elif cutlass.const_expr(mode == "high"):
                        gvr._red_shared_add1__reg(address + 4 * (key >> 8))
                    else:
                        gvr._red_shared_add1_if_eq(
                            address + 4 * (key & 255),
                            cutlass.Uint32(key >> 8),
                            cutlass.Uint32(base),
                        )
    cute.arch.barrier()
    if cutlass.const_expr(mode == "window"):
        gvr.scan_cross_w(hist, work, target, tid, result, blk=512, nb=bins)
    else:
        gvr.scan_cross_w_parts(
            hist, work, target, tid, result, cutlass.Int32(0), blk=512, nb=bins, parts=1
        )
    cute.arch.barrier()
    crossed = result[gvr.RES_B]
    remaining = target - result[gvr.RES_ABOVE]
    cute.arch.barrier()
    return crossed, remaining


@cute.jit
def emit_packed(keys, length, tid, pivot, remaining, scratch, selected):
    lane = tid % 32
    warp = tid // 32
    flags = cute.make_rmem_tensor((8,), cutlass.Int32)
    prior = cute.make_rmem_tensor((8,), cutlass.Int32)
    for group in cutlass.range_constexpr(8):
        first = (group * 512 + tid) * 4
        greater = cutlass.Int32(0)
        equal = cutlass.Int32(0)
        for j in cutlass.range_constexpr(4):
            key = _half_code(keys[group][j // 2], j % 2 == 1, False)
            if first + j < length and key > pivot:
                greater |= 1 << j
            if first + j < length and key == pivot:
                equal |= 1 << j
        flags[group] = greater | (equal << 4)
        # Both totals fit in 16 bits for the 16,384-slot candidate domain.
        count = cutlass.Int32(cute.arch.popc(greater)) + (
            cutlass.Int32(cute.arch.popc(equal)) << 16
        )
        inclusive = scan_warp(count, lane)
        prior[group] = inclusive - count
        if lane == 31:
            scratch[group * 16 + warp] = inclusive
    cute.arch.barrier()
    if warp == 0:
        carry = cutlass.Int32(0)
        for group in cutlass.range_constexpr(4):
            value = scratch[group * 32 + lane]
            scanned = scan_warp(value, lane)
            scratch[group * 32 + lane] = scanned - value + carry
            carry += cute.arch.shuffle_sync(scanned, 31)
    cute.arch.barrier()
    for group in cutlass.range_constexpr(8):
        prefix = prior[group] + scratch[group * 16 + warp]
        ties = prefix >> 16
        pos = (prefix & 0xFFFF) + min(ties, remaining)
        for j in cutlass.range_constexpr(4):
            greater = (flags[group] & (1 << j)) != 0
            equal = (flags[group] & (16 << j)) != 0
            if greater or (equal and ties < remaining):
                selected[pos] = (group * 512 + tid) * 4 + j
                pos += 1
            ties += cutlass.Int32(equal)


class QueuedSelector:
    """Recover native BF16 rows over the sorted candidate blocks."""

    def __init__(self, pdl):
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        scores,
        ends,
        counts,
        blocks,
        out,
        logical,
        thresholds,
        queue,
        stream: cuda.CUstream,
    ):
        self.kernel(scores, ends, blocks, logical, thresholds, queue).launch(
            grid=(self.sms, 1, 1), block=(512, 1, 1), stream=stream, use_pdl=self.pdl
        )

    @cute.jit
    def select_row(
        self,
        row,
        length,
        scores,
        thresholds,
        blocks,
        logical,
        tid,
        hist,
        work,
        result,
        full: cutlass.Constexpr,
    ):
        address = scores[row, None].iterator.toint()
        keys = [cute.make_rmem_tensor((2,), cutlass.Uint32) for _ in range(8)]
        for group in cutlass.range_constexpr(8):
            first = (group * 512 + tid) * 4
            left = cutlass.Uint32(0)
            right = cutlass.Uint32(0)
            if cutlass.const_expr(full) or first + 3 < length:
                left, right = gvr._ld_g_nc_v2_b32(address + cutlass.Int64(first) * 2)
            elif first < length:
                left = cutlass.Uint32(
                    gvr._ld_g_nc_u16(address + cutlass.Int64(first) * 2)
                )
                if first + 1 < length:
                    left |= (
                        cutlass.Uint32(
                            gvr._ld_g_nc_u16(address + cutlass.Int64(first + 1) * 2)
                        )
                        << 16
                    )
                if first + 2 < length:
                    right = cutlass.Uint32(
                        gvr._ld_g_nc_u16(address + cutlass.Int64(first + 2) * 2)
                    )
            keys[group][0] = ordered_pair(left)
            keys[group][1] = ordered_pair(right)
        center = cutlass.Int32(ordered_pair(bits32(thresholds[row]) >> 16) & 0xFFFF)
        base = max(0, min(65536 - 1024, center - 512))
        digit, remaining = packed_cutoff(
            keys, length, tid, hist, work, result, 512, base, "window", full
        )
        pivot = base + digit
        if digit == 0 or digit == 1023:
            high, remaining = packed_cutoff(
                keys, length, tid, hist, work, result, 512, 0, "high", full
            )
            low, remaining = packed_cutoff(
                keys, length, tid, hist, work, result, remaining, high, "low", full
            )
            pivot = (high << 8) | low
        selected = cute.make_tensor(hist.iterator + 256, cute.make_layout(512))
        emit_packed(keys, length, tid, pivot, remaining, hist, selected)
        cute.arch.barrier()
        slot = selected[tid]
        logical[row, tid] = blocks[row, slot // 8] * 8 + slot % 8

    @cute.kernel
    def kernel(self, scores, ends, blocks, logical, thresholds, queue):
        pdl_prologue(self.pdl)
        tid = cute.arch.thread_idx()[0]
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(1024), byte_alignment=16
        )
        work = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32))
        result = smem.allocate_tensor(cutlass.Int32, cute.make_layout(6))
        for task in cutlass.range(cute.arch.block_idx()[0], queue[0], self.sms):
            row = queue[task + 1]
            length = min(max(ends[row], 0), 16384)
            if length <= 512:
                slot = cutlass.Int32(-1)
                if tid < length:
                    slot = blocks[row, tid // 8] * 8 + tid % 8
                logical[row, tid] = slot
            elif length == 16384:
                self.select_row(
                    row,
                    length,
                    scores,
                    thresholds,
                    blocks,
                    logical,
                    tid,
                    hist,
                    work,
                    result,
                    True,
                )
            else:
                self.select_row(
                    row,
                    length,
                    scores,
                    thresholds,
                    blocks,
                    logical,
                    tid,
                    hist,
                    work,
                    result,
                    False,
                )
            cute.arch.barrier()
