# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Source-rank reduction of BF16 or FP32 rank partials and individual BF16 rows."""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, T
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace


_BF16_MAX = 3.3895313892515355e38
_FP32_UNIT_ROUNDOFF = 2.0 ** -24
_REPAIR_TOLERANCE = 0.0099


class RankFoldMixin:
    @cute.kernel
    def _rank_fold(self, partial: cute.Tensor, singles: cute.Tensor, ids: cute.Tensor,
                   weights: cute.Tensor, out: cute.Tensor):
        token, tile, _ = cute.arch.block_idx()
        col = tile * 1024 + cute.arch.thread_idx()[0] * 8
        if col < self.hidden:
            sums = cute.make_rmem_tensor((8,), cutlass.Float32)
            sums.fill(cutlass.Float32(0))
            slot_bits = cute.make_rmem_tensor((self.num_topk,), cutlass.Int32)
            seen, twice, triple = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
            four, five = cutlass.Int32(0), cutlass.Int32(0)
            for k in cutlass.range_constexpr(self.num_topk):
                expert = cutlass.Int32(ids[token, k])
                bit = cutlass.Int32(0)
                if expert >= 0:
                    bit = cutlass.Int32(1) << (expert // self.num_experts_per_rank)
                slot_bits[k] = bit
                if cutlass.const_expr(self.token_comm.combine_min_copies == 5):
                    five |= four & bit
                if cutlass.const_expr(self.token_comm.combine_min_copies >= 4):
                    four |= triple & bit
                triple |= twice & bit
                twice |= seen & bit
                seen |= bit
            merged = seen if cutlass.const_expr(self.token_comm.combine_min_copies == 1) else triple
            if cutlass.const_expr(self.token_comm.combine_min_copies == 4):
                merged = four
            elif cutlass.const_expr(self.token_comm.combine_min_copies == 5):
                merged = five
            for r in cutlass.range_constexpr(self.world_size):
                if (merged >> r) & 1:
                    idx = (Int64(token)*self.world_size + r)*self.hidden + col
                    v = cute.make_rmem_tensor((8,), self.dedup_partial_dtype)
                    src = cute.make_tensor(partial.iterator + idx, cute.make_layout(8))
                    cute.autovec_copy(src, v)
                    for j in cutlass.range_constexpr(8):
                        sums[j] += cutlass.Float32(v[j])
                elif (seen >> r) & 1:
                    for k in cutlass.range_constexpr(self.num_topk):
                        if (slot_bits[k] >> r) & 1:
                            idx = (Int64(token)*self.num_topk + k)*self.hidden + col
                            v = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                            src = cute.make_tensor(singles.iterator + idx, cute.make_layout(8))
                            cute.autovec_copy(src, v)
                            for j in cutlass.range_constexpr(8):
                                x = cutlass.Float32(v[j])
                                if cutlass.const_expr(not self.apply_topk_in_fc1):
                                    x *= weights[token, k]
                                sums[j] += x
            values = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            values.store(sums.load().to(cutlass.BFloat16))
            dst = cute.make_tensor(out.iterator + Int64(token)*self.hidden + col, cute.make_layout(8))
            cute.autovec_copy(values, dst)

    @cute.jit
    def _magnitude(self, v: Float32):
        """Clear the sign bit without introducing another rounding step."""
        bits = Int32(llvm.bitcast(T.i32(), v.ir_value())) & Int32(0x7FFFFFFF)
        return Float32(llvm.bitcast(T.f32(), bits.ir_value()))

    @cute.jit
    def _certified_sum(self, value: Float32, error_bound: Float32):
        lo = Float32(cutlass.BFloat16(value - error_bound))
        hi = Float32(cutlass.BFloat16(value + error_bound))
        rounded_sum = Float32(cutlass.BFloat16(value))
        finite = (
            (self._magnitude(rounded_sum) <= Float32(_BF16_MAX))
            & (self._magnitude(lo) <= Float32(_BF16_MAX))
            & (self._magnitude(hi) <= Float32(_BF16_MAX))
        )
        certified = (
            finite
            & (
                self._magnitude(rounded_sum - lo)
                <= Float32(_REPAIR_TOLERANCE) * (Float32(1) + self._magnitude(lo))
            )
            & (
                self._magnitude(rounded_sum - hi)
                <= Float32(_REPAIR_TOLERANCE) * (Float32(1) + self._magnitude(hi))
            )
        )
        return certified

    @cute.kernel
    def _rank_fold_repaired(
        self,
        partial: cute.Tensor,
        singles: cute.Tensor,
        ids: cute.Tensor,
        peer_fc2: cute.Tensor,
        out: cute.Tensor,
    ):
        """Use the original top-k order whenever BF16 rank rounding may exceed tolerance."""
        token, tile, _ = cute.arch.block_idx()
        col = tile * 1024 + cute.arch.thread_idx()[0] * 8
        if cutlass.const_expr(getattr(self, "warp_route_masks", False)):
            # Ballot across every lane before the column bounds check.
            lane = cute.arch.lane_idx()
            local_owner = Int32(-1)
            if lane < self.num_topk:
                expert = Int32(ids[token, lane])
                if expert >= 0:
                    local_owner = expert // self.num_experts_per_rank
            warp_owners = cute.make_rmem_tensor((self.num_topk,), Int32)
            for j in cutlass.range_constexpr(self.num_topk):
                warp_owners[j] = cute.arch.shuffle_sync(local_owner, Int32(j))
            rank_slots = cute.make_rmem_tensor((self.world_size,), Int32)
            for r in cutlass.range_constexpr(self.world_size):
                rank_slots[r] = Int32(cute.arch.vote_ballot_sync(local_owner == Int32(r)))
        if col < self.hidden:
            sums = cute.make_rmem_tensor((8,), Float32)
            wire_roundoff = cute.make_rmem_tensor((8,), Float32)
            abs_term_bound = cute.make_rmem_tensor((8,), Float32)
            sums.fill(Float32(0))
            wire_roundoff.fill(Float32(0))
            abs_term_bound.fill(Float32(0))
            slot_owners = cute.make_rmem_tensor((self.num_topk,), Int32)
            if cutlass.const_expr(getattr(self, "warp_route_masks", False)):
                for j in cutlass.range_constexpr(self.num_topk):
                    slot_owners[j] = warp_owners[j]
            else:
                for j in cutlass.range_constexpr(self.num_topk):
                    expert = Int32(ids[token, j])
                    slot_owners[j] = Int32(-1)
                    if expert >= 0:
                        slot_owners[j] = expert // self.num_experts_per_rank
            merged = Int32(0)
            merged_multiple = Int32(0)
            if cutlass.const_expr(getattr(self, "repair_with_residual", False)):
                first_slots = cute.make_rmem_tensor((self.world_size,), Int32)
            # A merged slot does not carry an individual expert vector. Its
            # first word holds the row index in its expert rank's FC2 pool.
            # The first such slot also holds that group's maximum magnitude.
            slot_metadata = cute.recast_tensor(singles, Int32)
            for r in cutlass.range_constexpr(self.world_size):
                if cutlass.const_expr(getattr(self, "warp_route_masks", False)):
                    slots = rank_slots[r]
                    count = Int32(cute.arch.popc(slots))
                    first = Int32(cute.arch.popc((slots & (-slots)) - Int32(1)))
                else:
                    count = Int32(0)
                    first = Int32(self.num_topk)
                    for k in cutlass.range_constexpr(self.num_topk):
                        if slot_owners[k] == r:
                            count += Int32(1)
                            first = cutlass.min(first, Int32(k))
                if cutlass.const_expr(getattr(self, "repair_with_residual", False)):
                    first_slots[r] = first
                if count >= self.token_comm.combine_min_copies:
                    merged |= Int32(1) << r
                    bounds = Float32(0)
                    if count > 1:
                        merged_multiple |= Int32(1) << r
                        ix = (Int64(token) * self.num_topk + first) * (self.hidden // 2) + 1
                        bits = (slot_metadata.iterator + ix).load()
                        bounds = Float32(llvm.bitcast(T.f32(), bits.ir_value())) * Float32(count)
                    pos = (Int64(token) * self.world_size + r) * self.hidden + col
                    v = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                    cute.autovec_copy(cute.make_tensor(partial.iterator + pos, cute.make_layout(8)), v)
                    for j in cutlass.range_constexpr(8):
                        term = Float32(v[j])
                        sums[j] += term
                        mag = self._magnitude(term)
                        if count > 1:
                            bits = Int32(llvm.bitcast(T.i32(), mag.ir_value())) + Int32(65536)
                            nxt = Float32(llvm.bitcast(T.f32(), bits.ir_value()))
                            wire_roundoff[j] += (nxt - mag) * Float32(0.5)
                            abs_term_bound[j] += bounds
                        else:
                            abs_term_bound[j] += mag
                elif count > 0:
                    for k in cutlass.range_constexpr(self.num_topk):
                        if cutlass.const_expr(getattr(self, "warp_route_masks", False)):
                            belongs = (slots >> k) & Int32(1)
                        else:
                            belongs = slot_owners[k] == r
                        if belongs:
                            v = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                            pos = (Int64(token) * self.num_topk + k) * self.hidden + col
                            cute.autovec_copy(
                                cute.make_tensor(singles.iterator + pos, cute.make_layout(8)), v
                            )
                            for j in cutlass.range_constexpr(8):
                                term = Float32(v[j])
                                sums[j] += term
                                abs_term_bound[j] += self._magnitude(term)
            # Bound the error from rounding each rank partial to BF16 and
            # accumulating the two FP32 reduction orders. BF16 rounding is
            # monotone, so checking the rounded interval endpoints suffices.
            # The 0.0099 margin is inside the 0.01 output validation bound.
            needs_repair = Int32(0)
            for j in cutlass.range_constexpr(8):
                error_bound = (
                    wire_roundoff[j]
                    + abs_term_bound[j]
                    * Float32(4 * (self.num_topk + self.world_size + 4) * _FP32_UNIT_ROUNDOFF)
                    + Float32(1.0e-7)
                )
                certified = self._certified_sum(sums[j], error_bound)
                if not certified:
                    needs_repair = Int32(1)
            if cutlass.const_expr(getattr(self, "repair_with_residual", False)):
                if needs_repair != 0:
                    error = cute.make_rmem_tensor((8,), Float32)
                    for j in cutlass.range_constexpr(8):
                        error[j] = (
                            abs_term_bound[j] * Float32(6 * (self.num_topk+self.world_size+4) * _FP32_UNIT_ROUNDOFF)
                            + Float32(1.0e-7)
                        )
                    missing = Int32(0)
                    for owner in cutlass.range_constexpr(self.world_size):
                        if (merged_multiple >> owner) & 1:
                            header = (Int64(token) * self.num_topk + first_slots[owner]) * (self.hidden // 2)
                            residual_row = (slot_metadata.iterator + header + 2).load()
                            if residual_row < 0:
                                missing = Int32(1)
                            else:
                                addr = peer_fc2[owner] + (Int64(residual_row) * self.hidden + col) * 2
                                ptr = cute.make_ptr(cutlass.BFloat16, addr, AddressSpace.gmem, assumed_align=16)
                                delta = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                                cute.autovec_copy(cute.make_tensor(ptr, cute.make_layout(8)), delta)
                                for j in cutlass.range_constexpr(8):
                                    value = Float32(delta[j])
                                    sums[j] += value
                                    mag = self._magnitude(value)
                                    bits = Int32(llvm.bitcast(T.i32(), mag.ir_value())) + Int32(65536)
                                    upper = Float32(llvm.bitcast(T.f32(), bits.ir_value()))
                                    error[j] += (upper - mag) * Float32(0.5)
                    needs_repair = missing
                    for j in cutlass.range_constexpr(8):
                        if not self._certified_sum(sums[j], error[j]):
                            needs_repair = Int32(1)
            if needs_repair != 0:
                # Match the four independent accumulators of SM90 TopkReduce.
                acc = cute.make_rmem_tensor((8, 4), Float32)
                acc.fill(Float32(0))
                for k in cutlass.range_constexpr(self.num_topk):
                    owner = slot_owners[k]
                    if owner >= 0:
                        bit = Int32(1) << owner
                        pos = (Int64(token) * self.num_topk + k) * self.hidden + col
                        addr = singles.iterator.toint() + pos * 2
                        if merged_multiple & bit:
                            ix = (Int64(token) * self.num_topk + k) * (self.hidden // 2)
                            row = (slot_metadata.iterator + ix).load()
                            addr = peer_fc2[owner] + (Int64(row) * self.hidden + col) * 2
                        elif merged & bit:
                            addr = (
                                partial.iterator.toint()
                                + ((Int64(token) * self.world_size + owner) * self.hidden + col) * 2
                            )
                        ptr = cute.make_ptr(cutlass.BFloat16, addr, AddressSpace.gmem, assumed_align=16)
                        v = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                        cute.autovec_copy(cute.make_tensor(ptr, cute.make_layout(8)), v)
                        for j in cutlass.range_constexpr(8):
                            acc[j, k % 4] += Float32(v[j])
                for j in cutlass.range_constexpr(8):
                    sums[j] = ((acc[j, 0] + acc[j, 1]) + acc[j, 2]) + acc[j, 3]
            v = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            v.store(sums.load().to(cutlass.BFloat16))
            cute.autovec_copy(
                v, cute.make_tensor(out.iterator + Int64(token) * self.hidden + col, cute.make_layout(8))
            )
