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
"""Publish causal and candidate-domain bounds in one launch."""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from ....selective_prefill_metadata import SelectivePrefillMetadata
from .validation import load_four


class SparseSelectivePrefillMetadata(SelectivePrefillMetadata):
    @cute.jit
    def __call__(
        self,
        weights: cute.Tensor,
        scales: cute.Tensor,
        q_scales: cute.Tensor,
        active: cute.Tensor,
        physical_kv: cute.Tensor,
        row_ends: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        score_ends: cute.Tensor,
        flags: cute.Tensor,
        error: cute.Tensor,
        step_error: cute.Tensor,
        candidate_ends: cute.Tensor,
        candidate_lens: cute.Tensor,
        key_extent: cutlass.Int32,
        enabled: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.check):
            self.validate(weights, scales, q_scales, active, physical_kv, flags, key_extent).launch(
                grid=(self.check_ctas, 1, 1), block=(256, 1, 1), stream=stream
            )
        self.publish(
            active,
            physical_kv,
            row_ends,
            starts,
            ends,
            score_ends,
            flags,
            error,
            step_error,
            candidate_ends,
            candidate_lens,
            key_extent,
            enabled,
        ).launch(
            grid=(cute.ceil_div(ends.shape[0], 32), 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def publish(
        self,
        active: cute.Tensor,
        physical_kv: cute.Tensor,
        row_ends: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        score_ends: cute.Tensor,
        flags: cute.Tensor,
        error: cute.Tensor,
        step_error: cute.Tensor,
        candidate_ends: cute.Tensor,
        candidate_lens: cute.Tensor,
        key_extent: cutlass.Int32,
        enabled: cutlass.Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        bad = cutlass.Int32(0)
        if cutlass.const_expr(self.check):
            for offset in cutlass.range_constexpr(cute.ceil_div(self.check_ctas, 32)):
                index = offset * 32 + lane
                if index < self.check_ctas:
                    bad = bad | flags[index]
            bad = cute.arch.warp_redux_sync(bad, "max")
        capacity_bad = cutlass.Int32(physical_kv[active[1]] > key_extent)
        numerical_bad = bad
        bad = bad | capacity_bad
        row = block * 32 + lane
        if row < ends.shape[0]:
            live = active[0]
            end = row_ends[min(row, max(live - 1, 0))]
            starts[row] = cutlass.Int32(0) if row < live or bad != 0 else end
            bound = end if bad == 0 else cutlass.Int32(0)
            ends[row] = bound
            start = cutlass.Int32(0) if row < live or bad != 0 else end
            # K3 emits all keys directly for these rows. K1/K2 see an empty
            # scoring interval, while K3/K4 retain the original valid bounds.
            score_ends[row] = bound if bound - start > self.top_k else start
            candidate_end = (
                bound if (bound > start) & (enabled != 0) else cutlass.Int32(0)
            )
            kept = min((candidate_end + 7) // 8, 2048)
            candidate_ends[row] = candidate_end
            candidate_lens[row] = (
                ((kept - 1) * 8 + (candidate_end - 1) % 8 + 1)
                if candidate_end > 0
                else cutlass.Int32(0)
            )

        if block == 0 and lane == 0 and numerical_bad != 0:
            cute.arch.atomic_or(error.iterator.llvm_ptr, cutlass.Int32(16), sem="relaxed", scope="gpu")
        if block == 0 and lane == 0 and capacity_bad != 0:
            cute.arch.atomic_or(step_error.iterator.llvm_ptr, cutlass.Int32(4), sem="relaxed", scope="gpu")


class CompleteCandidateBounds:
    def __init__(self, top_k):
        self.top_k = top_k

    @cute.jit
    def __call__(
        self,
        active,
        owners,
        prefix,
        row_ends,
        starts,
        ends,
        score_ends,
        blocks,
        error,
        enabled: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.publish(
            active,
            owners,
            prefix,
            row_ends,
            starts,
            ends,
            score_ends,
            blocks,
            error,
            enabled,
        ).launch(
            grid=(cute.ceil_div(ends.shape[0], 4), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def publish(
        self,
        active,
        owners,
        prefix,
        row_ends,
        starts,
        ends,
        score_ends,
        blocks,
        error,
        enabled,
    ):
        row = 4 * cute.arch.block_idx()[0] + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        if row < ends.shape[0]:
            owner = owners[row]
            start = prefix[active[1]]
            length = cutlass.Int32(0)
            bad = cutlass.Int32(0)
            if owner >= 0:
                start = prefix[owner]
                raw = row_ends[row]
                length = min(prefix[owner + 1] - start, max(0, raw))
                bad = cutlass.Int32(raw != length)
            end = start + length
            if length > 0 and enabled != 0:
                count = cute.ceil_div(length, 8)
                for base in cutlass.range(0, 2048, 128, unroll=4):
                    col = base + lane * 4
                    values = load_four(blocks.iterator, cutlass.Int64(row) * 2048 + col)
                    for j in cutlass.range_constexpr(4):
                        want = col + j if col + j < count else cutlass.Int32(2147483647)
                        bad = bad | cutlass.Int32(values[j] != want)
                bad = cute.arch.warp_redux_sync(bad, "max")
            if lane == 0:
                starts[row] = start
                ends[row] = end if enabled != 0 and bad == 0 else start
                # K2 bounds a query tile by its last row. Keep the scoring
                # bounds monotone even when K3 must suppress an invalid row.
                score_ends[row] = (
                    end if enabled != 0 and end - start > self.top_k else start
                )
                if bad != 0 and enabled != 0:
                    cute.arch.atomic_or(
                        error.iterator.llvm_ptr,
                        cutlass.Int32(32),
                        sem="relaxed",
                        scope="gpu",
                    )
