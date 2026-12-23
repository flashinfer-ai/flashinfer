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
"""Device step validation for continuous TopK."""

import cutlass
import cutlass.cute as cute
from cutlass.utils.smem_allocator import SmemAllocator

_REFRESH_THREADS = 512
_REFRESH_ROWS_PER_CTA = 2048


class TopKCapacityRefreshKernel:
    """Validate continuous prefixes and publish safe per-row bounds.

    Invalid rows have owner -1. Status bits 1, 2 and 4 flag errors in the
    supplied extents, prefixes and capacity, respectively.
    """

    def __init__(
        self,
        max_context,
        max_rows,
        max_batch,
        ratio,
        *,
        max_query_rows=None,
    ):
        self.max_context = max_context
        self.max_rows = max_rows
        self.max_query_rows = max_rows if max_query_rows is None else max_query_rows
        rows_per_round = 2 * _REFRESH_THREADS * max_batch
        self.validation_ctas = min(
            32, (max_rows + rows_per_round - 1) // rows_per_round
        )
        self.max_batch = max_batch
        self.ratio = ratio
        self.score_top_k = 0
        self.publish_ctas = max(
            1, (max_rows + _REFRESH_ROWS_PER_CTA - 1) // _REFRESH_ROWS_PER_CTA
        )

    @cute.jit
    def _block_or(self, value, shared, tidx):
        """OR one Int32 across the CTA; ``shared`` is a one-word scratch."""
        cute.arch.sync_threads()
        if tidx == 0:
            shared[0] = 0
        cute.arch.sync_threads()
        if value != 0:
            cute.arch.atomic_or(shared.iterator, value, sem="relaxed", scope="cta")
        cute.arch.sync_threads()
        return shared[0]

    @cute.jit
    def _prefix_code(
        self, qo, kv, step, shared, tidx, next_n, limits=None, num_keys=None
    ):
        """Extent bit 1, or the OR of prefix bit 2 and capacity bit 4."""
        if cutlass.const_expr(limits is None):
            max_context, max_rows, max_batch = (
                self.max_context,
                self.max_rows,
                self.max_batch,
            )
        else:
            max_context, max_rows, max_batch = limits
        supplied_rows = step[0]
        batches = step[1]
        code = cutlass.Int32(0)
        if (
            (supplied_rows < 0)
            | (supplied_rows > max_rows)
            | (batches < 0)
            | (batches > max_batch)
        ):
            code = cutlass.Int32(1)
        local = cutlass.Int32(0)
        if code == 0:
            if tidx == 0:
                if (qo[0] != 0) | (kv[0] != 0):
                    local = local | 2
            if cutlass.const_expr(num_keys is not None):
                if tidx == 0:
                    total = cutlass.Int64(0)
                    if cutlass.const_expr(self.ratio == 1 or self.max_batch == 1):
                        total = cutlass.Int64(kv[batches]) // self.ratio
                    else:
                        for request in cutlass.range(batches):
                            total += (
                                cutlass.Int64(kv[request + 1])
                                - cutlass.Int64(kv[request])
                            ) // self.ratio
                    if total > num_keys:
                        local = local | 4
            request = tidx
            while request < batches:
                qb, qe = (cutlass.Int64(qo[request]), cutlass.Int64(qo[request + 1]))
                kb, ke = (cutlass.Int64(kv[request]), cutlass.Int64(kv[request + 1]))
                if (qb < 0) | (qe < qb) | (kb < 0) | (ke < kb) | (ke - kb < qe - qb):
                    local = local | 2
                if (next_n != 0) & (qe - qb != next_n):
                    local = local | 2
                if cutlass.const_expr(self.max_query_rows < self.max_rows):
                    if qe - qb > self.max_query_rows:
                        local = local | 4
                if (qe > supplied_rows) | (ke - kb > max_context):
                    local = local | 4
                request = request + _REFRESH_THREADS
        if cutlass.const_expr(limits is None and self.max_batch <= 32):
            if tidx < 32:
                value = cute.arch.warp_redux_sync(local, "or")
                if tidx == 0:
                    shared[0] = value
            cute.arch.sync_threads()
            return code | shared[0]
        return code | self._block_or(local, shared, tidx)

    @cute.jit
    def _block_inclusive_sum(self, value, warp_totals, tidx):
        """Inclusive CTA sum of one Int32 per thread, plus the CTA total."""
        lane = tidx % 32
        warp = tidx // 32
        inclusive = value
        for step in cutlass.range_constexpr(5):
            prior = cute.arch.shuffle_sync_up(
                inclusive, 1 << step, mask=4294967295, mask_and_clamp=0
            )
            if lane >= 1 << step:
                inclusive = inclusive + prior
        cute.arch.sync_threads()
        if lane == 31:
            warp_totals[warp] = inclusive
        cute.arch.sync_threads()
        before = cutlass.Int32(0)
        total = cutlass.Int32(0)
        for other in cutlass.range_constexpr(_REFRESH_THREADS // 32):
            if other < warp:
                before = before + warp_totals[other]
            total = total + warp_totals[other]
        return (before + inclusive, total)

    @cute.kernel
    def publish_kernel(
        self,
        qo: cute.Tensor,
        kv: cute.Tensor,
        step: cute.Tensor,
        safe_qo: cute.Tensor,
        physical_kv: cute.Tensor,
        active: cute.Tensor,
        row_ends: cute.Tensor,
        row_requests: cute.Tensor,
        error: cute.Tensor,
        repair_error: cute.Tensor,
        next_n: cutlass.Int32,
        ranges,
        score_windows,
        runtime_limits=None,
        num_keys=None,
    ):
        max_rows, max_batch = self.max_rows, self.max_batch
        limits = None
        if cutlass.const_expr(runtime_limits is not None):
            max_rows, max_batch = row_ends.shape[0], qo.shape[0] - 1
            limits = (runtime_limits[0], max_rows, max_batch)
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        smem = SmemAllocator()
        shared = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_ordered_layout((1,), order=(0,)),
            byte_alignment=16,
        )
        warp_totals = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_ordered_layout((_REFRESH_THREADS // 32,), order=(0,)),
            byte_alignment=16,
        )
        if cutlass.const_expr(ranges is None):
            code = self._prefix_code(
                qo, kv, step, shared, tidx, next_n, limits, num_keys
            )
        else:
            local = cutlass.Int32(0)
            if (qo[0] != 0) | (kv[0] != 0):
                local = cutlass.Int32(2)
            for tile in cutlass.range(
                tidx, step[1] * self.validation_ctas, _REFRESH_THREADS
            ):
                local = local | ranges[1][tile]
            code = self._block_or(local, shared, tidx)
        batches = step[1]
        active_rows = cutlass.Int32(0)
        active_batches = cutlass.Int32(0)
        if code == 0:
            active_rows = qo[batches]
            active_batches = batches
        if cta == 0:
            if tidx == 0:
                repair_error[0] = cutlass.Int32(0)
                error[0] = code
                active[0] = active_rows
                active[1] = active_batches
                safe_qo[0] = cutlass.Int32(0)
                physical_kv[0] = cutlass.Int32(0)
            if cutlass.const_expr(
                runtime_limits is None
                and (ranges is not None or self.ratio == 1 or self.max_batch == 1)
            ):
                for request in cutlass.range(tidx, self.max_batch, _REFRESH_THREADS):
                    end_req = min(request + 1, active_batches)
                    if code == 0:
                        safe_qo[request + 1] = qo[end_req]
                        if cutlass.const_expr(ranges is None):
                            physical_kv[request + 1] = kv[end_req] // self.ratio
                        else:
                            physical_kv[request + 1] = kv[end_req]
                    else:
                        safe_qo[request + 1] = 0
                        physical_kv[request + 1] = 0
            else:
                carry = cutlass.Int32(0)
                base = cutlass.Int32(0)
                while base < max_batch:
                    request = base + tidx
                    physical = cutlass.Int32(0)
                    query_end = active_rows
                    if request < active_batches:
                        query_end = qo[request + 1]
                        length = cutlass.Int64(kv[request + 1]) - cutlass.Int64(
                            kv[request]
                        )
                        if cutlass.const_expr(runtime_limits is None):
                            physical = cutlass.Int32(length // self.ratio)
                        else:
                            physical = cutlass.Int32(length >> runtime_limits[1])
                    inclusive, total = self._block_inclusive_sum(
                        physical, warp_totals, tidx
                    )
                    if request < max_batch:
                        safe_qo[request + 1] = query_end
                        physical_kv[request + 1] = carry + inclusive
                    carry = carry + total
                    base = base + _REFRESH_THREADS
        row = cta * _REFRESH_ROWS_PER_CTA + tidx
        row_limit = min((cta + 1) * _REFRESH_ROWS_PER_CTA, max_rows)
        while row < row_limit:
            row_end = cutlass.Int32(0)
            owner = cutlass.Int32(-1)
            if row < active_rows:
                low = cutlass.Int32(0)
                high = active_batches - 1
                while low < high:
                    middle = (low + high + 1) // 2
                    if qo[middle] <= row:
                        low = middle
                    else:
                        high = middle - 1
                owner = low
                if cutlass.const_expr(ranges is None):
                    q_length = qo[owner + 1] - qo[owner]
                    kv_length = kv[owner + 1] - kv[owner]
                    visible = cutlass.Int64(kv_length) - q_length + row - qo[owner] + 1
                    if cutlass.const_expr(runtime_limits is None):
                        row_end = cutlass.Int32(visible // self.ratio)
                    else:
                        row_end = cutlass.Int32(visible >> runtime_limits[1])
                else:
                    row_end = ranges[0][row] - kv[owner]
            row_ends[row] = row_end
            row_requests[row] = owner
            if cutlass.const_expr(len(score_windows) > 0):
                starts, ends, score_ends = score_windows
                start, end = cutlass.Int32(0), row_end
                if owner < 0 and active_rows > 0:
                    if cutlass.const_expr(
                        ranges is None and runtime_limits is not None
                    ):
                        end = kv[1] >> runtime_limits[1]
                    elif cutlass.const_expr(ranges is None):
                        end = kv[1] // self.ratio
                    else:
                        end = kv[1]
                    start = end
                starts[row] = start
                ends[row] = end
                score_ends[row] = end if end - start > self.score_top_k else start
            row = row + _REFRESH_THREADS
