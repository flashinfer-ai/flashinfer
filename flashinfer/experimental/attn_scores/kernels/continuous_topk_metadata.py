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
"""Device step validation for continuous selective TopK."""

import cutlass
import cutlass.cute as cute

from cutlass.utils.smem_allocator import SmemAllocator

from .topk_metadata import (
    TopKCapacityRefreshKernel,
    _REFRESH_ROWS_PER_CTA,
    _REFRESH_THREADS,
)


class SelectiveContinuousCapacityRefreshKernel(TopKCapacityRefreshKernel):
    """Validate ragged continuous prefixes and publish bounds in one launch.

    Each layer bounds the sum of pooled request lengths by its K storage extent.
    """

    @cute.jit
    def __call__(
        self,
        bound,
        next_n: cutlass.Int32,
        stream,
        ranges=None,
        num_keys=None,
    ):
        self.publish_kernel(
            *bound[:10],
            next_n,
            ranges,
            bound[10:],
            num_keys=num_keys,
        ).launch(
            grid=(self.publish_ctas, 1, 1),
            block=(_REFRESH_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def runtime(self, operands, next_n: cutlass.Int32, limits, stream):
        self.publish_kernel(*operands[:10], next_n, None, operands[10:], limits).launch(
            grid=(cute.ceil_div(operands[6].shape[0], _REFRESH_ROWS_PER_CTA), 1, 1),
            block=(_REFRESH_THREADS, 1, 1),
            stream=stream,
        )


class KeyCapacityGuard:
    """Empty the step when its live keys exceed a layer's bound K rows.

    The result matches a refresh that fails with capacity bit 4. One CTA reads
    the total before clearing the prefix it was read from.
    """

    @cute.jit
    def __call__(self, step, windows, key_extent: cutlass.Int32, stream):
        self.kernel(step, windows, key_extent).launch(
            grid=(1, 1, 1), block=(_REFRESH_THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, step, windows, key_extent: cutlass.Int32):
        safe_qo, physical_kv, active, row_ends, row_requests, error = step
        starts, ends, score_ends = windows
        tidx, _, _ = cute.arch.thread_idx()
        over = physical_kv[active[1]] > key_extent
        cute.arch.sync_threads()
        if over:
            for i in cutlass.range(tidx, physical_kv.shape[0], _REFRESH_THREADS):
                safe_qo[i] = cutlass.Int32(0)
                physical_kv[i] = cutlass.Int32(0)
            for row in cutlass.range(tidx, row_ends.shape[0], _REFRESH_THREADS):
                row_ends[row] = cutlass.Int32(0)
                row_requests[row] = cutlass.Int32(-1)
                starts[row] = cutlass.Int32(0)
                ends[row] = cutlass.Int32(0)
                score_ends[row] = cutlass.Int32(0)
            if tidx == 0:
                active[0] = cutlass.Int32(0)
                active[1] = cutlass.Int32(0)
                cute.arch.atomic_or(
                    error.iterator.llvm_ptr,
                    cutlass.Int32(4),
                    sem="relaxed",
                    scope="gpu",
                )


class StagePrefixes:
    """Snapshot two external prefix arrays and their extents on the caller stream."""

    @cute.jit
    def __call__(
        self,
        buffers,
        qo: cutlass.Int64,
        kv: cutlass.Int64,
        rows: cutlass.Int32,
        batches: cutlass.Int32,
        stream,
    ):
        self.kernel(buffers, qo, kv, rows, batches).launch(
            grid=(cute.ceil_div(batches + 1, 32), 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        buffers,
        qo: cutlass.Int64,
        kv: cutlass.Int64,
        rows: cutlass.Int32,
        batches: cutlass.Int32,
    ):
        dst_q, dst_k, shape = buffers
        i = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
        if i <= batches:
            layout = cute.make_layout(batches + 1)
            if qo != dst_q.iterator.toint():
                src = cute.make_ptr(
                    cutlass.Int32, qo, cute.AddressSpace.gmem, assumed_align=4
                )
                dst_q[i] = cute.make_tensor(src, layout)[i]
            if kv != dst_k.iterator.toint():
                src = cute.make_ptr(
                    cutlass.Int32, kv, cute.AddressSpace.gmem, assumed_align=4
                )
                dst_k[i] = cute.make_tensor(src, layout)[i]
        if i == 0:
            shape[0], shape[1] = rows, batches


class RefreshRangeInputs:
    """Snapshot the inputs and validate each request in parallel on the caller stream."""

    def __init__(self, refresh):
        self.refresh = refresh

    @cute.jit
    def __call__(
        self,
        bound,
        qo: cutlass.Int64,
        kv: cutlass.Int64,
        starts: cutlass.Int64,
        ends: cutlass.Int64,
        rows: cutlass.Int32,
        batches: cutlass.Int32,
        stream,
        num_keys=None,
    ):
        qbuf, kbuf, shape = bound[:3]
        sbuf, ebuf, flags = bound[-3:]
        dst = (qbuf, kbuf, sbuf, ebuf, shape, flags)
        self.kernel(dst, qo, kv, starts, ends, rows, batches, num_keys).launch(
            grid=(
                cute.ceil_div(max(rows, batches + 1), _REFRESH_THREADS)
                + batches * self.refresh.validation_ctas,
                1,
                1,
            ),
            block=(_REFRESH_THREADS, 1, 1),
            stream=stream,
        )

        self.refresh(
            bound[:-3],
            cutlass.Int32(0),
            stream,
            (ebuf, flags),
            num_keys,
        )

    @cute.jit
    def _input(self, addr, size):
        ptr = cute.make_ptr(
            cutlass.Int32, addr, cute.AddressSpace.gmem, assumed_align=4
        )
        return cute.make_tensor(ptr, cute.make_layout(size))

    @cute.jit
    def validate_request(
        self, qb, qe, kb, ke, rows, starts, ends, block, tid, flags, num_keys
    ):
        shared = SmemAllocator().allocate_tensor(
            element_type=cutlass.Int32, layout=cute.make_layout(1), byte_alignment=16
        )
        code = cutlass.Int32(0)
        if (qb < 0) | (qe < qb) | (kb < 0) | (ke < kb):
            code = code | 2
        if (qe > rows) | (cutlass.Int64(qe) - qb > self.refresh.max_query_rows):
            code = code | 4
        if cutlass.const_expr(num_keys is not None):
            if ke > num_keys:
                code = code | 4
        if code == 0:
            count = qe - qb
            # The trailing rows at the final physical end determine the compression phase.
            tail = cutlass.Int32(0)
            for offset in cutlass.range_constexpr(self.refresh.ratio):
                if offset < count:
                    if ends[qe - 1 - offset] == ke:
                        tail += 1
            base = cutlass.Int64(ke - kb) * self.refresh.ratio
            phase = max(cutlass.Int64(max(tail - 1, 0)), cutlass.Int64(count) - base)
            length = base + phase
            if phase >= self.refresh.ratio:
                code = code | 2
            if length > self.refresh.max_context:
                code = code | 4
            for row in cutlass.range(
                cutlass.Int64(qb)
                + (block % self.refresh.validation_ctas) * _REFRESH_THREADS
                + tid,
                cutlass.Int64(qe),
                self.refresh.validation_ctas * _REFRESH_THREADS,
            ):
                expected = (
                    kb + (length - (cutlass.Int64(qe) - row - 1)) // self.refresh.ratio
                )
                if (starts[row] != kb) | (ends[row] != expected):
                    code = code | 2
        result = self.refresh._block_or(code, shared, tid)
        if tid == 0:
            flags[block] = result

    @cute.kernel
    def kernel(
        self,
        dst,
        qo: cutlass.Int64,
        kv: cutlass.Int64,
        starts: cutlass.Int64,
        ends: cutlass.Int64,
        rows: cutlass.Int32,
        batches: cutlass.Int32,
        num_keys,
    ):
        block, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        qbuf, kbuf, sbuf, ebuf, shape, flags = dst
        start_src = self._input(starts, rows)
        end_src = self._input(ends, rows)
        q_src = self._input(qo, batches + 1)
        k_src = self._input(kv, batches + 1)
        checks = batches * self.refresh.validation_ctas
        if block < checks:
            request = block // self.refresh.validation_ctas
            qb, qe, kb, ke = cutlass.Int32(0), rows, cutlass.Int32(0), cutlass.Int32(0)
            if qo != 0:
                qb, qe = q_src[request], q_src[request + 1]
                kb, ke = k_src[request], k_src[request + 1]
            elif rows > 0:
                ke = end_src[rows - 1]
            self.validate_request(
                qb, qe, kb, ke, rows, start_src, end_src, block, tid, flags, num_keys
            )
        else:
            i = (block - checks) * _REFRESH_THREADS + tid
            if i < rows:
                if starts != sbuf.iterator.toint():
                    sbuf[i] = start_src[i]
                if ends != ebuf.iterator.toint():
                    ebuf[i] = end_src[i]
            if i <= batches:
                if qo == 0:
                    qbuf[i] = rows * i
                    count = cutlass.Int32(0)
                    if (i == 1) & (rows > 0):
                        count = end_src[rows - 1]
                    kbuf[i] = count
                else:
                    if qo != qbuf.iterator.toint():
                        qbuf[i] = q_src[i]
                    if kv != kbuf.iterator.toint():
                        kbuf[i] = k_src[i]
            if i == 0:
                shape[0], shape[1] = rows, batches
