# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Copy one request between packed storage and the reusable scoring workspace."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute


class PackedRequestCopy:
    def __init__(self, width):
        self.width = width

    @cute.jit
    def __call__(
        self,
        src: cute.Tensor,
        dst: cute.Tensor,
        prefix: cute.Tensor,
        request: cutlass.Int32,
        words: cutlass.Int32,
        scatter: cutlass.Int32,
        tail_rows: cutlass.Int32,
        padding: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.copy(src, dst, prefix, request, words, scatter, tail_rows, padding).launch(
            grid=(256, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def copy(
        self,
        src: cute.Tensor,
        dst: cute.Tensor,
        prefix: cute.Tensor,
        request: cutlass.Int32,
        words: cutlass.Int32,
        scatter: cutlass.Int32,
        tail_rows: cutlass.Int32,
        padding: cutlass.Int32,
    ):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        first = cutlass.Int64(prefix[request]) * words
        count = cutlass.Int64(prefix[request + 1] - prefix[request]) * words
        source = cutlass.Int64(0)
        target = first
        if scatter == 0:
            source = first
            target = cutlass.Int64(0)
        lane = cutlass.Int64(bx * 256 + tx)
        i = lane * self.width
        while i < count:
            src_tile = cute.make_tensor(
                (src.iterator + (source + i)).align(self.width * 4),
                cute.make_layout(self.width),
            )
            dst_tile = cute.make_tensor(
                (dst.iterator + (target + i)).align(self.width * 4),
                cute.make_layout(self.width),
            )
            dst_tile.store(src_tile.load())
            i += 65536 * self.width
        if tail_rows != 0:
            i = first + count + lane
            while i < cutlass.Int64(tail_rows) * words:
                dst[i] = padding
                i += 65536


class PackedRequestGather:
    """Gather disjoint fields and publish live bounds in the same launch."""

    def __init__(self, rows, fields, top_k, validation_ctas=0, direct_sparse_kv=False):
        if direct_sparse_kv and validation_ctas:
            raise ValueError("sparse KV pointers and Qwen validation are exclusive")
        self.direct_sparse_kv = direct_sparse_kv
        self.kv_fields = tuple((i, f[1]) for i, f in enumerate(fields) if f[0])
        self.validation_ctas = validation_ctas
        self.top_k = top_k
        self.bounds_blocks = (rows + 255) // 256
        self.fields = []
        blocks = self.bounds_blocks
        for kv, words, width, elements in fields:
            count = min(1024, (elements + 256 * width - 1) // (256 * width))
            self.fields.append((kv, words, width, blocks, count))
            blocks += count
        self.blocks = blocks

    @cute.jit
    def __call__(
        self, bounds, sources, targets, request: cutlass.Int32, stream: cuda.CUstream
    ):
        self.gather(bounds, sources, targets, request).launch(
            grid=(self.blocks, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def gather(self, bounds, sources, targets, request: cutlass.Int32):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        (
            qp,
            kp,
            ends,
            active,
            local_kv,
            local_ends,
            starts,
            limits,
            score_limits,
            local_qp,
            row_requests,
        ) = bounds[:11]
        if bx < self.bounds_blocks:
            first = qp[request]
            rows = qp[request + 1] - first
            row = bx * 256 + tx
            if row == 0:
                if cutlass.const_expr(self.direct_sparse_kv):
                    pointers = cute.make_tensor(
                        cute.recast_ptr(bounds[11].iterator, dtype=cutlass.Uint64),
                        cute.make_layout(2),
                    )
                    pointers[0] = cutlass.Uint64(0)
                    pointers[1] = cutlass.Uint64(0)
                    if ((kp[request] | kp[request + 1]) & 7) == 0:
                        for i in cutlass.range_constexpr(len(self.kv_fields)):
                            f, stride = self.kv_fields[i]
                            pointers[i] = cutlass.Uint64(
                                sources[f].iterator.toint()
                            ) + (cutlass.Uint64(kp[request]) * stride * 4)
                active[0] = rows
                active[1] = 1
                local_qp[1] = rows
                local_kv[1] = kp[request + 1] - kp[request]
            bad = cutlass.Int32(0)
            if cutlass.const_expr(self.validation_ctas > 0):
                lane = tx % 32
                if lane < self.validation_ctas:
                    bad = bounds[11][
                        cutlass.Int64(request) * self.validation_ctas + lane
                    ]
                bad = cute.arch.warp_redux_sync(bad, "max")
                if row == 0 and bad != 0:
                    cute.arch.atomic_or(
                        bounds[12].iterator.llvm_ptr,
                        cutlass.Int32(16),
                        sem="relaxed",
                        scope="gpu",
                    )
            if row < local_ends.shape[0]:
                row_requests[row] = (
                    cutlass.Int32(0) if row < rows else cutlass.Int32(-1)
                )
                local_end = cutlass.Int32(0)
                if row < rows:
                    local_end = ends[first + row]
                local_ends[row] = local_end
            if cutlass.const_expr(self.top_k > 0):
                if row < limits.shape[0]:
                    end = cutlass.Int32(0)
                    if rows > 0 and bad == 0:
                        end = ends[first + min(row, rows - 1)]
                    start = cutlass.Int32(0) if row < rows else end
                    starts[row] = start
                    limits[row] = end
                    score_limits[row] = end if end - start > self.top_k else start
        for f in cutlass.range_constexpr(len(self.fields)):
            kv, words, width, base, blocks = self.fields[f]
            if bx >= base and bx < base + blocks:
                prefix = kp if cutlass.const_expr(kv) else qp
                first = cutlass.Int64(prefix[request]) * words
                count = cutlass.Int64(prefix[request + 1] - prefix[request]) * words
                if cutlass.const_expr(kv and self.direct_sparse_kv):
                    if ((kp[request] | kp[request + 1]) & 7) == 0:
                        count = cutlass.Int64(0)
                i = cutlass.Int64((bx - base) * 256 + tx) * width
                while i < count:
                    src = cute.make_tensor(
                        (sources[f].iterator + (first + i)).align(width * 4),
                        cute.make_layout(width),
                    )
                    dst = cute.make_tensor(
                        (targets[f].iterator + i).align(width * 4),
                        cute.make_layout(width),
                    )
                    dst.store(src.load())
                    i += blocks * 256 * width
