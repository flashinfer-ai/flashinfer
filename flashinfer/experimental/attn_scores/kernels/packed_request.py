# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Address request-local windows in packed prefill storage."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute


class PackedScoreWindows:
    """Publish monotone physical windows for the persistent query-tile scheduler."""

    def __init__(self, checks, top_k, align_blocks=False):
        self.top_k = top_k
        self.checks = checks
        self.align_blocks = align_blocks

    @cute.jit
    def __call__(self, args, stream: cuda.CUstream):
        self.kernel(*args).launch(
            grid=(cute.ceil_div(args[0].shape[0], 8), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, owners, prefix, local_ends, active, starts, ends, score_ends, flags, error
    ):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0] * 8 + tid // 32
        lane = tid % 32
        if row < starts.shape[0]:
            owner = owners[row]
            base = prefix[max(owner, 0)]
            if cutlass.const_expr(self.align_blocks):
                base = aligned_base(base, max(owner, 0))
            end = base + local_ends[row]
            if owner < 0:
                end = prefix[active[1]]
                if cutlass.const_expr(self.align_blocks):
                    end = aligned_base(end, active[1])
                base = end
            if cutlass.const_expr(self.checks > 0):
                bad = cutlass.Int32(0)
                if owner >= 0 and lane < self.checks:
                    bad = flags[cutlass.Int64(owner) * self.checks + lane]
                bad = cute.arch.warp_redux_sync(bad, "max")
                if bad != 0:
                    base = end
                    if lane == 0:
                        cute.arch.atomic_or(
                            error.iterator.llvm_ptr,
                            cutlass.Int32(16),
                            sem="relaxed",
                            scope="gpu",
                        )
            if lane == 0:
                starts[row] = base
                ends[row] = end
                if cutlass.const_expr(not self.align_blocks):
                    score_ends[row] = end if end - base > self.top_k else base


class LocalTokenIndices:
    @cute.jit
    def __call__(self, indices, starts, ends, stream: cuda.CUstream):
        self.kernel(indices, starts, ends).launch(
            grid=(indices.shape[0], 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, indices, starts, ends):
        row = cute.arch.block_idx()[0]
        base = starts[row]
        if (base != 0) & (ends[row] > base):
            for col in cutlass.range(cute.arch.thread_idx()[0], indices.shape[1], 256):
                idx = indices[row, col]
                indices[row, col] = idx - base if idx >= base else -1


@cute.jit
def aligned_base(offset, request):
    return cutlass.Int32((cutlass.Int64(offset) + 7 * cutlass.Int64(request)) // 8 * 8)


class ConsumerPoolLayout:
    """Use the caller's pool directly when all block starts are aligned."""

    @cute.jit
    def __call__(self, args, stream: cuda.CUstream):
        self.kernel(*args).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, prefix, keys, scales, offsets, pointers):
        lane = cute.arch.lane_idx()
        mask = cutlass.Int32(0)
        for r in cutlass.range(lane, prefix.shape[0] - 1, 32):
            mask |= prefix[r] & 7
        aligned = cute.arch.warp_redux_sync(mask, "or") == 0
        if lane == 0:
            pointers[0] = (
                cutlass.Int64(keys.iterator.toint()) if aligned else cutlass.Int64(0)
            )
            pointers[1] = (
                cutlass.Int64(scales.iterator.toint()) if aligned else cutlass.Int64(0)
            )
        for r in cutlass.range(lane, prefix.shape[0] - 1, 32):
            offsets[r] = prefix[r] if aligned else aligned_base(prefix[r], r)


class AlignBlockKeys:
    """Align request-local candidate blocks in the staged K and scale pool."""

    def __init__(self, local_capacity, direct=False):
        self.direct = direct
        self.blocks = min(64 if direct else 512, (local_capacity + 63) // 64)

    @cute.jit
    def __call__(self, args, stream: cuda.CUstream):
        self.kernel(*args).launch(
            grid=(args[0].shape[0] - 1, self.blocks, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, prefix, keys, scales, packed_keys, packed_scales, pointers):
        request, tile, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        first = prefix[request]
        count = prefix[request + 1] - first
        dst = aligned_base(first, request)
        if cutlass.const_expr(self.direct):
            if pointers[0] != 0:
                count = cutlass.Int32(0)
        while tile * 64 < count:
            row = tile * 64 + tid // 4
            if row < count:
                col = (tid % 4) * 4
                src = cute.make_tensor(
                    (keys.iterator + cutlass.Int64(first + row) * 16 + col).align(16),
                    cute.make_layout(4),
                )
                out = cute.make_tensor(
                    (packed_keys.iterator + cutlass.Int64(dst + row) * 16 + col).align(
                        16
                    ),
                    cute.make_layout(4),
                )
                out.store(src.load())
            row = tile * 64 + tid
            if tid < 64 and row < count:
                packed_scales[dst + row] = scales[first + row]
            tile += self.blocks
