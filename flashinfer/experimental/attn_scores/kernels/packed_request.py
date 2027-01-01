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
        self.threads = 256 if checks else 32
        self.rows_per_cta = self.threads // 32 if checks else self.threads

    @cute.jit
    def __call__(self, args, stream: cuda.CUstream):
        self.kernel(*args).launch(
            grid=(cute.ceil_div(args[0].shape[0], self.rows_per_cta), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, owners, prefix, local_ends, active, starts, ends, score_ends, flags, error
    ):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0] * self.rows_per_cta
        lane = tid % 32
        if cutlass.const_expr(self.checks > 0):
            row += tid // 32
        else:
            row += tid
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
            if cutlass.const_expr(self.checks == 0) or lane == 0:
                starts[row] = base
                ends[row] = end
                if cutlass.const_expr(not self.align_blocks):
                    score_ends[row] = end if end - base > self.top_k else base


class LocalTokenIndices:
    """Convert four adjacent token indices per lane using aligned loads and stores."""

    @cute.jit
    def __call__(self, indices, starts, ends, stream: cuda.CUstream):
        lanes = max(32, indices.shape[1] // 32)
        self.kernel(indices, starts, ends, lanes).launch(
            grid=(cute.ceil_div(indices.shape[0], 128 // lanes), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, indices, starts, ends, lanes: cutlass.Constexpr):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0] * (128 // lanes) + tid // lanes
        if row < indices.shape[0]:
            base = starts[row]
            if (base != 0) & (ends[row] > base):
                values = cute.make_rmem_tensor((4,), cutlass.Int32)
                for group in cutlass.range_constexpr(indices.shape[1] // (4 * lanes)):
                    col = group * lanes + tid % lanes
                    chunk = cute.local_tile(indices[row, None], (4,), (col,))
                    cute.autovec_copy(chunk, values)
                    for i in cutlass.range_constexpr(4):
                        values[i] = values[i] - base if values[i] >= base else -1
                    cute.autovec_copy(values, chunk)


@cute.jit
def aligned_base(offset, request):
    return cutlass.Int32((cutlass.Int64(offset) + 7 * cutlass.Int64(request)) // 8 * 8)


class ConsumerPoolLayout:
    """Use the caller's pool directly when all block starts are aligned."""

    @cute.jit
    def __call__(self, args, stream: cuda.CUstream):
        self.kernel(*args).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, prefix, keys, scales, offsets, pointers, active):
        lane = cute.arch.lane_idx()
        mask = cutlass.Int32(0)
        for r in cutlass.range(lane, active[1], 32):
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

    def __init__(self, local_capacity, *, row_bytes, direct=False):
        self.direct = direct
        # One 16-byte copy per lane. MXFP4 packs 64 bytes per key, MXFP8 128.
        self.words = row_bytes // 4
        self.lanes = row_bytes // 16
        self.rows = 256 // self.lanes
        self.blocks = min(
            64 if direct else 512, (local_capacity + self.rows - 1) // self.rows
        )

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
        while tile * self.rows < count:
            row = tile * self.rows + tid // self.lanes
            if row < count:
                col = (tid % self.lanes) * 4
                src = cute.make_tensor(
                    (
                        keys.iterator + cutlass.Int64(first + row) * self.words + col
                    ).align(16),
                    cute.make_layout(4),
                )
                out = cute.make_tensor(
                    (
                        packed_keys.iterator
                        + cutlass.Int64(dst + row) * self.words
                        + col
                    ).align(16),
                    cute.make_layout(4),
                )
                out.store(src.load())
            row = tile * self.rows + tid
            if tid < self.rows and row < count:
                packed_scales[dst + row] = scales[first + row]
            tile += self.blocks
