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
"""Exact radix selection for typed block scores and sparse candidates."""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from .deterministic import select_dense, select_entries, finish_blocks
from .recovery_selection import select
from .selection import candidate_index, candidate_score
from .candidate_publication_sort import publication_sort


class SparseSelector:
    def __init__(self, dtype, recovery=False, deterministic=False, sort=True):
        self.sort = sort
        self.deterministic = deterministic
        self.dtype = dtype
        self.recovery = recovery

    @cute.jit
    def __call__(self, scores, counts, lengths, blocks, out, stream: cuda.CUstream):
        self.kernel(scores, counts, lengths, blocks, out).launch(
            grid=(out.shape[0], 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, scores, counts, lengths, blocks, out, token_scores=None):
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout(256))
        scalars = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))
        if cutlass.const_expr(self.deterministic):
            scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(264))
            if cutlass.const_expr(not self.recovery):
                bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(512))
        required = min(512, lengths[row])
        count = counts[row]
        failed = count < required or count > 4096
        execute = failed if cutlass.const_expr(self.recovery) else not failed
        if execute:
            if required > 0:
                extent = lengths[row] if cutlass.const_expr(self.recovery) else count
                kind = cutlass.const_expr("dense" if self.recovery else "linear")
                if cutlass.const_expr(not self.recovery and token_scores is not None):
                    kind = cutlass.const_expr("linear_slot")
                if cutlass.const_expr(self.deterministic):
                    if cutlass.const_expr(self.recovery):
                        select_dense(
                            row, tid, scores, 0, extent, required, scratch, out
                        )
                    else:
                        select_entries(
                            scores,
                            row,
                            tid,
                            0,
                            extent,
                            tid,
                            256,
                            0,
                            required,
                            scratch,
                            bits,
                            out,
                            self.dtype,
                            False,
                            2,
                            sort=self.sort,
                        )
                    for i in cutlass.range(required + tid, 512, 256):
                        out[row, i] = -1
                else:
                    select(
                        row,
                        tid,
                        scores,
                        cutlass.Int32(0),
                        extent,
                        required,
                        hist,
                        scalars,
                        out,
                        lengths,
                        512,
                        kind,
                        self.dtype,
                        False,
                    )
                cute.arch.barrier()
                for i in cutlass.range(tid, 512, 256):
                    local = out[row, i]
                    if cutlass.const_expr(token_scores is not None):
                        value = cutlass.Float32(-float("inf"))
                        if local >= 0:
                            entry = scores[cutlass.Int64(row), local]
                            if cutlass.const_expr(self.recovery):
                                value = cutlass.Float32(entry)
                            else:
                                value = candidate_score(entry, self.dtype, False)
                                local = candidate_index(entry, False)
                        token_scores[row, i] = token_scores.element_type(
                            value if value == value else -float("inf")
                        )
                    if local >= 0:
                        out[row, i] = blocks[row, local // 8] * 8 + local % 8
            else:
                for i in cutlass.range(tid, 512, 256):
                    out[row, i] = -1
                    if cutlass.const_expr(token_scores is not None):
                        token_scores[row, i] = token_scores.element_type(-float("inf"))


class ScoredSparseSelector(SparseSelector):
    @cute.jit
    def __call__(
        self, scores, counts, lengths, blocks, out, token_scores, stream: cuda.CUstream
    ):
        self.kernel(scores, counts, lengths, blocks, out, token_scores).launch(
            grid=(out.shape[0], 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )


class Float32BlockSelector:
    """Sample-filter block TopK followed by sorted candidate publication."""

    def __init__(self, columns, deterministic=False):
        self.deterministic = deterministic
        from flashinfer.topk_varlen.kernels.gvr2_topk_decode import GvrMainKernel

        self.words = (columns + 8191) // 8192
        self.selector = GvrMainKernel(
            256,
            4,
            4,
            256,
            8,
            False,
            varlen=True,
            hint_free=True,
            prefill=True,
            prefill_abs=True,
        )

    @cute.jit
    def __call__(self, scores, ends, out, lengths, starts, stream: cuda.CUstream):
        self.bounds(ends, out, lengths, starts).launch(
            grid=((out.shape[0] + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
        )
        block_starts = cute.make_tensor(
            out.iterator, cute.make_layout(out.shape[0], stride=out.stride[0])
        )
        self.selector.kern(
            scores,
            block_starts,
            out,
            lengths,
            cutlass.Int32(scores.shape[1]),
            cutlass.Int32(scores.shape[1]),
            cutlass.Int32(2048),
            cutlass.Int32(8192),
            cutlass.Int32(1024),
            cutlass.Int32(1),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            lengths,
            cutlass.Int32(2816),
            cutlass.Int32(64),
            cutlass.Int32(4096),
            cutlass.Int32(1),
            cutlass.Int32(0),
        ).launch(
            grid=(1, out.shape[0], 1),
            block=(256, 1, 1),
            min_blocks_per_mp=4,
            stream=stream,
        )
        self.finish(scores, ends, out, lengths, starts).launch(
            grid=(out.shape[0], 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def bounds(self, ends, out, lengths, starts):
        row = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        if row < out.shape[0]:
            first = starts[row] // 8
            out[row, 0] = first
            lengths[row] = (
                (ends[row] + 7) // 8
                - first
                - (1 if cutlass.const_expr(self.deterministic) else 0)
                if ends[row] > starts[row]
                else 0
            )

    @cute.kernel
    def finish(self, scores, ends, out, lengths, starts):
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        smem = cutlass.utils.SmemAllocator()
        bitmap = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout(256 * self.words)
        )
        prefix = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))
        required = (
            min(2048, (ends[row] + 7) // 8 - starts[row] // 8)
            if ends[row] > starts[row]
            else 0
        )
        if cutlass.const_expr(self.deterministic):
            scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(264))
            first = starts[row] // 8
            last = (ends[row] + 7) // 8 - 1
            if last - first + 1 > 2048 and required > 0:
                finish_blocks(
                    scores,
                    row,
                    tid,
                    out,
                    first,
                    last,
                    scratch,
                    bitmap,
                    self.words,
                )
            else:
                for i in cutlass.range(tid, 2048, 256):
                    out[row, i] = first + i if i < required else 2147483647
        else:
            if required > 0:
                publication_sort(
                    row,
                    tid,
                    out,
                    bitmap,
                    prefix,
                    self.words,
                    (ends[row] - 1) // 8,
                )
            else:
                for i in cutlass.range(tid, out.shape[1], 256):
                    out[row, i] = 2147483647
        partial = ends[row] % 8
        if tid == 0:
            lengths[row] = required * 8 - (
                8 - partial if partial != 0 and required > 0 else 0
            )
