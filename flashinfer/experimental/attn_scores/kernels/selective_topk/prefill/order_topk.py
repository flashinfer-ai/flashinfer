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

"""Order each row's selected indices by key position (bitmap ranking).

The selector and the recovery stage emit indices in no particular order. This
stage reads their staging row and writes the public row in ascending index
order, moving every score with its index and the padding to the tail. A row's
indices are distinct, so marking them in a bitmap over the keys and counting
the marks below an index gives that index its rank: no comparison sort.
"""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from ...._compile_cache import disk_cached_compile
from .. import memory as indexer_memory
from ..api import DTYPES
from ..pdl import pdl_prologue

# Bitmap and rank table take 8 bytes of shared memory per 32 keys.
MAX_KEYS = 524288


def bitmap_words(keys):
    """Bitmap size for ``keys`` keys: a power of two with a whole share per thread."""
    return max(OrderTopK.threads, 1 << (((keys + 31) // 32) - 1).bit_length())


class OrderTopK:
    threads = 512

    def __init__(self, k, words, dtype, values, pdl=False):
        if k % self.threads or words % self.threads:
            raise ValueError(
                "top_k and the bitmap size must be multiples of the block size"
            )
        self.k, self.words, self.dtype = k, words, dtype
        self.values, self.pdl = bool(values), bool(pdl)

    @cute.jit
    def __call__(self, ids, scores, out, out_scores, lengths, stream: cuda.CUstream):
        self.kernel(ids, scores, out, out_scores, lengths).launch(
            grid=(ids.shape[0], 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, ids, scores, out, out_scores, lengths):
        pdl_prologue(self.pdl)
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = tid // 32
        share = self.words // self.threads
        mem = indexer_memory.SmemAllocator()
        bits = mem.allocate_tensor(
            cutlass.Uint32, cute.make_layout(self.words), byte_alignment=128
        )
        rank = mem.allocate_tensor(
            cutlass.Int32, cute.make_layout(self.words), byte_alignment=128
        )
        sums = mem.allocate_tensor(
            cutlass.Int32, cute.make_layout(self.threads // 32), byte_alignment=16
        )
        first = tid * share
        for j in cutlass.range_constexpr(share):
            bits[first + j] = cutlass.Uint32(0)
        cute.arch.barrier(barrier_id=0, number_of_threads=self.threads)
        for slot in cutlass.range(tid, self.k, self.threads):
            key = ids[row, slot]
            if key >= 0:
                cute.arch.atomic_or(
                    (bits.iterator + (key >> 5)).llvm_ptr,
                    cutlass.Uint32(1) << cutlass.Uint32(key & 31),
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.barrier(barrier_id=0, number_of_threads=self.threads)
        # Marks before each bitmap word: one count per thread share, then a block prefix sum.
        count = cutlass.Int32(0)
        for j in cutlass.range_constexpr(share):
            count += cutlass.Int32(cute.arch.popc(bits[first + j]))
        inclusive = count
        for step in cutlass.range_constexpr(5):
            delta = 1 << step
            other = cute.arch.shuffle_sync_up(
                inclusive, delta, mask=-1, mask_and_clamp=0
            )
            if lane >= delta:
                inclusive += other
        if lane == 31:
            sums[warp] = inclusive
        cute.arch.barrier(barrier_id=0, number_of_threads=self.threads)
        earlier = cutlass.Int32(0)
        total = cutlass.Int32(0)
        if lane < self.threads // 32:
            total = sums[lane]
            if lane < warp:
                earlier = total
        earlier = cute.arch.warp_redux_sync(earlier, "add")
        total = cute.arch.warp_redux_sync(total, "add")
        before = earlier + inclusive - count
        for j in cutlass.range_constexpr(share):
            rank[first + j] = before
            before += cutlass.Int32(cute.arch.popc(bits[first + j]))
        cute.arch.barrier(barrier_id=0, number_of_threads=self.threads)
        if tid == 0:
            lengths[row] = total
        for slot in cutlass.range(tid, self.k, self.threads):
            key = ids[row, slot]
            if key >= 0:
                word = key >> 5
                below = bits[word] & (
                    (cutlass.Uint32(1) << cutlass.Uint32(key & 31)) - cutlass.Uint32(1)
                )
                place = rank[word] + cutlass.Int32(cute.arch.popc(below))
                out[row, place] = key
                if cutlass.const_expr(self.values):
                    out_scores[row, place] = scores[row, slot]
            if slot >= total:
                out[row, slot] = -1
                if cutlass.const_expr(self.values):
                    out_scores[row, slot] = self.dtype(float("-inf"))


@functools.cache
@disk_cached_compile("order_topk")
def compile_order(k, words, logits_dtype, values, pdl=False):
    """``logits_dtype`` is a torch dtype; without ``values`` the score arguments are unused."""
    dtype = DTYPES[logits_dtype]
    score = dtype if values else cutlass.Int32

    def fake(element, ndim):
        dims = tuple(cute.sym_int() for _ in range(ndim))
        return cute.runtime.make_fake_compact_tensor(
            element, dims, stride_order=tuple(reversed(range(ndim))), assumed_align=16
        )

    tensors = (
        fake(cutlass.Int32, 2),
        fake(score, 2),
        fake(cutlass.Int32, 2),
        fake(score, 2),
        fake(cutlass.Int32, 1),
    )
    return cute.compile(
        OrderTopK(k, words, dtype, values, pdl=pdl),
        *tensors,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
