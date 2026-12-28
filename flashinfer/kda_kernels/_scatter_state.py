"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import triton
import triton.language as tl


@triton.jit
def _scatter_rows(src, dst, slots, s0, s1, s2, s3, H: tl.constexpr, D: tl.constexpr):
    # Each program writes one head row. Skip padding on device so the
    # number of active slots can change between CUDA graph replays.
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row // (H * D)).to(tl.int64)
    if slot >= 0:
        k = tl.arange(0, D)
        offset = slot * s0 + (row // D % H) * s1 + (row % D) * s2
        tl.store(dst + offset + k * s3, tl.load(src + row * D + k))


def scatter_state(src, dst, slots):
    batch, heads, v, k = src.shape
    if batch:
        _scatter_rows[(batch * heads * v,)](
            src, dst, slots, *dst.stride(), heads, k, num_warps=1
        )
