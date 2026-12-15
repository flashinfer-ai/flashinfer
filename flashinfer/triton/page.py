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
def get_batch_indices_positions_kernel(
    append_indptr,
    seq_lens_ptr,
    batch_indices_ptr,
    positions_ptr,
    indptr_stride,
    seq_lens_stride,
    batch_indices_stride,
    positions_stride,
    num_stages: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    batch_idx64 = batch_idx.to(tl.int64)

    batch_start = tl.load(append_indptr + batch_idx64 * indptr_stride)
    batch_end = tl.load(append_indptr + (batch_idx64 + 1) * indptr_stride)
    seq_len = tl.load(seq_lens_ptr + batch_idx64 * seq_lens_stride)

    for i in tl.range(batch_start, batch_end, 128, num_stages=num_stages):
        offsets = tl.arange(0, 128) + i
        offsets64 = offsets.to(tl.int64)
        mask = offsets < batch_end
        tl.store(batch_indices_ptr + offsets64 * batch_indices_stride, batch_idx, mask)
        tl.store(
            positions_ptr + offsets64 * positions_stride,
            offsets + seq_len - batch_end,
            mask,
        )
