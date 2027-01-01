# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.sparse import BlockSparseAttentionWrapper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("last_len", [15, 16])
def test_custom_mask_with_empty_kv_request(last_len):
    # Three requests with 17, 0 and last_len keys, respectively. The middle
    # request must not consume space in the packed mask buffer.
    device = torch.device("cuda")
    qo_indptr = torch.tensor([0, 4, 6, 8], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 2, 2, 3], dtype=torch.int32, device=device)
    kv_indices = torch.arange(3, dtype=torch.int32, device=device)
    last_page_len = torch.tensor([1, 0, last_len], dtype=torch.int32, device=device)
    first_mask = torch.zeros((4, 17), dtype=torch.bool, device=device)
    first_mask[:, 0] = True
    last_mask = torch.zeros((2, last_len), dtype=torch.bool, device=device)
    last_mask[:, -1] = True
    mask = torch.cat((first_mask.flatten(), last_mask.flatten()))

    workspace = torch.empty(16 << 20, dtype=torch.uint8, device=device)
    wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, backend="fa2")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        last_page_len,
        1,
        1,
        64,
        16,
        custom_mask=mask,
    )
    assert wrapper._mask_indptr_buf.tolist() == [0, 9, 9, 13]

    q = torch.zeros((8, 1, 64), dtype=torch.float16, device=device)
    k = torch.zeros((3, 16, 1, 64), dtype=torch.float16, device=device)
    v = torch.zeros_like(k)
    v[0, 0] = 3
    v[2, last_len - 1] = 7
    out = wrapper.run(q, (k, v))
    torch.testing.assert_close(out[:4], torch.full_like(out[:4], 3))
    torch.testing.assert_close(out[6:], torch.full_like(out[6:], 7))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_block_sparse_mask_with_empty_row():
    device = torch.device("cuda")
    indptr = torch.tensor([0, 1, 1, 2], dtype=torch.int32, device=device)
    indices = torch.tensor([0, 0], dtype=torch.int32, device=device)
    mask = torch.zeros((2, 16, 16), dtype=torch.bool, device=device)
    mask[0, :, 0] = True
    mask[1, :, -1] = True
    workspace = torch.empty(16 << 20, dtype=torch.uint8, device=device)
    wrapper = BlockSparseAttentionWrapper(workspace, backend="fa2")
    wrapper.plan(indptr, indices, 48, 16, 16, 16, 1, 1, 64, mask=mask)
    assert wrapper._mask_indptr_buf.tolist() == [0, 32, 32, 64]

    q = torch.zeros((48, 1, 64), dtype=torch.float16, device=device)
    k = torch.zeros((16, 1, 64), dtype=torch.float16, device=device)
    v = torch.zeros_like(k)
    v[0] = 3
    v[-1] = 7
    out = wrapper.run(q, k, v)
    torch.testing.assert_close(out[:16], torch.full_like(out[:16], 3))
    torch.testing.assert_close(out[32:], torch.full_like(out[32:], 7))
