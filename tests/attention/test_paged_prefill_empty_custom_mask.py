# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_custom_mask_with_empty_kv_request():
    # Three requests with 17, 0 and 16 keys, respectively. The middle
    # request must not consume space in the packed mask buffer.
    device = torch.device("cuda")
    qo_indptr = torch.tensor([0, 4, 6, 8], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 2, 2, 3], dtype=torch.int32, device=device)
    kv_indices = torch.arange(3, dtype=torch.int32, device=device)
    last_page_len = torch.tensor([1, 0, 16], dtype=torch.int32, device=device)
    first_mask = torch.zeros((4, 17), dtype=torch.bool, device=device)
    first_mask[:, 0] = True
    last_mask = torch.zeros((2, 16), dtype=torch.bool, device=device)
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
    v[2, -1] = 7
    out = wrapper.run(q, (k, v))
    torch.testing.assert_close(out[:4], torch.full_like(out[:4], 3))
    torch.testing.assert_close(out[6:], torch.full_like(out[6:], 7))
