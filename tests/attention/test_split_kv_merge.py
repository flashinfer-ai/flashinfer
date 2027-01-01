"""
Copyright (c) 2023 by FlashInfer team.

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

import math

import pytest
import torch

import flashinfer


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_merge_two_splits(dtype, head_dim):
    """Exercise the large-set dispatch (two positions and two splits)."""
    torch.manual_seed(42)
    v = torch.randn(2, 2, 8, head_dim, dtype=dtype, device="cuda")
    s = torch.randn(2, 2, 8, device="cuda") * 32
    s[:, 0, 0] = -torch.inf
    s[:, 1, 1] = -torch.inf
    s[:, :, 2] = -torch.inf

    out, lse = flashinfer.merge_states(v, s)
    logits = s * math.log(2)
    weights = torch.softmax(logits, dim=1).nan_to_num()
    expected = (v.float() * weights.unsqueeze(-1)).sum(dim=1)
    tol = 0.008 if dtype == torch.bfloat16 else 0.001
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)
    torch.testing.assert_close(lse, torch.logsumexp(logits, dim=1) / math.log(2))
    assert torch.count_nonzero(out[:, 2]) == 0
    assert torch.isneginf(lse[:, 2]).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decode_mixed_split_counts(dtype):
    """Exercise copy, register merge and staged merge in the same launch."""
    torch.manual_seed(42)
    num_heads, kv_heads, dim, page_size = 32, 8, 128, 16
    pages = [1, 16, 19, 32, 35]
    batch = len(pages)
    indptr = torch.tensor([0] + pages, device="cuda").cumsum(0).int()
    indices = torch.arange(sum(pages), device="cuda", dtype=torch.int32)
    last = torch.full((batch,), page_size, device="cuda", dtype=torch.int32)
    q = torch.randn(batch, num_heads, dim, device="cuda", dtype=dtype)
    kv = torch.randn(
        sum(pages), 2, page_size, kv_heads, dim, device="cuda", dtype=dtype
    )
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.uint8),
        "NHD",
        backend="fa2",
        use_tensor_cores=True,
    )
    wrapper.plan(
        indptr,
        indices,
        last,
        num_heads,
        kv_heads,
        dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        fixed_split_size=8,
    )
    out, lse = wrapper.run(q, kv, return_lse=True)
    torch.testing.assert_close(wrapper.run(q, kv), out)
    for i, block in enumerate(kv.split(pages)):
        k, v = block.transpose(0, 1).reshape(2, -1, kv_heads, dim).float().unbind()
        query = q[i].float().reshape(kv_heads, -1, dim)
        scores = torch.einsum("hgd,thd->hgt", query, k) / math.sqrt(dim)
        expected = torch.einsum("hgt,thd->hgd", scores.softmax(-1), v)
        tol = 0.008 if dtype == torch.bfloat16 else 0.001
        torch.testing.assert_close(
            out[i].float(), expected.reshape(num_heads, dim), atol=tol, rtol=tol
        )
        ref_lse = scores.logsumexp(-1).flatten() / math.log(2)
        torch.testing.assert_close(lse[i], ref_lse, atol=1e-3, rtol=1e-4)
