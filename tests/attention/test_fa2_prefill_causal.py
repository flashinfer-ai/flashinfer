# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import pytest
import torch

import flashinfer


@pytest.mark.parametrize("layout", ["single", "ragged", "paged"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "qo_len,kv_len", [(128, 64), (320, 128), (128, 128), (64, 128)]
)
def test_fa2_prefill_causal_alignment(layout, causal, qo_len, kv_len):
    # In #11327, row 64 of the 128/64 case must see only V[0]. The 320/128
    # case also has an entire query tile before the first visible key.
    num_heads, head_dim = 8, 128
    q = torch.empty(qo_len, num_heads, head_dim, device="cuda", dtype=torch.float16)
    k = torch.empty(kv_len, num_heads, head_dim, device="cuda", dtype=q.dtype)
    v = torch.empty_like(k)
    if (qo_len, kv_len) == (128, 64):
        q.zero_()
        k.zero_()
        v.fill_(-1)
        v[0] = 1
    else:
        generator = torch.Generator(device=q.device).manual_seed(11327)
        q.normal_(std=0.5, generator=generator)
        k.normal_(std=0.5, generator=generator)
        v.normal_(generator=generator)

    if layout == "single":
        if causal and qo_len > kv_len:
            with pytest.raises(
                RuntimeError, match="kv_len must be greater than or equal to qo_len"
            ):
                flashinfer.single_prefill_with_kv_cache(
                    q, k, v, causal=True, backend="fa2"
                )
            return
        out, lse = flashinfer.single_prefill_with_kv_cache(
            q, k, v, causal=causal, backend="fa2", return_lse=True
        )
    else:
        workspace = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
        qo_indptr = torch.tensor([0, qo_len], dtype=torch.int32, device="cuda")
        page_size = 16 if layout == "paged" else 1
        num_pages = kv_len // page_size
        kv_indptr = torch.tensor([0, num_pages], dtype=torch.int32, device="cuda")
        options = dict(
            num_qo_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim_qk=head_dim,
            causal=causal,
            q_data_type=q.dtype,
            kv_data_type=k.dtype,
        )
        if layout == "paged":
            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                workspace, backend="fa2"
            )
            wrapper.plan(
                qo_indptr,
                kv_indptr,
                torch.arange(num_pages, dtype=torch.int32, device="cuda"),
                torch.tensor([page_size], dtype=torch.int32, device="cuda"),
                page_size=page_size,
                **options,
            )
            cache = (
                k.unflatten(0, (num_pages, page_size)),
                v.unflatten(0, (num_pages, page_size)),
            )
            out, lse = wrapper.run(q, cache, return_lse=True)
        else:
            wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                workspace, backend="fa2"
            )
            wrapper.plan(qo_indptr, kv_indptr, **options)
            out, lse = wrapper.run(q, k, v, return_lse=True)

    # Bottom-right alignment gives fully masked rows zero probability mass.
    q64, k64, v64 = (x.transpose(0, 1).double() for x in (q, k, v))
    scores = (q64 @ k64.transpose(1, 2)) / math.sqrt(head_dim)
    if causal:
        allowed = torch.ones(qo_len, kv_len, device=q.device, dtype=torch.bool).tril(
            diagonal=kv_len - qo_len
        )
        scores.masked_fill_(~allowed, -torch.inf)
    ref_out = (scores.softmax(-1).nan_to_num() @ v64).transpose(0, 1)
    ref_lse = scores.logsumexp(-1).T / math.log(2)
    torch.testing.assert_close(out.double(), ref_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(lse.double(), ref_lse, rtol=2e-4, atol=2e-4)
    if causal and qo_len > kv_len:
        first = qo_len - kv_len
        assert torch.count_nonzero(out[:first]) == 0
        torch.testing.assert_close(out[first], v[0], rtol=0, atol=0)
