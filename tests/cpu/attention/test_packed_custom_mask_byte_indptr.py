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

import pytest
import torch

from flashinfer.prefill import (
    _bit_mask_indptr_to_byte_mask_indptr,
    _compute_mask_indptr,
    _compute_page_mask_indptr,
    _resolve_jit_mask_indptr_dtype,
)


@pytest.mark.cpu_only
def test_paged_bit_mask_indptr_to_byte_mask_indptr_issue_11300():
    qo_indptr = torch.tensor([0, 64, 128], dtype=torch.int32)
    paged_kv_indptr = torch.tensor([0, 1, 2], dtype=torch.int32)
    paged_kv_last_page_len = torch.tensor([8, 8], dtype=torch.int32)
    bit_indptr = _compute_page_mask_indptr(
        qo_indptr,
        paged_kv_indptr,
        paged_kv_last_page_len,
        page_size=4,
    )
    assert bit_indptr.tolist() == [0, 512, 1024]

    byte_indptr = _bit_mask_indptr_to_byte_mask_indptr(bit_indptr)
    assert byte_indptr.dtype == torch.int32
    assert byte_indptr.tolist() == [0, 64, 128]


@pytest.mark.cpu_only
@pytest.mark.parametrize("out_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "bit_offsets,expected_bytes",
    [
        ([0], [0]),
        ([0, 27, 43], [0, 4, 6]),
        ([0, 0, 45, 61], [0, 0, 6, 8]),
        ([0, 1, 8, 9, 17, 17], [0, 1, 2, 3, 4, 4]),
    ],
)
def test_bit_mask_indptr_to_byte_mask_indptr_edge_cases(
    out_dtype,
    bit_offsets,
    expected_bytes,
):
    bit_indptr = torch.tensor(bit_offsets, dtype=torch.int64)
    byte_indptr = _bit_mask_indptr_to_byte_mask_indptr(bit_indptr, dtype=out_dtype)
    assert byte_indptr.dtype == out_dtype
    assert byte_indptr.tolist() == expected_bytes


@pytest.mark.cpu_only
def test_ragged_mask_indptr_matches_segment_packbits_byte_contract():
    gen = torch.Generator(device="cpu").manual_seed(11300)
    for _ in range(128):
        batch_size = int(torch.randint(1, 17, (1,), generator=gen).item())
        q_lens = torch.randint(0, 33, (batch_size,), generator=gen, dtype=torch.int32)
        kv_lens = torch.randint(0, 65, (batch_size,), generator=gen, dtype=torch.int32)

        qo_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
        kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
        qo_indptr[1:] = torch.cumsum(q_lens, dim=0)
        kv_indptr[1:] = torch.cumsum(kv_lens, dim=0)

        bit_indptr = _compute_mask_indptr(qo_indptr, kv_indptr)
        byte_indptr = _bit_mask_indptr_to_byte_mask_indptr(bit_indptr)

        expected = [0]
        for q_len, kv_len in zip(q_lens.tolist(), kv_lens.tolist(), strict=True):
            expected.append(expected[-1] + (q_len * kv_len + 7) // 8)
        assert byte_indptr.tolist() == expected


@pytest.mark.cpu_only
def test_resolve_jit_mask_indptr_dtype_cpu():
    assert _resolve_jit_mask_indptr_dtype(["other_buf"], ["float*"]) is None
    assert (
        _resolve_jit_mask_indptr_dtype(["maybe_mask_indptr"], ["const int32_t*"])
        == torch.int32
    )
    assert (
        _resolve_jit_mask_indptr_dtype(
            ["maybe_mask_indptr"], ["const ::std::int64_t *"]
        )
        == torch.int64
    )
    with pytest.raises(ValueError, match="Unsupported C dtype"):
        _resolve_jit_mask_indptr_dtype(["maybe_mask_indptr"], ["float*"])
