"""
Copyright (c) 2024 by FlashInfer team.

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

from typing import Literal

import numpy
import pytest
import torch

import flashinfer


def numpy_packbits_ref(x_cpu: torch.Tensor, bitorder: Literal["big", "little"]):
    x_np = (x_cpu != 0).numpy()
    x_packed = numpy.packbits(x_np, bitorder=bitorder)
    return torch.tensor(x_packed)


@pytest.mark.parametrize("num_elements", [1, 10, 99, 128, 999, 5000, 131072, 999999])
@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_packbits(num_elements, bitorder):
    torch.manual_seed(42)
    x_cpu = torch.rand(num_elements) < 0.5
    x_gpu = x_cpu.to(0)
    x_packed_ref = numpy_packbits_ref(x_cpu, bitorder)
    x_packed = flashinfer.quantization.packbits(x_gpu, bitorder)

    assert torch.equal(x_packed_ref.cpu(), x_packed.cpu())


@pytest.mark.parametrize("batch_size", [1, 10, 99, 128, 777, 999])
@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_segment_packbits(batch_size, bitorder):
    torch.manual_seed(42)
    old_indptr = torch.cumsum(torch.arange(batch_size + 1), 0).to(0)
    num_elements = old_indptr[-1].item()
    x_cpu = torch.rand(num_elements) < 0.5
    x_gpu = x_cpu.to(0)

    y_gpu, new_indptr = flashinfer.quantization.segment_packbits(
        x_gpu, old_indptr, bitorder
    )

    for i in range(batch_size):
        x_segment_i = x_gpu[old_indptr[i] : old_indptr[i + 1]]
        y_segment_i_ref = flashinfer.packbits(x_segment_i, bitorder)
        assert torch.equal(y_gpu[new_indptr[i] : new_indptr[i + 1]], y_segment_i_ref)


@pytest.mark.parametrize(
    "dtype", [torch.bool, torch.uint8, torch.int32, torch.int64, torch.float16]
)
@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_segment_packbits_input_dtype(dtype, bitorder):
    x_cpu = torch.tensor([2, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1], dtype=dtype)
    offsets = [0, 0, 3, 11, 13]
    expected_segments = [
        numpy_packbits_ref(x_cpu[start:end], bitorder)
        for start, end in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    expected_indptr = [0]
    for segment in expected_segments:
        expected_indptr.append(expected_indptr[-1] + segment.numel())

    packed, indptr = flashinfer.segment_packbits(
        x_cpu.to("cuda"), torch.tensor(offsets, device="cuda"), bitorder
    )

    assert torch.equal(packed.cpu(), torch.cat(expected_segments))
    assert indptr.cpu().tolist() == expected_indptr


def test_segment_packbits_empty_batch():
    x = torch.empty(0, dtype=torch.bool, device="cuda")
    indptr = torch.tensor([0], dtype=torch.int32, device="cuda")
    y, new_indptr = flashinfer.segment_packbits(x, indptr, bitorder="big")
    assert y.numel() == 0
    assert new_indptr.tolist() == [0]


@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_segment_packbits_exceeds_int32_elements(bitorder):
    # Regression test: segments crossing and starting past INT32_MAX previously
    # overflowed int32 indptr truncation and CUB BlockLoad's int valid_items.
    offsets = [0, 7, (1 << 31) - 3, (1 << 31) + 1003, (1 << 31) + 5000]
    n = offsets[-1]
    free_mem, _ = torch.cuda.mem_get_info()
    # Needs ~2.15 GiB for bool input + ~268 MiB for packed output + reference.
    if free_mem < 5 * (1 << 30):
        pytest.skip("requires at least 5 GiB free GPU memory")

    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.zeros(n, dtype=torch.bool, device="cuda")
    # Populate non-uniform bits in every segment, including start/middle/end of
    # the large segment and all elements of segments crossing or starting > 2^31.
    x[:4096] = torch.randint(
        0, 2, (4096,), dtype=torch.bool, device="cuda", generator=gen
    )
    mid = 1 << 30
    x[mid : mid + 4096] = torch.randint(
        0, 2, (4096,), dtype=torch.bool, device="cuda", generator=gen
    )
    tail_start = (1 << 31) - 4096
    x[tail_start:] = torch.randint(
        0, 2, (n - tail_start,), dtype=torch.bool, device="cuda", generator=gen
    )

    indptr = torch.tensor(offsets, dtype=torch.int64, device="cuda")
    y, new_indptr = flashinfer.segment_packbits(x, indptr, bitorder=bitorder)

    expected_indptr = [0]
    for s, e in zip(offsets[:-1], offsets[1:], strict=True):
        expected_indptr.append(expected_indptr[-1] + (e - s + 7) // 8)
    # Output byte offsets fit in int32 even though input bit count exceeds 2^31.
    assert new_indptr.dtype == torch.int32
    assert new_indptr.tolist() == expected_indptr

    for i, (s, e) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        out_s, out_e = expected_indptr[i], expected_indptr[i + 1]
        ref = flashinfer.packbits(x[s:e], bitorder=bitorder)
        assert torch.equal(y[out_s:out_e], ref)

    bad_indptr = torch.tensor([0, n + 1], dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="exceeds x.numel"):
        flashinfer.segment_packbits(x, bad_indptr, bitorder=bitorder)


def test_segment_packbits_ragged_prefill_two_large_custom_masks():
    # Two 33000x33000 custom masks exceed 2^31 input bits (2.178e9) while packed
    # byte offsets (~272M) still fit in int32. Returning int32 new_indptr keeps
    # attention kernels that read mask_indptr as int32 reading each request's own mask.
    seq_len = 33000
    total_mask_bits = 2 * seq_len * seq_len
    free_mem, _ = torch.cuda.mem_get_info()
    if free_mem < 5 * (1 << 30):
        pytest.skip("requires at least 5 GiB free GPU memory")

    device = torch.device("cuda")
    custom_mask = torch.zeros(total_mask_bits, dtype=torch.bool, device=device)
    # Request 0 attends only to key 0; request 1 attends only to key seq_len - 1.
    req0_mask = custom_mask[: seq_len * seq_len].view(seq_len, seq_len)
    req1_mask = custom_mask[seq_len * seq_len :].view(seq_len, seq_len)
    req0_mask[:, 0] = True
    req1_mask[:, -1] = True

    head_dim = 64
    q = torch.zeros(2 * seq_len, 1, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.zeros(2 * seq_len, 1, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.zeros(2 * seq_len, 1, head_dim, dtype=torch.bfloat16, device=device)
    v[0] = 1.0
    v[seq_len - 1] = -2.0
    v[seq_len] = 3.0
    v[2 * seq_len - 1] = -4.0

    qo_indptr = torch.tensor(
        [0, seq_len, 2 * seq_len], dtype=torch.int64, device=device
    )
    kv_indptr = torch.tensor(
        [0, seq_len, 2 * seq_len], dtype=torch.int64, device=device
    )
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend="fa2"
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads=1,
        num_kv_heads=1,
        head_dim_qk=head_dim,
        custom_mask=custom_mask,
        q_data_type=torch.bfloat16,
    )
    assert wrapper._mask_indptr_buf.dtype == torch.int32
    out = wrapper.run(q, k, v)
    assert torch.allclose(out[:seq_len], torch.full_like(out[:seq_len], 1.0))
    assert torch.allclose(out[seq_len:], torch.full_like(out[seq_len:], -4.0))


if __name__ == "__main__":
    test_packbits(999999, "big")
    test_segment_packbits(77, "little")
