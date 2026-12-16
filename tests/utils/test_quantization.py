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
    # Regression test: segments with > INT32_MAX elements previously overflowed
    # int32 indptr truncation and CUB BlockLoad's int valid_items parameter.
    n = (1 << 31) + 256
    free_mem, _ = torch.cuda.mem_get_info()
    # Needs ~2.15 GiB for bool input + ~268 MiB for packed output + headroom.
    if free_mem < 4 * (1 << 30):
        pytest.skip("requires at least 4 GiB free GPU memory")
    x = torch.ones(n, dtype=torch.bool, device="cuda")
    x[0] = False
    x[-1] = False
    indptr = torch.tensor([0, n], dtype=torch.int64, device="cuda")
    y, new_indptr = flashinfer.segment_packbits(x, indptr, bitorder=bitorder)
    assert new_indptr.dtype == torch.int64
    assert new_indptr.tolist() == [0, (n + 7) // 8]
    expected_first = 0x7F if bitorder == "big" else 0xFE
    expected_last = 0xFE if bitorder == "big" else 0x7F
    assert y[0].item() == expected_first
    assert y[1].item() == 0xFF
    assert y[-2].item() == 0xFF
    assert y[-1].item() == expected_last
    assert torch.all(y[1:-1] == 0xFF).item()


if __name__ == "__main__":
    test_packbits(999999, "big")
    test_segment_packbits(77, "little")
