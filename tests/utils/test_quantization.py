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

import importlib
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


@pytest.mark.parametrize("bitorder", ["big", "little"])
@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int8])
def test_packbits_empty(bitorder, dtype):
    x = torch.empty(0, dtype=dtype, device="cuda")
    result = flashinfer.packbits(x, bitorder)
    assert result.shape == (0,)
    assert result.dtype == torch.uint8
    assert result.device == x.device


@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_packbits_noncanonical_bool(bitorder):
    raw = torch.tensor([0, 2, 128, 255, 0, 254, 1, 0, 128], dtype=torch.uint8)
    # Reinterpret the bytes directly. Casting to bool would normalize them.
    x = raw.cuda().view(torch.bool)
    result = flashinfer.packbits(x, bitorder)
    assert torch.equal(result.cpu(), numpy_packbits_ref(raw, bitorder))


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.bool])
@pytest.mark.parametrize("bitorder", ["big", "little"])
@pytest.mark.parametrize("offset,stride", [(0, 1), (1, 1), (0, 2)])
def test_packbits_byte_masks(dtype, bitorder, offset, stride):
    # Exercise every eight-bit pattern with a tail.
    patterns = (torch.arange(256)[:, None] >> torch.arange(8)) & 1
    values = torch.cat([patterns.flatten(), torch.ones(7, dtype=torch.long)])
    values = (values * (-128 if dtype == torch.int8 else 254)).to(dtype)
    storage = torch.empty(offset + stride * values.numel(), device="cuda", dtype=dtype)
    x = storage[offset::stride]
    x.copy_(values)
    for n in (7, 8, 9, 2047, 2048, 2055):
        result = flashinfer.packbits(x[:n], bitorder)
        assert torch.equal(result.cpu(), numpy_packbits_ref(values[:n], bitorder))


@pytest.mark.parametrize("dtype", [torch.bool, torch.int8, torch.uint8])
@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_packbits_legacy_provider(monkeypatch, dtype, bitorder):
    module = importlib.import_module("flashinfer.quantization.packbits")
    raw = torch.tensor([0, 2, 254, 128, 0, 0, 255, 0, 254], dtype=torch.uint8)

    class LegacyProvider:
        def packbits(self, mask, order, out):
            assert mask.numel() > 0
            assert mask.dtype == torch.bool
            assert torch.equal(mask.view(torch.uint8).cpu(), raw.ne(0).byte())
            out.copy_(numpy_packbits_ref(mask.cpu(), order))

    monkeypatch.setattr(module, "get_quantization_module", LegacyProvider)
    x = raw.cuda().view(dtype)
    assert flashinfer.packbits(x[:0], bitorder).numel() == 0
    result = flashinfer.packbits(x, bitorder)
    assert torch.equal(result.cpu(), numpy_packbits_ref(raw, bitorder))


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


@pytest.mark.parametrize("arch,expected", [("sm90a", "legacy"), ("sm89", "modern")])
@pytest.mark.parametrize(
    "cross_device",
    [
        pytest.param(False, id="same-device"),
        pytest.param(
            True,
            id="cross-device",
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2,
                reason="Requires two visible CUDA devices",
            ),
        ),
    ],
)
def test_packbits_mixed_aot_providers(
    monkeypatch, tmp_path, arch, expected, cross_device
):
    from types import SimpleNamespace
    from flashinfer.jit import core, env

    module = importlib.import_module("flashinfer.quantization.packbits")
    raw = torch.tensor([0, 254, 128, 2, 0, 0, 255, 0], dtype=torch.uint8, device="cuda")

    calls = []

    def legacy(mask, order, out):
        calls.append("legacy")
        assert torch.cuda.current_device() == mask.device.index
        assert mask.dtype == torch.bool
        assert torch.equal(mask.view(torch.uint8), raw.ne(0).byte())
        out.fill_(114)

    def modern(mask, order, out):
        calls.append("modern")
        assert torch.cuda.current_device() == mask.device.index
        assert mask.data_ptr() == raw.data_ptr()
        out.fill_(114)

    def no_jit():
        pytest.fail("A compatible AOT provider was available")

    providers = core._HeterogeneousAOTModule(
        [
            (
                env.AOTArtifact("old", tmp_path / "old.so", frozenset({"sm90a"})),
                SimpleNamespace(packbits=legacy),
            ),
            (
                env.AOTArtifact("new", tmp_path / "new.so", frozenset({"sm89"})),
                SimpleNamespace(packbits_bytes=modern),
            ),
        ],
        no_jit,
    )
    monkeypatch.setattr(module, "get_quantization_module", lambda: providers)

    def target(device_index):
        assert device_index == raw.device.index
        return arch

    monkeypatch.setattr(env, "_cuda_architecture_for_device", target)
    current = raw.device.index
    if cross_device:
        current = (current + 1) % torch.cuda.device_count()
    with torch.cuda.device(current):
        assert flashinfer.packbits(raw).item() == 114
        assert calls == [expected]
        assert torch.cuda.current_device() == current


if __name__ == "__main__":
    test_packbits(999999, "big")
    test_segment_packbits(77, "little")
