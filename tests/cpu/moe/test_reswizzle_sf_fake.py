"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

CPU tests for the ``trtllm::reswizzle_sf`` fake tensor implementation.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from flashinfer.fused_moe.utils import compute_swizzled_sf_shape, reswizzle_sf
from flashinfer.utils import ceil_div, round_up


def _make_input_shape(
    num_partitions: int,
    rows: int,
    cols: int,
    scaling_vector_size: int,
    input_ndim: int,
) -> tuple[int, ...]:
    sf_cols = ceil_div(cols, scaling_vector_size)
    padded_rows, padded_sf_cols = compute_swizzled_sf_shape(rows, sf_cols)
    if input_ndim == 1:
        return (num_partitions * padded_rows * padded_sf_cols,)
    if input_ndim == 3:
        return (num_partitions, padded_rows, padded_sf_cols)
    raise ValueError(f"Unsupported input_ndim: {input_ndim}")


def _call_reswizzle(op, sf: torch.Tensor, rows: int, cols: int, svs: int | None):
    if svs is None:
        return op(sf, rows, cols)
    return op(sf, rows, cols, svs)


_FAKE_SHAPE_CASES = [
    # NVFP4 (scaling_vector_size=16): aligned and unaligned shapes.
    (2, 64, 1024, 16),
    (2, 256, 2048, 16),
    (3, 50, 70, 16),
    # Default scaling_vector_size (omitted -> 16).
    (1, 128, 512, None),
    (2, 64, 1024, None),
    # MXFP8 (scaling_vector_size=32): aligned and unaligned shapes.
    (2, 128, 1024, 32),
    (2, 64, 160, 32),
    (3, 70, 150, 32),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_partitions, rows, cols, scaling_vector_size", _FAKE_SHAPE_CASES
)
@pytest.mark.parametrize("input_ndim", [1, 3])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_reswizzle_sf_fake_shape_and_metadata(
    num_partitions, rows, cols, scaling_vector_size, input_ndim, dtype
):
    effective_svs = 16 if scaling_vector_size is None else scaling_vector_size
    sf_cols = ceil_div(cols, effective_svs)
    total_rows = num_partitions * rows
    expected_sz = round_up(total_rows, 128) * round_up(sf_cols, 4)
    input_shape = _make_input_shape(
        num_partitions, rows, cols, effective_svs, input_ndim
    )

    with FakeTensorMode():
        fake_sf = torch.empty(input_shape, dtype=dtype, device="cpu")
        fake_out = _call_reswizzle(
            torch.ops.trtllm.reswizzle_sf,
            fake_sf,
            rows,
            cols,
            scaling_vector_size,
        )

    assert isinstance(fake_out, FakeTensor)
    assert fake_out.ndim == 1
    assert fake_out.shape == (expected_sz,)
    assert fake_out.numel() == expected_sz
    assert fake_out.dtype == dtype
    assert fake_out.device == fake_sf.device


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_partitions, rows, cols, scaling_vector_size",
    [
        (2, 64, 1024, 16),
        (3, 50, 70, 16),
        (2, 64, 1024, None),
        (2, 128, 1024, 32),
        (3, 70, 150, 32),
    ],
)
@pytest.mark.parametrize("input_ndim", [1, 3])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_reswizzle_sf_fake_matches_concrete_shape_cpu(
    monkeypatch, num_partitions, rows, cols, scaling_vector_size, input_ndim, dtype
):
    effective_svs = 16 if scaling_vector_size is None else scaling_vector_size
    sf_cols = ceil_div(cols, effective_svs)
    padded_rows, padded_sf_cols = compute_swizzled_sf_shape(rows, sf_cols)
    total_rows = num_partitions * rows
    expected_sz = round_up(total_rows, 128) * round_up(sf_cols, 4)
    input_shape = _make_input_shape(
        num_partitions, rows, cols, effective_svs, input_ndim
    )

    reverse_shapes: list[tuple[int, ...]] = []
    interleave_shapes: list[tuple[int, ...]] = []

    def _stub_block_scale_interleave_reverse(x: torch.Tensor) -> torch.Tensor:
        assert x.ndim in (2, 3)
        assert x.shape[-2] % 128 == 0
        assert x.shape[-1] % 4 == 0
        reverse_shapes.append(tuple(x.shape))
        return torch.empty_like(x)

    def _stub_block_scale_interleave(x: torch.Tensor) -> torch.Tensor:
        assert x.ndim in (2, 3)
        batch = x.shape[0] if x.ndim == 3 else 1
        out_rows, out_cols = compute_swizzled_sf_shape(x.shape[-2], x.shape[-1])
        interleave_shapes.append(tuple(x.shape))
        return x.new_empty(batch * out_rows * out_cols)

    monkeypatch.setattr(
        torch.ops.trtllm,
        "block_scale_interleave_reverse",
        _stub_block_scale_interleave_reverse,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "block_scale_interleave",
        _stub_block_scale_interleave,
        raising=False,
    )

    sf = torch.empty(input_shape, dtype=dtype, device="cpu")
    concrete_out = _call_reswizzle(reswizzle_sf, sf, rows, cols, scaling_vector_size)

    assert reverse_shapes == [(num_partitions, padded_rows, padded_sf_cols)]
    assert interleave_shapes == [(1, total_rows, sf_cols)]

    with FakeTensorMode() as mode:
        fake_sf = mode.from_tensor(sf)
        fake_out = _call_reswizzle(
            torch.ops.trtllm.reswizzle_sf,
            fake_sf,
            rows,
            cols,
            scaling_vector_size,
        )

    assert len(reverse_shapes) == 1
    assert len(interleave_shapes) == 1
    assert isinstance(fake_out, FakeTensor)
    assert concrete_out.shape == (expected_sz,)
    assert fake_out.shape == concrete_out.shape
    assert fake_out.dtype == concrete_out.dtype == dtype
    assert fake_out.device == concrete_out.device == sf.device


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_partitions, rows, cols, scaling_vector_size",
    [
        (2, 64, 1024, 16),
        (3, 50, 70, 16),
        (2, 128, 1024, 32),
        (3, 70, 150, 32),
    ],
)
def test_reswizzle_sf_fake_downstream_view(
    num_partitions, rows, cols, scaling_vector_size
):
    sf_cols = ceil_div(cols, scaling_vector_size)
    total_rows = num_partitions * rows
    expected_2d_shape = (round_up(total_rows, 128), round_up(sf_cols, 4))
    input_shape = _make_input_shape(
        num_partitions, rows, cols, scaling_vector_size, input_ndim=1
    )

    with FakeTensorMode():
        fake_sf = torch.empty(input_shape, dtype=torch.uint8, device="cpu")
        fake_out = torch.ops.trtllm.reswizzle_sf(
            fake_sf, rows, cols, scaling_vector_size
        )
        viewed = fake_out.view(round_up(total_rows, 128), round_up(sf_cols, 4))

    assert isinstance(viewed, FakeTensor)
    assert viewed.shape == expected_2d_shape
    assert viewed.dtype == torch.uint8
    assert viewed.device == fake_sf.device
