# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from flashinfer.gemm import gemm_base
from flashinfer.gemm.gemm_base import (
    _cudnn_gemm_fp4,
    _cudnn_gemm_fp4_requirement,
    _cudnn_gemm_fp4_runner,
    _get_real_fp4_shape_from_packed_uint8,
    _real_fp4_shape_stride,
    mm_fp4,
)

pytestmark = pytest.mark.cpu_only


def _nvfp4_cpu_operands(m: int = 16, n: int = 32, k: int = 64):
    a = torch.zeros((m, k // 2), dtype=torch.uint8)
    b = torch.zeros((n, k // 2), dtype=torch.uint8).T
    # Pad scale storage to the 128x4 layout so validation reaches the stride
    # contract under test. B's scales use the quantizer output's transpose.
    sf_m = (m + 127) // 128 * 128
    sf_n = (n + 127) // 128 * 128
    sf_k = (k // 16 + 3) // 4 * 4
    a_descale = torch.zeros((sf_m, sf_k), dtype=torch.float8_e4m3fn)
    b_descale = torch.zeros((sf_n, sf_k), dtype=torch.float8_e4m3fn).T
    alpha = torch.ones((1,), dtype=torch.float32)
    return a, b, a_descale, b_descale, alpha


def _mock_sm100_cudnn(monkeypatch, *, override_shape_available: bool):
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr(
        "flashinfer.jit.cpp_ext.get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(
        gemm_base, "get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr(
        gemm_base,
        "_is_cudnn_override_shape_available",
        lambda: override_shape_available,
    )
    monkeypatch.setattr(
        gemm_base, "_cudnn_available_or_raise_for_backend", lambda _: True
    )
    monkeypatch.setattr(gemm_base, "_check_cudnn_fp4_availability", lambda: None)


def _packed_view(rows, kp, layout):
    def zeros(m, k):
        return torch.zeros((m, k), dtype=torch.uint8)

    if layout == "k_strided":
        return zeros(rows, 2 * kp)[:, ::2]
    if layout == "transposed":
        return zeros(kp, rows).T
    if layout == "broadcast":
        return zeros(rows, 1).expand(rows, kp)
    if layout == "padded":
        return zeros(rows, kp + 8)[:, :kp]
    if layout == "stepped":
        return zeros(2 * rows, kp)[::2, :]
    assert layout == "contiguous"
    return zeros(rows, kp)


@pytest.mark.parametrize(
    "shape,stride,packed_dim",
    [
        ((32,), (1,), -1),
        ((16, 32), (1,), None),
        ((16, 32), (32, 1), 0),
        ((16, 32), (32, 1), -3),
    ],
)
def test_invalid_packed_metadata(shape, stride, packed_dim):
    with pytest.raises(ValueError):
        _real_fp4_shape_stride(shape, stride, packed_dim)


@pytest.mark.parametrize("packed_dim", [-1, -2])
@pytest.mark.parametrize("layout", ["k_strided", "transposed", "broadcast"])
def test_invalid_packed_stride(packed_dim, layout):
    x = _packed_view(16, 32, layout)
    if packed_dim == -2:
        x = x.T
    shape, stride = tuple(x.shape), x.stride()
    with pytest.raises(ValueError, match="packed K dimension") as exc:
        _get_real_fp4_shape_from_packed_uint8(x, packed_dim=packed_dim)
    for detail in (f"{packed_dim=}", f"{shape=}", f"{stride=}"):
        assert detail in str(exc.value)
    with pytest.raises(ValueError, match="packed K dimension"):
        _real_fp4_shape_stride(shape, stride, packed_dim)

    if layout == "k_strided":
        assert stride == ((64, 2) if packed_dim == -1 else (2, 64))
        with pytest.raises(ValueError, match="stride 1"):
            _get_real_fp4_shape_from_packed_uint8(x)
        with pytest.raises(ValueError, match="stride 1"):
            _real_fp4_shape_stride(shape, stride, None)


@pytest.mark.parametrize(
    "layout,pitch", [("contiguous", 32), ("padded", 40), ("stepped", 64)]
)
@pytest.mark.parametrize("rows", [1, 16])
def test_valid_packed_views(layout, pitch, rows):
    x = _packed_view(rows, 32, layout)
    for tensor, dim, shape, stride in (
        (x, -1, (1, rows, 64), (rows * 64, pitch * 2, 1)),
        (x.T, -2, (1, 64, rows), (rows * 64, 1, pitch * 2)),
    ):
        expected = (shape, stride)
        assert _get_real_fp4_shape_from_packed_uint8(tensor, packed_dim=dim) == expected
        assert _get_real_fp4_shape_from_packed_uint8(tensor) == expected


def test_singleton_unit_strides():
    b = torch.zeros((32, 1), dtype=torch.uint8)
    a = b.T
    assert a.stride() == b.stride() == (1, 1)
    for tensor, dim, expected in (
        (a, -1, ((1, 1, 64), (64, 2, 1))),
        (b, -2, ((1, 64, 1), (64, 1, 2))),
    ):
        assert _get_real_fp4_shape_from_packed_uint8(tensor, packed_dim=dim) == expected
        assert _get_real_fp4_shape_from_packed_uint8(tensor) == expected


def test_grouped_packed_views():
    tokens = torch.zeros((16, 32), dtype=torch.uint8).unsqueeze(0)
    weights = torch.zeros((4, 48, 32), dtype=torch.uint8).transpose(1, 2)
    assert _get_real_fp4_shape_from_packed_uint8(tokens, packed_dim=-1) == (
        (1, 16, 64),
        (1024, 64, 1),
    )
    assert _get_real_fp4_shape_from_packed_uint8(weights, packed_dim=-2) == (
        (4, 64, 48),
        (3072, 1, 64),
    )


@pytest.mark.parametrize("operand", ["a", "b"])
@pytest.mark.parametrize("layout", ["k_strided", "transposed", "broadcast"])
@pytest.mark.parametrize("override", [False, True])
def test_cudnn_rejects_invalid_k_stride(monkeypatch, operand, layout, override):
    _mock_sm100_cudnn(monkeypatch, override_shape_available=override)
    a, b, a_descale, b_descale, alpha = _nvfp4_cpu_operands()
    if operand == "a":
        a = _packed_view(16, 32, layout)
    else:
        b = _packed_view(32, 32, layout).T
    args = (a, b, a_descale, b_descale)
    for func in (_cudnn_gemm_fp4_requirement, mm_fp4):
        with pytest.raises(ValueError, match="unit stride along K") as exc:
            func(*args, alpha=alpha, backend="cudnn")
        for detail in (
            f"{a.shape=}",
            f"{a.stride()=}",
            f"{b.shape=}",
            f"{b.stride()=}",
        ):
            assert detail in str(exc.value)
    assert _cudnn_gemm_fp4_requirement(*args, alpha=alpha, backend="auto") is False


@pytest.mark.parametrize("backend", ["auto", "cudnn"])
@pytest.mark.parametrize("a_layout", ["contiguous", "padded", "stepped"])
@pytest.mark.parametrize("b_layout", ["contiguous", "padded", "stepped"])
def test_cudnn_accepts_outer_strides(monkeypatch, backend, a_layout, b_layout):
    _mock_sm100_cudnn(monkeypatch, override_shape_available=False)
    _, _, a_descale, b_descale, alpha = _nvfp4_cpu_operands()
    a = _packed_view(16, 32, a_layout)
    b = _packed_view(32, 32, b_layout).T
    assert _cudnn_gemm_fp4_requirement(
        a, b, a_descale, b_descale, alpha=alpha, backend=backend
    )


@pytest.mark.parametrize("operand", ["a", "b"])
@pytest.mark.parametrize("layout", ["k_strided", "transposed"])
def test_invalid_k_stride_fails_before_graph_build(monkeypatch, operand, layout):
    monkeypatch.setattr(gemm_base, "_check_cudnn_availability", lambda: None)
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: True)
    a, b, a_descale, b_descale, alpha = _nvfp4_cpu_operands()
    if operand == "a":
        a = _packed_view(16, 32, layout)
    else:
        b = _packed_view(32, 32, layout).T

    with pytest.raises(ValueError, match="packed K dimension"):
        _cudnn_gemm_fp4(a, b, a_descale, b_descale, alpha=alpha)
    runner = _cudnn_gemm_fp4_runner(gemm_base._MM_FP4_TUNING_CONFIG_128x4)
    with pytest.raises(ValueError, match="packed K dimension"):
        runner._get_override_graph(a, b, alpha, torch.bfloat16, 16, True)
