"""Host-side contract tests for indexer_prologue_qw_new_optim."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("catlass")

from flashinfer.catlass_dsl.indexer_prologue_qw_new_optim import kernel


@pytest.mark.parametrize(
    ("t", "expected"),
    (
        (1, (1, 32)),
        (32, (1, 32)),
        (33, (1, 64)),
        (65, (1, 96)),
        (97, (2, 64)),
        (256, (2, 128)),
        (512, (2, 256)),
    ),
)
def test_plan(t, expected):
    assert kernel._plan(t) == expected


def test_single_launch_limit_is_explicit():
    qr = torch.empty((513, 1280), device="meta")
    with pytest.raises(NotImplementedError, match="chunked host scheduling"):
        kernel.run(*(None, qr), *((None,) * 6), 1.0)


def test_float8_zero_allocation_matches_dtype():
    value = kernel._zeros((4,), torch.float8_e4m3fn, torch.device("cpu"))
    assert value.dtype == torch.float8_e4m3fn
    assert torch.equal(value.view(torch.uint8), torch.zeros(4, dtype=torch.uint8))


def test_workspace_cache_replaces_shape_without_retaining_old_buffer():
    kernel._OUT_BUF.clear()
    first = kernel._cached_buffer((0, "test"), (2,), torch.float32, torch.device("cpu"))
    first_ref = weakref.ref(first)
    del first
    second = kernel._cached_buffer(
        (0, "test"), (3,), torch.float32, torch.device("cpu")
    )
    gc.collect()
    assert len(kernel._OUT_BUF) == 1
    assert first_ref() is None
    assert tuple(second.shape) == (3,)


def test_converted_weight_cache_uses_weak_reference(monkeypatch):
    kernel._FRACTAL_NZ_WEIGHT_CACHE.clear()
    monkeypatch.setattr(kernel.torch_npu, "get_npu_format", lambda tensor: 2)
    monkeypatch.setattr(
        kernel.torch_npu, "npu_format_cast", lambda tensor, _format: tensor.clone()
    )
    weight = torch.empty((8, 8), dtype=torch.uint8)
    packed = kernel._fractal_nz_weight(weight)
    assert packed is not weight
    assert len(kernel._FRACTAL_NZ_WEIGHT_CACHE) == 1
    del weight, packed
    gc.collect()
    assert kernel._FRACTAL_NZ_WEIGHT_CACHE == {}
