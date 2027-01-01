"""SM12x mm_mxfp8(backend="auto") switches from b12x to cuDNN above M = 1024."""

import pytest
import torch

from flashinfer.gemm import gemm_base

ALL_SM12X = ["b12x", "cutlass", "cudnn"]


def _rank(monkeypatch, m, *, n=128, cudnn_available=True, suitable=ALL_SM12X):
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", cudnn_available)
    a = torch.zeros(m, 128, dtype=torch.float8_e4m3fn)
    b = torch.zeros(n, 128, dtype=torch.float8_e4m3fn).t()
    sf = torch.zeros(512, dtype=torch.uint8)
    return gemm_base._heuristic_func_mm_mxfp8(
        list(suitable), a, b, sf, sf, use_8x4_sf_layout=False
    )


@pytest.mark.parametrize("m", [1, 128, 1024])
def test_sm12x_auto_prefers_b12x_up_to_cutoff(monkeypatch, m):
    assert _rank(monkeypatch, m) == ["b12x", "cutlass", "cudnn"]


@pytest.mark.parametrize("m", [1025, 2048, 4096])
def test_sm12x_auto_prefers_cudnn_above_cutoff(monkeypatch, m):
    assert _rank(monkeypatch, m) == ["cudnn", "b12x", "cutlass"]


@pytest.mark.parametrize("n", [128, 136])
def test_sm12x_auto_prefers_cudnn_above_cutoff_when_n_aligned(monkeypatch, n):
    assert _rank(monkeypatch, 4096, n=n) == ["cudnn", "b12x", "cutlass"]


@pytest.mark.parametrize("n", [129, 130, 132, 255])
def test_sm12x_auto_keeps_b12x_when_n_not_aligned(monkeypatch, n):
    assert _rank(monkeypatch, 4096, n=n) == ["b12x", "cutlass", "cudnn"]


def test_sm12x_auto_keeps_b12x_when_cudnn_unavailable(monkeypatch):
    assert _rank(monkeypatch, 4096, cudnn_available=False) == ["b12x", "cutlass"]


def test_sm12x_auto_keeps_b12x_when_cudnn_not_suitable(monkeypatch):
    assert _rank(monkeypatch, 4096, suitable=["b12x", "cutlass"]) == [
        "b12x",
        "cutlass",
    ]


def test_sm12x_auto_filters_missing_cutlass_above_cutoff(monkeypatch):
    assert _rank(monkeypatch, 4096, suitable=["b12x", "cudnn"]) == ["cudnn", "b12x"]
