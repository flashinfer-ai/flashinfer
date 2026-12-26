"""Host checks for scale-block alignment of nonempty FP8 GEMM group starts."""

from unittest.mock import Mock

import pytest
import torch

import flashinfer.utils as fi_utils
from flashinfer.gemm import gemm_base


def _mock_device(monkeypatch, major):
    monkeypatch.setattr(fi_utils, "get_compute_capability", lambda device: (major, 0))
    monkeypatch.setattr(gemm_base, "is_sm100a_supported", lambda device: major == 10)
    monkeypatch.setattr(gemm_base, "is_sm12x_supported", lambda device: major == 12)


def _problem(m_indptr, scale_m=128):
    """Inputs for grouped FP8 GEMM with K-major scales."""
    groups = len(m_indptr) - 1
    rows = m_indptr[-1]
    scale_rows = (rows + scale_m - 1) // scale_m
    return {
        "a": torch.ones(rows, 128, dtype=torch.float8_e4m3fn),
        "b": torch.ones(groups, 128, 128, dtype=torch.float8_e4m3fn),
        "a_scale": torch.ones(scale_rows, 1, dtype=torch.float32),
        "b_scale": torch.ones(groups, 1, 1, dtype=torch.float32),
        "m_indptr": torch.tensor(m_indptr, dtype=torch.int32),
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "m_indptr",
    [
        pytest.param([0, 64, 192], id="partial-tail"),
        pytest.param([0, 64, 256], id="aligned-end"),
        pytest.param([0, 64, 64, 192], id="empty-before-unaligned-start"),
    ],
)
@pytest.mark.parametrize("backend", ["trtllm", "auto"])
def test_group_gemm_fp8_nt_groupwise_rejects_unaligned_m_indptr(
    monkeypatch, m_indptr, backend
):
    """A segment starting at row 64 makes rows 128-191 use block 0's scale."""
    _mock_device(monkeypatch, 10)

    with pytest.raises(ValueError, match=r"multiples of scale_granularity_mnk.*\[64\]"):
        gemm_base.group_gemm_fp8_nt_groupwise(
            **_problem(m_indptr),
            backend=backend,
            scale_granularity_mnk=(128, 128, 128),
            scale_major_mode="K",
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "m_indptr,scale_granularity_mnk",
    [
        pytest.param([0, 128, 256], (128, 128, 128), id="block-aligned"),
        pytest.param([0, 128, 192], (128, 128, 128), id="partial-tail"),
        pytest.param([0, 64], (128, 128, 128), id="single-partial-block"),
        pytest.param([0, 128, 192, 192], (128, 128, 128), id="empty-last-group"),
        pytest.param([0, 64, 192], (1, 128, 128), id="per-token-scales"),
    ],
)
def test_group_gemm_fp8_nt_groupwise_accepts_supported_m_indptr(
    monkeypatch, m_indptr, scale_granularity_mnk
):
    """Only nonempty segment starts need scale-block alignment."""
    _mock_device(monkeypatch, 10)

    assert (
        gemm_base._check_group_gemm_fp8_nt_groupwise_problem_size(
            **_problem(m_indptr, scale_granularity_mnk[0]),
            scale_granularity_mnk=scale_granularity_mnk,
            scale_major_mode="K",
        )
        is True
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "major,backend,scale_m",
    [
        pytest.param(8, "trtllm", 128, id="sm8x-global-row-scales"),
        pytest.param(10, "cutile", 128, id="cutile-checks-granularity"),
        pytest.param(10, "trtllm", 256, id="unsupported-granularity"),
    ],
)
def test_group_gemm_fp8_alignment_defers_to_backend(
    monkeypatch, major, backend, scale_m
):
    """The common check must preserve each backend's scale handling and errors."""
    _mock_device(monkeypatch, major)
    assert gemm_base._check_group_gemm_fp8_nt_groupwise_problem_size(
        **_problem([0, 64, 192], scale_m),
        scale_granularity_mnk=(scale_m, 128, 128),
        scale_major_mode="K",
        backend=backend,
    )


@pytest.mark.cpu_only
def test_group_gemm_fp8_preserves_sm12x_group_limit(monkeypatch):
    _mock_device(monkeypatch, 12)
    with pytest.raises(RuntimeError, match="num_groups > 1"):
        gemm_base._check_group_gemm_fp8_nt_groupwise_problem_size(
            **_problem([0, 64, 192]),
            scale_granularity_mnk=(128, 128, 128),
            scale_major_mode="K",
        )


@pytest.mark.cpu_only
def test_group_gemm_fp8_alignment_avoids_host_read_during_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    m_indptr = Mock(is_cuda=True)
    gemm_base._check_group_gemm_fp8_nt_groupwise_m_indptr(m_indptr, 128)
    m_indptr.tolist.assert_not_called()
