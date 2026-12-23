"""Regression: block-scaled grouped FP8 GEMM rejects an unaligned ``m_indptr``.

With ``scale_granularity_mnk=(128, 128, 128)`` the grouped kernels advance the
per-group scale pointer by ``m_indptr[i] // 128`` and scale the group's rows
from that block, so a group that starts inside a 128-row scale block would
silently reuse its predecessor's scale. The check that rejects such offsets
runs on the host, so these cases need no GPU.
"""

import pytest
import torch

import flashinfer.utils as fi_utils
from flashinfer.gemm import gemm_base


def _problem(m_indptr):
    """Inputs for a 2-group FP8 groupwise GEMM over `m_indptr` (K-major scales)."""
    return {
        "a": torch.ones(int(m_indptr[-1]), 128, dtype=torch.float8_e4m3fn),
        "b": torch.ones(2, 128, 128, dtype=torch.float8_e4m3fn),
        "a_scale": torch.ones(2, 1, dtype=torch.float32),
        "b_scale": torch.ones(2, 1, 1, dtype=torch.float32),
        "m_indptr": torch.tensor(m_indptr, dtype=torch.int32),
    }


@pytest.mark.cpu_only
def test_group_gemm_fp8_nt_groupwise_rejects_unaligned_m_indptr(monkeypatch):
    """A segment starting at row 64 makes rows 128-191 use block 0's scale."""
    # Stand in for an SM100 device: the call must be rejected by the host-side
    # problem check, before any CUDA allocation or kernel launch.
    monkeypatch.setattr(fi_utils, "get_compute_capability", lambda device: (10, 0))

    with pytest.raises(ValueError, match="multiples of scale_granularity_mnk"):
        gemm_base.group_gemm_fp8_nt_groupwise(
            **_problem([0, 64, 192]),
            scale_granularity_mnk=(128, 128, 128),
            scale_major_mode="K",
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "m_indptr,scale_granularity_mnk",
    [
        pytest.param([0, 128, 256], (128, 128, 128), id="block-aligned"),
        pytest.param([0, 64, 192], (1, 128, 128), id="per-token-scales"),
    ],
)
def test_group_gemm_fp8_nt_groupwise_accepts_supported_m_indptr(
    monkeypatch, m_indptr, scale_granularity_mnk
):
    """Aligned segments, and per-token scales that carry no block offset, pass."""
    monkeypatch.setattr(gemm_base, "is_sm12x_supported", lambda device: False)

    assert (
        gemm_base._check_group_gemm_fp8_nt_groupwise_problem_size(
            **_problem(m_indptr),
            scale_granularity_mnk=scale_granularity_mnk,
            scale_major_mode="K",
        )
        is True
    )
