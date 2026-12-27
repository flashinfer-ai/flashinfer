# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from packaging.version import Version


def _require_cudnn_batch_invariant_device(archs, parts, min_frontend=False):
    """Skip unless the current device is one of ``archs`` and cuDNN Frontend carries the BATCH_INVARIANT note;
    ``min_frontend`` also requires ``nvidia-cudnn-frontend >= 1.36`` (the classes of ``mm_tf32``, ``bmm_fp8`` and
    ``gemm_fp8_nt_groupwise``)."""
    from flashinfer.utils import get_compute_capability

    if (
        not torch.cuda.is_available()
        or get_compute_capability(torch.device("cuda")) not in archs
    ):
        pytest.skip(f"requires {parts}")

    try:
        import cudnn
    except ModuleNotFoundError as exc:
        if exc.name != "cudnn":
            raise
        pytest.skip("cuDNN Frontend is not installed")
    if min_frontend:
        from flashinfer.batch_invariant import BatchInvariantUnsupportedError
        from flashinfer.batch_invariant.support import require_cudnn_frontend

        try:
            require_cudnn_frontend("gemm", cudnn)
        except BatchInvariantUnsupportedError:
            pytest.skip(
                f"this class needs nvidia-cudnn-frontend >= 1.36, found {getattr(cudnn, '__version__', None)}"
            )
    if not hasattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"):
        if Version(cudnn.__version__) < Version("1.34.0"):
            pytest.skip(
                f"cuDNN Frontend {cudnn.__version__} lacks batch-invariant GEMM"
            )
        pytest.fail(f"cuDNN Frontend {cudnn.__version__} is missing BATCH_INVARIANT")


@pytest.fixture(scope="session")
def cudnn_batch_invariant_device():
    from flashinfer.gemm.batch_invariant.api import MM_BF16_ARCHS

    _require_cudnn_batch_invariant_device(MM_BF16_ARCHS, "SM100, SM103 or SM107")


@pytest.fixture(scope="session")
def cudnn_batch_invariant_fe136_device():
    """``mm_tf32`` and ``gemm_fp8_nt_groupwise``: SM100 / SM103 / SM107 and ``nvidia-cudnn-frontend >= 1.36``."""
    from flashinfer.gemm.batch_invariant.api import MM_BF16_ARCHS

    _require_cudnn_batch_invariant_device(
        MM_BF16_ARCHS, "SM100, SM103 or SM107", min_frontend=True
    )


@pytest.fixture(scope="session")
def cudnn_batch_invariant_fp8_device():
    """``bmm_fp8``'s per-tensor FP8 class: also SM90 (a K-major weight only), and ``nvidia-cudnn-frontend >= 1.36``."""
    from flashinfer.gemm.batch_invariant.api import BMM_FP8_ARCHS

    _require_cudnn_batch_invariant_device(
        BMM_FP8_ARCHS, "SM90, SM100, SM103 or SM107", min_frontend=True
    )
