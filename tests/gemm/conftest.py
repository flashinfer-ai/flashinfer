# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


def _require_cudnn_batch_invariant_device(archs, parts):
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError
    from flashinfer.batch_invariant.support import require_cudnn_frontend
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
    try:
        require_cudnn_frontend("gemm", cudnn)
    except BatchInvariantUnsupportedError:
        pytest.skip(
            f"batch-invariant GEMMs need nvidia-cudnn-frontend >= 1.36, found {getattr(cudnn, '__version__', None)}"
        )
    # A release new enough to pass the version check must carry the note.
    if not hasattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"):
        pytest.fail(f"cuDNN Frontend {cudnn.__version__} is missing BATCH_INVARIANT")


@pytest.fixture(scope="session")
def cudnn_batch_invariant_device():
    from flashinfer.gemm.batch_invariant.api import MM_BF16_ARCHS

    _require_cudnn_batch_invariant_device(MM_BF16_ARCHS, "SM100, SM103 or SM107")


@pytest.fixture(scope="session")
def cudnn_batch_invariant_fp8_device():
    """The per-tensor FP8 class also runs on SM90 (a K-major weight only)."""
    from flashinfer.gemm.batch_invariant.api import BMM_FP8_ARCHS

    _require_cudnn_batch_invariant_device(BMM_FP8_ARCHS, "SM90, SM100, SM103 or SM107")
