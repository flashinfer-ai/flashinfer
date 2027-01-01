"""Require CUDA at the pytest boundary of a declared GPU CI lane."""

import os

import pytest


def pytest_sessionstart():
    """Fail a GPU lane before unavailable CUDA can turn its tests into skips."""
    lane = os.environ.get("CI_GPU_NAME")
    # The CPU Unittest lane also sets CI_GPU_NAME (to "CPU") for lane
    # reporting while running with --no-gpu; it must not require CUDA.
    if not lane or lane == "CPU":
        return

    import torch

    if not torch.cuda.is_available():
        raise pytest.UsageError(
            f"GPU CI lane {lane!r} requires an available CUDA device; "
            "check the driver/runtime and CUDA_VISIBLE_DEVICES"
        )
