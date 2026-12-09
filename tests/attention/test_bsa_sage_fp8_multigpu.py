"""Capture on an input device while another CUDA device is current."""

import pytest
import torch

from tests.attention.test_bsa_sage_fp8_sm100 import (
    _check_auto_split_capture,
    pytestmark as requires_sm100,
)

pytestmark = [
    requires_sm100,
    pytest.mark.node_exclusive,
    pytest.mark.skipif(
        torch.cuda.device_count() < 2, reason="requires two CUDA devices"
    ),
]


def test_auto_split_capture_with_other_device_current(monkeypatch):
    _check_auto_split_capture(monkeypatch, other_device_current=True)
