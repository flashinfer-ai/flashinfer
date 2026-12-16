# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant RMSNorm class without a device: its registry entry, its receipt, and the error a host tensor
raises before any kernel."""

import re

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi

pytestmark = pytest.mark.cpu_only


def test_the_registry_entry():
    info = bi.CLASSES["rmsnorm"]
    assert (info.name, info.dims) == ("rmsnorm.bi", ("hidden", "dtype"))
    assert bi.class_name("rmsnorm") == "rmsnorm.bi"
    with pytest.raises(TypeError, match="hidden"):
        bi.fingerprint("rmsnorm", dtype=torch.bfloat16)


def test_the_receipt_needs_no_device():
    """The receipt is computed from the frontend's class name and the stack's versions alone."""
    try:
        receipt = bi.fingerprint("rmsnorm", hidden=4096, dtype=torch.bfloat16)
    except bi.BatchInvariantUnsupportedError as exc:
        pytest.skip(str(exc))  # no cuDNN Frontend with the engine in this environment
    assert re.fullmatch(r"rmsnorm-cudnn-bf16-h4096-[0-9a-f]{16}", receipt), receipt
    assert bi.fingerprint("rmsnorm", hidden=4096, dtype="bfloat16") == receipt


def test_a_host_tensor_raises_before_any_kernel():
    x, w = (
        torch.zeros(4, 64, dtype=torch.bfloat16),
        torch.ones(64, dtype=torch.bfloat16),
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="rmsnorm.bi"):
        flashinfer.rmsnorm(x, w, batch_invariant=True)
