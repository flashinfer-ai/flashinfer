# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The receipt of batch-invariant RMSNorm, which cuDNN's plan serves: ``rmsnorm-cudnn-<dtype>-sm<cc>-<digest>``, the rule
of the cuDNN GEMMs' receipts. The cuDNN-FE class of a row (the hidden size and the input dtype), the architecture and the
cuDNN-FE and CuTe DSL versions enter the receipt; the rows do not."""

import importlib.util
import re

import pytest
import torch

from flashinfer import batch_invariant as bi

BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32


@pytest.fixture
def cudnn_fe():
    cudnn = pytest.importorskip("cudnn")
    if (
        not hasattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT")
        or importlib.util.find_spec("cudnn.norm.batch_invariant") is None
    ):
        pytest.skip(f"cuDNN Frontend {cudnn.__version__} lacks batch-invariant RMSNorm")
    return cudnn


def fp(**kw):
    return bi.fingerprint(
        "rmsnorm", **{"hidden": 4096, "dtype": BF16, "arch": "sm_100", **kw}
    )


def test_receipt_names_the_cudnn_plan(cudnn_fe, monkeypatch):
    f = fp()
    assert re.fullmatch(r"rmsnorm-cudnn-bf16-sm100-[0-9a-f]{16}", f), f
    assert f == fp(arch=(10, 0)) == fp(dtype="bf16")
    assert bi.class_name("rmsnorm") == "rmsnorm"
    # the hidden size, the input dtype and the architecture are dimensions
    receipts = {
        fp(hidden=hidden, dtype=dtype, arch=arch)
        for hidden in (4096, 5120)
        for dtype in (BF16, F16, F32)
        for arch in ("sm_100", "sm_103", "sm_107")
    }
    assert len(receipts) == 18
    assert fp(dtype=F16).startswith("rmsnorm-cudnn-fp16-sm100-")
    assert fp(dtype="fp32", arch="sm_107").startswith("rmsnorm-cudnn-fp32-sm107-")
    # the rows are not a dimension; a missing or unknown dtype, or an unknown architecture, is refused
    with pytest.raises(TypeError):
        fp(rows=16)
    with pytest.raises(TypeError):
        bi.fingerprint("rmsnorm", hidden=4096, arch="sm_100")
    with pytest.raises(ValueError):
        fp(dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        fp(arch="sm_90")
    # another cuDNN-FE build, or another CuTe DSL compiler under it, may give other bits: its receipt differs
    with monkeypatch.context() as m:
        m.setattr(bi, "_dist_version", lambda name: "0.0.0+receipt-test")
        assert fp() != f
    monkeypatch.setattr(cudnn_fe, "__version__", "0.0.0+receipt-test")
    assert fp() != f


def test_the_frontend_names_the_class_of_a_row(cudnn_fe):
    """The cuDNN-FE class name fixes the granule ``V`` and the lane count ``L`` of the sum of squares from the hidden
    size and the input dtype; the receipt digests it."""
    from flashinfer.norm.batch_invariant.cudnn_rmsnorm import class_name

    assert class_name(4096, BF16) == "rmsnorm.bi.v1[bf16,H=4096,V=8,L=128]"
    assert re.fullmatch(
        r"rmsnorm\.bi\.v1\[fp16,H=100,V=4,L=\d+\]", class_name(100, F16)
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="dtype"):
        class_name(4096, torch.float8_e4m3fn)


def test_unindexed_cuda_follows_device_changes(cudnn_fe, monkeypatch):
    from functools import cache

    from flashinfer import utils

    @cache
    def capability(device):
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        return [(10, 0), (10, 3)][index]

    monkeypatch.setattr(utils, "get_compute_capability", capability)
    for current, family in [(0, "sm_100"), (1, "sm_103"), (0, "sm_100")]:
        monkeypatch.setattr(torch.cuda, "current_device", lambda index=current: index)
        assert fp(arch=torch.device("cuda")) == fp(arch=family)


def test_default_architecture_is_the_current_device(cudnn_fe):
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="needs arch="):
            bi.fingerprint("rmsnorm", hidden=4096, dtype=BF16)
        return
    from flashinfer.gemm.batch_invariant.heuristic import FAMILY_OF_CC

    if torch.cuda.get_device_capability() in FAMILY_OF_CC:
        assert bi.fingerprint("rmsnorm", hidden=4096, dtype=BF16) == fp(
            arch=torch.device("cuda")
        )
    else:
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="not a part of the mode"
        ):
            bi.fingerprint("rmsnorm", hidden=4096, dtype=BF16)
