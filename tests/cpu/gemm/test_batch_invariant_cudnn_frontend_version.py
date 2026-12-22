# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The cuDNN Frontend version gate of the batch-invariant GEMMs, without a device. The classes of ``mm_tf32``,
``bmm_fp8`` (and its 2-D entry) and ``gemm_fp8_nt_groupwise`` need ``nvidia-cudnn-frontend >= 1.36``: below it they raise
:class:`BatchInvariantUnsupportedError` before reading their inputs, even when the older release carries the
BATCH_INVARIANT note. The other cuDNN classes need only the note, so a 1.35 release reaches their input checks."""

import types

import pytest
import torch

from flashinfer.batch_invariant import BatchInvariantUnsupportedError
from flashinfer.batch_invariant.support import require_cudnn_frontend

pytestmark = pytest.mark.cpu_only

REQUIREMENT = r"nvidia-cudnn-frontend >= 1\.36"
E4 = torch.float8_e4m3fn


def _frontend(version):
    fe = types.SimpleNamespace(
        numerical_note=types.SimpleNamespace(BATCH_INVARIANT=object())
    )
    if version is not None:
        fe.__version__ = version
    return fe


@pytest.mark.parametrize(
    "version",
    [
        "1.36.0",
        "1.36.0.dev20261201",
        "1.36.0rc1",
        "1.36.1+g1a68a7d",
        "1.37.0",
        "1.100.0",
        "2.0.0",
    ],
)
def test_releases_from_1_36_pass(version):
    require_cudnn_frontend("gemm.tf32", _frontend(version))


@pytest.mark.parametrize(
    "version", ["1.35.1", "1.35.0.post1", "1.9.0", "0.36.0", "unknown", 136, None]
)
def test_older_or_unknown_releases_raise(version):
    with pytest.raises(BatchInvariantUnsupportedError, match=REQUIREMENT):
        require_cudnn_frontend("gemm.tf32", _frontend(version))


def test_a_missing_frontend_raises():
    with pytest.raises(BatchInvariantUnsupportedError, match=REQUIREMENT):
        require_cudnn_frontend("gemm.tf32", None)


def _zeros(*shape, dtype=torch.float32):
    return torch.zeros(*shape).to(dtype)


#: class -> a call of its API entry on CPU inputs: the gate must refuse it before any input check
NEEDS_1_36 = {
    "gemm.tf32": lambda api: api.mm_tf32_batch_invariant(_zeros(4, 64), _zeros(64, 64)),
    "gemm.fp8 (mm)": lambda api: api.mm_fp8_batch_invariant(
        _zeros(4, 64, dtype=E4), _zeros(64, 64, dtype=E4), _zeros(1), _zeros(1)
    ),
    "gemm.fp8 (bmm)": lambda api: api.bmm_fp8_batch_invariant(
        _zeros(2, 4, 64, dtype=E4),
        _zeros(2, 64, 64, dtype=E4),
        _zeros(1),
        _zeros(1),
        torch.bfloat16,
    ),
    "gemm.e4m3.kblock128": lambda api: api.gemm_fp8_nt_groupwise_batch_invariant(
        _zeros(4, 128, dtype=E4),
        _zeros(64, 128, dtype=E4),
        _zeros(4, 1),
        _zeros(1, 1),
    ),
}


def _public_mm_mxfp8_mxfp4(api):
    import flashinfer

    # both values of batch_invariant run this class; the default call must not need 1.36
    return flashinfer.mm_mxfp8_mxfp4(
        _zeros(4, 64, dtype=E4),
        _zeros(32, 64, dtype=torch.uint8),
        _zeros(512, dtype=torch.uint8),
        _zeros(512, dtype=torch.uint8),
    )


#: class -> a call of its API entry on CPU inputs: a 1.35 release with the note passes the gate, so the call reaches its
#: device check
NEEDS_THE_NOTE = {
    "gemm.bf16": lambda api: api.mm_bf16_batch_invariant(
        _zeros(4, 64, dtype=torch.bfloat16), _zeros(64, 64, dtype=torch.bfloat16)
    ),
    "gemm.mxfp8": lambda api: api.mm_mxfp8_batch_invariant(
        _zeros(4, 64, dtype=E4),
        _zeros(64, 64, dtype=E4),
        _zeros(512, dtype=torch.uint8),
        _zeros(512, dtype=torch.uint8),
    ),
    "gemm.fp4": lambda api: api.mm_fp4_batch_invariant(
        _zeros(4, 32, dtype=torch.uint8),
        _zeros(32, 64, dtype=torch.uint8),
        _zeros(512, dtype=torch.uint8),
        _zeros(512, dtype=torch.uint8),
    ),
    "gemm.mxfp4w8a": lambda api: api.mm_mxfp8_mxfp4_batch_invariant(
        _zeros(4, 64, dtype=E4),
        _zeros(32, 64, dtype=torch.uint8),
        _zeros(512, dtype=torch.uint8),
        _zeros(512, dtype=torch.uint8),
    ),
    "gemm.mxfp4w8a (public, flag omitted)": _public_mm_mxfp8_mxfp4,
}


@pytest.fixture
def frontend_1_35(monkeypatch):
    """The GEMM module's cuDNN Frontend replaced by a 1.35 release that already carries the BATCH_INVARIANT note."""
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(gemm_base, "cudnn", _frontend("1.35.1"), raising=False)
    return gemm_base


@pytest.mark.parametrize("entry", NEEDS_1_36)
def test_entries_needing_1_36_refuse_an_older_frontend(entry, frontend_1_35):
    from flashinfer.gemm.batch_invariant import api

    with pytest.raises(BatchInvariantUnsupportedError, match=REQUIREMENT):
        NEEDS_1_36[entry](api)


@pytest.mark.parametrize("entry", NEEDS_THE_NOTE)
def test_other_entries_take_an_older_frontend_with_the_note(entry, frontend_1_35):
    from flashinfer.gemm.batch_invariant import api

    with pytest.raises(BatchInvariantUnsupportedError, match="device cpu"):
        NEEDS_THE_NOTE[entry](api)


def test_public_mm_tf32_refuses_an_older_frontend(frontend_1_35):
    import flashinfer

    a, b = _zeros(4, 64), _zeros(64, 64)
    with pytest.raises(BatchInvariantUnsupportedError, match=REQUIREMENT):
        flashinfer.mm_tf32(a, b, backend="auto", batch_invariant=True)
