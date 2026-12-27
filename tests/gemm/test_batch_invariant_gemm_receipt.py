# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The receipts of the batch-invariant GEMMs that cuDNN's plan serves (``mm_bf16``, ``mm_tf32``, ``bmm_fp8``,
``gemm_fp8_nt_groupwise``, ``mm_mxfp8``, ``mm_fp4``, ``mm_mxfp8_mxfp4``): ``gemm-cudnn-<tag>-sm<cc>-<digest>``, the rule
of the cuDNN attention class. The bits come from the plan cuDNN selects, so the cuDNN-FE version and the architecture
enter the receipt; M does not."""

import sys
import types

import pytest
import torch

from flashinfer import batch_invariant as bi

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
BF16, F16 = torch.bfloat16, torch.float16

#: op -> (its non-shape dimensions, the receipt tag they give, the class name)
CASES = {
    "mm_bf16": ({}, "bf16", "gemm.bf16"),
    "bmm_fp8": ({"dtype": E4, "out_dtype": BF16}, "e4m3-bf16", "gemm.fp8"),
    "mm_mxfp8": ({"out_dtype": BF16}, "mxfp8-bf16", "gemm.mxfp8"),
    "mm_fp4": ({"out_dtype": BF16}, "nvfp4-bf16", "gemm.fp4"),
    "mm_mxfp8_mxfp4": ({"out_dtype": BF16}, "mxfp4w8a-bf16", "gemm.mxfp4w8a"),
    "mm_tf32": ({}, "tf32-f32", "gemm.tf32"),
}


@pytest.fixture
def cudnn_fe(monkeypatch):
    """A cuDNN Frontend that meets the receipt's requirement. The receipt reads only the version and the BATCH_INVARIANT
    note, so a stand-in keeps these tests free of the installed release."""
    fe = types.SimpleNamespace(
        __version__="1.36.0",
        numerical_note=types.SimpleNamespace(BATCH_INVARIANT=object()),
    )
    monkeypatch.setitem(sys.modules, "cudnn", fe)
    return fe


@pytest.mark.parametrize("op", CASES)
def test_receipt_names_the_cudnn_plan(op, cudnn_fe, monkeypatch):
    dims, tag, cls = CASES[op]

    def fp(**kw):
        return bi.fingerprint(
            op, **{"N": 4096, "K": 4096, **dims, "arch": "sm_100", **kw}
        )

    f = fp()
    assert f.startswith(f"gemm-cudnn-{tag}-sm100-") and f == fp(arch=(10, 0))
    assert bi.class_name(op) == cls
    # the weight shape and the architecture are dimensions
    shapes = {
        fp(N=N, K=K, arch=arch)
        for N in (2048, 4096)
        for K in (4096, 8192)
        for arch in ("sm_100", "sm_103", "sm_107")
    }
    assert len(shapes) == 12
    # M is not a dimension; a missing format or an unknown architecture is refused
    with pytest.raises(TypeError):
        fp(M=16)
    if dims:
        with pytest.raises(TypeError):
            bi.fingerprint(op, N=4096, K=4096, arch="sm_100")
    with pytest.raises(ValueError):
        fp(arch="sm_80")
    # SM90 runs only the per-tensor fp8 class, with bits of its own
    if op == "bmm_fp8":
        sm90 = fp(arch="sm_90")
        assert sm90.startswith(f"gemm-cudnn-{tag}-sm90-") and sm90 == fp(arch=(9, 0))
        assert sm90 not in shapes
    else:
        with pytest.raises(ValueError):
            fp(arch="sm_90")
        with pytest.raises(ValueError):
            fp(arch=(9, 0))
    # another cuDNN-FE build, or another CuTe DSL compiler under it, may give other bits: its receipt differs
    with monkeypatch.context() as m:
        m.setattr(bi, "_dist_version", lambda name: "0.0.0+receipt-test")
        assert fp() != f
    monkeypatch.setattr(cudnn_fe, "__version__", "1.36.0+receipt-test")
    assert fp() != f


#: the ops whose operators need nvidia-cudnn-frontend >= 1.36; the other cuDNN GEMMs need only the BATCH_INVARIANT note
NEEDS_FE_1_36 = ("mm_tf32", "bmm_fp8", "gemm_fp8_nt_groupwise")


@pytest.mark.parametrize("op", [*CASES, "gemm_fp8_nt_groupwise"])
def test_receipt_requires_what_the_operator_requires(op, cudnn_fe, monkeypatch):
    from flashinfer.batch_invariant.support import CUDNN_FRONTEND_MIN_VERSION_CLASSES

    if op in CASES:
        dims = {"N": 4096, "K": 4096, **CASES[op][0]}
    else:
        dims = {"K": 7168, "out_dtype": BF16}
    versioned = op in NEEDS_FE_1_36
    assert (bi.class_name(op) in CUDNN_FRONTEND_MIN_VERSION_CLASSES) == versioned
    f = bi.fingerprint(op, **dims, arch="sm_100")
    # a 1.35 release that carries the note: a receipt (of its own version) unless the operator needs 1.36
    monkeypatch.setattr(cudnn_fe, "__version__", "1.35.1")
    if versioned:
        with pytest.raises(bi.BatchInvariantUnsupportedError, match=r">= 1\.36"):
            bi.fingerprint(op, **dims, arch="sm_100")
    else:
        assert bi.fingerprint(op, **dims, arch="sm_100") not in ("", f)
    monkeypatch.setitem(sys.modules, "cudnn", None)  # no cuDNN Frontend installed
    with pytest.raises(
        bi.BatchInvariantUnsupportedError,
        match=r">= 1\.36" if versioned else r">= 1\.34",
    ):
        bi.fingerprint(op, **dims, arch="sm_100")


def test_formats_and_bias_are_dimensions(cudnn_fe):
    fp = bi.fingerprint
    fp8 = {
        fp("bmm_fp8", N=4096, K=4096, dtype=dt, out_dtype=od, arch="sm_100")
        for dt in (E4, E5, "e4m3", "e5m2")
        for od in (BF16, F16, "bf16", "f16")
    }
    assert len(fp8) == 4
    with pytest.raises(ValueError):
        fp("bmm_fp8", N=4096, K=4096, dtype=BF16, out_dtype=BF16, arch="sm_100")
    fp4 = {
        fp("mm_fp4", N=4096, K=4096, out_dtype=od, use_nvfp4=nv, arch="sm_100")
        for od in (BF16, F16)
        for nv in (True, False)
    }
    assert len(fp4) == 4
    assert fp(
        "mm_fp4", N=4096, K=4096, out_dtype=BF16, use_nvfp4=False, arch="sm_100"
    ).startswith("gemm-cudnn-mxfp4-bf16-sm100-")
    for op in ("mm_mxfp8", "mm_fp4", "mm_mxfp8_mxfp4"):
        with pytest.raises(ValueError):
            fp(op, N=4096, K=4096, out_dtype=torch.float32, arch="sm_100")
    biased = fp("mm_bf16", N=4096, K=4096, bias=True, arch="sm_100")
    assert biased.startswith("gemm-cudnn-bf16-bias-sm100-")
    assert fp("mm_bf16", N=4096, K=4096, bias=False, arch="sm_100") != biased
    # the mixed operator's contract on the weight shape still holds
    with pytest.raises(ValueError):
        fp("mm_mxfp8_mxfp4", N=4096, K=4096 + 32, out_dtype=BF16, arch="sm_100")
    with pytest.raises(ValueError):
        fp("mm_mxfp8_mxfp4", N=4100, K=4096, out_dtype=BF16, arch="sm_100")
    # the fp8 block-scale class: K and the output dtype are its dimensions, N is not (no split variant)
    g = fp("gemm_fp8_nt_groupwise", K=7168, out_dtype=BF16, arch="sm_100")
    assert g.startswith("gemm-cudnn-e4m3-kblock128-bf16-sm100-")
    assert bi.class_name("gemm_fp8_nt_groupwise") == "gemm.e4m3.kblock128"
    assert g != fp("gemm_fp8_nt_groupwise", K=7168, out_dtype=F16, arch="sm_100")
    assert g != fp("gemm_fp8_nt_groupwise", K=7168 + 128, out_dtype=BF16, arch="sm_100")
    assert g != fp("gemm_fp8_nt_groupwise", K=7168, out_dtype=BF16, arch="sm_103")
    with pytest.raises(TypeError):
        fp("gemm_fp8_nt_groupwise", N=4096, K=7168, out_dtype=BF16, arch="sm_100")
    for bad in ({"K": 7168 + 64}, {"out_dtype": torch.float32}, {"arch": "sm_90"}):
        with pytest.raises(ValueError):
            fp(
                "gemm_fp8_nt_groupwise",
                **{"K": 7168, "out_dtype": BF16, "arch": "sm_100", **bad},
            )
    # the fp32-weight class: the output dtype is a dimension (fp32 by default), the activation dtype is not
    tf32 = {
        fp("mm_tf32", N=4096, K=4096, out_dtype=od, arch="sm_100")
        for od in (torch.float32, BF16, "f32", "bf16")
    }
    assert len(tf32) == 2
    assert fp("mm_tf32", N=4096, K=4096, arch="sm_100") == fp(
        "mm_tf32", N=4096, K=4096, out_dtype=torch.float32, arch="sm_100"
    )
    assert fp("mm_tf32", N=4096, K=4096, out_dtype=BF16, arch="sm_100").startswith(
        "gemm-cudnn-tf32-bf16-sm100-"
    )
    for bad in ({"out_dtype": F16}, {"N": 4100}, {"K": 4100}, {"arch": "sm_90"}):
        with pytest.raises(ValueError):
            fp("mm_tf32", **{"N": 4096, "K": 4096, "arch": "sm_100", **bad})


@pytest.mark.parametrize("op", CASES)
def test_unindexed_cuda_follows_device_changes(op, cudnn_fe, monkeypatch):
    from functools import cache

    from flashinfer import utils

    @cache
    def capability(device):
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        return [(10, 0), (10, 3)][index]

    monkeypatch.setattr(utils, "get_compute_capability", capability)
    dims, _, _ = CASES[op]
    for current, family in [(0, "sm_100"), (1, "sm_103"), (0, "sm_100")]:
        monkeypatch.setattr(torch.cuda, "current_device", lambda index=current: index)
        actual = bi.fingerprint(op, N=4096, K=4096, arch=torch.device("cuda"), **dims)
        assert actual == bi.fingerprint(op, N=4096, K=4096, arch=family, **dims)


def test_default_architecture_is_the_current_device(cudnn_fe):
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="needs arch="):
            bi.fingerprint("mm_bf16", N=4096, K=4096)
        return
    from flashinfer.gemm.batch_invariant.heuristic import FAMILY_OF_CC

    if torch.cuda.get_device_capability() in FAMILY_OF_CC:
        for op, (dims, _, _) in CASES.items():
            assert bi.fingerprint(op, N=4096, K=4096, **dims) == bi.fingerprint(
                op, N=4096, K=4096, **dims, arch=torch.device("cuda")
            )
    elif torch.cuda.get_device_capability() == (9, 0):
        dims = CASES["bmm_fp8"][0]
        assert bi.fingerprint("bmm_fp8", N=4096, K=4096, **dims) == bi.fingerprint(
            "bmm_fp8", N=4096, K=4096, **dims, arch="sm_90"
        )
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="not a part of the mode"
        ):
            bi.fingerprint("mm_bf16", N=4096, K=4096)
    else:
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="not a part of the mode"
        ):
            bi.fingerprint("mm_bf16", N=4096, K=4096)
