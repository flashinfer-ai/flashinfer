# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The receipts of the batch-invariant GEMMs that cuDNN's plan serves (``mm_bf16``, ``bmm_fp8``, ``mm_mxfp8``,
``mm_fp4``, ``mm_mxfp8_mxfp4``): ``gemm-cudnn-<tag>-sm<cc>-<digest>``, the rule of the cuDNN attention class. The bits
come from the plan cuDNN selects, so the cuDNN-FE version and the architecture enter the receipt; M does not."""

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
}


@pytest.fixture
def cudnn_fe():
    cudnn = pytest.importorskip("cudnn")
    if not hasattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"):
        pytest.skip(f"cuDNN Frontend {cudnn.__version__} lacks BATCH_INVARIANT")
    return cudnn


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
        fp(arch="sm_90")
    # another cuDNN-FE build, or another CuTe DSL compiler under it, may give other bits: its receipt differs
    with monkeypatch.context() as m:
        m.setattr(bi, "_dist_version", lambda name: "0.0.0+receipt-test")
        assert fp() != f
    monkeypatch.setattr(cudnn_fe, "__version__", "0.0.0+receipt-test")
    assert fp() != f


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
    # the fp8 block-scale class stays FlashInfer's kernel and keeps its specification's receipt
    assert fp("gemm_fp8_nt_groupwise", K=7168, out_dtype=BF16).startswith(
        "gemm-e4m3-kblock128-"
    )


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
    else:
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="not a part of the mode"
        ):
            bi.fingerprint("mm_bf16", N=4096, K=4096)
