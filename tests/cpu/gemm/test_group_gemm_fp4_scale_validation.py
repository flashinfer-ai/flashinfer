# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flashinfer.utils
from flashinfer.gemm import gemm_base


pytestmark = pytest.mark.cpu_only


class _FakeDeviceTensor(torch.Tensor):
    _fake_device: torch.device

    @staticmethod
    def __new__(cls, shape, dtype=torch.uint8, device="cuda:0"):
        base = torch.empty(tuple(shape), dtype=dtype, device="meta")
        t = torch.Tensor._make_subclass(cls, base, require_grad=False)
        t._fake_device = torch.device(device)
        return t

    @property
    def device(self):  # type: ignore[override]
        return self._fake_device


def _fake(shape, dtype=torch.uint8, device="cuda:0"):
    return _FakeDeviceTensor(shape, dtype=dtype, device=device)


def _patch_capability(monkeypatch, cc=(12, 0)):
    def _get_compute_capability(device):
        return cc

    monkeypatch.setattr(
        flashinfer.utils, "get_compute_capability", _get_compute_capability
    )
    monkeypatch.setattr(gemm_base, "get_compute_capability", _get_compute_capability)
    monkeypatch.setattr(gemm_base, "is_sm12x_supported", lambda device: cc[0] == 12)
    monkeypatch.setattr(
        flashinfer.utils, "version_at_least", lambda *args, **kwargs: True
    )


def _mxfp4_inputs(
    cum_m,
    n,
    k,
    num_groups,
    a_scale_rows,
    b_scale_rows=None,
    b_scale_groups=None,
    sf_k=None,
    dtype_a=torch.float8_e4m3fn,
    device="cuda:0",
):
    if b_scale_rows is None:
        b_scale_rows = ((n + 127) // 128) * 128
    if b_scale_groups is None:
        b_scale_groups = num_groups
    if sf_k is None:
        sf_k = k // 32
    a = _fake((cum_m, k), dtype=dtype_a, device=device)
    b = _fake((num_groups, n, k // 2), dtype=torch.uint8, device=device)
    a_scale = _fake((a_scale_rows, sf_k), dtype=torch.uint8, device=device)
    b_scale = _fake(
        (b_scale_groups, b_scale_rows, sf_k), dtype=torch.uint8, device=device
    )
    m_indptr = _fake((num_groups + 1,), dtype=torch.int32, device=device)
    return a, b, a_scale, b_scale, m_indptr


def _nvfp4_inputs(
    cum_m,
    n,
    k,
    num_groups,
    a_scale_rows,
    b_scale_rows=None,
    b_scale_groups=None,
    sf_k=None,
    device="cuda:0",
):
    if b_scale_rows is None:
        b_scale_rows = ((n + 127) // 128) * 128
    if b_scale_groups is None:
        b_scale_groups = num_groups
    if sf_k is None:
        sf_k = k // 16
    a = _fake((cum_m, k // 2), dtype=torch.uint8, device=device)
    b = _fake((num_groups, n, k // 2), dtype=torch.uint8, device=device)
    a_scale = _fake((a_scale_rows, sf_k), dtype=torch.uint8, device=device)
    b_scale = _fake(
        (b_scale_groups, b_scale_rows, sf_k), dtype=torch.uint8, device=device
    )
    m_indptr = _fake((num_groups + 1,), dtype=torch.int32, device=device)
    return a, b, a_scale, b_scale, m_indptr


def _raw(fn):
    return getattr(fn, "__wrapped__", fn)


@pytest.mark.parametrize("cc", [(10, 0), (12, 0), (8, 0)])
@pytest.mark.parametrize(
    "api",
    [
        gemm_base.group_gemm_mxfp4_nt_groupwise,
        gemm_base.group_gemm_mxfp8_mxfp4_nt_groupwise,
    ],
)
@pytest.mark.parametrize("a_scale_rows", [384, 512])
def test_issue_11536_mxfp4_rejects_undersized_a_scale(
    monkeypatch, cc, api, a_scale_rows
):
    _patch_capability(monkeypatch, cc)
    a, b, a_scale, b_scale, m_indptr = _mxfp4_inputs(
        cum_m=384,
        n=128,
        k=128,
        num_groups=3,
        a_scale_rows=a_scale_rows,
        sf_k=4,
    )
    with pytest.raises(
        ValueError,
        match="a_scale must have at least 640 rows, but got " + str(a_scale_rows),
    ):
        api(a, b, a_scale, b_scale, m_indptr)


@pytest.mark.parametrize("cc", [(10, 0), (12, 0), (8, 0)])
def test_mxfp4_accepts_cuda_graph_safe_a_scale(monkeypatch, cc):
    _patch_capability(monkeypatch, cc)
    args = _mxfp4_inputs(
        cum_m=384,
        n=128,
        k=128,
        num_groups=3,
        a_scale_rows=640,
        sf_k=4,
    )
    assert _raw(gemm_base._check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size)(
        *args
    )


@pytest.mark.parametrize("a_scale_rows", [384, 512])
def test_nvfp4_rejects_undersized_a_scale(monkeypatch, a_scale_rows):
    _patch_capability(monkeypatch, (12, 0))
    a, b, a_scale, b_scale, m_indptr = _nvfp4_inputs(
        cum_m=384,
        n=128,
        k=128,
        num_groups=3,
        a_scale_rows=a_scale_rows,
        sf_k=8,
    )
    with pytest.raises(
        ValueError,
        match="a_scale must have at least 640 rows, but got " + str(a_scale_rows),
    ):
        gemm_base.group_gemm_nvfp4_nt_groupwise(a, b, a_scale, b_scale, m_indptr)


def test_nvfp4_accepts_cuda_graph_safe_a_scale(monkeypatch):
    _patch_capability(monkeypatch, (12, 0))
    args = _nvfp4_inputs(
        cum_m=384,
        n=128,
        k=128,
        num_groups=3,
        a_scale_rows=640,
        sf_k=8,
    )
    assert _raw(gemm_base._check_group_gemm_nvfp4_nt_groupwise_problem_size)(*args)


@pytest.mark.parametrize(
    "checker,inputs_factory,sf_k",
    [
        (
            gemm_base._check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size,
            _mxfp4_inputs,
            4,
        ),
        (
            gemm_base._check_group_gemm_nvfp4_nt_groupwise_problem_size,
            _nvfp4_inputs,
            8,
        ),
    ],
)
def test_b_scale_and_a_scale_shape_validation(
    monkeypatch, checker, inputs_factory, sf_k
):
    _patch_capability(monkeypatch, (12, 0))
    raw = _raw(checker)

    for bad_b_scale_rows in (64, 256):
        a, b, a_scale, b_scale, m_indptr = inputs_factory(
            cum_m=256,
            n=64,
            k=128,
            num_groups=2,
            a_scale_rows=384,
            b_scale_rows=bad_b_scale_rows,
            sf_k=sf_k,
        )
        with pytest.raises(ValueError, match=r"b_scale.shape\[1\] must equal 128"):
            raw(a, b, a_scale, b_scale, m_indptr)

    a, b, a_scale, b_scale, m_indptr = inputs_factory(
        cum_m=256,
        n=64,
        k=128,
        num_groups=2,
        a_scale_rows=384,
        b_scale_rows=128,
        sf_k=sf_k,
    )
    assert raw(a, b, a_scale, b_scale, m_indptr)

    a, b, a_scale, b_scale, m_indptr = inputs_factory(
        cum_m=256,
        n=64,
        k=128,
        num_groups=2,
        a_scale_rows=384,
        b_scale_rows=128,
        b_scale_groups=1,
        sf_k=sf_k,
    )
    with pytest.raises(ValueError, match=r"b_scale.shape\[0\] must equal"):
        raw(a, b, a_scale, b_scale, m_indptr)

    a, b, a_scale, b_scale, m_indptr = inputs_factory(
        cum_m=256,
        n=64,
        k=128,
        num_groups=2,
        a_scale_rows=384,
        b_scale_rows=128,
        sf_k=sf_k + 1,
    )
    with pytest.raises(ValueError, match=r"a_scale.shape\[1\] must equal"):
        raw(a, b, a_scale, b_scale, m_indptr)

    a, b, a_scale, b_scale, m_indptr = inputs_factory(
        cum_m=256,
        n=64,
        k=128,
        num_groups=2,
        a_scale_rows=384,
        b_scale_rows=128,
        sf_k=sf_k,
    )
    b_scale = _fake((2, 128, sf_k + 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match=r"b_scale.shape\[2\] must equal"):
        raw(a, b, a_scale, b_scale, m_indptr)


@pytest.mark.parametrize(
    "checker,inputs_factory,sf_k",
    [
        (
            gemm_base._check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size,
            _mxfp4_inputs,
            4,
        ),
        (
            gemm_base._check_group_gemm_nvfp4_nt_groupwise_problem_size,
            _nvfp4_inputs,
            8,
        ),
    ],
)
def test_rank_and_m_indptr_validation(monkeypatch, checker, inputs_factory, sf_k):
    _patch_capability(monkeypatch, (12, 0))
    raw = _raw(checker)
    base = inputs_factory(
        cum_m=256,
        n=128,
        k=128,
        num_groups=2,
        a_scale_rows=384,
        sf_k=sf_k,
    )
    a, b, a_scale, b_scale, m_indptr = base

    with pytest.raises(ValueError, match=r"a must be a 2D tensor"):
        raw(_fake((2, 256, 128), dtype=a.dtype), b, a_scale, b_scale, m_indptr)
    with pytest.raises(ValueError, match=r"a_scale must be a 2D tensor"):
        raw(a, b, _fake((384,), dtype=torch.uint8), b_scale, m_indptr)
    with pytest.raises(ValueError, match=r"b must be a 3D tensor"):
        raw(a, _fake((2, 128), dtype=torch.uint8), a_scale, b_scale, m_indptr)
    with pytest.raises(ValueError, match=r"b_scale must be a 3D tensor"):
        raw(a, b, a_scale, _fake((2, 128), dtype=torch.uint8), m_indptr)
    with pytest.raises(ValueError, match=r"m_indptr must be a non-empty 1D tensor"):
        raw(a, b, a_scale, b_scale, _fake((2, 2), dtype=torch.int32))
    with pytest.raises(ValueError, match=r"m_indptr must be a non-empty 1D tensor"):
        raw(a, b, a_scale, b_scale, _fake((0,), dtype=torch.int32))


@pytest.mark.parametrize(
    "checker,inputs_factory,sf_k",
    [
        (
            gemm_base._check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size,
            _mxfp4_inputs,
            4,
        ),
        (
            gemm_base._check_group_gemm_nvfp4_nt_groupwise_problem_size,
            _nvfp4_inputs,
            8,
        ),
    ],
)
def test_device_validation_before_capability_query(
    monkeypatch, checker, inputs_factory, sf_k
):
    def _forbid_capability(device):
        raise AssertionError("get_compute_capability should not be queried")

    monkeypatch.setattr(flashinfer.utils, "get_compute_capability", _forbid_capability)
    monkeypatch.setattr(gemm_base, "get_compute_capability", _forbid_capability)
    raw = _raw(checker)
    a, b, a_scale, b_scale, m_indptr = inputs_factory(
        cum_m=256,
        n=128,
        k=128,
        num_groups=2,
        a_scale_rows=384,
        sf_k=sf_k,
    )

    with pytest.raises(ValueError, match="a must be a CUDA tensor"):
        raw(
            _fake(a.shape, dtype=a.dtype, device="cpu"),
            b,
            a_scale,
            b_scale,
            m_indptr,
        )
    with pytest.raises(ValueError, match="b must be on the same device as a"):
        raw(
            a,
            _fake(b.shape, dtype=b.dtype, device="cuda:1"),
            a_scale,
            b_scale,
            m_indptr,
        )
    with pytest.raises(ValueError, match="a_scale must be on the same device as a"):
        raw(
            a,
            b,
            _fake(a_scale.shape, dtype=a_scale.dtype, device="cuda:1"),
            b_scale,
            m_indptr,
        )
    with pytest.raises(ValueError, match="b_scale must be on the same device as a"):
        raw(
            a,
            b,
            a_scale,
            _fake(b_scale.shape, dtype=b_scale.dtype, device="cuda:1"),
            m_indptr,
        )
    with pytest.raises(ValueError, match="m_indptr must be on the same device as a"):
        raw(
            a,
            b,
            a_scale,
            b_scale,
            _fake(m_indptr.shape, dtype=m_indptr.dtype, device="cuda:1"),
        )
    with pytest.raises(ValueError, match="out must be on the same device as a"):
        raw(
            a,
            b,
            a_scale,
            b_scale,
            m_indptr,
            out=_fake((256, 128), dtype=torch.bfloat16, device="cuda:1"),
        )
    if inputs_factory is _nvfp4_inputs:
        with pytest.raises(ValueError, match="alpha must be on the same device as a"):
            raw(
                a,
                b,
                a_scale,
                b_scale,
                m_indptr,
                alpha=_fake((2,), dtype=torch.float32, device="cuda:1"),
            )


@pytest.mark.parametrize(
    "checker,inputs_factory,sf_k,sf_a_shape_a_dim",
    [
        (
            gemm_base._check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size,
            _mxfp4_inputs,
            4,
            128,
        ),
        (
            gemm_base._check_group_gemm_nvfp4_nt_groupwise_problem_size,
            _nvfp4_inputs,
            8,
            64,
        ),
    ],
)
def test_empty_batch_cases(
    monkeypatch, checker, inputs_factory, sf_k, sf_a_shape_a_dim
):
    _patch_capability(monkeypatch, (12, 0))
    raw = _raw(checker)

    args = inputs_factory(
        cum_m=0,
        n=128,
        k=128,
        num_groups=3,
        a_scale_rows=0,
        sf_k=sf_k,
    )
    assert raw(*args)

    dtype_a = torch.float8_e4m3fn if inputs_factory is _mxfp4_inputs else torch.uint8
    a = _fake((0, sf_a_shape_a_dim), dtype=dtype_a)
    b = _fake((0, 128, 64), dtype=torch.uint8)
    a_scale = _fake((0, sf_k), dtype=torch.uint8)
    b_scale = _fake((0, 128, sf_k), dtype=torch.uint8)
    m_indptr = _fake((1,), dtype=torch.int32)
    assert raw(a, b, a_scale, b_scale, m_indptr)

    def _forbid_workspace(*_args, **_kwargs):
        raise AssertionError("workspace buffer must not be allocated on empty batch")

    monkeypatch.setattr(gemm_base, "_get_stream_cache_buf", _forbid_workspace)
    api = (
        gemm_base.group_gemm_mxfp8_mxfp4_nt_groupwise
        if inputs_factory is _mxfp4_inputs
        else gemm_base.group_gemm_nvfp4_nt_groupwise
    )
    empty_out = _fake((0, 128), dtype=torch.bfloat16)
    assert api(*args, out=empty_out) is empty_out
    assert api(a, b, a_scale, b_scale, m_indptr, out=empty_out) is empty_out
