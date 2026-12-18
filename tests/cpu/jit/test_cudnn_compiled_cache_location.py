# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer keeps cuDNN-FE's compiled-kernel cache under its own cache directory,
and never overrides a location the user chose."""

import pytest
import torch

from flashinfer import utils
from flashinfer.jit import env as jit_env

compiled_cache = pytest.importorskip("cudnn.frost.compiled_cache")


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(compiled_cache, "set_cache_dir", seen.append)
    monkeypatch.setattr(compiled_cache, "_dir_override", None, raising=False)
    utils._configure_cudnn_compiled_cache.cache_clear()
    yield seen
    utils._configure_cudnn_compiled_cache.cache_clear()


def test_unset_points_the_cache_under_flashinfer_cache_dir(monkeypatch, calls):
    monkeypatch.delenv("CUDNN_FRONTEND_COMPILED_CACHE", raising=False)
    path = utils._configure_cudnn_compiled_cache()
    expected = jit_env.FLASHINFER_CACHE_DIR / "cudnn_frontend" / "compiled_plans"
    assert path == str(expected)
    assert calls == [expected]
    utils._configure_cudnn_compiled_cache()
    assert len(calls) == 1


def test_batch_invariant_gemm_configures_cache_without_a_handle(monkeypatch, calls):
    from flashinfer.gemm import gemm_base

    monkeypatch.delenv("CUDNN_FRONTEND_COMPILED_CACHE", raising=False)
    assert gemm_base._cudnn_graph_handle(torch.device("cuda:0"), True) is None
    assert calls == [jit_env.FLASHINFER_CACHE_DIR / "cudnn_frontend" / "compiled_plans"]


def test_batch_invariant_w4a16_moe_configures_cache_without_a_handle(
    monkeypatch, calls
):
    pytest.importorskip(
        "cudnn.moe.batch_invariant.api_w4a16", exc_type=ModuleNotFoundError
    )
    from flashinfer.fused_moe.batch_invariant import runner_w4a16

    monkeypatch.delenv("CUDNN_FRONTEND_COMPILED_CACHE", raising=False)
    runner_w4a16._load_cudnn()
    assert calls == [jit_env.FLASHINFER_CACHE_DIR / "cudnn_frontend" / "compiled_plans"]


def test_a_user_location_is_never_overridden(monkeypatch, calls, tmp_path):
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    assert utils._configure_cudnn_compiled_cache() is None
    assert calls == []


def test_a_set_cache_dir_choice_is_never_overridden(monkeypatch, calls, tmp_path):
    monkeypatch.delenv("CUDNN_FRONTEND_COMPILED_CACHE", raising=False)
    monkeypatch.setattr(compiled_cache, "_dir_override", tmp_path)
    assert utils._configure_cudnn_compiled_cache() is None
    assert calls == []
