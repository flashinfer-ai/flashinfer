# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shape eligibility of the mm_bf16 cute-dsl backend; no GPU execution."""

import pytest
import torch

import flashinfer
from flashinfer.gemm.gemm_base import _cute_dsl_mm_bf16_requirement


@pytest.fixture
def sm100_with_cute_dsl(monkeypatch):
    """Report an SM100 device with the CuTe DSL installed."""
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr("flashinfer.gemm.gemm_base.is_sm100a_supported", lambda _: True)
    monkeypatch.setattr(
        "flashinfer.cute_dsl.availability.is_cute_dsl_available", lambda: True
    )


def _operands(m, k, n=10240):
    a = torch.empty((m, k), dtype=torch.bfloat16)
    b = torch.empty((n, k), dtype=torch.bfloat16)
    return a, b.T


@pytest.mark.cpu_only
@pytest.mark.parametrize("m,k", [(1, 320), (32, 320), (8, 0), (8, 192)])
def test_low_m_rejects_k_not_divisible_by_128(sm100_with_cute_dsl, m, k):
    """M <= 32 rejects K % 128 != 0 with a ValueError that names K."""
    a, b = _operands(m, k)
    with pytest.raises(
        ValueError,
        match=rf"requires K to be a positive multiple of 128 for M <= 32, got K={k}\.",
    ):
        flashinfer.mm_bf16(a, b, backend="cute-dsl")


@pytest.mark.cpu_only
def test_m_above_32_accepts_k_not_divisible_by_128(sm100_with_cute_dsl):
    """Under backend="auto", K is not checked above M = 32."""
    a, b = _operands(33, 320)
    assert _cute_dsl_mm_bf16_requirement(a, b, backend="auto")


def test_mm_fp4_precompile_worker_persists_loadable_kernel():
    """Require an SM100 GPU, CuTe DSL/CUDA toolchain, and writable disk cache.

    Persist a real 128x128x256 NVFP4-to-BF16 tactic through the worker,
    then require the parent to load it without invoking its compile callback.
    """
    import uuid

    if not torch.cuda.is_available():
        pytest.skip("Requires an SM100 CUDA GPU")
    device_index = torch.cuda.current_device()
    if torch.cuda.get_device_capability(device_index) != (10, 0):
        pytest.skip("Requires an SM100 CUDA GPU")
    pytest.importorskip("cutlass.cute", reason="Requires nvidia-cutlass-dsl")
    pytest.importorskip("tvm_ffi", reason="Requires TVM-FFI kernel persistence")

    from flashinfer.cute_dsl.utils import get_max_active_clusters
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.jit.cute_dsl_core import (
        JitSpecCuteDsl,
        _hash_source_files,
        build_and_load_cute_dsl_kernel,
        cute_dsl_cache_disabled,
    )

    if cute_dsl_cache_disabled():
        pytest.skip("Requires the on-disk CuTe DSL kernel cache to be enabled")

    tactic = ((128, 128), (1, 1), False, False, "sm100", None)
    cache_key = gemm_mm_fp4_cute_dsl._mm_fp4_cache_key(
        16, tactic, False, torch.bfloat16, l2_policy="b_ef"
    )
    max_active_clusters = get_max_active_clusters(1)
    disk_name = gemm_mm_fp4_cute_dsl._blockscaled_kernel_disk_name(
        cache_key, 1, max_active_clusters
    )
    kernel_name = f"{disk_name}_worker_test_{uuid.uuid4().hex}"
    key_files = gemm_mm_fp4_cute_dsl._blockscaled_gemm_cache_key_files()
    source_hash = _hash_source_files(tuple(key_files))

    def unexpected_parent_compile():
        pytest.fail("The parent must load the kernel persisted by the worker")

    assert not JitSpecCuteDsl(
        "mm_fp4", kernel_name, unexpected_parent_compile, source_hash
    ).is_compiled

    result = gemm_mm_fp4_cute_dsl._mm_fp4_precompile_worker(
        {
            "kernel_name": kernel_name,
            "device_index": device_index,
            "cache_key": cache_key,
            "sf_m": 1,
            "sf_n": 1,
            "sf_k": 4,
            "batch_size": 1,
            "max_active_clusters": max_active_clusters,
            "key_files": key_files,
        }
    )
    assert result == (kernel_name, None)
    assert JitSpecCuteDsl(
        "mm_fp4", kernel_name, unexpected_parent_compile, source_hash
    ).is_compiled

    compiled_kernel = build_and_load_cute_dsl_kernel(
        "mm_fp4",
        kernel_name,
        unexpected_parent_compile,
        extra_key_files=key_files,
    )
    assert callable(compiled_kernel)

