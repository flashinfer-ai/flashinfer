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

import functools
import weakref
from types import SimpleNamespace

import pytest
import torch

from flashinfer.autotuner import AutoTuner, autotune
from flashinfer.gemm import gemm_base
from flashinfer.gemm.gemm_base import CudnnPlanBuildInCaptureError, mm_fp4

pytestmark = pytest.mark.cpu_only


class _FakeGraph:
    def __init__(self, cache_m):
        self.cache_m = cache_m

    def get_execution_plan_count(self):
        return 1

    def get_engine_and_knobs_at_index(self, index):
        assert index == 0
        return 7, ()


def _reject_cute_dsl_arch(device):
    raise ValueError("CuTe DSL arch check disabled in this CPU test")


def _assert_warmup_builds(builds, cache_m, tuned):
    """Serving graphs use the bucket's cache_m; tuning adds only the shared
    all-plans graph (tactic 0) of the bucket's M tier, before any capture."""
    assert {m for m, tactic in builds if tactic != 0} == {cache_m}
    shared = next(
        (t for t in gemm_base._CUDNN_SHARED_CACHE_M_TIERS if cache_m <= t),
        gemm_base._OVERRIDE_SHAPE_CACHE_M,
    )
    assert {m for m, tactic in builds if tactic == 0} == ({shared} if tuned else set())


@pytest.fixture(
    params=[
        (129, 8193, torch.bfloat16, True, False),
        (129, 1023, torch.float16, False, True),
    ],
    ids=["nvfp4-untuned", "mxfp4-tuned"],
)
def sm121_fp4(request, monkeypatch):
    m, n, out_dtype, use_nvfp4, auto_tuning = request.param
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inputs, tactic, config, input_tensor_batches: 1.0,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (12, 1))
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _: (12, 1))
    monkeypatch.setattr(
        "flashinfer.jit.cpp_ext.get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(
        gemm_base, "get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(
        gemm_base,
        "cudnn",
        SimpleNamespace(
            backend_version=lambda: 92800,
            data_type=SimpleNamespace(FP4_E2M1=1, BFLOAT16=2, HALF=3),
        ),
        raising=False,
    )
    monkeypatch.setattr(gemm_base, "_ALLOW_CUDNN_PLAN_BUILD_IN_CAPTURE", False)
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: True)
    monkeypatch.setattr(
        gemm_base, "_cudnn_available_or_raise_for_backend", lambda _: True
    )
    monkeypatch.setattr(gemm_base, "_check_cudnn_fp4_availability", lambda: None)
    monkeypatch.setattr(gemm_base, "_check_cute_dsl_arch", _reject_cute_dsl_arch)
    # Keep auto on cuDNN even when CuTe DSL makes b12x eligible on SM121.
    # backend_requirement holds the original checkers from decoration time.
    for requirement in (
        gemm_base._cutlass_gemm_fp4_requirement,
        gemm_base._b12x_gemm_fp4_requirement,
    ):
        monkeypatch.setattr(
            requirement, "is_compute_capability_supported", lambda _: False
        )
    monkeypatch.setattr(
        gemm_base,
        "_get_stream_cache_buf",
        lambda *args: torch.empty(1, dtype=torch.uint8),
    )
    # Give each case its own runner cache and weak plan registry.
    monkeypatch.setattr(
        gemm_base,
        "_cudnn_gemm_fp4_runner",
        functools.lru_cache()(gemm_base._cudnn_gemm_fp4_runner.__wrapped__),
    )
    monkeypatch.setattr(
        gemm_base, "_cudnn_override_all_plans", weakref.WeakValueDictionary()
    )
    for attr in ("suitable_auto_backends", "dropped_experimental_backends"):
        monkeypatch.setattr(mm_fp4, attr, [], raising=False)

    attempts = []
    builds = []
    executions = []

    @functools.lru_cache()
    def build_graph(*, tactic, **kwargs):
        cache_m = kwargs["cache_m"]
        attempts.append((cache_m, tactic))
        gemm_base._check_cudnn_plan_build_not_capturing("GEMM")
        builds.append((cache_m, tactic))
        return _FakeGraph(cache_m)

    def execute_graph(graph, *args, tactic):
        executions.append((graph.cache_m, tactic))

    monkeypatch.setattr(
        gemm_base, "build_cudnn_gemm_fp4_graph_override_shape", build_graph
    )
    monkeypatch.setattr(
        gemm_base, "execute_cudnn_gemm_fp4_graph_override_shape", execute_graph
    )

    k = 256
    block_size = 16 if use_nvfp4 else 32

    # Scales in the 128x4 layout the quantizer returns and mm_fp4 reads: rows
    # padded to a multiple of 128 (k // block_size is already a multiple of 4).
    # Linear (m, k // block_size) scales at m = 129 are shorter than that layout,
    # so the storage check would skip cuDNN.
    def padded_rows(rows):
        return (rows + 127) // 128 * 128

    run = functools.partial(
        mm_fp4,
        torch.zeros((m, k // 2), dtype=torch.uint8),
        torch.zeros((n, k // 2), dtype=torch.uint8).T,
        torch.zeros((padded_rows(m), k // block_size), dtype=torch.uint8),
        torch.zeros((padded_rows(n), k // block_size), dtype=torch.uint8).T,
        alpha=torch.ones(1) if use_nvfp4 else None,
        out_dtype=out_dtype,
        out=torch.empty((m, n), dtype=out_dtype),
        block_size=block_size,
        backend="auto",
        use_nvfp4=use_nvfp4,
    )
    return m, auto_tuning, run, attempts, builds, executions


def test_mm_fp4_sm121_auto_capture_raises_on_offgrid_bucket_mismatch(
    sm121_fp4, monkeypatch
):
    m, auto_tuning, run, attempts, builds, executions = sm121_fp4
    with autotune(auto_tuning, tuning_buckets=(m,)):
        run()
    _assert_warmup_builds(builds, 129, auto_tuning)
    assert executions[-1] == (129, (7, ()) if auto_tuning else -1)
    warmup_executions = executions.copy()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(CudnnPlanBuildInCaptureError):
        run()
    assert attempts == [*builds, (256, -1)]
    assert executions == warmup_executions


def test_mm_fp4_sm121_auto_capture_reuses_plan_with_matching_bucket_context(
    sm121_fp4, monkeypatch
):
    m, auto_tuning, run, attempts, builds, executions = sm121_fp4
    tuning_buckets = (m,) if auto_tuning else None
    with autotune(auto_tuning, tuning_buckets=tuning_buckets):
        run()

    cache_m = 129 if auto_tuning else 256
    tactic = (7, ()) if auto_tuning else -1
    _assert_warmup_builds(builds, cache_m, auto_tuning)
    assert executions[-1] == (cache_m, tactic)
    warmup_builds = builds.copy()
    warmup_executions = executions.copy()

    with autotune(False, tuning_buckets=tuning_buckets), monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        run()
    assert attempts == builds == warmup_builds
    assert executions == [*warmup_executions, (cache_m, tactic)]
