# Copyright (c) 2026 by FlashInfer team.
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

"""Check the GPU regression workloads' register budgets without a GPU."""

from dataclasses import fields
import importlib

import pytest

from flashinfer.prims_ts.batched_gemm import batched_gemm_run as runner
from flashinfer.prims_ts.batched_gemm.batched_gemm_config import (
    BatchedGemmConfig,
    DType,
    make_config,
)
from flashinfer.prims_ts.batched_gemm.batched_gemm_kernel import (
    _ProductionTaskManager,
    _build_schedule_validate,
)
from flashinfer.prims_ts.cutlass_dsl import task_scheduling_scope

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("sm_arch", [100, 103, 107])
@pytest.mark.parametrize(
    "module_name,class_name,method_name,arguments",
    [
        (
            "fp4_fc1",
            "TestFp4Fc1HT",
            "test_ht_tile256_k256_batch_m_16bit_tma_multi_work_gpu",
            {"dtype_c": dtype},
        )
        for dtype in (DType.BF16, DType.FP16)
    ]
    + [
        (
            "mx",
            "TestMxFc1HighThroughput",
            name,
            arguments,
        )
        for name, arguments in [
            ("test_mxfp8_mxfp8_tile256_k128_tma_overlap", {}),
            ("test_mxfp8_mxfp8_tile256_k256_tma_overlap", {}),
            ("test_mxfp4_mxfp8_tile256_k128_tma_overlap_deep_pipeline", {"stages": 6}),
            ("test_mxfp4_mxfp8_tile256_k256_tma_overlap_multi_n_regression", {}),
        ]
    ],
)
def test_high_throughput_gpu_workloads_have_valid_register_budgets(
    monkeypatch, sm_arch, module_name, class_name, method_name, arguments
):
    # Capture the actual GPU test's launch configuration instead of duplicating
    # its tuning parameters in a CPU-only approximation.
    launches = []

    def capture_launch(**kwargs):
        launches.append(kwargs)
        return True

    monkeypatch.setattr(runner, "reference_check", capture_launch)
    module = importlib.import_module(f"tests.prims_ts.test_batched_gemm_{module_name}")
    instance = getattr(module, class_name)()
    getattr(instance, method_name)(**arguments)
    assert len(launches) == 1
    config_fields = {field.name for field in fields(BatchedGemmConfig) if field.init}
    options = {k: v for k, v in launches[0].items() if k in config_fields}
    options["sm_arch"] = sm_arch
    cfg = make_config(**options)

    with task_scheduling_scope():
        tasks, _, _, _ = _build_schedule_validate(cfg)
        # Exercise the production safety checks without constructing GPU
        # descriptors or running the expensive schedule/deadlock simulator.
        manager = _ProductionTaskManager.__new__(_ProductionTaskManager)
        manager.tasks = tasks
        manager._verbose = False
        # TaskManager.__init__'s default, which production kernels keep;
        # newer DSLs read it here and older ones ignore it.
        manager.num_cta_ranks = None
        manager._verify_warp_group_registers()
        manager._verify_register_budget()
