# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill the GEMM cache for the two largest Rubin shuffled matrices."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import time
from xml.etree import ElementTree

import pytest

PREFILL_COMPLETED = "GEMM cache prefill completed before numerical validation"
PREFILL_WORKER_ENV = "FLASHINFER_PRIMS_TS_PREFILL_WORKER"
PREFILL_WORKERS_ENV = "FLASHINFER_PRIMS_TS_PREFILL_WORKERS"


def verification_mode(item: pytest.Item) -> bool | None:
    """Whether this case runs exhaustive verification or uses the prefilled cache."""
    if not isinstance(item, pytest.Function):
        return None
    if item.path.name != "test_batched_gemm_rubin_shuffled.py":
        return None
    name = item.originalname
    if name not in {
        "test_shuffled_best_profile_gpu",
        "test_preloaded_epilogue_expert_scales_gpu",
    }:
        return None

    from flashinfer.prims_ts.batched_gemm.batched_gemm_config import DType
    from flashinfer.tllm_enums import WeightLayout

    params = item.callspec.params
    if params["layout"] != WeightLayout.MajorK:
        return False
    if name == "test_shuffled_best_profile_gpu":
        # Static 2x1, mixed routing in both orientations, and dense mixed clusters.
        return (params["mode"], params["group_size"], params["cluster_shape"]) in {
            ("fc1", 1, (2, 1)),
            ("fc1", 64, (4, 2)),
            ("routed-bf16", 1, (2, 4)),
            ("dense-bf16", 1, (2, 1)),
            ("dense-bf16", 1, (4, 4)),
        }
    # The four- and eight-warp preloads use different schedules. Cover both
    # with and without routed activation and keep the dtype/layout sweep warm.
    return params["dtype"] == DType.BF16 and not params["shuffled"]


def _worker_count(requested: int, cases: int) -> int:
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
    # Rubin measurements peaked at 3.35 GiB RSS per compiler process.
    bytes_per_worker = 4 << 30
    from scripts.infra.test_sharding.resource_monitor import cgroup_memory, cgroup_paths

    memory = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    with suppress(OSError, ValueError):
        for version, path in cgroup_paths():
            group = cgroup_memory(version, path)
            used = group["memory_used_bytes"]
            limit = group["memory_limit_bytes"]
            if used is not None and limit is not None:
                memory = min(memory, limit - used)
    return min(requested, cases, cpus, max(memory, 0) // bytes_per_worker)


def prefill_rubin_shuffled(session: pytest.Session) -> None:
    if os.environ.get(PREFILL_WORKER_ENV) == "1" or hasattr(
        session.config, "workerinput"
    ):
        return
    setting = os.environ.get(PREFILL_WORKERS_ENV, "8")
    if setting == "0":
        return
    nodes = [item.nodeid for item in session.items if verification_mode(item) is False]
    if not nodes:
        return
    try:
        requested = int(setting)
        if requested < 0:
            raise ValueError
    except ValueError:
        pytest.exit(
            f"{PREFILL_WORKERS_ENV} must be a nonnegative integer", returncode=1
        )

    import torch

    from flashinfer.cute_dsl.availability import is_cute_dsl_arch_supported
    from flashinfer.jit.cute_dsl_core import cute_dsl_cache_disabled

    if (
        cute_dsl_cache_disabled()
        or os.environ.get("FLASHINFER_DISABLE_JIT")
        or any(
            value
            for key, value in os.environ.items()
            if key.startswith("CUTE_DSL_KEEP")
        )
        or "--keep-" in os.environ.get("FLASHINFER_PRIMS_TS_COMPILE_OPTIONS", "")
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 7)
        or not is_cute_dsl_arch_supported(10, 7, native_only=True)
    ):
        return
    workers = _worker_count(requested, len(nodes))
    if not workers:
        return

    env = {**os.environ, PREFILL_WORKER_ENV: "1"}
    # The parent owns report outputs and test selection. Child node IDs already
    # identify exactly the items selected by the parent.
    env.pop("PYTEST_ADDOPTS", None)

    def compile_group(index, report_dir):
        cases = nodes[index::workers]
        report = Path(report_dir) / f"{index}.xml"
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    f"--junitxml={report}",
                    *cases,
                ],
                cwd=session.config.rootpath,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180 + 240 * len(cases),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"worker {index} timed out"
        if result.returncode:
            return result.stdout
        completed = sum(
            skip.get("message") == PREFILL_COMPLETED
            for skip in ElementTree.parse(report).iter("skipped")
        )
        if completed != len(cases):
            return f"worker {index} completed {completed}/{len(cases)} cache probes:\n{result.stdout}"
        return None

    started = time.monotonic()
    with (
        TemporaryDirectory(prefix="rubin-gemm-prefill-") as report_dir,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        errors = list(
            pool.map(lambda index: compile_group(index, report_dir), range(workers))
        )
    for error in errors:
        if error is not None:
            pytest.exit(f"Rubin GEMM prefill worker failed:\n{error}", returncode=1)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            f"Rubin GEMM prefill: checked {len(nodes)} cache entries in {workers} "
            f"processes ({time.monotonic() - started:.2f}s)"
        )
