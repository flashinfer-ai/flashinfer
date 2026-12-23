# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill the GEMM cache for the two largest Rubin shuffled matrices."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from threading import Thread
import time
from xml.etree import ElementTree

import pytest

logger = logging.getLogger(__name__)

PREFILL_COMPLETED = "GEMM cache prefill completed before numerical validation"
PREFILL_WORKER_ENV = "FLASHINFER_PRIMS_TS_PREFILL_WORKER"
PREFILL_WORKERS_ENV = "FLASHINFER_PRIMS_TS_PREFILL_WORKERS"
EXHAUSTIVE_CHECKS_ENV = "FLASHINFER_PRIMS_TS_EXHAUSTIVE_CHECKS"


def _run_worker(parent_pid: int, pytest_args: list[str]) -> int:
    """Run pytest while the session that started this worker is alive."""
    if os.name == "posix":
        if os.getppid() != parent_pid:
            return 1

        def watch_parent() -> None:
            while os.getppid() == parent_pid:
                time.sleep(1)
            os._exit(1)

        Thread(target=watch_parent, daemon=True).start()
    return pytest.main(pytest_args)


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

    exhaustive = os.environ.get(EXHAUSTIVE_CHECKS_ENV, "0").lower()
    if item.config.getoption("full", default=False) or exhaustive not in {
        "0",
        "false",
        "no",
        "off",
    }:
        return True

    from flashinfer.prims_ts.batched_gemm.batched_gemm_config import DType
    from flashinfer.tllm_enums import WeightLayout

    params = item.callspec.params
    if name == "test_shuffled_best_profile_gpu":
        # Cover the static and mixed-cluster task schedules in both load layouts.
        return (
            params["mode"],
            params["group_size"],
            params["cluster_shape"],
            params["layout"],
        ) in {
            ("fc1", 1, (2, 1), WeightLayout.MajorK),
            ("fc1", 1, (2, 2), WeightLayout.BlockMajorK),
            ("fc1", 64, (4, 2), WeightLayout.MajorK),
            ("routed-bf16", 1, (2, 1), WeightLayout.BlockMajorK),
            ("routed-bf16", 1, (2, 4), WeightLayout.MajorK),
            ("dense-bf16", 1, (2, 1), WeightLayout.MajorK),
            ("dense-bf16", 1, (2, 4), WeightLayout.BlockMajorK),
            ("dense-bf16", 1, (4, 4), WeightLayout.MajorK),
        }
    # Cover each four-/eight-warp schedule with and without routed activation.
    layout = (
        WeightLayout.BlockMajorK
        if params["mode"] == "dense-bf16" and params["warps"] == 8
        else WeightLayout.MajorK
    )
    return (
        params["dtype"] == DType.BF16
        and not params["shuffled"]
        and params["layout"] == layout
    )


def _worker_count(requested: int, cases: int) -> int:
    from flashinfer.gemm.gemm_bf16_cute_dsl_precompile import (
        cap_cute_dsl_compile_workers,
    )
    from scripts.infra.test_sharding.resource_monitor import cgroup_memory, cgroup_paths

    # Rubin measurements peaked at 3.35 GiB RSS per compiler process.
    worker_gib = 4
    workers = cap_cute_dsl_compile_workers(min(requested, cases), worker_gib=worker_gib)
    # The shared cap reads the cgroup mount root. Slurm steps can have tighter limits below it.
    with suppress(OSError, ValueError):
        for version, path in cgroup_paths():
            group = cgroup_memory(version, path)
            used = group["memory_used_bytes"]
            limit = group["memory_limit_bytes"]
            if used is not None and limit is not None:
                workers = min(workers, max(limit - used, 0) // (worker_gib << 30))
    return workers


def _worker_pytest_args(config: pytest.Config) -> list[str]:
    plugins = config.pluginmanager
    # Replay the parent's plugin policy without inheriting report or test selection options.
    args = ["-o", "addopts=", "--import-mode", config.getoption("importmode")]
    if config.inipath is not None:
        args.extend(["-c", str(config.inipath)])
    if confcutdir := config.getoption("confcutdir", default=None):
        args.extend(["--confcutdir", str(config.invocation_params.dir / confcutdir)])
    if config.getoption("noconftest", default=False):
        args.append("--noconftest")
    if not plugins.is_blocked("terminal"):
        args.append("-q")
    for name in config.getoption("plugins"):
        if not name.startswith("no:") and not plugins.is_blocked(name):
            args.extend(["-p", name])
    for name, plugin in plugins.list_name_plugin():
        if plugin is None:
            args.extend(["-p", f"no:{name}"])
    args.extend(["-p", "no:cacheprovider"])
    return args


def prefill_rubin_shuffled(session: pytest.Session) -> None:
    """Warm selected pytest cases through their fixtures and launch setup.

    The BF16 and batch-invariant precompile pools take kernel specs, while
    these workers need the collected pytest cases to reproduce the cache keys.
    """
    config = session.config
    if os.environ.get(PREFILL_WORKER_ENV) == "1" or hasattr(config, "workerinput"):
        return
    setting = os.environ.get(PREFILL_WORKERS_ENV, "8")
    if setting == "0":
        return
    nodes = [item.nodeid for item in session.items if verification_mode(item) is False]
    if not nodes:
        return
    plugins = config.pluginmanager
    if plugins.is_blocked("junitxml"):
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
    from flashinfer.prims_ts.utils import prims_ts_compile_dump_requested

    if (
        cute_dsl_cache_disabled()
        or os.environ.get("FLASHINFER_DISABLE_JIT")
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 7)
        or not is_cute_dsl_arch_supported(10, 7, native_only=True)
        or prims_ts_compile_dump_requested()
    ):
        return
    workers = _worker_count(requested, len(nodes))
    if not workers:
        return

    env = {**os.environ, PREFILL_WORKER_ENV: "1"}
    # The parent owns report outputs and test selection. Child node IDs already
    # identify the selected items. Replay plugin policy with worker-owned options.
    env.pop("PYTEST_ADDOPTS", None)
    if config.getoption("disable_plugin_autoload", default=False):
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    worker_options = _worker_pytest_args(config)
    parent_pid = str(os.getpid())

    def compile_group(index, report_dir):
        cases = nodes[index::workers]
        report = Path(report_dir) / f"{index}.xml"
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tests.prims_ts.rubin_shuffled_prefill",
                    parent_pid,
                    *worker_options,
                    f"--junitxml={report}",
                    *cases,
                ],
                cwd=config.rootpath,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=180 + 240 * len(cases),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"worker {index} timed out"
        except OSError as exc:
            return f"could not start worker {index}: {exc}"
        if result.returncode:
            return f"worker {index} exited with status {result.returncode}:\n{result.stdout}"
        try:
            completed = sum(
                skip.get("message") == PREFILL_COMPLETED
                for skip in ElementTree.parse(report).iter("skipped")
            )
        except (OSError, ElementTree.ParseError) as exc:
            return f"could not read worker {index}'s report: {exc}"
        if completed != len(cases):
            return f"worker {index} completed {completed}/{len(cases)} cache probes:\n{result.stdout}"
        return None

    started = time.monotonic()
    try:
        with (
            TemporaryDirectory(prefix="rubin-gemm-prefill-") as report_dir,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            errors = [
                error
                for error in pool.map(
                    lambda i: compile_group(i, report_dir), range(workers)
                )
                if error is not None
            ]
    except (OSError, RuntimeError) as exc:
        errors = [str(exc)]
    reporter = plugins.get_plugin("terminalreporter")
    if errors:
        warning = (
            "Rubin GEMM prefill failed; cache misses will compile on demand:\n"
            + "\n".join(errors)
        )
        if reporter is None:
            logger.warning("%s", warning)
        else:
            reporter.write_line(f"WARNING: {warning}", yellow=True)
    elif reporter is not None:
        reporter.write_line(
            f"Rubin GEMM prefill: checked {len(nodes)} cache entries in {workers} "
            f"processes ({time.monotonic() - started:.2f}s)"
        )


if __name__ == "__main__":
    raise SystemExit(_run_worker(int(sys.argv[1]), sys.argv[2:]))
