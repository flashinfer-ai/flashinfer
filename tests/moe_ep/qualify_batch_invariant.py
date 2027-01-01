#!/usr/bin/env python3
# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Qualify cuDNN MegaMoE BI host contracts, rollout and physical EP.

Run from a provisioned SM100/SM103/SM107 environment. The GPU suites deselect
unsupported formats. Missing dependencies, skips and empty runs are failures.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("bf16", "nvfp4", "mxfp4", "mxfp8", "a16")
SUPPORTED_CAPABILITIES = {(10, 0), (10, 3), (10, 7)}


def suite_files(suite):
    directory = "tests/cpu/moe_ep" if suite == "host" else "tests/moe_ep"
    return [f"{directory}/test_cudnn_megamoe_batch_invariant.py"]


def preflight_gpu(world_size, expected_arch=None, *, allow_unsupported=False):
    import torch

    if torch.cuda.device_count() < world_size:
        raise RuntimeError(f"BI qualification needs {world_size} physical visible GPUs")
    capabilities = [torch.cuda.get_device_capability(i) for i in range(world_size)]
    homogeneous = len(set(capabilities)) == 1
    if (
        homogeneous
        and capabilities[0] not in SUPPORTED_CAPABILITIES
        and allow_unsupported
    ):
        return None
    if not homogeneous or capabilities[0] not in SUPPORTED_CAPABILITIES:
        raise RuntimeError(
            f"BI qualification needs one homogeneous supported architecture: {capabilities}"
        )
    for source in range(world_size):
        for destination in range(world_size):
            if source != destination and not torch.cuda.can_device_access_peer(
                source, destination
            ):
                raise RuntimeError(
                    f"BI EP qualification needs full peer access: {source}->{destination}"
                )
    cc = capabilities[0]
    arch = f"sm_{cc[0]}{cc[1]}"
    if expected_arch and arch != expected_arch:
        raise RuntimeError(f"expected {expected_arch}, found {arch}")
    target = os.environ.setdefault("CUTE_DSL_ARCH", arch + "a")
    if target not in (arch, arch + "a"):
        raise RuntimeError(f"BI qualification needs native {arch}a, found {target}")
    if cc == (10, 7):
        # An SM107 Arch entry alone does not guarantee a compatible DSL compiler.
        from cudnn.frost.buffers import cutedsl_compiler_requirement_error

        error = cutedsl_compiler_requirement_error(cc)
        if error:
            raise RuntimeError(error)
    return arch


def _supported_case(item, arch, families=FAMILIES):
    params = getattr(getattr(item, "callspec", None), "params", {})
    kind = params.get("kind")
    if kind is None:
        return True
    family = "a16" if kind.startswith(("w4a16", "w8a16")) else kind.split("_", 1)[0]
    if family not in families:
        return False
    if family == "a16":
        # CuTe DSL selects its own compiler, which can differ from torch.version.cuda.
        from cutlass import CUDA_VERSION

        minimum = (13, 2) if kind == "w4a16" else (13, 0)
        return (CUDA_VERSION.major, CUDA_VERSION.minor) >= minimum
    return kind != "mxfp4" or arch == "sm_107"


def configure_native_qualification(config, items, capability, collecting):
    """Preserve BI qualification while the native runner owns rank launching."""
    import pytest

    from scripts.infra.test_sharding.gpu_resources import (
        matches_gpu_mode,
        resources_for_item,
    )

    arch = f"sm_{capability[0]}{capability[1]}"
    retained, excluded, qualified = [], [], []
    for item in items:
        if item.get_closest_marker("megamoe_bi") is None or not matches_gpu_mode(
            item, "multi"
        ):
            retained.append(item)
            continue
        if capability not in SUPPORTED_CAPABILITIES or _supported_case(item, arch):
            retained.append(item)
            qualified.append(item)
        else:
            excluded.append(item)
    if excluded:
        config.hook.pytest_deselected(items=excluded)
        items[:] = retained
    if collecting or config.option.collectonly or not qualified:
        return
    if os.environ.get("MEGA_NO_DIST") == "1":
        raise pytest.UsageError("BI qualification requires MEGA_NO_DIST unset")
    requirements = [resources_for_item(item) for item in qualified]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world < 2 or any(
        resources is None
        or resources.launcher != "torchrun"
        or resources.count != world
        or resources.ranks != world
        for resources in requirements
    ):
        raise pytest.UsageError(
            "BI qualification needs the declared physical torchrun group"
        )
    if preflight_gpu(world, allow_unsupported=True) is None:
        # Keep planned IDs so every rank can report unavailable coverage.
        mark = pytest.mark.skip(reason="MegaMoE BI requires SM100, SM103 or SM107")
        for item in qualified:
            item.add_marker(mark)
        return
    gate = QualificationGate(
        arch, {item.nodeid.split("::", 1)[0] for item in qualified}
    )
    gate.selected_nodeids = {item.nodeid for item in qualified}
    config.pluginmanager.register(gate, "megamoe-bi-qualification")


class QualificationGate:
    def __init__(self, arch=None, expected_sources=(), families=FAMILIES):
        # Planning can run before the test environment is installed.
        import pytest

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_runtest_makereport(item, call):
            report = yield
            if report.skipped and (
                self.selected_nodeids is None or item.nodeid in self.selected_nodeids
            ):
                # The native runner consumes case artifacts as well as exit status.
                self.skipped.append(report.nodeid)
                report.outcome = "failed"
                report.longrepr = (
                    f"BI qualification forbids skipped cases: {report.longrepr}"
                )
                if hasattr(report, "wasxfail"):
                    del report.wasxfail
            return report

        self.pytest_runtest_makereport = pytest_runtest_makereport
        self.arch = arch
        self.families = families
        self.passed = 0
        self.skipped = []
        self.deselected = []
        self.expected_sources = set(expected_sources)
        self.passed_sources = set()
        self.selected_nodeids = None

    def pytest_collection_modifyitems(self, config, items):
        if self.arch is None:
            return
        retained, excluded = [], []
        for item in items:
            selected = _supported_case(item, self.arch, self.families)
            (retained if selected else excluded).append(item)
        if excluded:
            self.deselected.extend(item.nodeid for item in excluded)
            config.hook.pytest_deselected(items=excluded)
            items[:] = retained

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_runtest_logreport(self, report):
        if (
            self.selected_nodeids is not None
            and report.nodeid not in self.selected_nodeids
        ):
            return
        if report.skipped:
            self.skipped.append(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed += 1
            self.passed_sources.add(report.nodeid.split("::", 1)[0])

    def pytest_sessionfinish(self, session, exitstatus):
        missing = self.expected_sources - self.passed_sources
        if self.skipped or not self.passed or missing:
            session.exitstatus = 1
            reporter = session.config.pluginmanager.get_plugin("terminalreporter")
            if reporter:
                reporter.write_line(
                    f"BI qualification FAILED: {self.passed} passed, {len(self.skipped)} skipped, missing sources={sorted(missing)}; skips/empty runs forbidden"
                )


def worker(args):
    import pytest

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    arch = None
    if args.suite != "host":
        import torch

        world = int(os.environ.get("WORLD_SIZE", "1")) if args.suite == "multi" else 1
        arch = preflight_gpu(world, args.arch)
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        if args.suite == "multi":
            if world < 2 or os.environ.get("MEGA_NO_DIST") == "1":
                raise RuntimeError(
                    "BI EP qualification requires torchrun and MEGA_NO_DIST unset"
                )
        else:
            os.environ["MEGA_NO_DIST"] = "1"
    rank = int(os.environ.get("RANK", "0"))
    files = suite_files(args.suite)
    gate = QualificationGate(arch, files, args.families)
    arguments = [
        *files,
        "-v",
        "-s",
        "-x",
        "--strict-markers",
        f"--junitxml={output / f'rank-{rank}.xml'}",
    ]
    if args.suite != "host":
        arguments += ["--gpu-resources-mode", args.suite]
    rc = int(pytest.main(arguments, plugins=[gate]))
    (output / f"rank-{rank}.json").write_text(
        json.dumps(
            dict(
                arch=arch,
                suite=args.suite,
                passed=gate.passed,
                skipped=gate.skipped,
                architecture_deselected=gate.deselected,
                exit_code=rc,
            ),
            indent=2,
        )
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


def run(command, log, timeout, env):
    with log.open("w") as stream:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 124


def worker_command(stage, args, output):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--suite",
        stage,
        "--families",
        *args.families,
        "--output-dir",
        str(output / stage),
    ]
    if args.arch:
        command += ["--arch", args.arch]
    if stage == "multi":
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={args.world_size}",
            "--no-python",
            *command,
        ]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("host", "single", "multi", "all"), default="all"
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        help="GPU format families (a16 covers W4A16 and W8A16)",
    )
    parser.add_argument("--arch", choices=("sm_100", "sm_103", "sm_107"))
    parser.add_argument("--world-size", choices=(2, 4, 8), type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout", type=int, default=7200, help="seconds per suite")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print commands without installing dependencies or running tests",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if args.worker:
        return worker(args)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stages = ("host", "single", "multi") if args.suite == "all" else (args.suite,)
    manifest = dict(arguments=vars(args), status="running", stages=[])
    path = output / "qualification.json"
    if args.plan:
        manifest.update(
            status="planned",
            stages=[
                dict(suite=stage, command=worker_command(stage, args, output))
                for stage in stages
            ],
        )
        path.write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest, indent=2))
        return
    try:
        if args.suite != "host":
            manifest["arch"] = preflight_gpu(
                args.world_size if "multi" in stages else 1, args.arch
            )
        for stage in stages:
            command = worker_command(stage, args, output)
            env = os.environ.copy()
            if stage == "host":
                env["CUDA_VISIBLE_DEVICES"] = ""
            elif stage == "multi":
                env.pop("MEGA_NO_DIST", None)
                env["FAIL_ON_DISTRIBUTED_SKIP"] = "1"
            record = dict(suite=stage, command=command, status="running")
            manifest["stages"].append(record)
            path.write_text(json.dumps(manifest, indent=2))
            print(
                f"BI qualification: {stage}; log={output / (stage + '.log')}",
                flush=True,
            )
            rc = run(command, output / (stage + ".log"), args.timeout, env)
            record.update(exit_code=rc, status="passed" if rc == 0 else "failed")
            if rc:
                raise RuntimeError(f"BI {stage} qualification failed with exit {rc}")
        manifest["status"] = "passed"
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
