"""Run declaration-selected tests inside an existing one-rank-per-node launch.

The CI host supplies a shared report mount and a fresh run ID, or Slurm/CI job
identity from which every rank derives the same run ID.
File exchanges coordinate selection and verdicts without claiming a TCP port
or relying on MPI for the control plane. Each task supervises its pytest child
so a failed or missing peer cannot leave a collective hanging indefinitely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import time
import xml.etree.ElementTree as ET

import pytest
from _pytest.junitxml import bin_xml_escape

from .discovery import discover
from .io import atomic_write_bytes, atomic_write_json
from .pytest_plugin import _gpu_resources
from .processes import start_process_group, terminate_process_group


class RankGroup:
    def __init__(
        self,
        directory: Path,
        rank: int,
        world: int,
        timeout: float,
        startup_timeout: float | None = None,
    ):
        startup_timeout = timeout if startup_timeout is None else startup_timeout
        if (
            world < 2
            or not 0 <= rank < world
            or not math.isfinite(timeout)
            or timeout <= 0
            or not math.isfinite(startup_timeout)
            or startup_timeout <= 0
        ):
            raise ValueError(
                "multi-node execution requires valid ranks and a positive timeout"
            )
        self.directory, self.rank, self.world, self.timeout = (
            directory,
            rank,
            world,
            timeout,
        )
        self.startup_timeout = startup_timeout
        directory.mkdir(parents=True, exist_ok=True)

    def abort(self, reason: str) -> None:
        # Link a complete record into place once; the supervisor must not replace
        # the child's original assertion with a secondary peer-abort message.
        temporary = self.directory / f".abort-{self.rank}-{os.getpid()}.json"
        atomic_write_json(temporary, reason)
        try:
            os.link(temporary, self.directory / f"abort-{self.rank}.json")
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)

    def check_peers(self) -> None:
        for path in self.directory.glob("abort-*.json"):
            if path.name != f"abort-{self.rank}.json":
                raise RuntimeError(f"peer failed: {path.read_text()}")

    def exchange(self, phase: str, value):
        directory = self.directory / phase
        atomic_write_json(directory / f"{self.rank}.json", value)
        paths = [directory / f"{rank}.json" for rank in range(self.world)]
        timeout = (
            self.startup_timeout if phase in {"collection", "empty"} else self.timeout
        )
        deadline = time.monotonic() + timeout
        while not all(path.exists() for path in paths):
            self.check_peers()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"missing ranks during {phase}")
            time.sleep(0.1)
        self.check_peers()
        return [json.loads(path.read_text()) for path in paths]


class MultiNodePlugin:
    def __init__(self, group: RankGroup, report: Path):
        self.group = group
        self.report = report
        self.reports: dict[str, list[pytest.TestReport]] = {}
        self.complete = False
        self.nodes: list[str] = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        selected, deselected = [], []
        for item in items:
            resources = _gpu_resources(item)
            if resources is None or self.group.world not in resources.nodes:
                deselected.append(item)
                continue
            # The Slurm job owns one GPU rank on each node. Do not pretend a
            # different rank/GPU layout is supported by this executor.
            if (
                resources.ranks != self.group.world
                or resources.count != self.group.world
            ):
                raise pytest.UsageError(
                    f"{item.nodeid}: requires one GPU per existing rank"
                )
            if resources.launcher == "mpi":
                from mpi4py import MPI

                if (MPI.COMM_WORLD.Get_size(), MPI.COMM_WORLD.Get_rank()) != (
                    self.group.world,
                    self.group.rank,
                ):
                    raise pytest.UsageError(
                        "MPI group does not match Slurm ranks; use compatible Slurm PMI wiring"
                    )
            selected.append(item)
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
        self.nodes = [item.nodeid for item in selected]
        metadata = dict(
            host=socket.gethostname(),
            nodes=[(item.nodeid, _gpu_resources(item).to_dict()) for item in selected],
        )
        peers = self.group.exchange("collection", metadata)
        if len({peer["host"] for peer in peers}) != self.group.world:
            raise pytest.UsageError(
                "multi-node execution requires one rank on each distinct host"
            )
        if any(peer["nodes"] != peers[0]["nodes"] for peer in peers):
            raise pytest.UsageError("ranks collected different distributed selections")

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        self.reports.setdefault(item.nodeid, []).append(report)
        # Publish before abort notification: a peer can terminate us immediately.
        self.publish()
        if report.failed:
            item.session.shouldfail = "distributed rank failed"
            self.group.abort(f"{item.nodeid}: {report.when} failed: {report.longrepr}")
        elif (self.group.directory / f"abort-{self.group.rank}.json").exists():
            item.session.shouldfail = "distributed rank failed"
        else:
            key = hashlib.sha256(item.nodeid.encode()).hexdigest()
            outcomes = self.group.exchange(f"{key}/{report.when}", report.outcome)
            if len(set(outcomes)) != 1:
                self.group.abort(
                    f"ranks disagree on {item.nodeid} {report.when}: {outcomes}"
                )
                raise RuntimeError("ranks disagree on test outcome")
        return report

    def pytest_sessionfinish(self, session, exitstatus):
        self.complete = exitstatus in (0, 1, 5)

    def publish(self, *, complete=False, errors=()):
        """Checkpoint observed results independently of pytest's session-end XML."""
        outcomes = dict(passed=0, failed=0, skipped=0)
        failures = []
        synthetic = 0
        root = ET.Element("testsuites")
        suite = ET.SubElement(
            root, "testsuite", name="multi-node", tests=str(len(self.nodes))
        )
        for nodeid in self.nodes:
            reports = self.reports.get(nodeid, [])
            failed = [report for report in reports if report.failed]
            skipped = [report for report in reports if report.skipped]
            finished = any(report.when == "teardown" for report in reports)
            pending = not failed and not skipped and not finished
            outcome = (
                "failed" if failed else "skipped" if skipped or pending else "passed"
            )
            outcomes[outcome] += 1
            synthetic += int(pending)
            case = ET.SubElement(
                suite,
                "testcase",
                name=bin_xml_escape(nodeid.split("::")[-1]),
                classname=bin_xml_escape(nodeid.split("::")[0]),
                time=str(sum(report.duration for report in reports)),
            )
            properties = ET.SubElement(case, "properties")
            ET.SubElement(
                properties,
                "property",
                name="pytest_nodeid",
                value=bin_xml_escape(nodeid),
            )
            ET.SubElement(
                properties, "property", name="synthetic", value=str(pending).lower()
            )
            if failed:
                diagnostic = "\n".join(str(report.longrepr) for report in failed)
                ET.SubElement(
                    case, "failure", message="rank assertion or fixture failure"
                ).text = bin_xml_escape(diagnostic)
                failures.append(
                    dict(nodeid=nodeid, synthetic=False, diagnostic=diagnostic)
                )
            elif outcome == "skipped":
                reason = (
                    str(skipped[0].longrepr)
                    if skipped
                    else "not completed: rank interrupted"
                )
                ET.SubElement(case, "skipped", message=bin_xml_escape(reason))
        for name, value in (
            ("failures", outcomes["failed"]),
            ("skipped", outcomes["skipped"]),
        ):
            suite.set(name, str(value))
        summary = dict(
            complete=complete and not synthetic,
            synthetic=synthetic,
            infrastructure_errors=list(errors),
            outcomes=outcomes,
            failed_nodes=failures,
        )
        # One atomic checkpoint lets the supervisor restore XML and counts from
        # the same observation even if the separate summary write is interrupted.
        atomic_write_json(
            self.report / "multi-node.checkpoint.json",
            dict(
                xml=ET.tostring(root, encoding="unicode"),
                summary=summary,
            ),
        )
        atomic_write_json(self.report / "run-summary.json", summary)


def worker(group: RankGroup, report: Path, paths: list[str]) -> int:
    plugin = MultiNodePlugin(group, report)
    status = int(
        pytest.main(
            [
                "-p",
                "scripts.infra.test_sharding.pytest_plugin",
                f"--junitxml={report / 'multi-node.xml'}",
                f"--flashinfer-result-json={report / 'multi-node.results.json'}",
                f"--flashinfer-telemetry-json={report / 'multi-node.telemetry.json'}",
                *paths,
            ],
            plugins=[plugin],
        )
    )
    if status == 5 and not plugin.nodes:
        status = 0
    if status or not plugin.complete:
        reason = f"pytest rank exited {status}"
        plugin.publish(errors=[reason])
        group.abort(reason)
        return status or 1
    try:
        peers = group.exchange("finished", dict(complete=True, status=status))
        errors = (
            []
            if all(peer["complete"] and peer["status"] == 0 for peer in peers)
            else ["incomplete or failed rank"]
        )
    except (RuntimeError, TimeoutError) as error:
        errors = [str(error)]
    plugin.publish(complete=not errors, errors=errors)
    return 1 if errors else status


def _positive_timeout(name: str, default: str) -> float:
    value = float(os.environ.get(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("paths", nargs="*", default=["tests"])
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "4"))
    files = [
        str(path)
        for path in discover(tuple(Path(path) for path in args.paths), node_count=world)
    ]
    if args.dry_run:
        print("Multi-node declaration candidates:\n" + "\n".join(files))
        return 0
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if (
        os.environ.get("LOCAL_RANK") != "0"
        or os.environ.get("SLURM_NTASKS_PER_NODE", "1") != "1"
    ):
        raise ValueError("multi-node executor requires one Slurm task per node")
    run_id = os.environ.get("FLASHINFER_DISTRIBUTED_RUN_ID")
    if run_id is None:
        job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("CI_JOB_ID")
        if not job_id:
            raise ValueError("set FLASHINFER_DISTRIBUTED_RUN_ID outside Slurm/CI")
        identity = f"{job_id}:{os.environ.get('SLURM_STEP_ID', '0')}"
        run_id = hashlib.sha256(identity.encode()).hexdigest()
        os.environ["FLASHINFER_DISTRIBUTED_RUN_ID"] = run_id
    if not run_id.isalnum():
        raise ValueError("invalid distributed run ID")
    report = Path(os.environ["JUNIT_DIR"]).resolve()
    run_timeout = _positive_timeout("UNIT_TEST_TIMEOUT_SECONDS", "7200")
    group = RankGroup(
        report.parent / f"distributed-{run_id}",
        rank,
        world,
        min(
            run_timeout,
            _positive_timeout("UNIT_TEST_DISTRIBUTED_TIMEOUT_SECONDS", "600"),
        ),
        min(
            run_timeout,
            _positive_timeout("UNIT_TEST_DISTRIBUTED_STARTUP_TIMEOUT_SECONDS", "1800"),
        ),
    )
    if args.worker:
        if not files:
            group.exchange("empty", [])
            atomic_write_json(
                report / "run-summary.json",
                dict(
                    complete=True,
                    synthetic=0,
                    infrastructure_errors=[],
                    outcomes=dict(passed=0, failed=0),
                ),
            )
            return 0
        return worker(group, report, files)
    try:
        with (group.directory / f"claim-{rank}").open("x"):
            pass
    except FileExistsError:
        group.abort(
            "distributed run ID was reused; a fresh launch identity is required"
        )
        raise
    for name in ("run-summary.json", "multi-node.xml", "multi-node.checkpoint.json"):
        (report / name).unlink(missing_ok=True)
    # Keep only the allocated GPU used by this rank, never expose a host GPU
    # outside the launcher's mask. No CUDA initialization happens in this parent.
    from .runner import visible_devices

    devices = [device for device in visible_devices() if device is not None]
    if not devices:
        raise RuntimeError("multi-node rank has no allocated GPU")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=devices[0],
        FLASHINFER_GPU_CAPACITY=str(world),
        FLASHINFER_TEST_RANK=str(rank),
    )

    def interrupted(signum, frame):
        raise InterruptedError(f"multi-node execution interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    process = None
    try:
        process = start_process_group(
            [
                sys.executable,
                "-m",
                "scripts.infra.test_sharding.multi_node",
                "--worker",
                *args.paths,
            ],
            # Slurm PMI2 passes its connection as a descriptor, not just env.
            pass_fds=(int(os.environ["PMI_FD"]),) if "PMI_FD" in os.environ else (),
        )
        deadline = time.monotonic() + run_timeout
        while process.poll() is None:
            group.check_peers()
            if time.monotonic() >= deadline:
                raise TimeoutError("multi-node pytest exceeded its deadline")
            time.sleep(0.1)
        if process.returncode:
            raise RuntimeError(f"pytest rank exited {process.returncode}")
        return 0
    except BaseException as error:
        group.abort(str(error))
        raise
    finally:
        if process is not None:
            # Descendants can outlive a crashed pytest leader.
            terminate_process_group(process, grace_seconds=1)
            # Restore the durable checkpoint after termination, even if pytest
            # began writing its session-end XML when another rank aborted.
            checkpoint = report / "multi-node.checkpoint.json"
            if process.returncode and checkpoint.exists():
                observed = json.loads(checkpoint.read_text())
                atomic_write_bytes(
                    report / "multi-node.xml", observed["xml"].encode("utf-8")
                )
                atomic_write_json(report / "run-summary.json", observed["summary"])


if __name__ == "__main__":
    raise SystemExit(main())
