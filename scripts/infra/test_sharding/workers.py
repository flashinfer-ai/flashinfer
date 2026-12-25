from __future__ import annotations

import csv
import errno
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from .distributed import launch_command, merge_rank_artifacts
from .gpu_resources import architecture_environment
from .host_cpu import (
    read_host_cpu_times as _read_host_cpu_times,
    host_cpu_percentages as _host_cpu_percentages,
)
from .io import atomic_write_json, atomic_write_xml, atomic_write_text
from .junit import annotate_batch_xml, validate_batch_xml
from .models import Batch, Unit
from .processes import start_process_group, terminate_process_group
from .progress import PYTEST_EVENT_PREFIX, decode_pytest_event
from .summary import batch_directory, batch_xml_path


_DEFAULT_MASTER_PORT = 29500
_MASTER_PORT_STRIDE = 100
_MAX_TCP_PORT = 65535


@dataclass(frozen=True)
class BatchExecution:
    status: str
    diagnostic: str = ""


@dataclass(frozen=True)
class BatchExecutionRequest:
    repo_root: Path
    pytest_root: Path
    junit_dir: Path
    unit: Unit
    batch: Batch
    attempt_id: str
    profile: str
    timeout_seconds: float | None
    timeout_reason: str | None
    grace_seconds: int
    worker_index: int
    device: str | None
    monitor_memory: bool
    memory_interval: float
    gpu_capacity: int | None = None
    rendezvous_port: int | None = None
    pytest_command_prefix: tuple[str, ...] = ()
    abort_event: threading.Event | None = None


@dataclass
class _BatchProgress:
    completed: int = 0
    current_nodeid: str | None = None
    current_started_at: float | None = None
    # Unlike current_nodeid, finish() does not clear this.
    last_started_nodeid: str | None = None
    last_function: str | None = None
    outcomes: Counter[str] = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def start(self, nodeid: str, started_at: float) -> tuple[str, bool]:
        function = nodeid.split("[", 1)[0]
        with self._lock:
            self.current_nodeid = nodeid
            self.current_started_at = started_at
            self.last_started_nodeid = nodeid
            should_print = function != self.last_function
            if should_print:
                self.last_function = function
        return function, should_print

    def finish(self, nodeid: str, outcome: str) -> None:
        with self._lock:
            self.completed += 1
            self.outcomes[outcome] += 1
            if self.current_nodeid == nodeid:
                self.current_nodeid = None
                self.current_started_at = None

    def current(self) -> tuple[str | None, float | None, int]:
        with self._lock:
            return self.current_nodeid, self.current_started_at, self.completed

    def last_started(self) -> str | None:
        with self._lock:
            return self.last_started_nodeid

    def totals(self) -> tuple[int, Counter[str]]:
        with self._lock:
            return self.completed, Counter(self.outcomes)


_CONSOLE_LOCK = threading.Lock()
_OUTPUT_DRAIN_SECONDS = 5.0


@dataclass(frozen=True)
class _ProcessTreeStats:
    worker_cpu_seconds: float
    descendant_cpu_seconds: float
    descendant_process_count: int
    running_process_count: int
    disk_sleep_process_count: int


@dataclass(frozen=True)
class _ProcessCpuStat:
    state: str
    own_cpu_seconds: float
    children_cpu_seconds: float


@dataclass(frozen=True)
class _ResourceSample:
    timestamp: float
    host_rss_mib: float
    gpu_memory_mib: float | None
    host_cpu_percent: float | None
    host_iowait_percent: float | None
    load1: float
    load5: float
    load15: float
    worker_cpu_seconds: float
    descendant_cpu_seconds: float
    descendant_process_count: int
    running_process_count: int
    disk_sleep_process_count: int


def write_console(message: str) -> None:
    with _CONSOLE_LOCK:
        print(message, flush=True)


@dataclass
class _OutputDrainState:
    error: str = ""
    console_enabled: bool = True

    def emit(self, message: str) -> None:
        with _CONSOLE_LOCK:
            if self.console_enabled:
                print(message, flush=True)

    def disable_console(self) -> None:
        with _CONSOLE_LOCK:
            self.console_enabled = False


def _descendant_pids(root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for process_dir in Path("/proc").iterdir():
        if not process_dir.name.isdigit():
            continue
        try:
            content = (process_dir / "status").read_text(encoding="utf-8")
            parent_line = next(
                line for line in content.splitlines() if line.startswith("PPid:")
            )
            children.setdefault(int(parent_line.split()[1]), []).append(
                int(process_dir.name)
            )
        except (OSError, StopIteration, ValueError):
            continue
    pids = {root_pid}
    pending = [root_pid]
    while pending:
        for pid in children.get(pending.pop(), []):
            if pid not in pids:
                pids.add(pid)
                pending.append(pid)
    return pids


def _rss_mib(pids: set[int]) -> float:
    total_kib = 0
    for pid in pids:
        try:
            for line in (
                Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines()
            ):
                if line.startswith("VmRSS:"):
                    total_kib += int(line.split()[1])
                    break
        except (OSError, ValueError):
            pass
    return total_kib / 1024


def _gpu_mib(pids: set[int]) -> float | None:
    snapshot_path = os.environ.get("FLASHINFER_RESOURCE_SNAPSHOT")
    if snapshot_path:
        try:
            snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
            age = time.time() - float(snapshot["timestamp"])
            if age > max(10, 3 * float(snapshot["interval_seconds"])) or age < 0:
                return None
            memory = snapshot["process_memory_mib"]
            if memory is None:
                return None
            values = [memory.get(str(pid), 0) for pid in pids]
            return None if any(value is None for value in values) else sum(values)
        except (OSError, ValueError, KeyError, TypeError):
            return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0.0
    total = 0.0
    for line in result.stdout.splitlines():
        try:
            pid_text, memory_text = line.split(",", 1)
            if int(pid_text.strip()) in pids:
                total += float(memory_text.strip())
        except ValueError:
            continue
    return total


def _parse_process_cpu_stat(stat: str, ticks_per_second: float) -> _ProcessCpuStat:
    fields = stat[stat.rfind(")") + 2 :].split()
    return _ProcessCpuStat(
        state=fields[0],
        own_cpu_seconds=(int(fields[11]) + int(fields[12])) / ticks_per_second,
        children_cpu_seconds=(int(fields[13]) + int(fields[14])) / ticks_per_second,
    )


def _process_tree_stats(root_pid: int, pids: set[int]) -> _ProcessTreeStats:
    try:
        ticks_per_second = float(os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError):
        ticks_per_second = 100.0
    cpu_stats: dict[int, _ProcessCpuStat] = {}
    for pid in pids:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            cpu_stat = _parse_process_cpu_stat(stat, ticks_per_second)
            cpu_stats[pid] = cpu_stat
        except (IndexError, OSError, ValueError):
            continue
    return _summarize_process_tree(root_pid, cpu_stats)


def _summarize_process_tree(
    root_pid: int, cpu_stats: dict[int, _ProcessCpuStat]
) -> _ProcessTreeStats:
    states = Counter(stats.state for stats in cpu_stats.values())
    root_stats = cpu_stats.get(root_pid)
    return _ProcessTreeStats(
        worker_cpu_seconds=root_stats.own_cpu_seconds if root_stats else 0.0,
        descendant_cpu_seconds=(root_stats.children_cpu_seconds if root_stats else 0.0)
        + sum(
            stats.own_cpu_seconds + stats.children_cpu_seconds
            for pid, stats in cpu_stats.items()
            if pid != root_pid
        ),
        descendant_process_count=max(0, len(cpu_stats) - int(root_pid in cpu_stats)),
        running_process_count=states["R"],
        disk_sleep_process_count=states["D"],
    )


def _monitor_resources(
    pid: int,
    stop: threading.Event,
    samples: list[_ResourceSample],
    interval: float,
) -> None:
    previous_cpu = _read_host_cpu_times()
    while not stop.is_set():
        pids = _descendant_pids(pid)
        current_cpu = _read_host_cpu_times()
        host_cpu_percent, host_iowait_percent = _host_cpu_percentages(
            previous_cpu, current_cpu
        )
        previous_cpu = current_cpu
        try:
            load1, load5, load15 = os.getloadavg()
        except OSError:
            load1 = load5 = load15 = 0.0
        process_stats = _process_tree_stats(pid, pids)
        samples.append(
            _ResourceSample(
                timestamp=time.time(),
                host_rss_mib=_rss_mib(pids),
                gpu_memory_mib=_gpu_mib(pids),
                host_cpu_percent=host_cpu_percent,
                host_iowait_percent=host_iowait_percent,
                load1=load1,
                load5=load5,
                load15=load15,
                worker_cpu_seconds=process_stats.worker_cpu_seconds,
                descendant_cpu_seconds=process_stats.descendant_cpu_seconds,
                descendant_process_count=process_stats.descendant_process_count,
                running_process_count=process_stats.running_process_count,
                disk_sleep_process_count=process_stats.disk_sleep_process_count,
            )
        )
        stop.wait(interval)


def _forward_pytest_output(
    stream: TextIO,
    log: TextIO,
    progress: _BatchProgress,
    *,
    worker_index: int,
    batch_id: str,
    source_file: str,
    log_path: Path,
    junit_path: Path,
    results_path: Path,
    drain_state: _OutputDrainState | None = None,
) -> None:
    state = drain_state or _OutputDrainState()
    for line in stream:
        event = decode_pytest_event(line)
        if event is None:
            log.write(line)
            log.flush()
            continue
        leading_output = line.split(PYTEST_EVENT_PREFIX, 1)[0]
        if leading_output:
            log.write(leading_output)
            log.flush()
        nodeid = str(event.get("nodeid", ""))
        if event.get("event") == "start":
            _, should_print = progress.start(
                nodeid, float(event.get("started_at", time.time()))
            )
            if should_print:
                state.emit(
                    f"PYTEST START worker={worker_index} batch={batch_id} node={nodeid}"
                )
        elif event.get("event") == "finish":
            outcome = str(event.get("outcome", "unknown"))
            duration = float(event.get("duration_seconds", 0.0))
            progress.finish(nodeid, outcome)
            if outcome in {"failed", "unknown"}:
                state.emit(
                    f"PYTEST RESULT worker={worker_index} batch={batch_id} "
                    f"outcome={outcome} duration={duration:.3f}s node={nodeid}"
                )
        elif event.get("event") == "failure":
            diagnostic = str(event.get("diagnostic", "pytest failure"))
            state.emit(
                "PYTEST FAILURE "
                f"worker={worker_index} source={source_file} node={nodeid} "
                f"phase={event.get('phase', 'unknown')}\n{diagnostic}"
            )
            if bool(event.get("diagnostic_truncated", False)):
                state.emit("[diagnostic truncated at 32768 bytes]")
            state.emit(
                f"PYTEST FAILURE ARTIFACTS log={log_path} "
                f"results={results_path} junit={junit_path}"
            )


def _drain_pytest_output(
    stream: TextIO,
    log: TextIO,
    progress: _BatchProgress,
    state: _OutputDrainState,
    *,
    worker_index: int,
    batch_id: str,
    source_file: str,
    log_path: Path,
    junit_path: Path,
    results_path: Path,
) -> None:
    try:
        _forward_pytest_output(
            stream,
            log,
            progress,
            worker_index=worker_index,
            batch_id=batch_id,
            source_file=source_file,
            log_path=log_path,
            junit_path=junit_path,
            results_path=results_path,
            drain_state=state,
        )
    except Exception as error:
        state.error = f"{type(error).__name__}: {error}"
    finally:
        stream.close()


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _discard_temporary_artifacts(*paths: Path) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


@dataclass(frozen=True)
class _BatchArtifacts:
    final_xml: Path
    selection: Path
    temporary_xml: Path
    temporary_results: Path
    temporary_telemetry: Path
    log: Path
    rank_directory: Path

    @property
    def final_results(self) -> Path:
        return self.final_xml.with_name(f"{self.final_xml.stem}.results.json")

    @property
    def temporary(self) -> tuple[Path, ...]:
        return (
            self.temporary_xml,
            self.temporary_results,
            self.temporary_telemetry,
            self.selection,
        )


@dataclass(frozen=True)
class _ProcessOutcome:
    returncode: int
    launched_at: float
    exited_at: float
    timed_out: bool
    aborted: bool
    termination_signal: str
    output_error: str
    samples: tuple[_ResourceSample, ...]
    progress: _BatchProgress
    # Byte offset in the batch log where this execution's output begins.
    log_offset: int = 0


def _batch_artifacts(request: BatchExecutionRequest) -> _BatchArtifacts:
    directory = batch_directory(request.junit_dir, request.unit)
    directory.mkdir(parents=True, exist_ok=True)
    final_xml = batch_xml_path(request.junit_dir, request.unit, request.batch)
    batch_id = request.batch.id
    return _BatchArtifacts(
        final_xml=final_xml,
        selection=_temporary(directory / f"{batch_id}.selection.json"),
        temporary_xml=_temporary(final_xml),
        temporary_results=_temporary(directory / f"{batch_id}.results.json"),
        temporary_telemetry=_temporary(directory / f"{batch_id}.telemetry.json"),
        log=directory / f"{batch_id}.log",
        rank_directory=directory / f"{batch_id}.ranks-{uuid.uuid4().hex}",
    )


def _pytest_command(
    request: BatchExecutionRequest, artifacts: _BatchArtifacts
) -> list[str]:
    arguments = [
        f"--rootdir={request.pytest_root}",
        "--continue-on-collection-errors",
        "-p",
        "scripts.infra.test_sharding.pytest_plugin",
        f"--flashinfer-node-file={artifacts.selection}",
        f"--flashinfer-result-json={artifacts.temporary_results}",
        f"--flashinfer-telemetry-json={artifacts.temporary_telemetry}",
        f"--junitxml={artifacts.temporary_xml}",
        # pytest's default capture holds a test's output until the test
        # reports, so a test that ends the process (a native exit()) loses it.
        # tee-sys also writes it to the batch log as it is printed, and still
        # attaches Python output to failure reports. Writes to the file
        # descriptors, from native code, go straight to the log.
        "--capture=tee-sys",
        request.batch.source_file,
    ]

    resources = request.batch.gpu_resources
    if resources is not None and resources.launcher != "self":
        return launch_command(
            resources, arguments, rendezvous_port=request.rendezvous_port
        )
    prefix = () if resources is not None else request.pytest_command_prefix
    return [*prefix, sys.executable, "-m", "pytest", *arguments]


def _worker_master_port(worker_index: int) -> str:
    if worker_index < 0:
        raise ValueError("worker index must be non-negative")
    port = _DEFAULT_MASTER_PORT + worker_index * _MASTER_PORT_STRIDE
    if port + _MASTER_PORT_STRIDE - 1 > _MAX_TCP_PORT:
        raise ValueError(f"worker {worker_index} has no valid rendezvous port block")
    return str(port)


@contextmanager
def reserve_master_port_block() -> Iterator[int]:
    """Lease a local block across packed coordinators sharing a network namespace.

    A listening guard just outside the usable block provides a kernel-backed
    lease without relying on shared container filesystems. Probe the usable
    ports too, so existing services are excluded. Explicit user ports bypass it.
    """
    width = _MASTER_PORT_STRIDE
    for base in range(_DEFAULT_MASTER_PORT, _MAX_TCP_PORT - width + 1, width + 1):
        with socket.socket() as guard:
            try:
                guard.bind(("127.0.0.1", base + width))
                guard.listen(1)
                for port in range(base, base + width):
                    with socket.socket() as probe:
                        probe.bind(("0.0.0.0", port))
            except OSError as error:
                if error.errno in {errno.EADDRINUSE, errno.EACCES}:
                    continue
                raise
            yield base
            return
    raise RuntimeError("no available local rendezvous port block")


def _pytest_environment(request: BatchExecutionRequest) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{request.repo_root}{os.pathsep}{pythonpath}"
        if pythonpath
        else str(request.repo_root)
    )
    # os._exit() and a native exit() skip flushing Python's stdout buffer, so
    # without this, output the test printed just before exiting is lost.
    env.setdefault("PYTHONUNBUFFERED", "1")
    if request.device is not None:
        env["CUDA_VISIBLE_DEVICES"] = request.device
    if request.gpu_capacity is not None:
        env["FLASHINFER_GPU_CAPACITY"] = str(request.gpu_capacity)
    resources = request.batch.gpu_resources
    if resources is not None:
        env.update(architecture_environment(resources.architecture))
        env["FLASHINFER_TEST_LAUNCHER"] = resources.launcher
    # Isolate each concurrent worker's rendezvous and sibling TCPStore ports.
    # Preserve explicit launcher configuration.
    if request.rendezvous_port is not None:
        env["MASTER_PORT"] = str(request.rendezvous_port)
    elif "MASTER_PORT" not in env:
        env["MASTER_PORT"] = _worker_master_port(request.worker_index)
    return env


def _run_pytest(
    request: BatchExecutionRequest,
    artifacts: _BatchArtifacts,
    command: list[str],
) -> _ProcessOutcome:
    launched_at = time.time()
    environment = _pytest_environment(request)
    environment["FLASHINFER_RANK_ARTIFACT_DIR"] = str(artifacts.rank_directory)
    samples: list[_ResourceSample] = []
    stop_monitor = threading.Event()
    monitor: threading.Thread | None = None
    termination_signal = ""
    progress = _BatchProgress()
    timed_out = False
    aborted = False
    exited_at: float | None = None
    output_errors: list[str] = []
    write_console(
        f"PYTEST BATCH START worker={request.worker_index} "
        f"batch={request.batch.id} source={request.batch.source_file} "
        f"device={environment.get('CUDA_VISIBLE_DEVICES', 'all')} "
        f"master_port={environment['MASTER_PORT']}"
    )
    with artifacts.log.open("a", encoding="utf-8") as log:
        # The log keeps earlier executions of this batch; remember where this
        # one starts so a failure tail cannot show their output.
        log_offset = log.tell()
        log.write(f"command: {' '.join(command)}\n")
        log.flush()
        process = start_process_group(
            command,
            cwd=request.pytest_root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        assert process.stdout is not None
        drain_state = _OutputDrainState()
        output_thread = threading.Thread(
            target=_drain_pytest_output,
            args=(process.stdout, log, progress, drain_state),
            kwargs={
                "worker_index": request.worker_index,
                "batch_id": request.batch.id,
                "source_file": request.batch.source_file,
                "log_path": artifacts.log,
                "junit_path": artifacts.final_xml,
                "results_path": artifacts.final_results,
            },
            daemon=True,
        )
        output_thread.start()
        if request.monitor_memory:
            monitor = threading.Thread(
                target=_monitor_resources,
                args=(process.pid, stop_monitor, samples, request.memory_interval),
                daemon=True,
            )
            monitor.start()
        try:
            timeout_at = (
                time.monotonic() + request.timeout_seconds
                if request.timeout_seconds is not None
                else None
            )
            while process.poll() is None:
                if request.abort_event is not None and request.abort_event.is_set():
                    aborted = True
                    termination_signal = terminate_process_group(
                        process, request.grace_seconds
                    )
                    break
                remaining = (
                    timeout_at - time.monotonic() if timeout_at is not None else None
                )
                if remaining is not None and remaining <= 0:
                    timed_out = True
                    termination_signal = terminate_process_group(
                        process, request.grace_seconds
                    )
                    break
                wait_seconds = 0.25 if remaining is None else min(0.25, remaining)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=wait_seconds)
            process.wait()
            exited_at = time.time()
            if not timed_out and not aborted:
                try:
                    terminate_process_group(process, request.grace_seconds)
                except OSError as error:
                    output_errors.append(
                        "cannot clean residual pytest process group: "
                        f"{type(error).__name__}: {error}"
                    )
        finally:
            stop_monitor.set()
            if monitor is not None:
                monitor.join(timeout=max(1.0, request.memory_interval + 1))
            # Keep observed samples even if pytest crashed or its XML cannot
            # be finalized. Allocation CSVs are additionally flushed live.
            atomic_write_text(
                artifacts.final_xml.with_name(f"{request.batch.id}.memory.csv"),
                _resource_csv(tuple(samples)),
            )
            output_thread.join(timeout=_OUTPUT_DRAIN_SECONDS)
            if output_thread.is_alive():
                drain_state.disable_console()
                output_errors.append(
                    f"pytest output did not reach EOF within {_OUTPUT_DRAIN_SECONDS:g} "
                    "seconds after process exit; a descendant may still hold stdout; "
                    f"log={artifacts.log}"
                )
            elif drain_state.error:
                output_errors.append(
                    f"pytest output reader failed: {drain_state.error}; "
                    f"log={artifacts.log}"
                )
    return _ProcessOutcome(
        returncode=int(process.returncode),
        launched_at=launched_at,
        exited_at=exited_at if exited_at is not None else time.time(),
        timed_out=timed_out,
        aborted=aborted,
        termination_signal=termination_signal,
        output_error="; ".join(output_errors),
        samples=tuple(samples),
        progress=progress,
        log_offset=log_offset,
    )


def _resource_csv(samples: tuple[_ResourceSample, ...]) -> str:
    resource_stream = io.StringIO(newline="")
    resource_writer = csv.writer(resource_stream, lineterminator="\n")
    resource_writer.writerow(
        [
            "timestamp",
            "host_rss_mib",
            "gpu_memory_mib",
            "host_cpu_percent",
            "host_iowait_percent",
            "load1",
            "load5",
            "load15",
            "worker_cpu_seconds",
            "descendant_cpu_seconds",
            "descendant_process_count",
            "running_process_count",
            "disk_sleep_process_count",
        ]
    )
    for sample in samples:
        resource_writer.writerow(
            [
                f"{sample.timestamp:.6f}",
                f"{sample.host_rss_mib:.3f}",
                "" if sample.gpu_memory_mib is None else f"{sample.gpu_memory_mib:.3f}",
                ""
                if sample.host_cpu_percent is None
                else f"{sample.host_cpu_percent:.3f}",
                ""
                if sample.host_iowait_percent is None
                else f"{sample.host_iowait_percent:.3f}",
                f"{sample.load1:.3f}",
                f"{sample.load5:.3f}",
                f"{sample.load15:.3f}",
                f"{sample.worker_cpu_seconds:.3f}",
                f"{sample.descendant_cpu_seconds:.3f}",
                sample.descendant_process_count,
                sample.running_process_count,
                sample.disk_sleep_process_count,
            ]
        )
    return resource_stream.getvalue()


_LOG_TAIL_LINES = 40
_LOG_TAIL_BYTES = 16384


def _print_log_tail(
    request: BatchExecutionRequest, artifacts: _BatchArtifacts, outcome: _ProcessOutcome
) -> None:
    """Print the end of this execution's batch log so the job trace holds the cause.

    The batch log lives in the job's JUnit directory, which is not always
    retained; the console line is. Reads a bounded snapshot of what is on disk
    now and never reads before this execution's starting offset.
    """
    try:
        with artifacts.log.open("rb") as log:
            log.seek(0, os.SEEK_END)
            end = log.tell()
            log.seek(max(outcome.log_offset, end - _LOG_TAIL_BYTES))
            tail = log.read(_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
    except OSError as error:
        write_console(
            f"PYTEST LOG TAIL worker={request.worker_index} batch={request.batch.id} "
            f"unavailable: {type(error).__name__}: {error}"
        )
        return
    lines = tail.splitlines()[-_LOG_TAIL_LINES:]
    write_console(
        f"PYTEST LOG TAIL worker={request.worker_index} batch={request.batch.id} "
        f"source={request.batch.source_file} lines={len(lines)}\n" + "\n".join(lines)
    )


def _timeout_result(
    request: BatchExecutionRequest,
    artifacts: _BatchArtifacts,
    outcome: _ProcessOutcome,
) -> BatchExecution:
    active_nodeid, _, _ = outcome.progress.current()
    completed, outcomes = outcome.progress.totals()
    write_console(
        f"PYTEST KILLED worker={request.worker_index} batch={request.batch.id} "
        f"source={request.batch.source_file} "
        f"reason={request.timeout_reason or 'timeout'} "
        f"signal={outcome.termination_signal} "
        f"completed_in_batch={completed} passed={outcomes['passed']} "
        f"failed={outcomes['failed']} skipped={outcomes['skipped']} "
        f"node={active_nodeid or 'unknown'} log={artifacts.log}"
    )
    _discard_temporary_artifacts(*artifacts.temporary)
    return BatchExecution("timeout", "pytest batch exceeded its time budget")


def _promote_batch_artifacts(
    request: BatchExecutionRequest,
    artifacts: _BatchArtifacts,
    outcome: _ProcessOutcome | None,
) -> None:
    batch = request.batch
    unit = request.unit
    annotate_batch_xml(
        artifacts.temporary_xml,
        {
            "batch_id": batch.id,
            "unit_id": unit.id,
            "shard_index": str(unit.shard_index),
            "attempt_id": request.attempt_id,
            "timing_profile": request.profile,
            "synthetic": "false",
        },
    )
    if outcome is not None and artifacts.temporary_telemetry.exists():
        try:
            telemetry = json.loads(
                artifacts.temporary_telemetry.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            telemetry = {}
        telemetry.update(
            {
                "process_launch": outcome.launched_at,
                "process_exit": outcome.exited_at,
                "batch_id": batch.id,
            }
        )
        atomic_write_json(artifacts.temporary_telemetry, telemetry)
    os.replace(artifacts.temporary_xml, artifacts.final_xml)
    if artifacts.temporary_results.exists():
        os.replace(artifacts.temporary_results, artifacts.final_results)
    if artifacts.temporary_telemetry.exists():
        os.replace(
            artifacts.temporary_telemetry,
            artifacts.final_xml.with_name(f"{batch.id}.telemetry.json"),
        )
    atomic_write_json(
        artifacts.final_xml.with_name(f"{batch.id}.meta.json"),
        {
            "attempt_id": request.attempt_id,
            "batch_id": batch.id,
            "unit_id": unit.id,
            "shard_index": unit.shard_index,
            "pytest_exit_code": outcome.returncode if outcome is not None else 0,
            "launched_at": outcome.launched_at if outcome is not None else None,
            "exited_at": outcome.exited_at if outcome is not None else None,
            "synthetic": False,
            "monitor_memory": request.monitor_memory,
            "gpu_resources": request.batch.gpu_resources.to_dict()
            if request.batch.gpu_resources
            else None,
            "assigned_devices": request.device,
            "allocation_gpu_count": request.gpu_capacity,
            "rank_artifacts": str(artifacts.rank_directory)
            if outcome is not None
            and request.batch.gpu_resources
            and request.batch.gpu_resources.launcher != "self"
            else None,
        },
    )
    artifacts.selection.unlink(missing_ok=True)


def execute_batch(request: BatchExecutionRequest) -> BatchExecution:
    artifacts = _batch_artifacts(request)
    atomic_write_json(artifacts.selection, list(request.batch.nodeids))
    resources = request.batch.gpu_resources
    if (
        resources is not None
        and request.gpu_capacity is not None
        and resources.count > request.gpu_capacity
    ):
        reason = f"GPU allocation unavailable: requires {resources.count}, allocation has {request.gpu_capacity}"
        root = ET.Element("testsuites")
        suite = ET.SubElement(
            root,
            "testsuite",
            tests=str(len(request.batch.nodeids)),
            skipped=str(len(request.batch.nodeids)),
        )
        results = []
        for nodeid in request.batch.nodeids:
            case = ET.SubElement(
                suite,
                "testcase",
                classname=request.batch.source_file,
                name=nodeid.split("::")[-1],
                time="0",
            )
            props = ET.SubElement(case, "properties")
            ET.SubElement(props, "property", name="pytest_nodeid", value=nodeid)
            ET.SubElement(props, "property", name="synthetic", value="false")
            ET.SubElement(case, "skipped", message=reason)
            results.append(
                dict(nodeid=nodeid, outcome="skipped", duration=0, diagnostic=reason)
            )
        atomic_write_xml(artifacts.temporary_xml, root)
        atomic_write_json(
            artifacts.temporary_results, dict(schema_version=1, results=results)
        )
        _promote_batch_artifacts(request, artifacts, None)
        write_console(reason)
        return BatchExecution("finalized")
    outcome = _run_pytest(request, artifacts, _pytest_command(request, artifacts))
    if outcome.output_error:
        _discard_temporary_artifacts(*artifacts.temporary)
        _print_log_tail(request, artifacts, outcome)
        return BatchExecution("infrastructure", outcome.output_error)
    if outcome.aborted:
        _discard_temporary_artifacts(*artifacts.temporary)
        return BatchExecution(
            "infrastructure",
            "pytest stopped because the runner lease heartbeat failed; "
            f"log={artifacts.log}",
        )
    if outcome.timed_out:
        return _timeout_result(request, artifacts, outcome)
    if outcome.returncode not in {0, 1}:
        _discard_temporary_artifacts(*artifacts.temporary)
        _print_log_tail(request, artifacts, outcome)
        return BatchExecution(
            "infrastructure",
            f"pytest exited with infrastructure exit code {outcome.returncode}; "
            f"log={artifacts.log}",
        )
    resources = request.batch.gpu_resources
    if resources is not None and resources.launcher != "self":
        try:
            merge_rank_artifacts(
                artifacts.temporary_xml,
                artifacts.temporary_results,
                artifacts.temporary_telemetry,
                resources.ranks,
                request.batch.nodeids,
                artifacts.rank_directory,
            )
        except (OSError, ValueError, KeyError, ET.ParseError) as error:
            return BatchExecution(
                "infrastructure",
                f"incomplete distributed results: {error}; log={artifacts.log}",
            )
    if not artifacts.temporary_xml.exists():
        # pytest writes JUnit XML at session end, so a process that exits 0 or 1
        # without it ended before then: a native library called exit(), or
        # os._exit() ran. Report the exit code and the last node that started,
        # and print the log tail, which carries the native error message.
        last_nodeid = outcome.progress.last_started()
        _discard_temporary_artifacts(*artifacts.temporary)
        _print_log_tail(request, artifacts, outcome)
        return BatchExecution(
            "infrastructure",
            f"pytest did not produce JUnit XML (exit code {outcome.returncode}; "
            f"last started node={last_nodeid or 'unknown'}); log={artifacts.log}",
        )
    validation = validate_batch_xml(artifacts.temporary_xml, request.batch.nodeids)
    if not validation.valid:
        _discard_temporary_artifacts(*artifacts.temporary)
        return BatchExecution(
            "infrastructure",
            "; ".join(validation.diagnostics) + f"; log={artifacts.log}",
        )
    _promote_batch_artifacts(request, artifacts, outcome)
    outcomes = Counter(case.outcome for case in validation.cases)
    write_console(
        f"PYTEST BATCH COMPLETE worker={request.worker_index} "
        f"batch={request.batch.id} finalized={len(validation.cases)} "
        f"passed={outcomes['passed']} failed={outcomes['failed']} "
        f"skipped={outcomes['skipped']}"
    )
    return BatchExecution("finalized")
