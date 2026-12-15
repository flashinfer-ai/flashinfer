from __future__ import annotations

import os
import signal
import sys
import time
from contextlib import suppress
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest

from scripts.infra.test_sharding import workers as workers_module
from scripts.infra.test_sharding.models import Batch, Unit
from scripts.infra.test_sharding.progress import encode_pytest_event
from scripts.infra.test_sharding.workers import (
    BatchExecutionRequest,
    _BatchProgress,
    _forward_pytest_output,
    _pytest_environment,
    _worker_master_port,
    execute_batch,
)


def test_descendant_scan_tolerates_exiting_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for pid, parent in [(30, 20), (20, 10), (40, 10)]:
        process_dir = tmp_path / str(pid)
        process_dir.mkdir()
        (process_dir / "status").write_text(f"PPid:\t{parent}\n")
    dying = tmp_path / "40" / "status"
    real_stat, real_read = Path.stat, Path.read_text

    def stat(path, *args, **kwargs):
        if path == dying:
            raise ProcessLookupError("process exited")
        return real_stat(path, *args, **kwargs)

    def read(path, *args, **kwargs):
        if path == dying:
            raise ProcessLookupError("process exited")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(workers_module, "Path", lambda path: tmp_path)
    assert workers_module._descendant_pids(10) == {10, 20, 30}


def test_abnormal_pytest_exit_does_not_finalize_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pythonpath = tmp_path / "fake-pythonpath"
    pytest_package = fake_pythonpath / "pytest"
    pytest_package.mkdir(parents=True)
    (pytest_package / "__init__.py").write_text("", encoding="utf-8")
    (pytest_package / "__main__.py").write_text(
        """\
import json
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

arguments = sys.argv[1:]
selection = next(value.split("=", 1)[1] for value in arguments if value.startswith("--flashinfer-node-file="))
xml_path = Path(next(value.split("=", 1)[1] for value in arguments if value.startswith("--junitxml=")))
nodeid = json.loads(Path(selection).read_text(encoding="utf-8"))[0]
xml_path.write_text(
    "<testsuites><testsuite tests=\\"1\\"><testcase name=\\"case\\" time=\\"0\\">"
    "<properties><property name=\\"pytest_nodeid\\" value=" + quoteattr(nodeid) + "/>"
    "</properties></testcase></testsuite></testsuites>",
    encoding="utf-8",
)
raise SystemExit(3)
""",
        encoding="utf-8",
    )
    existing_pythonpath = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH",
        (
            f"{fake_pythonpath}{os.pathsep}{existing_pythonpath}"
            if existing_pythonpath
            else str(fake_pythonpath)
        ),
    )
    nodeid = "tests/test_sample.py::test_case"
    batch = Batch(
        id="batch-1",
        source_file="tests/test_sample.py",
        nodeids=(nodeid,),
        estimated_ms=1000,
        overhead_ms=0,
        oversized=False,
    )
    unit = Unit(
        id="unit-1",
        batches=(batch,),
        estimated_ms=1000,
        oversized=False,
        shard_index=0,
    )

    result = execute_batch(
        BatchExecutionRequest(
            repo_root=Path(__file__).resolve().parents[3],
            pytest_root=Path(__file__).resolve().parents[3],
            junit_dir=tmp_path / "junit",
            unit=unit,
            batch=batch,
            attempt_id="attempt-1",
            profile="synthetic",
            timeout_seconds=10,
            timeout_reason=None,
            grace_seconds=0,
            worker_index=0,
            device=None,
            monitor_memory=False,
            memory_interval=1,
        )
    )

    assert result.status == "infrastructure"
    assert "exit code 3" in result.diagnostic
    assert not list((tmp_path / "junit").glob("shards/*/units/*/batches/*.xml"))


def test_failure_event_is_printed_with_source_node_diagnostic_and_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stream = StringIO(
        encode_pytest_event(
            "failure",
            nodeid="tests/test_sample.py::test_case",
            phase="call",
            diagnostic="assert expected == actual",
            diagnostic_truncated=False,
        )
        + "\n"
    )
    log = StringIO()

    _forward_pytest_output(
        stream,
        log,
        _BatchProgress(),
        worker_index=2,
        batch_id="batch-1",
        source_file="tests/test_sample.py",
        log_path=tmp_path / "batch.log",
        results_path=tmp_path / "batch.results.json",
        junit_path=tmp_path / "batch.xml",
    )

    output = capsys.readouterr().out
    assert "source=tests/test_sample.py" in output
    assert "node=tests/test_sample.py::test_case" in output
    assert "assert expected == actual" in output
    assert f"results={tmp_path / 'batch.results.json'}" in output
    assert f"junit={tmp_path / 'batch.xml'}" in output


def _fake_batch_request(tmp_path: Path) -> BatchExecutionRequest:
    nodeid = "tests/test_sample.py::test_case"
    batch = Batch(
        id="batch-1",
        source_file="tests/test_sample.py",
        nodeids=(nodeid,),
        estimated_ms=1000,
        overhead_ms=0,
        oversized=False,
    )
    unit = Unit(
        id="unit-1",
        batches=(batch,),
        estimated_ms=1000,
        oversized=False,
        shard_index=0,
    )
    return BatchExecutionRequest(
        repo_root=Path(__file__).resolve().parents[3],
        pytest_root=Path(__file__).resolve().parents[3],
        junit_dir=tmp_path / "junit",
        unit=unit,
        batch=batch,
        attempt_id="attempt-1",
        profile="synthetic",
        timeout_seconds=10,
        timeout_reason=None,
        grace_seconds=0,
        worker_index=0,
        device=None,
        monitor_memory=False,
        memory_interval=1,
    )


@pytest.mark.parametrize("worker_count", [1, 2, 4, 8])
def test_pytest_workers_get_isolated_default_master_port_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_count: int
) -> None:
    monkeypatch.delenv("MASTER_PORT", raising=False)
    request = _fake_batch_request(tmp_path)

    ports = [
        int(
            _pytest_environment(replace(request, worker_index=worker_index))[
                "MASTER_PORT"
            ]
        )
        for worker_index in range(worker_count)
    ]

    assert ports == [29500 + worker_index * 100 for worker_index in range(worker_count)]
    blocks = [set(range(port, port + 100)) for port in ports]
    assert all(
        left.isdisjoint(right)
        for left_index, left in enumerate(blocks)
        for right in blocks[left_index + 1 :]
    )


def test_explicit_master_port_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MASTER_PORT", "31234")

    environment = _pytest_environment(
        replace(_fake_batch_request(tmp_path), worker_index=360)
    )

    assert environment["MASTER_PORT"] == "31234"


def test_worker_master_port_defines_a_valid_block() -> None:
    assert _worker_master_port(0) == "29500"
    assert _worker_master_port(3) == "29800"
    assert _worker_master_port(359) == "65400"

    with pytest.raises(ValueError, match="non-negative"):
        _worker_master_port(-1)
    with pytest.raises(ValueError, match="no valid rendezvous port block"):
        _worker_master_port(360)


def _install_fake_pytest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    fake_pythonpath = tmp_path / "fake-pythonpath"
    pytest_package = fake_pythonpath / "pytest"
    pytest_package.mkdir(parents=True)
    (pytest_package / "__init__.py").write_text("", encoding="utf-8")
    (pytest_package / "__main__.py").write_text(source, encoding="utf-8")
    existing_pythonpath = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH",
        (
            f"{fake_pythonpath}{os.pathsep}{existing_pythonpath}"
            if existing_pythonpath
            else str(fake_pythonpath)
        ),
    )


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the Windows job object ends every descendant; none can escape the group",
)
def test_inherited_stdout_cannot_block_batch_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_pid_path = tmp_path / "escaped-child.pid"
    monkeypatch.setenv("ESCAPED_CHILD_PID_FILE", str(child_pid_path))
    monkeypatch.setattr(workers_module, "_OUTPUT_DRAIN_SECONDS", 0.05, raising=False)
    _install_fake_pytest(
        tmp_path,
        monkeypatch,
        """\
import json
import os
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

arguments = sys.argv[1:]
selection = next(value.split("=", 1)[1] for value in arguments if value.startswith("--flashinfer-node-file="))
xml_path = Path(next(value.split("=", 1)[1] for value in arguments if value.startswith("--junitxml=")))
nodeid = json.loads(Path(selection).read_text(encoding="utf-8"))[0]
child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(30)"],
    start_new_session=True,
)
Path(os.environ["ESCAPED_CHILD_PID_FILE"]).write_text(str(child.pid), encoding="utf-8")
xml_path.write_text(
    "<testsuites><testsuite tests=\\"1\\"><testcase name=\\"case\\" time=\\"0\\">"
    "<properties><property name=\\"pytest_nodeid\\" value=" + quoteattr(nodeid) + "/>"
    "</properties></testcase></testsuite></testsuites>",
    encoding="utf-8",
)
""",
    )
    started = time.monotonic()
    child_pid: int | None = None
    try:
        result = execute_batch(_fake_batch_request(tmp_path))
        child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    finally:
        if child_pid is None and child_pid_path.exists():
            child_pid = int(child_pid_path.read_text(encoding="utf-8"))
        if child_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)

    assert time.monotonic() - started < 3
    assert result.status == "infrastructure"
    assert "output did not reach EOF" in result.diagnostic


def test_output_reader_failure_is_an_infrastructure_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_pytest(
        tmp_path,
        monkeypatch,
        """\
import json
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

arguments = sys.argv[1:]
selection = next(value.split("=", 1)[1] for value in arguments if value.startswith("--flashinfer-node-file="))
xml_path = Path(next(value.split("=", 1)[1] for value in arguments if value.startswith("--junitxml=")))
nodeid = json.loads(Path(selection).read_text(encoding="utf-8"))[0]
print(
    '@@flashinfer-pytest-event@@ ' + json.dumps(
        {"event": "start", "nodeid": nodeid, "started_at": "not-a-time"}
    ),
    flush=True,
)
xml_path.write_text(
    "<testsuites><testsuite tests=\\"1\\"><testcase name=\\"case\\" time=\\"0\\">"
    "<properties><property name=\\"pytest_nodeid\\" value=" + quoteattr(nodeid) + "/>"
    "</properties></testcase></testsuite></testsuites>",
    encoding="utf-8",
)
""",
    )

    result = execute_batch(_fake_batch_request(tmp_path))

    assert result.status == "infrastructure"
    assert "pytest output reader failed" in result.diagnostic


def test_exit_without_junit_reports_exit_code_node_and_log_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A native library that calls exit(1) mid-test ends pytest with its
    # ordinary failure code before it writes JUnit XML.
    _install_fake_pytest(
        tmp_path,
        monkeypatch,
        """\
import json
import os
import sys
from pathlib import Path

arguments = sys.argv[1:]
selection = next(value.split("=", 1)[1] for value in arguments if value.startswith("--flashinfer-node-file="))
nodeid = json.loads(Path(selection).read_text(encoding="utf-8"))[0]
print(
    '@@flashinfer-pytest-event@@ ' + json.dumps(
        {"event": "start", "nodeid": nodeid, "started_at": 0.0}
    ),
    flush=True,
)
print("CUDA error: native failure from the kernel library", flush=True)
os._exit(1)
""",
    )

    result = execute_batch(_fake_batch_request(tmp_path))

    assert result.status == "infrastructure"
    assert "pytest did not produce JUnit XML (exit code 1;" in result.diagnostic
    assert "last started node=tests/test_sample.py::test_case" in result.diagnostic
    console = capsys.readouterr().out
    assert "PYTEST LOG TAIL worker=0 batch=batch-1" in console
    assert "CUDA error: native failure from the kernel library" in console
    assert not list((tmp_path / "junit").glob("shards/*/units/*/batches/*.xml"))


def test_last_started_node_survives_finish_without_changing_active_node() -> None:
    progress = _BatchProgress()
    progress.start("tests/test_sample.py::test_case[a]", 0.0)
    progress.finish("tests/test_sample.py::test_case[a]", "passed")

    active_nodeid, _, completed = progress.current()
    assert active_nodeid is None
    assert completed == 1
    assert progress.last_started() == "tests/test_sample.py::test_case[a]"


def test_exit_after_finish_reports_the_full_last_started_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Session teardown can exit() after the last test reports, when no node is
    # active; the diagnostic still names the last one that started.
    _install_fake_pytest(
        tmp_path,
        monkeypatch,
        """\
import json
import os
import sys
from pathlib import Path

arguments = sys.argv[1:]
selection = next(value.split("=", 1)[1] for value in arguments if value.startswith("--flashinfer-node-file="))
nodeid = json.loads(Path(selection).read_text(encoding="utf-8"))[0]
for event in (
    {"event": "start", "nodeid": nodeid, "started_at": 0.0},
    {"event": "finish", "nodeid": nodeid, "outcome": "passed"},
):
    print('@@flashinfer-pytest-event@@ ' + json.dumps(event), flush=True)
os._exit(1)
""",
    )

    result = execute_batch(_fake_batch_request(tmp_path))

    assert result.status == "infrastructure"
    assert "last started node=tests/test_sample.py::test_case)" in result.diagnostic


def test_log_tail_excludes_output_from_earlier_executions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = _fake_batch_request(tmp_path)
    log = workers_module._batch_artifacts(request).log
    log.write_text("OUTPUT FROM AN EARLIER EXECUTION\n", encoding="utf-8")
    _install_fake_pytest(
        tmp_path,
        monkeypatch,
        """\
import os

print("output from this execution", flush=True)
os._exit(1)
""",
    )

    execute_batch(request)

    console = capsys.readouterr().out
    assert "output from this execution" in console
    assert "OUTPUT FROM AN EARLIER EXECUTION" not in console
    assert "OUTPUT FROM AN EARLIER EXECUTION" in log.read_text(encoding="utf-8")


def test_output_error_prints_the_available_log_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_fake_pytest(
        tmp_path,
        monkeypatch,
        """\
import json
import sys
from pathlib import Path

arguments = sys.argv[1:]
selection = next(value.split("=", 1)[1] for value in arguments if value.startswith("--flashinfer-node-file="))
nodeid = json.loads(Path(selection).read_text(encoding="utf-8"))[0]
print("visible before the reader failed", flush=True)
print(
    '@@flashinfer-pytest-event@@ ' + json.dumps(
        {"event": "start", "nodeid": nodeid, "started_at": "not-a-time"}
    ),
    flush=True,
)
""",
    )

    result = execute_batch(_fake_batch_request(tmp_path))

    assert result.status == "infrastructure"
    assert "pytest output reader failed" in result.diagnostic
    console = capsys.readouterr().out
    assert "PYTEST LOG TAIL worker=0 batch=batch-1" in console
    assert "visible before the reader failed" in console


def _real_pytest_request(tmp_path: Path, source: str) -> BatchExecutionRequest:
    project = tmp_path / "project"
    project.mkdir()
    (project / "test_sample.py").write_text(source, encoding="utf-8")
    nodeids = tuple(
        f"test_sample.py::{line[4:].split('(', 1)[0]}"
        for line in source.splitlines()
        if line.startswith("def test_")
    )
    batch = Batch(
        id="batch-1",
        source_file="test_sample.py",
        nodeids=nodeids,
        estimated_ms=1000,
        overhead_ms=0,
        oversized=False,
    )
    unit = Unit(
        id="unit-1",
        batches=(batch,),
        estimated_ms=1000,
        oversized=False,
        shard_index=0,
    )
    return replace(
        _fake_batch_request(tmp_path),
        pytest_root=project,
        unit=unit,
        batch=batch,
        timeout_seconds=60,
    )


def test_real_pytest_keeps_output_of_a_test_that_ends_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Under pytest's default capture, output of a test that ends the process
    # (a native library's exit()) is discarded with the unfinished report.
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    request = _real_pytest_request(
        tmp_path,
        """\
import os
import sys


def test_passes():
    assert True


def test_native_exit():
    print("STDOUT BEFORE NATIVE EXIT")
    print("STDERR BEFORE NATIVE EXIT", file=sys.stderr)
    os.write(2, b"FD WRITE BEFORE NATIVE EXIT\\n")
    os._exit(1)
""",
    )

    result = execute_batch(request)

    assert result.status == "infrastructure"
    assert "last started node=test_sample.py::test_native_exit)" in result.diagnostic
    console = capsys.readouterr().out
    assert "PYTEST LOG TAIL worker=0 batch=batch-1" in console
    for line in (
        "STDOUT BEFORE NATIVE EXIT",
        "STDERR BEFORE NATIVE EXIT",
        "FD WRITE BEFORE NATIVE EXIT",
    ):
        assert line in console


def test_real_pytest_failure_report_still_has_captured_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    request = _real_pytest_request(
        tmp_path,
        """\
def test_fails():
    print("OUTPUT OF A FAILING TEST")
    assert False
""",
    )

    result = execute_batch(request)

    assert result.status != "infrastructure", result.diagnostic
    log = workers_module._batch_artifacts(request).log.read_text(encoding="utf-8")
    report = log.split("Captured stdout call", 1)
    assert len(report) == 2, log
    assert "OUTPUT OF A FAILING TEST" in report[1]


def test_packed_port_lease_skips_busy_blocks_and_releases_guard(monkeypatch):
    import socket

    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        base = occupied.getsockname()[1] - 1
        monkeypatch.setattr(workers_module, "_DEFAULT_MASTER_PORT", base)
        monkeypatch.setattr(workers_module, "_MASTER_PORT_STRIDE", 2)
        with workers_module.reserve_master_port_block() as selected:
            assert selected >= base + 3, (
                "the first block contains an occupied auxiliary port"
            )
            with socket.socket() as probe, pytest.raises(OSError):
                probe.bind(("127.0.0.1", selected + 2))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", selected + 2))
