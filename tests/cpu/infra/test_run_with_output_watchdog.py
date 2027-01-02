import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

WATCHDOG = (
    Path(__file__).parents[3] / "scripts" / "infra" / "run_with_output_watchdog.py"
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs the POSIX-only CI helper run_with_output_watchdog.py",
)


def assert_process_stopped(pid: int, message: str) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        stat_path = Path("/proc") / str(pid) / "stat"
        if (
            stat_path.is_file()
            and stat_path.read_text().rpartition(")")[2].split()[0] == "Z"
        ):
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    raise AssertionError(message)


def run_watchdog(
    *command: str, timeout_seconds: str = "5", term_grace_seconds: str = "0.1"
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(WATCHDOG),
            "--timeout-seconds",
            timeout_seconds,
            "--term-grace-seconds",
            term_grace_seconds,
            "--",
            *command,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.cpu_only
def test_watchdog_preserves_output_and_exit_status() -> None:
    result = run_watchdog(
        sys.executable,
        "-c",
        "import sys; print('compiler output', flush=True); sys.exit(7)",
    )

    assert result.returncode == 7
    assert result.stdout == "compiler output\n"


@pytest.mark.cpu_only
def test_watchdog_diagnoses_no_output(tmp_path: Path) -> None:
    diagnostics = tmp_path / "watchdog.txt"
    result = subprocess.run(
        [
            sys.executable,
            str(WATCHDOG),
            "--timeout-seconds",
            "0.2",
            "--term-grace-seconds",
            "0.1",
            "--diagnostics-file",
            str(diagnostics),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
        cwd=tmp_path,
    )

    assert result.returncode == 124
    assert result.stdout == ""
    assert "output watchdog fired" in result.stderr
    assert "===== process tree =====" in result.stderr
    assert "no_output_seconds=" in diagnostics.read_text()


@pytest.mark.cpu_only
def test_watchdog_kills_descendant_that_ignores_sigterm(tmp_path: Path) -> None:
    descendant_pid_file = tmp_path / "descendant.pid"
    descendant = """
import os
from pathlib import Path
import signal
import sys
import time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(30)
"""
    command = """
import subprocess
import sys
import time

subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])
time.sleep(30)
"""
    result = run_watchdog(
        sys.executable, "-c", command, descendant, str(descendant_pid_file)
    )

    descendant_pid = int(descendant_pid_file.read_text())
    assert_process_stopped(descendant_pid, "watchdog left a live descendant behind")

    assert result.returncode == 124


@pytest.mark.cpu_only
def test_watchdog_terminates_command_when_diagnostics_write_fails(
    tmp_path: Path,
) -> None:
    invalid_parent = tmp_path / "not-a-directory"
    invalid_parent.write_text("file")
    child_pid_file = tmp_path / "child.pid"
    command = """
import os
import pathlib
import sys
import time

pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(30)
"""
    result = subprocess.run(
        [
            sys.executable,
            str(WATCHDOG),
            "--timeout-seconds",
            "5",
            "--term-grace-seconds",
            "0.1",
            "--diagnostics-file",
            str(invalid_parent / "watchdog.txt"),
            "--",
            sys.executable,
            "-c",
            command,
            str(child_pid_file),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
        cwd=tmp_path,
    )

    assert result.returncode == 124
    assert "watchdog could not write" in result.stderr
    child_pid = int(child_pid_file.read_text())
    assert_process_stopped(child_pid, "watchdog left the child running")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--timeout-seconds", "nan"),
        ("--timeout-seconds", "inf"),
        ("--timeout-seconds", "-inf"),
        ("--timeout-seconds", "0"),
        ("--timeout-seconds", "-1"),
        ("--term-grace-seconds", "nan"),
        ("--term-grace-seconds", "inf"),
        ("--term-grace-seconds", "-inf"),
        ("--term-grace-seconds", "-0.1"),
    ],
)
def test_watchdog_rejects_invalid_timeout_arguments(flag: str, value: str) -> None:
    args = [sys.executable, str(WATCHDOG)]
    if flag == "--term-grace-seconds":
        args += ["--timeout-seconds", "5"]
    args += [
        f"{flag}={value}",
        "--",
        sys.executable,
        "-c",
        "print('should not run')",
    ]
    result = subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert "timeouts must be" in result.stderr
    assert "ValueError" not in result.stderr


@pytest.mark.cpu_only
def test_watchdog_accepts_zero_term_grace_seconds() -> None:
    result = run_watchdog(
        sys.executable,
        "-c",
        "print('ok')",
        term_grace_seconds="0",
    )

    assert result.returncode == 0
    assert result.stdout == "ok\n"
