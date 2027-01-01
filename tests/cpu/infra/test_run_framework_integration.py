"""CPU-only unit tests for scripts/infra/run_framework_integration.py."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

RUNNER = (
    Path(__file__).parents[3] / "scripts" / "infra" / "run_framework_integration.py"
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs the POSIX process-group helper run_framework_integration.py",
)

ALL_VLLM_PATHS = (
    "tests/v1/sample/test_topk_topp_sampler.py",
    "tests/kernels/attention/test_flashinfer.py",
    "tests/kernels/moe/test_flashinfer.py",
    "tests/kernels/quantization/test_flashinfer_scaled_mm.py",
    "tests/kernels/quantization/test_flashinfer_nvfp4_scaled_mm.py",
    "tests/kernels/quantization/test_flashinfer_mxfp8_trtllm.py",
    "tests/v1/attention/test_flashinfer_sparse_mla_sm120_api.py",
)
ALL_SGLANG_PATHS = (
    "test/registered/sampling/test_sampling_mask.py",
    "test/registered/backends/test_flashinfer_fusion_preflight.py",
    "test/registered/attention/test_kda_prefill_flashinfer.py",
    "test/registered/backends/test_flashinfer_trtllm_gen_moe_backend.py",
    "test/registered/backends/test_flashinfer_nvfp4_online_moe_backend.py",
)


def _run(
    *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _populate_frameworks(
    tmp_path: Path, *, omit: str | None = None
) -> tuple[Path, Path]:
    vllm = tmp_path / "vllm"
    sglang = tmp_path / "sglang"
    for rel in ALL_VLLM_PATHS:
        if rel == omit:
            continue
        path = vllm / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# stub\n", encoding="utf-8")
    for rel in ALL_SGLANG_PATHS:
        if rel == omit:
            continue
        path = sglang / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# stub\n", encoding="utf-8")
    return vllm, sglang


def _write_fake_python(path: Path, body: str) -> Path:
    path.write_text(f"#!/usr/bin/env python3\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat_path = Path("/proc") / str(pid) / "stat"
    if stat_path.is_file():
        return (
            stat_path.read_text(encoding="utf-8").rpartition(")")[2].split()[0] != "Z"
        )
    return True


def test_list_targets_reports_all_curated_targets() -> None:
    proc = _run("--list-targets")
    assert proc.returncode == 0
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 12
    assert any("vllm-flashinfer-sampler" in line for line in lines)
    assert any("sglang-flashinfer-nvfp4-moe" in line for line in lines)


@pytest.mark.parametrize(
    "bad_args",
    [
        ("--arch", "foo"),
        ("--arch", "sm0"),
        ("--timeout-sec", "0"),
        ("--timeout-sec", "-5"),
        ("--timeout-sec", "nan"),
        ("--timeout-sec", "inf"),
        ("--target", "does-not-exist"),
        ("--flashinfer-path", "/definitely/missing/flashinfer-dir"),
        ("--vllm-path", "/definitely/missing/vllm-dir"),
    ],
)
def test_invalid_cli_args_exit_2(bad_args: tuple[str, ...]) -> None:
    proc = _run(*bad_args)
    assert proc.returncode == 2
    assert proc.stderr.strip()


@pytest.mark.parametrize(
    ("arch", "expected_planned", "expected_skipped"),
    [
        ("sm86", 6, 6),
        ("sm_86", 6, 6),
        ("sm89", 7, 5),
        ("SM120", 12, 0),
    ],
)
def test_arch_filtering_in_dry_run(
    tmp_path: Path, arch: str, expected_planned: int, expected_skipped: int
) -> None:
    out = tmp_path / "report.json"
    proc = _run("--arch", arch, "--dry-run", "--json-out", str(out))
    assert proc.returncode == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["exit_code"] == 0
    assert data["summary"]["planned"] == expected_planned
    assert data["summary"]["skipped"] == expected_skipped
    assert not list(tmp_path.glob("*.tmp"))


def test_dry_run_validates_target_files_and_fails_closed_when_missing(
    tmp_path: Path,
) -> None:
    vllm, sglang = _populate_frameworks(tmp_path)
    out_ok = tmp_path / "ok.json"
    ok = _run(
        "--arch",
        "sm120",
        "--vllm-path",
        str(vllm),
        "--sglang-path",
        str(sglang),
        "--dry-run",
        "--json-out",
        str(out_ok),
    )
    assert ok.returncode == 0
    assert json.loads(out_ok.read_text(encoding="utf-8"))["summary"]["error"] == 0

    missing_root = tmp_path / "missing"
    vllm_m, sglang_m = _populate_frameworks(
        missing_root, omit="tests/kernels/moe/test_flashinfer.py"
    )
    out_err = tmp_path / "err.json"
    bad = _run(
        "--arch",
        "sm86",
        "--vllm-path",
        str(vllm_m),
        "--sglang-path",
        str(sglang_m),
        "--dry-run",
        "--json-out",
        str(out_err),
    )
    assert bad.returncode == 1
    data = json.loads(out_err.read_text(encoding="utf-8"))
    assert data["summary"]["error"] == 1
    by_name = {row["name"]: row for row in data["targets"]}
    assert by_name["vllm-flashinfer-moe"]["status"] == "error"
    assert "missing_target_file" in by_name["vllm-flashinfer-moe"]["reason"]


def test_live_mode_missing_framework_paths_fails_closed_unless_allowed(
    tmp_path: Path,
) -> None:
    out = tmp_path / "skip.json"
    proc = _run("--arch", "sm86", "--json-out", str(out))
    assert proc.returncode == 2
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"]["skipped"] == 12

    allowed = _run("--arch", "sm86", "--allow-all-skipped")
    assert allowed.returncode == 0


def test_live_execution_propagates_pythonpath_env_and_extra_args(
    tmp_path: Path,
) -> None:
    vllm, sglang = _populate_frameworks(tmp_path)
    fi_dir = tmp_path / "flashinfer_dropin"
    fi_dir.mkdir()
    capture = tmp_path / "captures.jsonl"
    fake_py = _write_fake_python(
        tmp_path / "fake_python.py",
        f"""
import json, os, sys
from pathlib import Path
rec = {{
    "argv": sys.argv[1:],
    "pythonpath": os.environ.get("PYTHONPATH", ""),
    "sampler_flag": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
    "cwd": os.getcwd(),
}}
with Path({str(capture)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec) + "\\n")
""",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = "/existing/site-packages"
    out = tmp_path / "live.json"
    proc = _run(
        "--arch",
        "sm86",
        "--framework",
        "vllm",
        "--target",
        "vllm-flashinfer-sampler",
        "--flashinfer-path",
        str(fi_dir),
        "--vllm-path",
        str(vllm),
        "--sglang-path",
        str(sglang),
        "--python",
        str(fake_py),
        "--json-out",
        str(out),
        "--",
        "-k",
        "boundary",
        env=env,
    )
    assert proc.returncode == 0
    recs = [
        json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()
    ]
    assert len(recs) == 1
    assert recs[0]["pythonpath"].startswith(
        f"{fi_dir.resolve()}{os.pathsep}/existing/site-packages"
    )
    assert recs[0]["sampler_flag"] == "1"
    assert recs[0]["argv"] == [
        "-m",
        "pytest",
        "-q",
        "tests/v1/sample/test_topk_topp_sampler.py",
        "-k",
        "boundary",
    ]
    assert Path(recs[0]["cwd"]).resolve() == vllm.resolve()


def test_mixed_pass_and_fail_exits_1(tmp_path: Path) -> None:
    vllm, sglang = _populate_frameworks(tmp_path)
    fake_py = _write_fake_python(
        tmp_path / "fake_python.py",
        """
import sys
raise SystemExit(1 if "test_topk_topp_sampler.py" in " ".join(sys.argv) else 0)
""",
    )
    out = tmp_path / "mixed.json"
    proc = _run(
        "--arch",
        "sm86",
        "--framework",
        "vllm",
        "--vllm-path",
        str(vllm),
        "--sglang-path",
        str(sglang),
        "--python",
        str(fake_py),
        "--json-out",
        str(out),
    )
    assert proc.returncode == 1
    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]
    assert summary["fail"] == 1
    assert summary["pass"] == 2


def test_timeout_kills_process_group_including_grandchild(tmp_path: Path) -> None:
    vllm, sglang = _populate_frameworks(tmp_path)
    pid_file = tmp_path / "grandchild.pid"
    fake_py = _write_fake_python(
        tmp_path / "hang_python.py",
        f"""
import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({str(pid_file)!r}).write_text(str(child.pid), encoding="utf-8")
time.sleep(60)
""",
    )
    out = tmp_path / "timeout.json"
    proc = _run(
        "--arch",
        "sm86",
        "--target",
        "vllm-flashinfer-sampler",
        "--vllm-path",
        str(vllm),
        "--sglang-path",
        str(sglang),
        "--python",
        str(fake_py),
        "--timeout-sec",
        "0.5",
        "--json-out",
        str(out),
    )
    assert proc.returncode == 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"]["timeout"] == 1
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _pid_alive(grandchild_pid):
        time.sleep(0.05)
    assert not _pid_alive(grandchild_pid), (
        f"grandchild {grandchild_pid} still alive after timeout"
    )


def test_timeout_sigkills_sigterm_ignoring_detached_grandchild(tmp_path: Path) -> None:
    vllm, sglang = _populate_frameworks(tmp_path)
    pid_file = tmp_path / "detached.pid"
    fake_py = _write_fake_python(
        tmp_path / "detached_python.py",
        f"""
import subprocess, sys, time
child_code = (
    "import os, signal, time; "
    "from pathlib import Path; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
    "time.sleep(60)"
)
subprocess.Popen(
    [sys.executable, "-c", child_code],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
time.sleep(60)
""",
    )
    out = tmp_path / "detached_timeout.json"
    proc = _run(
        "--arch",
        "sm86",
        "--target",
        "vllm-flashinfer-sampler",
        "--vllm-path",
        str(vllm),
        "--sglang-path",
        str(sglang),
        "--python",
        str(fake_py),
        "--timeout-sec",
        "0.5",
        "--json-out",
        str(out),
    )
    assert proc.returncode == 1
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["timeout"] == 1
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _pid_alive(grandchild_pid):
        time.sleep(0.05)
    assert not _pid_alive(grandchild_pid), (
        f"detached SIGTERM-ignoring grandchild {grandchild_pid} still alive"
    )


def test_timeout_detached_setsid_pipe_holder_preserves_partial_output(
    tmp_path: Path,
) -> None:
    vllm, sglang = _populate_frameworks(tmp_path)
    pid_file = tmp_path / "setsid_holder.pid"
    fake_py = _write_fake_python(
        tmp_path / "setsid_pipe_holder.py",
        f"""
import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    start_new_session=True,
)
Path({str(pid_file)!r}).write_text(str(child.pid), encoding="utf-8")
sys.stdout.write("PARTIAL_STDOUT_MARKER_11293\\n")
sys.stdout.flush()
sys.stderr.write("PARTIAL_STDERR_MARKER_11293\\n")
sys.stderr.flush()
time.sleep(60)
""",
    )
    out = tmp_path / "setsid_timeout.json"
    started = time.monotonic()
    try:
        proc = _run(
            "--arch",
            "sm86",
            "--target",
            "vllm-flashinfer-sampler",
            "--vllm-path",
            str(vllm),
            "--sglang-path",
            str(sglang),
            "--python",
            str(fake_py),
            "--timeout-sec",
            "0.5",
            "--json-out",
            str(out),
        )
        elapsed = time.monotonic() - started
        assert proc.returncode == 1
        assert elapsed < 20.0, f"runner hung on detached pipe holder ({elapsed:.1f}s)"
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["summary"]["timeout"] == 1
        row = next(r for r in data["targets"] if r["name"] == "vllm-flashinfer-sampler")
        assert "PARTIAL_STDOUT_MARKER_11293" in row["stdout_tail"]
        assert "PARTIAL_STDERR_MARKER_11293" in row["stderr_tail"]
    finally:
        if pid_file.is_file():
            import contextlib
            import signal

            holder_pid = int(pid_file.read_text(encoding="utf-8").strip())
            with contextlib.suppress(ProcessLookupError):
                os.killpg(holder_pid, signal.SIGKILL)
