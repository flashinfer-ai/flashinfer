# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only unit tests for scripts/infra/run_compute_sanitizer.py."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.infra import run_compute_sanitizer as rcs

pytestmark = pytest.mark.cpu_only
_POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32",
    reason="run_compute_sanitizer.py subprocess monitoring is POSIX/Linux-only",
)
_PASSING_JUNIT_XML = (
    '<testsuites><testsuite name="pytest" tests="1" skipped="0" '
    'failures="0" errors="0"/></testsuites>'
)


def _write_fake_sanitizer(
    path: Path,
    *,
    version: str = "2026.3.0.0",
    behavior_code: str = (
        'log_file.write_text("========= COMPUTE-SANITIZER\\n'
        '========= ERROR SUMMARY: 0 errors\\n", encoding="utf-8")\n'
        "if junit_file is not None:\n"
        f'    junit_file.write_text({_PASSING_JUNIT_XML!r}, encoding="utf-8")\n'
        "raise SystemExit(0)"
    ),
) -> Path:
    """Create an executable stub using /bin/sh + quoted python (spaces-safe)."""
    py_path = path.parent / f".{path.name}.py"
    py_path.write_text(
        textwrap.dedent(
            f"""\
            import json, os, sys
            from pathlib import Path

            args = sys.argv[1:]
            if args == ["--version"]:
                print("NVIDIA (R) Compute Sanitizer Version {version}")
                raise SystemExit(0)

            log_file = junit_file = None
            for idx, token in enumerate(args):
                if token == "--log-file" and idx + 1 < len(args):
                    log_file = Path(args[idx + 1].replace("%%", "%"))
                elif token.startswith("--junitxml="):
                    junit_file = Path(token.split("=", 1)[1])

            {textwrap.indent(textwrap.dedent(behavior_code), "            ").lstrip()}
            """
        ),
        encoding="utf-8",
    )
    path.write_text(
        "#!/bin/sh\n"
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(py_path.resolve()))} "$@"\n',
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _run(stub: Path | str, out_dir: Path, *extra: str) -> int:
    return rcs.main(
        ["--sanitizer-bin", str(stub), "--output-dir", str(out_dir), *extra]
    )


def _summary(out_dir: Path, name: str = "summary.json") -> dict[str, Any]:
    return json.loads((out_dir / name).read_text(encoding="utf-8"))


def _sleeper_cmd(pid_file: Path, *, ignore_sigterm: bool = True) -> list[str]:
    ignore = "signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore_sigterm else ""
    code = (
        f"import os, pathlib, signal, sys, time; {ignore}"
        "tmp = pathlib.Path(sys.argv[1] + '.tmp'); "
        "tmp.write_text(str(os.getpid()), encoding='utf-8'); "
        "os.replace(tmp, sys.argv[1]); time.sleep(30)"
    )
    return [sys.executable, "-c", code, str(pid_file)]


def _assert_process_stopped(pid: int) -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        try:
            stat_text = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
        except OSError:
            continue
        if stat_text.rpartition(")")[2].split()[0] == "Z":
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    raise AssertionError(f"descendant process {pid} survived cleanup")


def _defined_test_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    }


def _junit(
    tests: int, skipped: int = 0, failures: int = 0, errors: int = 0
) -> dict[str, Any]:
    return {
        "exists": True,
        "tests": tests,
        "skipped": skipped,
        "failures": failures,
        "errors": errors,
        "executed": max(0, tests - skipped),
    }


def test_builtin_suite_paths_selectors_and_env_invariants() -> None:
    assert "nonquant" in rcs.SUITES
    ast_cache: dict[Path, set[str]] = {}
    for suite_name, targets in rcs.SUITES.items():
        assert targets and len({t.name for t in targets}) == len(targets)
        for target in targets:
            target_tests: set[str] = set()
            for idx, token in enumerate(target.pytest_args):
                if token.startswith("tests/"):
                    file_part, *node_parts = token.split("::")
                    file_path = REPO_ROOT / file_part
                    assert file_path.is_file(), f"missing {file_part} in {suite_name}"
                    defined = ast_cache.setdefault(
                        file_path, _defined_test_names(file_path)
                    )
                    target_tests.update(defined)
                    if node_parts:
                        assert node_parts[-1].split("[", 1)[0] in defined
                elif token == "-k" and idx + 1 < len(target.pytest_args):
                    words = [w.strip("()") for w in target.pytest_args[idx + 1].split()]
                    for pos, word in enumerate(words):
                        if word.startswith("test_") and (
                            pos == 0 or words[pos - 1] != "not"
                        ):
                            assert any(word in name for name in target_tests), (
                                f"{word!r} unmatched"
                            )

    by_name = {t.name: t for t in rcs.SUITES["nonquant"]}
    assert ("FLASHINFER_USE_CUDA_NORM", "0") in by_name["norm-contract-default"].env
    assert ("FLASHINFER_USE_CUDA_NORM", "1") in by_name["norm-contract-cuda"].env
    prefill_args = by_name["fa2-prefill-contract"].pytest_args
    assert "not " not in " ".join(prefill_args) and "fa2" in prefill_args[-1]


@_POSIX_ONLY
def test_summary_schema_and_auto_report_api_errors(tmp_path: Path) -> None:
    for version, tool, expected in (
        ("2026.3.0.0", "memcheck", "extended"),
        ("2025.3.1.0", "memcheck", "explicit"),
        ("2026.3.0.0", "racecheck", None),
    ):
        stub = _write_fake_sanitizer(tmp_path / f"cs-{tool}-{version}", version=version)
        out_dir = tmp_path / f"out-{tool}-{version}"
        assert _run(stub, out_dir, "--tool", tool, "tests/utils/test_norm.py") == 0
        summary = _summary(out_dir)
        assert summary["schema_version"] == 1
        assert summary["report_api_errors"] == expected
        cmd = summary["targets"][0]["command"]
        assert cmd[cmd.index("--target-processes") + 1] == "all"
        if expected is None:
            assert "--report-api-errors" not in cmd
        else:
            assert cmd[cmd.index("--report-api-errors") + 1] == expected

    mode, warn = rcs.resolve_report_api_errors("auto", "")
    assert mode == "explicit" and warn


def test_select_targets_env_and_options(tmp_path: Path) -> None:
    full = rcs.select_targets(
        suite="nonquant", explicit_targets=(), shard_index=0, shard_count=1
    )
    shards = [
        rcs.select_targets(
            suite="nonquant", explicit_targets=(), shard_index=i, shard_count=3
        )
        for i in range(3)
    ]
    assert sorted(t.name for s in shards for t in s) == sorted(t.name for t in full)
    filtered = rcs.select_targets(
        suite="nonquant",
        explicit_targets=(),
        shard_index=0,
        shard_count=1,
        target_filter=["rope-cossin", "sampling-fuzz"],
    )
    assert [t.name for t in filtered] == ["sampling-fuzz", "rope-cossin"]
    dupes = rcs.select_targets(
        suite=None, explicit_targets=["tests/a.py"] * 3, shard_index=0, shard_count=1
    )
    assert [t.name for t in dupes] == ["tests-a.py", "tests-a.py-2", "tests-a.py-3"]
    for bad in (
        dict(suite=None, explicit_targets=(), shard_index=0, shard_count=1),
        dict(
            suite="nonquant",
            explicit_targets=("tests/a.py",),
            shard_index=0,
            shard_count=1,
        ),
        dict(suite="bogus", explicit_targets=(), shard_index=0, shard_count=1),
        dict(suite="nonquant", explicit_targets=(), shard_index=2, shard_count=2),
        dict(
            suite=None,
            explicit_targets=("tests/a.py",),
            shard_index=0,
            shard_count=1,
            target_filter=("rope-cossin",),
        ),
        dict(
            suite="nonquant",
            explicit_targets=(),
            shard_index=0,
            shard_count=1,
            target_filter=("missing",),
        ),
    ):
        with pytest.raises(rcs.ConfigError):
            rcs.select_targets(**bad)  # type: ignore[arg-type]

    opts = rcs.build_sanitizer_options(
        "memcheck", "extended", tmp_path / "dir%100" / "m.log"
    )
    assert opts[opts.index("--log-file") + 1].endswith("dir%%100/m.log")
    assert opts[opts.index("--target-processes") + 1] == "application-only"
    assert opts[opts.index("--report-api-errors") + 1] == "extended"
    opts_all = rcs.build_sanitizer_options(
        "memcheck",
        "extended",
        tmp_path / "m.log",
        target_processes="all",
    )
    assert opts_all[opts_all.index("--target-processes") + 1] == "all"

    target = rcs.SanitizerTarget("t", ("tests/a.py",), (("CUSTOM", "1"),))
    env, overrides = rcs.build_target_env(
        {"HOME": str(tmp_path)}, target, no_cuda_memory_caching=False
    )
    assert env["FLASHINFER_JIT_LINEINFO"] == "1" and env["FLASHINFER_JIT_DEBUG"] == "0"
    assert "PYTORCH_NO_CUDA_MEMORY_CACHING" not in env
    assert env["FLASHINFER_WORKSPACE_BASE"] == str(
        tmp_path / rcs.SANITIZER_WORKSPACE_SUBDIR
    )
    assert overrides["CUSTOM"] == "1"

    env_opt, _ = rcs.build_target_env(
        {
            "HOME": str(tmp_path),
            "FLASHINFER_JIT_DEBUG": "1",
            "FLASHINFER_WORKSPACE_BASE": "/ws",
        },
        target,
        no_cuda_memory_caching=True,
    )
    assert (
        env_opt["FLASHINFER_JIT_DEBUG"] == "1"
        and env_opt["PYTORCH_NO_CUDA_MEMORY_CACHING"] == "1"
    )


def test_cli_validation_dry_run_windows_and_numeric_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for bad_pytest in (
        ["--junitxml=/tmp/x.xml"],
        ["--junitxml", "/tmp/x.xml"],
        ["--junit-xml=/tmp/x.xml"],
        ["--junit-xml", "/tmp/x.xml"],
    ):
        assert rcs.main(["--dry-run", "tests/a.py", "--", *bad_pytest]) == 3
    assert rcs.main(["--dry-run", "--suite", "nonquant", "--", "-k", "rmsnorm"]) == 3

    assert (
        _run(
            tmp_path / "missing-ok",
            tmp_path / "dry",
            "--dry-run",
            "--tool",
            "synccheck",
            "--suite",
            "nonquant",
            "--shard-index",
            "0",
            "--shard-count",
            "2",
        )
        == 0
    )
    dry_out = capsys.readouterr().out
    assert "DRY RUN: tool=synccheck shard=0/2 targets=4" in dry_out
    assert "--target-processes application-only" in dry_out
    assert (
        _run(tmp_path / "missing-ok", tmp_path / "dry2", "--dry-run", "tests/a.py") == 0
    )
    assert "--target-processes all" in capsys.readouterr().out
    assert not (tmp_path / "dry" / "summary.json").exists()
    assert _run(tmp_path / "missing-cs", tmp_path / "o", "tests/a.py") == 3

    for flag, bad_val in (
        ("--timeout-seconds", "nan"),
        ("--timeout-grace-seconds", "inf"),
    ):
        with pytest.raises(SystemExit) as exc:
            rcs.parse_argv([flag, bad_val, "tests/a.py"])
        assert exc.value.code == 2

    # Large shard integer must not crash math.isfinite() with OverflowError.
    huge = "1" + "0" * 309
    assert rcs.parse_argv(["--shard-count", huge, "tests/a.py"])[0].shard_count == int(
        huge
    )

    monkeypatch.setattr(rcs.sys, "platform", "win32")
    assert rcs.main(["tests/a.py"]) == rcs.ExitCode.INFRA_ERROR


@_POSIX_ONLY
@pytest.mark.parametrize(
    ("tool", "stub_exit", "log_body", "junit_body", "expected_exit", "expected_status"),
    [
        (
            "memcheck",
            0,
            "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n",
            _PASSING_JUNIT_XML,
            0,
            "passed",
        ),
        (
            "racecheck",
            0,
            "========= COMPUTE-SANITIZER\n========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n",
            _PASSING_JUNIT_XML,
            0,
            "passed",
        ),
        (
            "memcheck",
            0,
            "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n",
            None,
            1,
            "test_failure",
        ),
        (
            "memcheck",
            0,
            "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n",
            '<testsuites><testsuite tests="0" skipped="0"/></testsuites>',
            1,
            "empty_selection",
        ),
        (
            "synccheck",
            86,
            "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 1 error\n",
            None,
            86,
            "sanitizer_error",
        ),
        (
            "racecheck",
            0,
            "========= COMPUTE-SANITIZER\n========= RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)\n",
            _PASSING_JUNIT_XML,
            86,
            "sanitizer_error",
        ),
        ("memcheck", 0, None, _PASSING_JUNIT_XML, 86, "sanitizer_error"),
        (
            "memcheck",
            255,
            "========= COMPUTE-SANITIZER\n========= Error: Target application terminated before first instrumented API call\n",
            None,
            1,
            "test_failure",
        ),
        (
            "memcheck",
            11,
            "========= COMPUTE-SANITIZER\n========= Error: process didn't terminate successfully\n========= ERROR SUMMARY: 0 errors\n",
            None,
            1,
            "target_crash",
        ),
        (
            "memcheck",
            5,
            "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n",
            None,
            1,
            "empty_selection",
        ),
        (
            "memcheck",
            1,
            "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n",
            None,
            1,
            "test_failure",
        ),
    ],
)
def test_end_to_end_classification(
    tmp_path: Path,
    tool: str,
    stub_exit: int,
    log_body: str | None,
    junit_body: str | None,
    expected_exit: int,
    expected_status: str,
) -> None:
    behavior = f"""\
        if {log_body!r} is not None and log_file is not None:
            log_file.write_text({log_body!r}, encoding="utf-8")
        if {junit_body!r} is not None and junit_file is not None:
            junit_file.write_text({junit_body!r}, encoding="utf-8")
        raise SystemExit({stub_exit})
    """
    stub = _write_fake_sanitizer(tmp_path / "fake-cs", behavior_code=behavior)
    out_dir = tmp_path / "out"
    assert (
        _run(stub, out_dir, "--tool", tool, "tests/utils/test_norm.py") == expected_exit
    )
    summary = _summary(out_dir)
    assert summary["exit_code"] == expected_exit
    assert summary["targets"][0]["status"] == expected_status


@_POSIX_ONLY
def test_unreadable_log_bad_junit_all_skipped_and_log_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unreadable sanitizer log must still classify as SANITIZER_ERROR and write summary.json.
    stub = _write_fake_sanitizer(tmp_path / "unreadable-cs")
    out_u = tmp_path / "out_unreadable"
    real_read_text = Path.read_text

    def _deny_san(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name.endswith(".sanitizer.log"):
            raise PermissionError(f"permission denied: {self}")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _deny_san)
    assert _run(stub, out_u, "tests/a.py") == rcs.ExitCode.SANITIZER_ERROR
    monkeypatch.undo()
    assert "unreadable sanitizer log" in _summary(out_u)["targets"][0]["reason"]

    # Non-numeric JUnit counters, unknown XML encodings, and skipped > tests are unusable.
    for bad_xml in (
        '<testsuites><testsuite tests="unknown" skipped="0"/></testsuites>',
        '<?xml version="1.0" encoding="made-up-encoding"?><testsuite tests="1"/>',
        '<testsuites><testsuite tests="1" skipped="2"/></testsuites>',
        '<testsuites><testsuite tests="5" skipped="0"/><testsuite tests="1" skipped="2"/></testsuites>',
    ):
        p = tmp_path / "bad.xml"
        p.write_text(bad_xml, encoding="utf-8")
        assert rcs.parse_junit_xml(p)["exists"] is False

    # All-skipped fails closed unless --allow-all-skipped is set.
    skip_xml = '<testsuites><testsuite tests="4" skipped="4"/></testsuites>'
    stub_skip = _write_fake_sanitizer(
        tmp_path / "skip-cs",
        behavior_code=f"""\
            log_file.write_text("========= COMPUTE-SANITIZER\\n========= ERROR SUMMARY: 0 errors\\n", encoding="utf-8")
            junit_file.write_text({skip_xml!r}, encoding="utf-8")
            raise SystemExit(0)
        """,
    )
    assert _run(stub_skip, tmp_path / "s1", "tests/a.py") == 1
    assert _run(stub_skip, tmp_path / "s2", "--allow-all-skipped", "tests/a.py") == 0

    # Print-limit trailer is not double-counted; racecheck + ERROR SUMMARY sums cleanly.
    trailer = tmp_path / "trailer.log"
    trailer.write_text(
        "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 33 errors\n"
        "========= ERROR SUMMARY: 31 errors were not printed. Use --print-limit\n",
        encoding="utf-8",
    )
    assert rcs.parse_sanitizer_log("memcheck", trailer)["errors"] == 33

    combo = tmp_path / "combo.log"
    combo.write_text(
        "========= COMPUTE-SANITIZER\n"
        "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n"
        "========= ERROR SUMMARY: 2 errors\n",
        encoding="utf-8",
    )
    assert rcs.parse_sanitizer_log("racecheck", combo)["errors"] == 2


@pytest.mark.parametrize(
    ("junit", "allow_skip", "expected_status", "expected_exit"),
    [
        ({"exists": False}, False, "test_failure", 1),
        (_junit(0), False, "empty_selection", 1),
        (_junit(0, errors=1), False, "test_failure", 1),
        (_junit(3, skipped=3), False, "all_skipped", 1),
        (_junit(3, skipped=3), True, "passed", 0),
        (_junit(2), False, "test_failure", 1),
    ],
)
def test_no_cuda_init_classified_from_junit(
    tmp_path: Path,
    junit: dict[str, Any],
    allow_skip: bool,
    expected_status: str,
    expected_exit: int,
) -> None:
    log = tmp_path / "no_init.log"
    log.write_text(
        "========= COMPUTE-SANITIZER\n"
        "========= Error: Target application terminated before first instrumented API call\n",
        encoding="utf-8",
    )
    status, code, _ = rcs.classify_target_result(
        tool="memcheck",
        returncode=255,
        timed_out=False,
        interrupted_signal=None,
        termination_signal="",
        timeout_seconds=60.0,
        log_summary=rcs.parse_sanitizer_log("memcheck", log),
        pytest_summary=junit,
        allow_all_skipped=allow_skip,
    )
    assert (status, code) == (expected_status, expected_exit)


@_POSIX_ONLY
def test_multi_target_precedence_env_and_relative_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("FLASHINFER_JIT_DEBUG", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_LINEINFO", raising=False)
    env_dump = tmp_path / "env.json"
    behavior = f"""\
        if "first" in args[-1]:
            Path({str(env_dump)!r}).write_text(
                json.dumps({{
                    "LINEINFO": os.environ.get("FLASHINFER_JIT_LINEINFO"),
                    "DEBUG": os.environ.get("FLASHINFER_JIT_DEBUG"),
                    "NO_CACHE": os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING"),
                }}),
                encoding="utf-8",
            )
            log_file.write_text("========= COMPUTE-SANITIZER\\n========= ERROR SUMMARY: 0 errors\\n", encoding="utf-8")
            raise SystemExit(1)
        log_file.write_text(
            "========= COMPUTE-SANITIZER\\n========= Invalid __global__ read of size 4 bytes\\n"
            "========= ERROR SUMMARY: 3 errors\\n",
            encoding="utf-8",
        )
        raise SystemExit(86)
    """
    stub = _write_fake_sanitizer(tmp_path / "rel-cs", behavior_code=behavior)
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "out"
    assert (
        _run(
            "./rel-cs",
            out_dir,
            "--no-cuda-memory-caching",
            "tests/first.py",
            "tests/second.py",
        )
        == 86
    )
    assert "Invalid __global__ read of size 4 bytes" in capsys.readouterr().out
    assert json.loads(env_dump.read_text(encoding="utf-8")) == {
        "LINEINFO": "1",
        "DEBUG": "0",
        "NO_CACHE": "1",
    }
    assert _summary(out_dir)["sanitizer_bin"] == str(stub.resolve())

    # Empty shard writes shard-scoped summary.json and skips execution.
    assert (
        _run(
            stub, out_dir, "--shard-index", "2", "--shard-count", "3", "tests/first.py"
        )
        == 0
    )
    assert (out_dir / "summary.memcheck.shard2of3.json").is_file()


@_POSIX_ONLY
def test_infra_errors_lock_version_decode_and_fixed_clock_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Invalid UTF-8 in --version falls back to empty string (explicit mode).
    bad_ver = tmp_path / "bad-ver-cs"
    bad_ver.write_text(
        "#!/bin/sh\n"
        f"{shlex.quote(sys.executable)} -c 'import sys; sys.stdout.buffer.write(b\"Version 2026.3.0.0\\xff\\n\")'\n",
        encoding="utf-8",
    )
    bad_ver.chmod(0o755)
    assert rcs._read_sanitizer_version(str(bad_ver)) == ""

    # 2. Fixed clock proves sub-10ms deadline is not stretched and expired deadline fires.
    monkeypatch.setattr(rcs.time, "monotonic", lambda: 100.0)
    wait_s, expired = rcs._next_poll_timeout(100.002)
    assert not expired and 0 < wait_s <= 0.002
    assert rcs._next_poll_timeout(99.999) == (0.0, True)
    monkeypatch.undo()

    # 3. Broken shebang and directory-at-artifact-path fail gracefully as infra_error (3).
    broken = tmp_path / "broken-cs"
    broken.write_text("#!/nonexistent/interpreter\n", encoding="utf-8")
    broken.chmod(0o755)
    out_b = tmp_path / "out_broken"
    assert _run(broken, out_b, "tests/a.py") == 3
    assert _summary(out_b)["targets"][0]["status"] == "infra_error"

    stub_ok = _write_fake_sanitizer(tmp_path / "ok-cs")
    out_dir_err = tmp_path / "out_dir_err"
    (out_dir_err / "tests-a.py.memcheck.sanitizer.log").mkdir(parents=True)
    assert _run(stub_ok, out_dir_err, "tests/a.py") == 3
    assert _summary(out_dir_err)["targets"][0]["status"] == "infra_error"

    # 4. Concurrent run on the same --output-dir is rejected cleanly via flock (exit 3).
    out_locked = tmp_path / "locked"
    with rcs._lock_output_dir(out_locked):
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "infra" / "run_compute_sanitizer.py"),
                "--sanitizer-bin",
                str(stub_ok),
                "--output-dir",
                str(out_locked),
                "tests/a.py",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    assert proc.returncode == rcs.ExitCode.INFRA_ERROR
    assert "already holds" in proc.stderr

    # 5. Summary JSON write failure reports outcomes without traceback and preserves higher exit codes.
    out_sum_dir = tmp_path / "out_summary_dir"
    (out_sum_dir / "summary.json").mkdir(parents=True)
    capsys.readouterr()
    assert _run(stub_ok, out_sum_dir, "tests/a.py") == rcs.ExitCode.INFRA_ERROR
    sum_err_out = capsys.readouterr().out
    assert "[PASSED         ] tests-a.py" in sum_err_out
    assert "ERROR: failed to write summary JSON" in sum_err_out
    assert "Summary JSON:" not in sum_err_out

    stub_san_err = _write_fake_sanitizer(
        tmp_path / "san-err-cs",
        behavior_code=(
            'log_file.write_text("========= COMPUTE-SANITIZER\\n'
            "========= Invalid __global__ write of size 4 bytes\\n"
            '========= ERROR SUMMARY: 1 error\\n", encoding="utf-8")\n'
            "raise SystemExit(86)"
        ),
    )
    out_sum_dir_err = tmp_path / "out_summary_dir_err"
    (out_sum_dir_err / "summary.json").mkdir(parents=True)
    lock_held = False
    excerpt_under_lock: list[bool] = []
    real_lock = rcs._lock_output_dir
    real_excerpt = rcs._failure_excerpt

    @contextlib.contextmanager
    def _track_lock(output_dir: Path):
        nonlocal lock_held
        with real_lock(output_dir):
            lock_held = True
            try:
                yield
            finally:
                lock_held = False

    def _track_excerpt(log_path: Path, max_lines: int = 25) -> list[str]:
        excerpt_under_lock.append(lock_held)
        return real_excerpt(log_path, max_lines=max_lines)

    monkeypatch.setattr(rcs, "_lock_output_dir", _track_lock)
    monkeypatch.setattr(rcs, "_failure_excerpt", _track_excerpt)
    assert (
        _run(stub_san_err, out_sum_dir_err, "tests/a.py")
        == rcs.ExitCode.SANITIZER_ERROR
    )
    san_sum_out = capsys.readouterr().out
    assert excerpt_under_lock == [True]
    assert "Invalid __global__ write of size 4 bytes" in san_sum_out
    assert "ERROR: failed to write summary JSON" in san_sum_out


@_POSIX_ONLY
def test_timeout_process_group_cleanup_and_large_log_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1a. Large stdout capture (512 KiB) is tested without a tight wall-clock race.
    stub_large = _write_fake_sanitizer(
        tmp_path / "large-log-cs",
        behavior_code=(
            'chunk = "X" * 4096\n'
            "for _ in range(128):\n"
            "    print(chunk, flush=True)\n"
            'log_file.write_text("========= COMPUTE-SANITIZER\\n========= ERROR SUMMARY: 0 errors\\n", encoding="utf-8")\n'
            f"junit_file.write_text({_PASSING_JUNIT_XML!r}, encoding='utf-8')\n"
            "raise SystemExit(0)"
        ),
    )
    out_large = tmp_path / "out_large"
    assert _run(stub_large, out_large, "tests/a.py") == 0
    assert (out_large / "tests-a.py.memcheck.pytest.log").stat().st_size >= 128 * 4096

    # 1b. Wall-clock timeout fires only after grandchild readiness, then kills SIGTERM-ignoring grandchild.
    desc_pid = tmp_path / "desc.pid"
    stub = _write_fake_sanitizer(
        tmp_path / "wall-cs",
        behavior_code=f"""\
            import subprocess, time
            subprocess.Popen({_sleeper_cmd(desc_pid)!r})
            time.sleep(30)
        """,
    )
    safety_deadline = time.monotonic() + 10.0

    def _expire_after_descendant_ready(
        _wall_deadline: float | None,
    ) -> tuple[float, bool]:
        if desc_pid.is_file() or time.monotonic() >= safety_deadline:
            return 0.0, True
        return 0.02, False

    monkeypatch.setattr(rcs, "_next_poll_timeout", _expire_after_descendant_ready)
    out_wall = tmp_path / "out_wall"
    assert (
        _run(
            stub,
            out_wall,
            "--timeout-seconds",
            "30",
            "--timeout-grace-seconds",
            "0.15",
            "tests/a.py",
        )
        == 124
    )
    monkeypatch.undo()
    assert desc_pid.is_file()
    _assert_process_stopped(int(desc_pid.read_text(encoding="utf-8")))

    # 2. Detached grandchild inheriting stdout is cleaned up immediately after leader exits 0.
    orphan_pid = tmp_path / "orphan.pid"
    leader_script = (
        "import pathlib, subprocess, time\n"
        f"subprocess.Popen({_sleeper_cmd(orphan_pid, ignore_sigterm=False)!r})\n"
        "deadline = time.monotonic() + 5.0\n"
        f"while not pathlib.Path({str(orphan_pid)!r}).is_file() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "print('leader-done', flush=True)\n"
    )
    started = time.monotonic()
    rc, _, timed_out, _, _ = rcs.run_monitored_process(
        [sys.executable, "-c", leader_script],
        env=os.environ,
        cwd=REPO_ROOT,
        pytest_log_path=tmp_path / "orphan.log",
        timeout_seconds=15.0,
        grace_seconds=0.15,
    )
    assert rc == 0 and not timed_out and (time.monotonic() - started) < 5.0
    assert "leader-done" in (tmp_path / "orphan.log").read_text(encoding="utf-8")
    _assert_process_stopped(int(orphan_pid.read_text(encoding="utf-8")))


@_POSIX_ONLY
def test_sigterm_during_and_between_targets_publishes_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. SIGTERM mid-target kills SIGTERM-ignoring grandchild and skips target 2.
    ready = tmp_path / "ready.pid"
    second_ran = tmp_path / "second.ran"
    stub = _write_fake_sanitizer(
        tmp_path / "sig-cs",
        behavior_code=f"""\
            import subprocess, time
            if "second" in args[-1]:
                Path({str(second_ran)!r}).write_text("ran", encoding="utf-8")
                raise SystemExit(0)
            subprocess.Popen({_sleeper_cmd(ready)!r})
            time.sleep(30)
        """,
    )
    out_dir = tmp_path / "sig_out"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "infra" / "run_compute_sanitizer.py"),
            "--sanitizer-bin",
            str(stub),
            "--timeout-grace-seconds",
            "0.15",
            "--output-dir",
            str(out_dir),
            "tests/first.py",
            "tests/second.py",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.is_file()
        pid = int(ready.read_text(encoding="utf-8"))
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 128 + signal.SIGTERM, stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    _assert_process_stopped(pid)
    assert not second_ran.exists()
    assert _summary(out_dir)["exit_code"] == 128 + signal.SIGTERM

    # 2. SIGTERM between targets still writes summary.json with target 1's outcome.
    stub_pass = _write_fake_sanitizer(tmp_path / "between-cs")
    real_parse_junit = rcs.parse_junit_xml

    def _sigterm_after_first(path: Path) -> dict[str, Any]:
        res = real_parse_junit(path)
        os.kill(os.getpid(), signal.SIGTERM)
        return res

    monkeypatch.setattr(rcs, "parse_junit_xml", _sigterm_after_first)
    out_between = tmp_path / "between_out"
    assert (
        _run(stub_pass, out_between, "tests/first.py", "tests/second.py")
        == 128 + signal.SIGTERM
    )
    summary_b = _summary(out_between)
    assert summary_b["exit_code"] == 128 + signal.SIGTERM
    assert [t["status"] for t in summary_b["targets"]] == ["passed"]
