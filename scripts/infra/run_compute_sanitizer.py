#!/usr/bin/env python3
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

"""Run FlashInfer pytest targets under NVIDIA compute-sanitizer (POSIX/Linux).

Exit codes:
  0     All selected targets passed with zero sanitizer errors/hazards.
  1     Pytest failure, target crash, all-skipped, empty selection, or missing JUnit.
  2     CLI usage error (argparse).
  3     Configuration error, missing binary, output-dir lock conflict, or launch failure.
  86    Sanitizer error/hazard reported or missing/unreadable/unparseable sanitizer log.
  124   Wall-clock timeout exceeded.
  128+N Execution interrupted by signal N (e.g. 130=SIGINT, 143=SIGTERM).
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Mapping, Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

try:
    import fcntl
except ImportError:  # pragma: no cover - POSIX-only stdlib module
    fcntl = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.infra.test_sharding.io import atomic_write_json
from scripts.infra.test_sharding.junit import test_suites
from scripts.infra.test_sharding.processes import (
    start_process_group,
    terminate_process_group,
)


class ExitCode(IntEnum):
    OK = 0
    TEST_FAILURE = 1
    INFRA_ERROR = 3
    SANITIZER_ERROR = 86
    TIMEOUT = 124


class ConfigError(ValueError):
    """Raised on invalid CLI arguments, unsupported OS, lock conflict, or missing binary."""


class SanitizerTarget(NamedTuple):
    name: str
    pytest_args: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()


TOOLS = ("memcheck", "racecheck", "synccheck")
REPORT_API_ERROR_MODES = ("auto", "explicit", "extended", "all", "no")
EXTENDED_API_ERRORS_MIN_VERSION = (2026, 1)
DEFAULT_TIMEOUT_SECONDS = 1800.0
DEFAULT_TIMEOUT_GRACE_SECONDS = 30.0
PYTEST_EMPTY_COLLECTION_EXIT_CODE = 5
SUMMARY_SCHEMA_VERSION = 1
SANITIZER_WORKSPACE_SUBDIR = Path(".cache") / "flashinfer-compute-sanitizer"

_SANITIZER_VERSION_RE = re.compile(r"\bVersion\s+(\d{4})\.(\d+)")
# Anchored so --print-limit trailers ("ERROR SUMMARY: N errors were not printed...")
# are not double-counted on top of the real total.
_ERROR_SUMMARY_RE = re.compile(r"^ERROR SUMMARY:\s*(\d+)\s+errors?\s*$")
_RACECHECK_SUMMARY_RE = re.compile(
    r"^RACECHECK SUMMARY:\s*(\d+)\s+hazards?\s+displayed\s*"
    r"\((\d+)\s+errors?,\s*(\d+)\s+warnings?\)"
)
_NumT = TypeVar("_NumT", int, float)
_NORM_EXPR = "test_rmsnorm_output_contract or test_norm_pdl_matches_plain_launch"

# Curated non-quantized preset validated under compute-sanitizer on Blackwell (sm120).
# Selectors are explicit whitelists so multi-arch CI runners do not pull in unvalidated backends.
# norm-contract-default exercises FlashInfer's default norm dispatch (CuTe DSL when
# nvidia-cutlass-dsl is installed, CUDA JIT fallback otherwise); norm-contract-cuda forces CUDA JIT.
SUITES: dict[str, tuple[SanitizerTarget, ...]] = {
    "nonquant": (
        SanitizerTarget("sampling-fuzz", ("tests/utils/test_sampling_fuzz.py",)),
        SanitizerTarget(
            "norm-contract-default",
            ("tests/utils/test_norm.py", "-k", _NORM_EXPR),
            (("FLASHINFER_USE_CUDA_NORM", "0"),),
        ),
        SanitizerTarget(
            "norm-contract-cuda",
            ("tests/utils/test_norm.py", "-k", _NORM_EXPR),
            (("FLASHINFER_USE_CUDA_NORM", "1"),),
        ),
        SanitizerTarget(
            "rope-cossin",
            ("tests/attention/test_rope.py", "-k", "test_rope_cos_sin_cache"),
        ),
        SanitizerTarget(
            "page-append",
            ("tests/attention/test_page.py::test_append_paged_kv_cache",),
        ),
        SanitizerTarget(
            "fa2-prefill-contract",
            (
                "tests/attention/test_paged_query_lengths_contract.py",
                "-k",
                "test_rejected_query_mask_preserves_accepted_plan and fa2",
            ),
        ),
        SanitizerTarget(
            "fa2-decode-contract",
            (
                "tests/attention/test_batch_decode_kernels.py",
                "-k",
                "test_paged_decode_extreme_negative_logits or "
                "test_tensor_core_decode_cuda_graph_padding_without_split_kv",
            ),
        ),
    ),
}


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return slug[:80] if slug else "target"


def resolve_sanitizer_binary(explicit_path: str | None) -> str:
    """Locate the compute-sanitizer executable as an absolute path or raise ConfigError."""
    candidates = (
        (explicit_path,)
        if explicit_path
        else ("compute-sanitizer", "/usr/local/cuda/bin/compute-sanitizer")
    )
    for raw in candidates:
        if os.sep in raw or (os.altsep and os.altsep in raw):
            path = Path(raw)
            if path.is_file() and os.access(path, os.X_OK):
                return str(path.resolve())
        elif found := shutil.which(raw):
            return str(Path(found).resolve())
    raise ConfigError(
        f"compute-sanitizer binary not found or not executable: {explicit_path}"
        if explicit_path
        else "compute-sanitizer not found on PATH or at /usr/local/cuda/bin/compute-sanitizer"
    )


def _read_sanitizer_version(sanitizer_bin: str) -> str:
    with contextlib.suppress(OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
        proc = subprocess.run(
            [sanitizer_bin, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            return " ".join(ln.strip() for ln in proc.stdout.splitlines() if ln.strip())
    return ""


def resolve_report_api_errors(
    requested: str, sanitizer_version: str
) -> tuple[str, str]:
    """Resolve ``auto`` to a concrete memcheck mode; return (mode, warning)."""
    if requested != "auto":
        return requested, ""
    match = _SANITIZER_VERSION_RE.search(sanitizer_version)
    if match is None:
        return (
            "explicit",
            "could not read compute-sanitizer version; --report-api-errors=auto falls back to explicit",
        )
    if (int(match.group(1)), int(match.group(2))) >= EXTENDED_API_ERRORS_MIN_VERSION:
        return "extended", ""
    return "explicit", ""


def build_sanitizer_options(
    tool: str,
    report_api_errors: str,
    log_file: Path,
    *,
    target_processes: str = "application-only",
) -> list[str]:
    """Construct compute-sanitizer options placed before the pytest command."""
    options = [
        "--tool",
        tool,
        "--error-exitcode",
        str(int(ExitCode.SANITIZER_ERROR)),
        # compute-sanitizer expands %p/%q{...} in --log-file and errors on bare %.
        "--log-file",
        str(log_file).replace("%", "%%"),
        "--target-processes",
        target_processes,
        "--check-exit-code",
        "yes",
        "--print-limit",
        "50",
        "--launch-timeout",
        "600",
        "--kill",
    ]
    if tool == "memcheck":
        options.extend(("--report-api-errors", report_api_errors))
    elif tool == "racecheck":
        options.extend(
            ("--racecheck-detect-level", "warn", "--racecheck-report", "all")
        )
    return options


def build_target_env(
    base_env: Mapping[str, str],
    target: SanitizerTarget,
    *,
    no_cuda_memory_caching: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build subprocess environment and return (full_env, applied_overrides)."""
    env, overrides = dict(base_env), {}
    for key, value in (
        ("PYTHONUNBUFFERED", "1"),
        ("FLASHINFER_JIT_LINEINFO", "1"),
        ("FLASHINFER_JIT_DEBUG", "0"),
    ):
        if not env.get(key):
            env[key] = overrides[key] = value
    if no_cuda_memory_caching:
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = overrides[
            "PYTORCH_NO_CUDA_MEMORY_CACHING"
        ] = "1"
    for key, value in target.env:
        env[key] = overrides[key] = value
    # -lineinfo is not part of FlashInfer's JIT cache path, so isolate sanitizer builds.
    if env.get("FLASHINFER_JIT_LINEINFO") == "1" and not env.get(
        "FLASHINFER_WORKSPACE_BASE"
    ):
        with contextlib.suppress(RuntimeError):
            home = Path(env["HOME"]) if env.get("HOME") else Path.home()
            ws = str(home / SANITIZER_WORKSPACE_SUBDIR)
            env["FLASHINFER_WORKSPACE_BASE"] = overrides[
                "FLASHINFER_WORKSPACE_BASE"
            ] = ws
    return env, overrides


def select_targets(
    *,
    suite: str | None,
    explicit_targets: Sequence[str],
    shard_index: int,
    shard_count: int,
    target_filter: Sequence[str] = (),
) -> list[SanitizerTarget]:
    """Resolve suite or explicit pytest targets and apply deterministic sharding."""
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ConfigError(
            f"invalid shard {shard_index}/{shard_count}: require 0 <= shard-index < shard-count"
        )
    if bool(suite) == bool(explicit_targets):
        raise ConfigError("pass either --suite <name> or explicit pytest targets")
    if target_filter and not suite:
        raise ConfigError("--target can only be used with --suite")

    if suite:
        if suite not in SUITES:
            raise ConfigError(
                f"unknown suite {suite!r}; available: {', '.join(sorted(SUITES))}"
            )
        all_targets = list(SUITES[suite])
        if target_filter:
            valid = {t.name for t in all_targets}
            unknown = [name for name in target_filter if name not in valid]
            if unknown:
                raise ConfigError(
                    f"unknown --target {unknown!r} for suite {suite!r}; "
                    f"available: {', '.join(sorted(valid))}"
                )
            wanted = set(target_filter)
            all_targets = [t for t in all_targets if t.name in wanted]
    else:
        used: set[str] = set()
        all_targets = []
        for raw in explicit_targets:
            base = _slugify(raw)
            name, suffix = base, 2
            while name in used:
                name, suffix = f"{base}-{suffix}", suffix + 1
            used.add(name)
            all_targets.append(SanitizerTarget(name, (raw,)))
    return all_targets[shard_index::shard_count]


def parse_sanitizer_log(tool: str, log_path: Path) -> dict[str, Any]:
    """Parse compute-sanitizer --log-file text into structured counts."""
    base: dict[str, Any] = {
        "exists": False,
        "summary_found": False,
        "errors": 0,
        "warnings": 0,
        "hazards": 0,
        "aborted": False,
        "no_cuda_init": False,
        "summary_line": "",
        "detail": "",
    }
    try:
        raw_text = log_path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return {**base, "detail": f"missing sanitizer log: {log_path}"}
    except OSError as error:
        return {
            **base,
            "exists": True,
            "detail": f"unreadable sanitizer log {log_path}: {error}",
        }

    lines = [
        ln.removeprefix("=========").strip()
        for ln in raw_text.splitlines()
        if ln.strip()
    ]
    base["exists"] = True
    base["aborted"] = any(
        "process didn't terminate successfully" in ln.lower() for ln in lines
    )
    base["no_cuda_init"] = any(
        "terminated before first instrumented api call" in ln.lower() for ln in lines
    )
    race = [(ln, m) for ln in lines if (m := _RACECHECK_SUMMARY_RE.search(ln))]
    errs = [(ln, m) for ln in lines if (m := _ERROR_SUMMARY_RE.search(ln))]
    err_total = sum(int(m.group(1)) for _, m in errs)
    err_line = next(
        (ln for ln, m in errs if int(m.group(1)) > 0), errs[-1][0] if errs else ""
    )

    if tool == "racecheck" and race:
        hazards = sum(int(m.group(1)) for _, m in race)
        race_errs = sum(int(m.group(2)) for _, m in race)
        warnings = sum(int(m.group(3)) for _, m in race)
        race_line = next(
            (ln for ln, m in race if any(int(m.group(i)) > 0 for i in (1, 2, 3))),
            race[-1][0],
        )
        return {
            **base,
            "summary_found": True,
            "errors": race_errs + err_total,
            "warnings": warnings,
            "hazards": hazards,
            "summary_line": f"{race_line}; {err_line}" if err_total > 0 else race_line,
        }
    if errs:
        return {
            **base,
            "summary_found": True,
            "errors": err_total,
            "summary_line": err_line,
        }
    excerpt = next(
        (ln for ln in lines if "error" in ln.lower()),
        next((ln for ln in reversed(lines) if ln.upper() != "COMPUTE-SANITIZER"), ""),
    )
    detail = "sanitizer log does not contain an ERROR/RACECHECK SUMMARY line"
    return {**base, "detail": f"{detail} ({excerpt[:200]})" if excerpt else detail}


def parse_junit_xml(junit_path: Path) -> dict[str, Any]:
    """Parse pytest JUnit XML report into executed/skipped counts."""
    empty = {
        "exists": False,
        "tests": 0,
        "skipped": 0,
        "failures": 0,
        "errors": 0,
        "executed": 0,
    }
    try:
        suites = test_suites(ET.parse(junit_path).getroot())
        if not suites:
            return empty
        tests = skipped = failures = errors = 0
        for suite in suites:
            s_tests = int(suite.attrib.get("tests", "0"))
            s_skipped = int(suite.attrib.get("skipped", "0"))
            s_failures = int(suite.attrib.get("failures", "0"))
            s_errors = int(suite.attrib.get("errors", "0"))
            if min(s_tests, s_skipped, s_failures, s_errors) < 0 or s_skipped > s_tests:
                return empty
            tests += s_tests
            skipped += s_skipped
            failures += s_failures
            errors += s_errors
    except (ET.ParseError, OSError, ValueError, LookupError):
        return empty
    return {
        "exists": True,
        "tests": tests,
        "skipped": skipped,
        "failures": failures,
        "errors": errors,
        "executed": tests - skipped,
    }


def classify_target_result(
    *,
    tool: str,
    returncode: int | None,
    timed_out: bool,
    interrupted_signal: int | None,
    termination_signal: str,
    timeout_seconds: float,
    log_summary: Mapping[str, Any],
    pytest_summary: Mapping[str, Any],
    allow_all_skipped: bool = False,
) -> tuple[str, int, str]:
    """Map process result + sanitizer/pytest summaries to (status, exit_code, reason)."""
    if interrupted_signal is not None:
        return (
            "interrupted",
            128 + interrupted_signal,
            f"interrupted by signal {interrupted_signal}",
        )
    if timed_out:
        return (
            "timeout",
            int(ExitCode.TIMEOUT),
            f"exceeded wall-clock ({timeout_seconds:g}s) timeout (terminated via {termination_signal})",
        )
    if returncode == ExitCode.SANITIZER_ERROR:
        msg = (
            log_summary["summary_line"]
            or log_summary["detail"]
            or f"compute-sanitizer exited with {int(ExitCode.SANITIZER_ERROR)}"
        )
        return "sanitizer_error", int(ExitCode.SANITIZER_ERROR), msg

    if not log_summary["summary_found"]:
        if log_summary["no_cuda_init"]:
            return _classify_junit(
                pytest_summary,
                allow_all_skipped=allow_all_skipped,
                prefix="target exited before initializing CUDA",
                require_cuda=True,
            )
        return (
            "sanitizer_error",
            int(ExitCode.SANITIZER_ERROR),
            log_summary["detail"] or "missing sanitizer summary",
        )

    race_tripped = tool == "racecheck" and (
        log_summary["errors"] > 0 or log_summary["warnings"] > 0
    )
    if log_summary["errors"] > 0 or race_tripped:
        return (
            "sanitizer_error",
            int(ExitCode.SANITIZER_ERROR),
            log_summary["summary_line"]
            or f"sanitizer reported {log_summary['errors']} error(s)",
        )
    if log_summary["aborted"]:
        return (
            "target_crash",
            1,
            f"target process did not terminate cleanly (returncode={returncode})",
        )
    if returncode == PYTEST_EMPTY_COLLECTION_EXIT_CODE:
        return "empty_selection", 1, "pytest collected/selected 0 tests (exit code 5)"
    if returncode != 0:
        return "test_failure", 1, f"pytest exited with code {returncode}"

    status, code, reason = _classify_junit(
        pytest_summary, allow_all_skipped=allow_all_skipped
    )
    if status == "passed" and not reason:
        reason = log_summary["summary_line"] or "0 errors"
    return status, code, reason


def _classify_junit(
    pytest_summary: Mapping[str, Any],
    *,
    allow_all_skipped: bool,
    prefix: str = "",
    require_cuda: bool = False,
) -> tuple[str, int, str]:
    lead = f"{prefix}: " if prefix else ""
    if not pytest_summary["exists"]:
        return "test_failure", 1, f"{lead}missing or invalid JUnit report"
    if pytest_summary["failures"] or pytest_summary["errors"]:
        return (
            "test_failure",
            1,
            f"{lead}{pytest_summary['failures']} failure(s), {pytest_summary['errors']} error(s)",
        )
    if pytest_summary["tests"] == 0:
        return "empty_selection", 1, f"{lead}pytest collected/selected 0 tests"
    if pytest_summary["executed"] == 0:
        if allow_all_skipped:
            return (
                "passed",
                0,
                f"{lead}all {pytest_summary['tests']} test(s) skipped (accepted by --allow-all-skipped)",
            )
        return (
            "all_skipped",
            1,
            f"{lead}all {pytest_summary['tests']} collected test(s) were skipped "
            "(0 executed; pass --allow-all-skipped to accept)",
        )
    if require_cuda:
        return (
            "test_failure",
            1,
            f"{lead}{pytest_summary['executed']} test(s) ran without any observed CUDA call",
        )
    return "passed", 0, ""


def overall_exit_code(
    outcomes: Sequence[Mapping[str, Any]], interrupted_signal: int | None = None
) -> int:
    """Compute overall exit code: interrupted > 86 > 124 > 3 > 1 > 0."""
    if interrupted_signal is not None:
        return 128 + interrupted_signal
    for outcome in outcomes:
        if outcome["status"] == "interrupted":
            return int(outcome["exit_code"])
    codes = {int(outcome["exit_code"]) for outcome in outcomes}
    for code in (
        ExitCode.SANITIZER_ERROR,
        ExitCode.TIMEOUT,
        ExitCode.INFRA_ERROR,
        ExitCode.TEST_FAILURE,
    ):
        if int(code) in codes:
            return int(code)
    return int(ExitCode.OK)


class _SignalState:
    def __init__(self) -> None:
        self.active_process: subprocess.Popen[bytes] | None = None
        self.received_signal: int | None = None


@contextlib.contextmanager
def _forward_termination_signals(state: _SignalState) -> Iterator[None]:
    """Forward SIGTERM/SIGINT to the active child process group; escalate repeat SIGINT."""
    prev_term, prev_int = (
        signal.getsignal(signal.SIGTERM),
        signal.getsignal(signal.SIGINT),
    )
    seen_sigint = False

    def _handler(signum: int, _frame: object) -> None:
        nonlocal seen_sigint
        if state.received_signal is None:
            state.received_signal = signum
        if (proc := state.active_process) is None:
            return
        sig = signal.SIGKILL if (signum == signal.SIGINT and seen_sigint) else signum
        if signum == signal.SIGINT:
            seen_sigint = True
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, sig)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def _next_poll_timeout(wall_deadline: float | None) -> tuple[float, bool]:
    if wall_deadline is None:
        return 0.25, False
    remaining = wall_deadline - time.monotonic()
    if remaining <= 0:
        return 0.0, True
    return min(0.25, remaining), False


def run_monitored_process(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    pytest_log_path: Path,
    timeout_seconds: float,
    grace_seconds: float,
    signal_state: _SignalState | None = None,
) -> tuple[int | None, float, bool, str, int | None]:
    """Run ``command`` in its own process group, logging to ``pytest_log_path``.

    Returns (returncode, elapsed_seconds, timed_out, termination_signal, interrupted_signal).
    """
    pytest_log_path.parent.mkdir(parents=True, exist_ok=True)
    timed_out, termination_signal = False, ""
    local_signals = signal_state is None
    sig_state = signal_state or _SignalState()
    process: subprocess.Popen[bytes] | None = None
    group_cleaned = False

    def _terminate_once(proc: subprocess.Popen[bytes]) -> str:
        nonlocal group_cleaned
        group_cleaned = True
        return terminate_process_group(proc, grace_seconds)

    def _cleanup() -> None:
        # Clean up the whole process group even after leader exit so detached workers die.
        try:
            if process is not None and not group_cleaned:
                with contextlib.suppress(OSError):
                    _terminate_once(process)
        finally:
            if sig_state.active_process is process:
                sig_state.active_process = None

    with contextlib.ExitStack() as stack:
        log_stream = stack.enter_context(pytest_log_path.open("wb"))
        if local_signals:
            stack.enter_context(_forward_termination_signals(sig_state))
        stack.callback(_cleanup)
        if sig_state.received_signal is not None:
            return None, 0.0, False, "", sig_state.received_signal

        process = start_process_group(
            command, cwd=cwd, env=dict(env), stdout=log_stream, stderr=subprocess.STDOUT
        )
        sig_state.active_process = process
        started = time.monotonic()
        wall_deadline = started + timeout_seconds if timeout_seconds > 0 else None

        while sig_state.received_signal is None and process.poll() is None:
            wait_s, expired = _next_poll_timeout(wall_deadline)
            if expired:
                timed_out, termination_signal = True, _terminate_once(process)
                break
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=wait_s)

        if sig_state.received_signal is not None and not termination_signal:
            termination_signal = _terminate_once(process)
        elif not timed_out and _next_poll_timeout(wall_deadline)[1]:
            timed_out, termination_signal = True, _terminate_once(process)
        returncode = process.poll()

    return (
        returncode,
        time.monotonic() - started,
        timed_out,
        termination_signal,
        sig_state.received_signal,
    )


@contextlib.contextmanager
def _lock_output_dir(output_dir: Path) -> Iterator[None]:
    """Prevent concurrent invocations from clobbering shared artifacts in ``output_dir``."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        lock_path = output_dir / ".run.lock"
        lock_file = lock_path.open("a+", encoding="utf-8")
    except OSError as error:
        raise ConfigError(
            f"cannot open output-dir lock in {output_dir}: {error}"
        ) from error
    with lock_file:
        if fcntl is not None:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ConfigError(
                    f"another compute-sanitizer run already holds {lock_path}; "
                    "use a separate --output-dir for concurrent runs"
                ) from error
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _bounded_number(
    cast: Callable[[str], _NumT], *, min_value: float = 0, strict: bool = False
) -> Callable[[str], _NumT]:
    def _parse(value: str) -> _NumT:
        parsed = cast(value)
        if (isinstance(parsed, float) and not math.isfinite(parsed)) or (
            parsed <= min_value if strict else parsed < min_value
        ):
            bound = f"> {min_value:g}" if strict else f">= {min_value:g}"
            raise argparse.ArgumentTypeError(f"must be finite and {bound}")
        return parsed

    return _parse


def parse_argv(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    """Parse CLI arguments, splitting optional ``-- <extra pytest args>`` first."""
    parser = argparse.ArgumentParser(
        description="Run FlashInfer pytest targets under NVIDIA compute-sanitizer (POSIX/Linux).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("--tool", choices=TOOLS, default="memcheck")
    add(
        "--suite",
        choices=sorted(SUITES),
        help="built-in preset (exclusive with explicit targets)",
    )
    add(
        "--target",
        action="append",
        default=[],
        help="filter --suite to named target(s)",
    )
    add("--shard-index", type=_bounded_number(int, min_value=0), default=0)
    add("--shard-count", type=_bounded_number(int, min_value=0, strict=True), default=1)
    add("--sanitizer-bin", default=None, help="explicit path to compute-sanitizer")
    add(
        "--report-api-errors",
        choices=REPORT_API_ERROR_MODES,
        default="auto",
        help="memcheck --report-api-errors mode (auto=extended on 2026.1+, explicit otherwise)",
    )
    add(
        "--no-cuda-memory-caching",
        action="store_true",
        help="set PYTORCH_NO_CUDA_MEMORY_CACHING=1 (opt-in: breaks CUDA graph capture)",
    )
    add(
        "--allow-all-skipped",
        action="store_true",
        help="accept 100%% skipped pytest targets",
    )
    add(
        "--timeout-seconds",
        type=_bounded_number(float, min_value=0),
        default=DEFAULT_TIMEOUT_SECONDS,
        help="per-target wall-clock timeout (0 disables)",
    )
    add(
        "--timeout-grace-seconds",
        type=_bounded_number(float, min_value=0),
        default=DEFAULT_TIMEOUT_GRACE_SECONDS,
        help="SIGTERM->SIGKILL grace period",
    )
    add("--output-dir", type=Path, default=Path("./compute-sanitizer-results"))
    add(
        "--dry-run",
        action="store_true",
        help="print resolved commands without executing",
    )
    add(
        "targets",
        nargs="*",
        help="explicit pytest targets/node IDs (append -- <pytest args>)",
    )

    raw = list(argv)
    if "--" in raw:
        split_at = raw.index("--")
        return parser.parse_args(raw[:split_at]), raw[split_at + 1 :]
    return parser.parse_args(raw), []


def _validate_extra_pytest_args(
    targets: Sequence[SanitizerTarget], extra_pytest_args: Sequence[str]
) -> None:
    for token in extra_pytest_args:
        if token in ("--junitxml", "--junit-xml") or token.startswith(
            ("--junitxml=", "--junit-xml=")
        ):
            raise ConfigError(
                "do not pass --junitxml/--junit-xml in extra pytest args; "
                "the wrapper manages JUnit XML output"
            )
    has_extra_k = any(
        token == "-k" or (token.startswith("-k") and len(token) > 2)
        for token in extra_pytest_args
    )
    if has_extra_k and any("-k" in target.pytest_args for target in targets):
        raise ConfigError(
            "cannot pass -k in extra pytest args when a --suite target already defines -k"
        )


def _safe_print(text: str) -> None:
    with contextlib.suppress(OSError):
        print(text, flush=True)


def _failure_excerpt(log_path: Path, max_lines: int = 25) -> list[str]:
    try:
        lines = [
            ln
            for ln in log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if ln.strip()
        ]
    except FileNotFoundError:
        return []
    except OSError as error:
        return [f"    (could not read {log_path.name}: {error})"]
    if not lines:
        return []
    out = [f"    --- excerpt ({log_path.name}) ---"]
    out.extend(f"    {ln}" for ln in lines[:max_lines])
    if len(lines) > max_lines:
        out.append(f"    ... ({len(lines) - max_lines} more lines in {log_path})")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    started_at, started_monotonic = time.time(), time.monotonic()
    try:
        args, extra_pytest_args = parse_argv(sys.argv[1:] if argv is None else argv)
        targets = select_targets(
            suite=args.suite,
            explicit_targets=args.targets,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            target_filter=args.target,
        )
        _validate_extra_pytest_args(targets, extra_pytest_args)
        output_dir = args.output_dir.resolve()
        summary_path = output_dir / (
            f"summary.{args.tool}.shard{args.shard_index}of{args.shard_count}.json"
            if args.shard_count > 1
            else "summary.json"
        )
        report_api_errors_requested = args.report_api_errors
        if args.dry_run:
            try:
                sanitizer_bin = resolve_sanitizer_binary(args.sanitizer_bin)
                sanitizer_version = _read_sanitizer_version(sanitizer_bin)
            except ConfigError:
                sanitizer_bin, sanitizer_version = (
                    args.sanitizer_bin or "compute-sanitizer",
                    "",
                )
        else:
            if sys.platform == "win32":
                raise ConfigError(
                    "run_compute_sanitizer.py requires POSIX/Linux monitoring"
                )
            sanitizer_bin = resolve_sanitizer_binary(args.sanitizer_bin)
            sanitizer_version = _read_sanitizer_version(sanitizer_bin)

        if args.tool == "memcheck":
            args.report_api_errors, warning = resolve_report_api_errors(
                args.report_api_errors, sanitizer_version
            )
            if warning:
                print(f"WARNING: {warning}", file=sys.stderr)

        # Curated --suite presets are validated as parent-only; explicit pytest targets
        # may spawn CUDA child processes (e.g. torch.compile CUDA-graph tests).
        target_processes = "application-only" if args.suite else "all"
        plans = []
        for target in targets:
            san_log = output_dir / f"{target.name}.{args.tool}.sanitizer.log"
            pytest_log = output_dir / f"{target.name}.{args.tool}.pytest.log"
            junit_xml = output_dir / f"{target.name}.{args.tool}.junit.xml"
            command = [
                sanitizer_bin,
                *build_sanitizer_options(
                    args.tool,
                    args.report_api_errors,
                    san_log,
                    target_processes=target_processes,
                ),
                sys.executable,
                "-m",
                "pytest",
                f"--junitxml={junit_xml}",
                *target.pytest_args,
                *extra_pytest_args,
            ]
            env, overrides = build_target_env(
                os.environ, target, no_cuda_memory_caching=args.no_cuda_memory_caching
            )
            plans.append(
                (target, command, env, overrides, san_log, pytest_log, junit_xml)
            )

        if args.dry_run:
            print(
                f"DRY RUN: tool={args.tool} shard={args.shard_index}/{args.shard_count} "
                f"targets={len(targets)}"
            )
            for target, command, _, overrides, *_ in plans:
                env_s = " ".join(
                    f"{k}={shlex.quote(v)}" for k, v in sorted(overrides.items())
                )
                print(f"[{target.name}] {env_s} {shlex.join(command)}".strip())
            return int(ExitCode.OK)

        return _execute_plans(
            args=args,
            plans=plans,
            output_dir=output_dir,
            summary_path=summary_path,
            sanitizer_bin=sanitizer_bin,
            sanitizer_version=sanitizer_version,
            report_api_errors_requested=report_api_errors_requested,
            started_at=started_at,
            started_monotonic=started_monotonic,
        )
    except ConfigError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return int(ExitCode.INFRA_ERROR)


def _execute_plans(
    *,
    args: argparse.Namespace,
    plans: Sequence[
        tuple[
            SanitizerTarget, list[str], dict[str, str], dict[str, str], Path, Path, Path
        ]
    ],
    output_dir: Path,
    summary_path: Path,
    sanitizer_bin: str,
    sanitizer_version: str,
    report_api_errors_requested: str,
    started_at: float,
    started_monotonic: float,
) -> int:
    outcomes: list[dict[str, Any]] = []
    sig_state = _SignalState()
    with _lock_output_dir(output_dir):
        with _forward_termination_signals(sig_state):
            for idx, (
                target,
                command,
                env,
                overrides,
                san_log,
                pytest_log,
                junit_xml,
            ) in enumerate(plans, start=1):
                if sig_state.received_signal is not None:
                    break
                _safe_print(
                    f"\n=== [{idx}/{len(plans)}] {target.name} ({args.tool}) ===\n"
                    f"Command: {shlex.join(command)}\nPytest log: {pytest_log}"
                )
                try:
                    san_log.unlink(missing_ok=True)
                    junit_xml.unlink(missing_ok=True)
                    rc, elapsed, timed_out, term_sig, interrupted = (
                        run_monitored_process(
                            command,
                            env=env,
                            cwd=REPO_ROOT,
                            pytest_log_path=pytest_log,
                            timeout_seconds=args.timeout_seconds,
                            grace_seconds=args.timeout_grace_seconds,
                            signal_state=sig_state,
                        )
                    )
                except OSError as error:
                    outcomes.append(
                        {
                            "name": target.name,
                            "status": "infra_error",
                            "exit_code": int(ExitCode.INFRA_ERROR),
                            "raw_returncode": None,
                            "elapsed_seconds": 0.0,
                            "command": list(command),
                            "env_overrides": overrides,
                            "sanitizer_log": str(san_log),
                            "pytest_log": str(pytest_log),
                            "junit_xml": str(junit_xml),
                            "sanitizer_summary": {
                                "exists": False,
                                "summary_found": False,
                            },
                            "pytest_summary": {"exists": False},
                            "reason": f"target setup/launch failed: {error}",
                        }
                    )
                    continue

                log_summary = parse_sanitizer_log(args.tool, san_log)
                pytest_summary = parse_junit_xml(junit_xml)
                status, exit_code, reason = classify_target_result(
                    tool=args.tool,
                    returncode=rc,
                    timed_out=timed_out,
                    interrupted_signal=interrupted,
                    termination_signal=term_sig,
                    timeout_seconds=args.timeout_seconds,
                    log_summary=log_summary,
                    pytest_summary=pytest_summary,
                    allow_all_skipped=args.allow_all_skipped,
                )
                outcomes.append(
                    {
                        "name": target.name,
                        "status": status,
                        "exit_code": exit_code,
                        "raw_returncode": rc,
                        "elapsed_seconds": round(elapsed, 3),
                        "command": list(command),
                        "env_overrides": overrides,
                        "sanitizer_log": str(san_log),
                        "pytest_log": str(pytest_log),
                        "junit_xml": str(junit_xml),
                        "sanitizer_summary": log_summary,
                        "pytest_summary": pytest_summary,
                        "reason": reason,
                    }
                )
                if sig_state.received_signal is not None:
                    break

        # Finalization boundary: default SIGTERM/SIGINT restored before committing summary.
        overall_code = overall_exit_code(outcomes, sig_state.received_signal)
        summary_write_error: str | None = None
        try:
            atomic_write_json(
                summary_path,
                {
                    "schema_version": SUMMARY_SCHEMA_VERSION,
                    "tool": args.tool,
                    "suite": args.suite,
                    "shard_index": args.shard_index,
                    "shard_count": args.shard_count,
                    "sanitizer_bin": sanitizer_bin,
                    "sanitizer_version": sanitizer_version,
                    "no_cuda_memory_caching": args.no_cuda_memory_caching,
                    "report_api_errors": args.report_api_errors
                    if args.tool == "memcheck"
                    else None,
                    "report_api_errors_requested": (
                        report_api_errors_requested if args.tool == "memcheck" else None
                    ),
                    "allow_all_skipped": args.allow_all_skipped,
                    "started_at": started_at,
                    "ended_at": time.time(),
                    "elapsed_seconds": round(time.monotonic() - started_monotonic, 3),
                    "exit_code": overall_code,
                    "targets": outcomes,
                },
            )
        except OSError as error:
            summary_write_error = (
                f"failed to write summary JSON {summary_path}: {error}"
            )
            if overall_code == int(ExitCode.OK):
                overall_code = int(ExitCode.INFRA_ERROR)
        excerpts = {
            idx: _failure_excerpt(Path(item["sanitizer_log"]))
            for idx, item in enumerate(outcomes)
            if item["status"] == "sanitizer_error"
        }

    summary_lines = [
        f"\n{'=' * 42}\nCOMPUTE-SANITIZER SUMMARY (tool={args.tool})\n{'=' * 42}"
    ]
    if not outcomes:
        summary_lines.append("  (no targets assigned to this shard)")
    for idx, item in enumerate(outcomes):
        summary_lines.append(
            f"  [{item['status'].upper():15s}] {item['name']} "
            f"({item['elapsed_seconds']:.1f}s, exit={item['exit_code']}) — {item['reason']}"
        )
        if item["status"] != "passed":
            summary_lines.append(
                f"    sanitizer_log: {item['sanitizer_log']}\n    pytest_log:    {item['pytest_log']}"
            )
            if item["status"] == "sanitizer_error":
                summary_lines.extend(excerpts.get(idx, ()))
    if summary_write_error is not None:
        summary_lines.append(f"ERROR: {summary_write_error}")
    else:
        summary_lines.append(f"Summary JSON: {summary_path}")
    summary_lines.append(f"Overall exit code: {overall_code}\n{'=' * 42}")
    _safe_print("\n".join(summary_lines))
    return overall_code


if __name__ == "__main__":
    raise SystemExit(main())
