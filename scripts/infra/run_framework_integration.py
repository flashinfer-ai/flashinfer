#!/usr/bin/env python3
"""Runner-independent Tier D framework-integration harness for FlashInfer.

Drops an optional FlashInfer source tree onto PYTHONPATH ahead of installed
packages and executes curated upstream vLLM / SGLang pytest targets with
architecture-aware filtering, process-group timeout cleanup, and atomic JSON
reporting.

Exit codes:
  0: all executed targets passed (or --list-targets / clean --dry-run)
  1: one or more targets failed, timed out, or errored (e.g. missing file)
  2: invalid CLI arguments or all targets skipped without --allow-all-skipped
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_TIMEOUT_SEC = 600.0
OUTPUT_TAIL_CHARS = 4000
_ARCH_RE = re.compile(r"^sm_?(\d+)$", re.IGNORECASE)
_TERM_GRACE_SEC = 5.0


@dataclass(frozen=True)
class Target:
    """One curated upstream framework integration pytest target."""

    name: str
    framework: str
    path: str
    min_sm: int
    env: tuple[tuple[str, str], ...] = ()


TARGETS: tuple[Target, ...] = (
    Target(
        name="vllm-flashinfer-sampler",
        framework="vllm",
        path="tests/v1/sample/test_topk_topp_sampler.py",
        min_sm=80,
        env=(("VLLM_USE_FLASHINFER_SAMPLER", "1"),),
    ),
    Target(
        name="vllm-flashinfer-attention",
        framework="vllm",
        path="tests/kernels/attention/test_flashinfer.py",
        min_sm=80,
    ),
    Target(
        name="vllm-flashinfer-moe",
        framework="vllm",
        path="tests/kernels/moe/test_flashinfer.py",
        min_sm=80,
    ),
    Target(
        name="vllm-flashinfer-scaled-mm",
        framework="vllm",
        path="tests/kernels/quantization/test_flashinfer_scaled_mm.py",
        min_sm=89,
    ),
    Target(
        name="vllm-flashinfer-nvfp4",
        framework="vllm",
        path="tests/kernels/quantization/test_flashinfer_nvfp4_scaled_mm.py",
        min_sm=100,
    ),
    Target(
        name="vllm-flashinfer-mxfp8",
        framework="vllm",
        path="tests/kernels/quantization/test_flashinfer_mxfp8_trtllm.py",
        min_sm=100,
    ),
    Target(
        name="vllm-flashinfer-sparse-mla-sm120",
        framework="vllm",
        path="tests/v1/attention/test_flashinfer_sparse_mla_sm120_api.py",
        min_sm=120,
    ),
    Target(
        name="sglang-flashinfer-sampling-mask",
        framework="sglang",
        path="test/registered/sampling/test_sampling_mask.py",
        min_sm=80,
    ),
    Target(
        name="sglang-flashinfer-fusion-preflight",
        framework="sglang",
        path="test/registered/backends/test_flashinfer_fusion_preflight.py",
        min_sm=80,
    ),
    Target(
        name="sglang-flashinfer-kda-prefill",
        framework="sglang",
        path="test/registered/attention/test_kda_prefill_flashinfer.py",
        min_sm=80,
    ),
    Target(
        name="sglang-flashinfer-trtllm-moe",
        framework="sglang",
        path="test/registered/backends/test_flashinfer_trtllm_gen_moe_backend.py",
        min_sm=100,
    ),
    Target(
        name="sglang-flashinfer-nvfp4-moe",
        framework="sglang",
        path="test/registered/backends/test_flashinfer_nvfp4_online_moe_backend.py",
        min_sm=100,
    ),
)

TARGETS_BY_NAME: dict[str, Target] = {t.name: t for t in TARGETS}


def _parse_arch(value: str) -> int | None:
    """Return numeric SM version (e.g. 86) or None if auto-detection fails."""
    if value.lower() == "auto":
        return _detect_sm()
    match = _ARCH_RE.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"invalid --arch {value!r}; expected 'auto' or smNN/sm_NN")
    sm = int(match.group(1))
    if sm <= 0:
        raise ValueError(f"invalid --arch {value!r}; SM version must be positive")
    return sm


def _detect_sm() -> int | None:
    """Query nvidia-smi for the minimum visible GPU compute capability."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    caps: list[int] = []
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        major_s, sep, minor_s = line.partition(".")
        if sep and major_s.isdigit() and minor_s.isdigit():
            caps.append(int(major_s) * 10 + int(minor_s))
    return min(caps) if caps else None


def _detect_git_ref(path: Path | None) -> str | None:
    """Return short HEAD SHA when ``path`` is a git checkout, else None."""
    if path is None:
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    ref = proc.stdout.strip()
    return ref if proc.returncode == 0 and ref else None


def _tail(text: str | None, limit: int = OUTPUT_TAIL_CHARS) -> str:
    if not text:
        return ""
    return text[-limit:]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write strict JSON (disallowing NaN/Infinity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _select_targets(framework: str, requested: Sequence[str]) -> list[Target]:
    if requested:
        unknown = [name for name in requested if name not in TARGETS_BY_NAME]
        if unknown:
            raise ValueError(f"unknown target(s): {', '.join(unknown)}")
        chosen = [TARGETS_BY_NAME[name] for name in requested]
        if framework != "all":
            chosen = [t for t in chosen if t.framework == framework]
        return chosen
    if framework == "all":
        return list(TARGETS)
    return [t for t in TARGETS if t.framework == framework]


def _build_env(target: Target, flashinfer_path: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(target.env)
    if flashinfer_path is not None:
        resolved = str(flashinfer_path.resolve())
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{resolved}{os.pathsep}{existing}" if existing else resolved
        )
    return env


def _process_group_alive(pgid: int) -> bool:
    """Return True if any process in POSIX process group ``pgid`` still exists."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _decode_partial(chunk: str | bytes | None) -> str:
    """Decode TimeoutExpired partial output (bytes even when text=True)."""
    if chunk is None:
        return ""
    if isinstance(chunk, bytes):
        return chunk.decode("utf-8", errors="replace")
    return chunk


def _kill_process_group(
    proc: subprocess.Popen[str], *, force: bool = False
) -> tuple[str, str]:
    """Terminate a child's entire POSIX process group with bounded draining."""
    deadline = time.monotonic() + _TERM_GRACE_SEC
    if not force:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            stdout, stderr = proc.communicate(timeout=_TERM_GRACE_SEC)
        except subprocess.TimeoutExpired as exc:
            stdout = _decode_partial(exc.output)
            stderr = _decode_partial(exc.stderr)
        else:
            while _process_group_alive(proc.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            if not _process_group_alive(proc.pid):
                return stdout, stderr
    else:
        stdout, stderr = "", ""

    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    try:
        extra_out, extra_err = proc.communicate(timeout=_TERM_GRACE_SEC)
        return (extra_out or stdout), (extra_err or stderr)
    except subprocess.TimeoutExpired as exc:
        # A descendant may have called setsid() and kept inherited pipes open.
        stdout = _decode_partial(exc.output) or stdout
        stderr = _decode_partial(exc.stderr) or stderr
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)
        return stdout, stderr


def _run_target(
    target: Target,
    *,
    framework_path: Path | None,
    sm: int | None,
    flashinfer_path: Path | None,
    python_bin: str,
    timeout_sec: float,
    dry_run: bool,
    extra_pytest_args: Sequence[str],
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": target.name,
        "framework": target.framework,
        "path": target.path,
        "min_sm": target.min_sm,
        "env_overrides": dict(target.env),
        "command": None,
        "exit_code": None,
        "elapsed_s": 0.0,
        "reason": None,
        "stdout_tail": "",
        "stderr_tail": "",
    }
    if sm is None:
        base["status"] = "skipped"
        base["reason"] = "arch_unknown"
        return base
    if sm < target.min_sm:
        base["status"] = "skipped"
        base["reason"] = "arch_unsupported"
        return base

    cmd = [python_bin, "-m", "pytest", "-q", target.path, *extra_pytest_args]
    base["command"] = cmd

    if framework_path is not None:
        target_file = framework_path / target.path
        if not target_file.is_file():
            base["status"] = "error"
            base["reason"] = f"missing_target_file: {target_file}"
            base["exit_code"] = 1
            return base

    if dry_run:
        base["status"] = "planned"
        base["reason"] = "dry_run"
        return base

    if framework_path is None:
        base["status"] = "skipped"
        base["reason"] = "missing_framework_path"
        return base

    child_env = _build_env(target, flashinfer_path)
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=framework_path,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as exc:
        base["status"] = "error"
        base["reason"] = f"spawn_failed: {exc}"
        base["exit_code"] = 1
        base["elapsed_s"] = round(time.monotonic() - started, 3)
        return base

    try:
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired as exc:
            kill_out, kill_err = _kill_process_group(proc)
            stdout = kill_out or _decode_partial(exc.output)
            stderr = kill_err or _decode_partial(exc.stderr)
            base["elapsed_s"] = round(time.monotonic() - started, 3)
            base["exit_code"] = 1
            base["status"] = "timeout"
            base["reason"] = f"timeout_after_{timeout_sec}s"
            base["stdout_tail"] = _tail(stdout)
            base["stderr_tail"] = _tail(stderr)
            return base
    except BaseException:
        # Covers interrupts during both initial wait and timeout cleanup.
        _kill_process_group(proc, force=True)
        raise

    elapsed = round(time.monotonic() - started, 3)
    rc = proc.returncode
    base["elapsed_s"] = elapsed
    base["exit_code"] = rc
    base["stdout_tail"] = _tail(stdout)
    base["stderr_tail"] = _tail(stderr)
    base["status"] = "pass" if rc == 0 else "fail"
    if rc != 0:
        base["reason"] = f"pytest_exit_{rc}"
    return base


def _validate_dir(raw: str | None, flag: str) -> Path | None:
    if raw is None:
        return None
    path = Path(raw)
    if not path.is_dir():
        raise ValueError(f"{flag} is not a directory: {raw}")
    return path.resolve()


def _split_extra_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        return list(argv), []
    idx = argv.index("--")
    return list(argv[:idx]), list(argv[idx + 1 :])


def parse_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    main_argv, extra_pytest_args = _split_extra_args(argv)
    parser = argparse.ArgumentParser(
        description="Runner-independent Tier D framework-integration harness for FlashInfer."
    )
    parser.add_argument("--framework", choices=("vllm", "sglang", "all"), default="all")
    parser.add_argument("--target", action="append", default=[], dest="targets")
    parser.add_argument("--list-targets", action="store_true")
    parser.add_argument("--flashinfer-path", default=None)
    parser.add_argument("--vllm-path", default=None)
    parser.add_argument("--sglang-path", default=None)
    parser.add_argument("--vllm-ref", default=None)
    parser.add_argument("--sglang-ref", default=None)
    parser.add_argument("--arch", default="auto")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-all-skipped", action="store_true")
    return parser.parse_args(main_argv), extra_pytest_args


def _print_targets() -> None:
    for t in TARGETS:
        env_s = " ".join(f"{k}={v}" for k, v in t.env) or "-"
        print(
            f"{t.name:36s} framework={t.framework:6s} min_sm={t.min_sm:<3d} path={t.path} env={env_s}"
        )


def _summarize(results: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "total": len(results),
        "planned": 0,
        "pass": 0,
        "fail": 0,
        "timeout": 0,
        "error": 0,
        "skipped": 0,
    }
    for row in results:
        status = row["status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


def _compute_exit_code(
    summary: dict[str, int], *, dry_run: bool, allow_all_skipped: bool
) -> int:
    if summary["fail"] > 0 or summary["timeout"] > 0 or summary["error"] > 0:
        return 1
    if not dry_run and summary["total"] > 0 and summary["skipped"] == summary["total"]:
        return 0 if allow_all_skipped else 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args, extra_pytest_args = parse_args(raw_argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return 0 if code == 0 else 2

    if args.list_targets:
        _print_targets()
        return 0

    try:
        if not math.isfinite(args.timeout_sec) or args.timeout_sec <= 0:
            raise ValueError(
                f"--timeout-sec must be finite and > 0, got {args.timeout_sec!r}"
            )
        sm = _parse_arch(args.arch)
        selected = _select_targets(args.framework, args.targets)
        if not selected:
            raise ValueError("no targets matched the requested filters")
        flashinfer_path = _validate_dir(args.flashinfer_path, "--flashinfer-path")
        vllm_path = _validate_dir(args.vllm_path, "--vllm-path")
        sglang_path = _validate_dir(args.sglang_path, "--sglang-path")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    fw_paths = {"vllm": vllm_path, "sglang": sglang_path}
    refs = {
        "vllm": args.vllm_ref or _detect_git_ref(vllm_path),
        "sglang": args.sglang_ref or _detect_git_ref(sglang_path),
    }

    results = [
        _run_target(
            target,
            framework_path=fw_paths[target.framework],
            sm=sm,
            flashinfer_path=flashinfer_path,
            python_bin=args.python,
            timeout_sec=args.timeout_sec,
            dry_run=args.dry_run,
            extra_pytest_args=extra_pytest_args,
        )
        for target in selected
    ]
    summary = _summarize(results)
    exit_code = _compute_exit_code(
        summary, dry_run=args.dry_run, allow_all_skipped=args.allow_all_skipped
    )

    for row in results:
        tag = row["status"].upper()
        detail = row["reason"] or (f"{row['elapsed_s']}s" if not args.dry_run else "")
        cmd_s = " ".join(row["command"]) if row["command"] else "-"
        print(f"[{tag:7s}] {row['name']} ({detail}) cmd={cmd_s}")

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "harness": "run_framework_integration",
        "dry_run": args.dry_run,
        "framework": args.framework,
        "arch_requested": args.arch,
        "arch_sm": sm,
        "flashinfer_path": str(flashinfer_path) if flashinfer_path else None,
        "framework_paths": {k: (str(v) if v else None) for k, v in fw_paths.items()},
        "refs": refs,
        "timeout_sec": args.timeout_sec,
        "extra_pytest_args": extra_pytest_args,
        "exit_code": exit_code,
        "summary": summary,
        "targets": results,
    }
    if args.json_out:
        _write_json_atomic(Path(args.json_out), report)

    print(
        f"Summary: total={summary['total']} planned={summary['planned']} "
        f"pass={summary['pass']} fail={summary['fail']} timeout={summary['timeout']} "
        f"error={summary['error']} skipped={summary['skipped']} exit_code={exit_code}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
