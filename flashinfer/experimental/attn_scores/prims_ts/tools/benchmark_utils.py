# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared timing, GPU clocks, Full + GVRv2 prefill control, oracles and reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import torch
import argparse
from contextlib import contextmanager, nullcontext
import copy
import enum
from decimal import Decimal
import gc
import importlib
import importlib.metadata


"""Benchmark provenance, clocks and receipt rendering."""


# Logs go to stderr; stdout has PASS lines, Markdown and optional --print-json output.
_LOG = logging.getLogger(__name__)


class GPUClockMonitor:
    """Continuously sample the measured GPU, without host commands in a block."""

    def __enter__(self):
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        self.uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
        self.samples = []
        self.raw = []
        self.ready = threading.Event()
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                self.uuid,
                "--query-gpu=timestamp,uuid,clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def read():
            for line in self.process.stdout:
                self.raw.append(line.rstrip())
                fields = [field.strip() for field in line.split(",")]
                try:
                    stamp = (
                        datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                        * 1e9
                    )
                    if fields[1].lower() != self.uuid.lower():
                        continue
                    self.samples.append(
                        {
                            "utc_ns": int(stamp),
                            "uuid": fields[1],
                            "sm_mhz": int(fields[2]),
                            "memory_mhz": int(fields[3]),
                            "power_w": float(fields[4]),
                            "throttle_reasons": fields[5],
                        }
                    )
                    self.ready.set()
                except (ValueError, IndexError):
                    continue
            self.ready.set()

        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        if not self.ready.wait(timeout=10) or not self.samples:
            self.__exit__()
            raise RuntimeError(
                "GPU clock capture produced no samples: " + "\n".join(self.raw)
            )
        return self

    def between(self, begin, end):
        rows = [row for row in self.samples if begin <= row["utc_ns"] <= end]
        if not rows:
            raise RuntimeError("measured block has no clock samples for " + self.uuid)
        return {"uuid": self.uuid, "samples": rows}

    def __exit__(self, *exc):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=10)
        self.reader.join(timeout=2)
        self.process.stdout.close()


def object_cubins(path):
    """CUDA ELFs embedded in a cached host object, excluding host code."""
    data = Path(path).read_bytes()
    cubins = []
    offset = data.find(b"\x7fELF", 4)
    while offset >= 0:
        end = offset + 4
        if data[offset + 4 : offset + 6] == b"\x02\x01":
            header = struct.unpack_from("<16sHHIQQQIHHHHHH", data, offset)
            if header[2] == 190:  # EM_CUDA
                # Section and program header tables; cubins place either last.
                size = max(
                    header[8],
                    header[5] + header[9] * header[10],
                    header[6] + header[11] * header[12],
                )
                for index in range(header[12]):
                    section = struct.unpack_from(
                        "<IIQQQQIIQQ", data, offset + header[6] + index * header[11]
                    )
                    if section[1] != 8:  # SHT_NOBITS has no file payload.
                        size = max(size, section[4] + section[5])
                cubins.append(data[offset : offset + size])
                end = offset + size
        offset = data.find(b"\x7fELF", end)
    return cubins


TIMING_SCRIPT = Path(__file__).resolve()


def source_identity(tree=None, *, script=None):
    script = Path(script).resolve() if script is not None else TIMING_SCRIPT
    tree = Path(tree or TIMING_SCRIPT.parents[5]).resolve()

    def git(*arguments):
        return subprocess.check_output(
            ["git", "-C", str(tree), *arguments], stderr=subprocess.PIPE
        )

    identity = {
        "tree": str(tree),
        "cubin_hash_format": "cuda-elf-including-program-headers-v2",
        "script": str(script),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
    }
    try:
        identity.update(
            commit=git("rev-parse", "HEAD").decode().strip(),
            dirty=bool(git("status", "--porcelain")),
            diff_sha256=hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest(),
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        identity.update(commit=None, dirty=None, provenance_error=str(error))
    return identity


def _percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(samples),
        "p10_us": _percentile(samples, 0.10),
        "p90_us": _percentile(samples, 0.90),
    }


@contextmanager
def atomic_output(path):
    """Publish a complete file and discard failed writes."""
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as temporary:
            pending = Path(temporary.name)
            yield temporary
            temporary.flush()
            os.fsync(temporary.fileno())
        if path.exists():
            pending.chmod(path.stat().st_mode)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _save_result(path, result):
    """Atomically replace this invocation's already-reserved output file."""
    with atomic_output(path) as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


class _ProgressFormatter(logging.Formatter):
    """Prefix each line with wall-clock time and seconds since the run started."""

    def format(self, record: logging.LogRecord) -> str:
        clock = time.strftime("%H:%M:%S", time.localtime(record.created))
        elapsed = record.relativeCreated / 1000.0
        return f"[{clock} +{elapsed:7.1f}s] {record.getMessage()}"


def _configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_ProgressFormatter())
    _LOG.addHandler(handler)
    _LOG.setLevel(level)
    _LOG.propagate = False
    jit_core = sys.modules.get("flashinfer.jit.core")
    if jit_core is not None and "FLASHINFER_LOGGING_LEVEL" not in os.environ:
        jit_core.logger.setLevel(level)


def _duration(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1e3:.0f} ms"
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(seconds, 60.0)
    return f"{int(minutes)} min {rest:04.1f} s"


def _stage(description: str):
    """Announce a stage; call the returned function when it finishes."""
    _LOG.info("%s ...", description)
    start = time.perf_counter()

    def done() -> None:
        _LOG.info("%s: done in %s", description, _duration(time.perf_counter() - start))

    return done


@contextmanager
def forbid_jit(stage: str = "timing"):
    """Fail immediately if FlashInfer or CuTe-DSL tries to JIT-compile inside a timed/capture region."""
    previous_env = os.environ.get("FLASHINFER_DISABLE_JIT")
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    cute_mod = sys.modules.get("cutlass.cute")
    previous_compile = (
        getattr(cute_mod, "compile", None) if cute_mod is not None else None
    )
    if cute_mod is not None and previous_compile is not None:

        def _reject_compile(*args, **kwargs):
            raise RuntimeError(f"unexpected JIT compilation during {stage}")

        cute_mod.compile = _reject_compile
    try:
        yield
    finally:
        if cute_mod is not None and previous_compile is not None:
            cute_mod.compile = previous_compile
        if previous_env is None:
            os.environ.pop("FLASHINFER_DISABLE_JIT", None)
        else:
            os.environ["FLASHINFER_DISABLE_JIT"] = previous_env


def _representative_comparison(pairs, time_saved_pct):
    """Compute one representative latency per arm across AB/BA before rounding."""
    a_median = 0.5 * (pairs["ab"]["a"]["median_us"] + pairs["ba"]["a"]["median_us"])
    b_median = 0.5 * (pairs["ab"]["b"]["median_us"] + pairs["ba"]["b"]["median_us"])
    saved = 100.0 * (1.0 - b_median / a_median)
    discrepancy = abs(time_saved_pct["ab"] - time_saved_pct["ba"])
    return {
        "a_median_us": a_median,
        "b_median_us": b_median,
        "ratio": a_median / b_median,
        "time_saved_pct": saved,
        "order_discrepancy_pct": discrepancy,
        "order_discrepancy_exceeds_1pct": discrepancy > 1.0,
    }


def _comparison_from_blocks(aa, pairs, *, identical_config=False):
    floor = max(
        abs(pair[1]["median_us"] / pair[0]["median_us"] - 1) * 100
        for pair in aa.values()
    )
    deltas = [
        100 * (1 - pairs[order]["b"]["median_us"] / pairs[order]["a"]["median_us"])
        for order in ("ab", "ba")
    ]
    time_saved = dict(zip(("ab", "ba"), deltas, strict=True))
    blocked = not identical_config and all(delta <= -1.0 for delta in deltas)
    return {
        "aa": aa,
        "aa_floor_pct": floor,
        "pairs": pairs,
        "time_saved_pct": time_saved,
        "representative": _representative_comparison(pairs, time_saved),
        "regression_blocked": blocked,
        **({"identical_config": True} if identical_config else {}),
    }


def _validated_summary(values, repeats):
    if (
        len(values) != repeats
        or not values
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
            for value in values
        )
    ):
        raise ValueError("each route requires the declared positive finite samples")
    summary = _summarize(values)
    return tuple(summary[field] for field in ("median_us", "p10_us", "p90_us"))


def prefill_partition_info(wrapper):
    """Report the actual topology and an admitted packaged-tactic provenance."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        resolved_kernel_names,
    )

    engine = getattr(wrapper._capacity_plan, "_engine", None)
    cfg = getattr(engine, "_candidate_config", None)
    plan = getattr(engine, "_candidate_plan", None)
    key = getattr(engine, "_candidate_key", None)
    parts = getattr(engine, "glm_kv_parts", None)
    publication = getattr(plan, "publication", "banked")
    partitions = getattr(plan, "partitions", None)
    if partitions is None and parts is not None:
        partitions = 4 * parts
    choice = getattr(engine, "tactic", None)
    packaged = asdict(plan.tactic) if choice is not None else None
    primsts = cfg is not None or plan is not None or key is not None
    return dict(
        split_kv=getattr(engine, "candidate_split_kv", parts),
        kv_streams=getattr(cfg, "epi_wg_kv", getattr(plan, "epi_wg_kv", 1)),
        selector_kv_parts=parts,
        selector_partitions=partitions,
        banks_per_row=partitions if publication == "banked" else None,
        publication=publication,
        from_packaged_shortlist=packaged is not None if primsts else None,
        packaged_tactic=packaged,
        shortlist_key=asdict(key) if key is not None else None,
        tactic=choice,
        kernel_names=resolved_kernel_names(
            k1=getattr(engine, "_sampler_variant", None),
            k2=cfg,
            launches=getattr(engine, "stages", ()),
        ),
        plan_origin="serving_cell"
        if choice is not None
        else "packaged_shortlist"
        if packaged is not None
        else "unverified_or_fallback"
        if primsts
        else "cutedsl",
        resolved_config=asdict(cfg) if cfg is not None else None,
    )


def identical_public_routes(routes):
    left, right = (routes[role] for role in ("a", "b"))
    needs_config = left.get("route") == "public_paged_selective" or (
        left.get("route") == "public_prefill_selective"
        and left.get("backend", "primsts") == "primsts"
    )
    return bool(
        (not needs_config or left.get("resolved_config"))
        and left.get("kernel_cubins")
        and left.get("launch_sources")
        and left.get("backend") == right.get("backend")
        and left.get("tactic") == right.get("tactic")
        and left.get("resolved_config") == right.get("resolved_config")
        and left.get("kv_per_work_item") == right.get("kv_per_work_item")
        and left["kernel_cubins"] == right.get("kernel_cubins")
        and left["launch_sources"] == right.get("launch_sources")
    )


identical_decode_routes = identical_public_routes


# Only legacy prefill distinguishes layer-only and full-step receipts.
_RESULT_SCHEMAS = {
    ("prefill", "legacy", False): 21,
    ("prefill", "legacy", True): 22,
    ("prefill", "natural", None): 22,
    ("decode", "natural", None): 23,
    ("decode", "block", None): 23,
    ("prefill", "block", None): 24,
}


def _result_schema(args):
    layer_only = args.layer_only if args.timing_protocol == "legacy" else None
    return _RESULT_SCHEMAS[args.phase, args.timing_protocol, layer_only]


def result_protocol(result):
    """Validate a receipt before rendering. Older files omit phase or protocol."""
    version = result["schema_version"]
    phase = result.get("phase")
    protocol = result.get("protocol", {}).get("timing_protocol")
    for (kind, timing, _), schema in _RESULT_SCHEMAS.items():
        if version != schema or phase not in (None, kind):
            continue
        # Natural timing always records its protocol.
        if protocol == timing or (protocol is None and timing != "natural"):
            return timing
    raise ValueError(
        f"unsupported schema {version} for phase {phase} with timing protocol {protocol}"
    )


def _is_public_pair(rows):
    public_routes = ("public_paged_selective", "public_prefill_selective")
    return bool(rows) and all(
        row.get("routes", {}).get(role, {}).get("route") in public_routes
        for row in rows
        for role in ("a", "b")
    )


def render_natural_result(result):
    """Render natural-order raw blocks without inventing AB/BA strata."""
    public_pair = _is_public_pair(result["rows"])
    label_a, label_b, ratio_label = (
        ("Arm A us", "Arm B us", "A / B")
        if public_pair
        else ("Full + GVRv2 us", "Selective headline us", "Full / Selective")
    )
    lines = [
        "Natural order; fixed timer, one block per arm.",
        "",
        f"| B | H | Q | Keys | {label_a} | cutedsl us | {label_b} | Context selective us | {ratio_label} | Flags |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    if result.get("status") in ("failed", "running", "partial", "starting"):
        lines.insert(0, f"Partial result (run status {result['status']}).\n")
    for row in result["rows"]:
        prefill = "natural_comparison" in row
        blocks = row["natural_comparison" if prefill else "comparison"]["blocks"]
        a_key = (
            "a"
            if ("a" in blocks and public_pair)
            else ("full_gvr2" if prefill else "a")
        )
        b_key = (
            "b"
            if ("b" in blocks and public_pair)
            else ("selective" if prefill else "b")
        )
        a = blocks.get(a_key, {}).get("median_us")
        b = blocks[b_key]["median_us"]
        native = (
            f"{blocks['cutedsl']['median_us']:.3f}" if "cutedsl" in blocks else "n/a"
        )
        keys = row["physical_kv"] if prefill else row["physical_keys"]
        headline = row.get("headline_eligible", True)
        flags = []
        if not headline:
            flags.append(row.get("partition_status", "unmatched"))
        if row.get("full_mismatch"):
            flags.append("FULL_MISMATCH")
        headline_us = f"{b:.3f}" if headline else "n/a"
        context_us = "-" if headline else f"{b:.3f}"
        ratio = f"{a / b:.3f}" if headline and a is not None else "n/a"
        full_us = f"{a:.3f}" if a is not None else "n/a"
        if row.get("full_unavailable"):
            flags.append("Full N/A")
        lines.append(
            f"| {row['bs']} | {row['num_heads']} | {row['q']} | {keys} | "
            f"{full_us} | {native} | {headline_us} | {context_us} | {ratio} | "
            f"{', '.join(flags) or 'pass'} |"
        )
        if row.get("full_unavailable"):
            lines.append(f"\nFull+GVRv2 N/A: {row['full_unavailable']}\n")
        if row.get("partitions"):
            summary = {
                role: {
                    name: value
                    for name, value in fields.items()
                    if name != "resolved_config"
                }
                for role, fields in row["partitions"].items()
            }
            lines.append("\nPartitions: " + json.dumps(summary, sort_keys=True))
            lines.append(f"Matched banked partitions: {row['matched_partitions']}.\n")
        if row.get("cutedsl_unavailable"):
            lines.append("cutedsl unavailable: " + row["cutedsl_unavailable"])
    return "\n".join(lines)


def render_decode_result(result):
    """Render paired block or natural records without importing Torch or initializing CUDA."""
    if result.get("protocol", {}).get("timing_protocol") == "natural":
        return render_natural_result(result)
    public_pair = _is_public_pair(result["rows"])
    native_full_pair = bool(result["rows"]) and all(
        row.get("routes", {}).get("a", {}).get("route")
        in ("native_paged_full_gvr2", "native_full_gvr2")
        for row in result["rows"]
    )
    if native_full_pair:
        backends = {row.get("backend", "primsts") for row in result["rows"]}
        label_a = "Native Full + GVRv2 (us)"
        label_b = (
            "Indexer-throwaway + TopK (us)"
            if backends == {"cutedsl"}
            else "PrimsTS (us)"
        )
    else:
        label_a, label_b = "Arm A (us)", "Arm B (us)"
    lines = [
        "Paged decode. KV is original tokens, and keys are compressed."
        if result.get("phase", "decode") == "decode"
        else "Prefill API; KV is original tokens, keys are compressed.",
        "",
        f"A/A then AB/BA; {result['protocol']['warmup_seconds']:g} s warmup, "
        f"{result['protocol']['samples']} samples targeting "
        f"{result['protocol'].get('target_seconds', 1.0):g} s, at least 10 replays per sample, "
        f"{result['protocol']['pause_seconds']:g} s pause.",
        "",
        f"| B | H | Q | Keys | {label_a} | {label_b} | A / B | Saved | A/A floor | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    if result.get("status") != "complete":
        lines.insert(0, "Partial result; the invocation did not complete.\n")

    def _arm_description(role, identity):
        parts = [f"Arm {role.upper()}: {identity['route']}"]
        if identity.get("backend"):
            parts.append(f"backend={identity['backend']}")
        if identity.get("tree"):
            commit = (identity.get("commit") or "unknown")[:10]
            dirty = "+dirty" if identity.get("dirty") else ""
            parts.append(f"tree={Path(identity['tree']).name} ({commit}{dirty})")
        schedule = identity.get(
            "scorer_schedule",
            "balanced" if identity.get("split_kv") else "public default",
        )
        parts.append(f"schedule: {schedule}")
        return "; ".join(parts) + "."

    descriptions = {
        _arm_description(role, identity)
        for row in result["rows"]
        for role, identity in row.get("routes", {}).items()
    }
    lines[0:0] = [*sorted(descriptions), ""]
    if any(row.get("full_unavailable") for row in result["rows"]):
        lines[0:0] = [
            "Full N/A cells time one PrimsTS block per construction order.",
            "",
        ]
    stratum_tables = []
    if result.get("construction_strata"):
        for stratum in result["construction_strata"]:
            stratum_tables.append(render_decode_result(stratum))
        expected_rows = _aggregate_decode_rows(result["construction_strata"])
        if result["rows"] != expected_rows:
            raise ValueError("aggregate differs from raw construction strata")
    tactic_changes = []
    for row in result["rows"]:
        comparison = row["comparison"]
        if row.get("full_unavailable"):
            block = comparison["blocks"]["b"]
            if not result.get("construction_strata"):
                _validate_block(block, result["protocol"])
            lines.append(
                f"| {row['bs']} | {row['num_heads']} | {row.get('q', 1)} | {row['physical_keys']} | "
                f"n/a | {block['median_us']:.3f} | n/a | n/a | n/a | Full N/A |"
            )
            lines.append(f"\nFull+GVRv2 N/A: {row['full_unavailable']}\n")
            continue
        if not result.get("construction_strata"):
            _validate_comparison(comparison, result["protocol"])
        saved = comparison["time_saved_pct"]
        rep = comparison.get("representative") or _representative_comparison(
            comparison["pairs"], saved
        )
        identical = comparison.get("identical_config", False)
        if identical and not identical_public_routes(row["routes"]):
            raise ValueError(
                "identical config requires matching configs and kernel cubins"
            )
        blocked = not identical and all(value <= -1 for value in saved.values())
        if comparison["regression_blocked"] != blocked:
            raise ValueError("regression verdict differs from both measured orders")
        if rep["order_discrepancy_pct"] > 1.0:
            saved_text = (
                f"{rep['time_saved_pct']:+.2f}% "
                f"(AB {saved['ab']:+.2f}% / BA {saved['ba']:+.2f}%)"
            )
        else:
            saved_text = f"{rep['time_saved_pct']:+.2f}%"
        lines.append(
            f"| {row['bs']} | {row['num_heads']} | {row.get('q', 1)} | {row['physical_keys']} | "
            f"{rep['a_median_us']:.3f} | {rep['b_median_us']:.3f} | {rep['ratio']:.3f} | "
            f"{saved_text} | {comparison['aa_floor_pct']:.2f}% | "
            f"{'FULL_MISMATCH' if row.get('full_mismatch') else 'identical config' if identical else 'BLOCK' if blocked else 'PASS'} |"
        )
        if public_pair:
            tactic_a = row.get("routes", {}).get("a", {}).get("tactic")
            tactic_b = row.get("routes", {}).get("b", {}).get("tactic")
            if tactic_a != tactic_b and (tactic_a is not None or tactic_b is not None):
                tactic_changes.append(
                    f"Tactic change (B {row['bs']}, H {row['num_heads']}, Q {row.get('q', 1)}, "
                    f"keys {row['physical_keys']}): A={tactic_a} -> B={tactic_b}"
                )
    setup_rows = [row for row in result["rows"] if row.get("step_comparison")]
    if setup_rows:
        step_a, step_b = (
            ("Arm A (us)", "Arm B (us)")
            if public_pair
            else ("Full (us)", "PrimsTS (us)")
        )
        lines.extend(
            [
                "",
                "Per-step setup (separate from layer time):",
                "",
                f"| H | Q | {step_a} | {step_b} |",
                "| --- | --- | --- | --- |",
            ]
        )
        for row in setup_rows:
            if not result.get("construction_strata"):
                _validate_comparison(row["step_comparison"], result["protocol"])
            step_rep = row["step_comparison"].get(
                "representative"
            ) or _representative_comparison(
                row["step_comparison"]["pairs"],
                row["step_comparison"]["time_saved_pct"],
            )
            lines.append(
                f"| {row['num_heads']} | {row['q']} | {step_rep['a_median_us']:.3f} | {step_rep['b_median_us']:.3f} |"
            )
    lines.extend(
        [
            "",
            "A = native Full + GVRv2; B = PrimsTS unless the arm descriptions specify a config or revision comparison.",
            "Representative latencies average AB and BA medians before computing ratio and Saved = 100 x (1 - B/A); AB/BA order savings are shown separately only when their discrepancy exceeds 1%. Under 1% is noise; BLOCK requires a loss of at least 1% in both orders.",
        ]
    )
    for note in tactic_changes:
        lines.extend(["", note])
    for row in result["rows"]:
        for role, identity in row.get("routes", {}).items():
            if identity.get("resolved_config") is not None:
                lines.extend(
                    [
                        "",
                        f"Resolved {role.upper()} (B {row['bs']}, H {row['num_heads']}, keys {row['physical_keys']}): `"
                        + json.dumps(identity["resolved_config"], sort_keys=True)
                        + "`",
                    ]
                )
    for index, table in enumerate(stratum_tables, start=1):
        order = result["construction_strata"][index - 1]["rows"][0][
            "construction_order"
        ]
        lines.extend(["", f"Construction stratum {index} ({order}):", "", table])
    return "\n".join(lines)


def _validate_comparison(comparison, protocol):
    if set(comparison["aa"]) != {"a", "b"} or set(comparison["pairs"]) != {
        "ab",
        "ba",
    }:
        raise ValueError("own A/A and both orders are required")
    for pair in comparison["aa"].values():
        if len(pair) != 2:
            raise ValueError("each A/A requires two blocks")
        for block in pair:
            _validate_block(block, protocol)
    for pair in comparison["pairs"].values():
        for block in pair.values():
            _validate_block(block, protocol)
    expected = _comparison_from_blocks(
        comparison["aa"],
        comparison["pairs"],
        identical_config=comparison.get("identical_config", False),
    )
    if "representative" not in comparison:
        expected.pop("representative", None)
    if comparison != expected:
        raise ValueError("comparison differs from its raw blocks")


def _validate_block(block, protocol):
    _validated_summary(block["samples_us"], protocol["samples"])
    if (
        block["warmup_seconds"] != protocol["warmup_seconds"]
        or block["pause_seconds"] < protocol["pause_seconds"]
        or block["warmup_elapsed_seconds"] < protocol["warmup_seconds"]
    ):
        raise ValueError("block warmup or pause differs from the protocol")
    if block["inner"] < 10 or not math.isclose(
        statistics.median(block["samples_us"]), block["median_us"], rel_tol=1e-12
    ):
        raise ValueError("block replay count or summary is invalid")
    if not block.get("clocks", {}).get("samples"):
        raise ValueError("block has no measured GPU clock samples")


def _aggregate_comparisons(comparisons):
    comparison = {"pairs": {}, "time_saved_pct": {}}
    for order in ("ab", "ba"):
        pair = {
            role: {
                "median_us": statistics.mean(
                    measured["pairs"][order][role]["median_us"]
                    for measured in comparisons
                )
            }
            for role in ("a", "b")
        }
        comparison["pairs"][order] = pair
        comparison["time_saved_pct"][order] = 100 * (
            1 - pair["b"]["median_us"] / pair["a"]["median_us"]
        )
    comparison["representative"] = _representative_comparison(
        comparison["pairs"], comparison["time_saved_pct"]
    )
    comparison["aa_floor_pct"] = max(
        measured["aa_floor_pct"] for measured in comparisons
    )
    identical = all(measured.get("identical_config", False) for measured in comparisons)
    if identical:
        comparison["identical_config"] = True
    comparison["regression_blocked"] = not identical and all(
        value <= -1 for value in comparison["time_saved_pct"].values()
    )
    comparison["aggregation"] = (
        "mean absolute arm medians across fresh opposite construction orders, then ratio"
    )
    return comparison


def _aggregate_decode_rows(strata):
    if len(strata) != 2 or strata[0]["device"] != strata[1]["device"]:
        raise ValueError("expected two construction strata on the same GPU")
    rows = []
    for left, right in zip(strata[0]["rows"], strata[1]["rows"], strict=True):
        fields = (
            "bs",
            "num_heads",
            "q",
            "kv",
            "physical_keys",
            "compression_ratio",
            "top_k",
            "page_size",
            "physical_capacity",
        )

        def route_contracts(row):
            return {
                role: {
                    key: value
                    for key, value in identity.items()
                    if key
                    not in ("lengths_ptr", "page_table_ptr", "autotune_profiling")
                }
                for role, identity in row["routes"].items()
            }

        if (
            any(left[key] != right[key] for key in fields)
            or route_contracts(left) != route_contracts(right)
            or left.get("full_unavailable") != right.get("full_unavailable")
        ):
            raise ValueError("construction strata measured different cells")
        if left.get("full_unavailable"):
            comparison = {
                "blocks": {
                    "b": {
                        "median_us": statistics.mean(
                            row["comparison"]["blocks"]["b"]["median_us"]
                            for row in (left, right)
                        )
                    }
                }
            }
        else:
            comparison = _aggregate_comparisons(
                [left["comparison"], right["comparison"]]
            )
        step_comparison = None
        if (
            left.get("step_comparison") is not None
            or right.get("step_comparison") is not None
        ):
            step_comparison = _aggregate_comparisons(
                [left["step_comparison"], right["step_comparison"]]
            )
        status = full_check_status((left, right))
        combined = {
            **left,
            "status": status,
            "comparison": comparison,
            **(
                {"step_comparison": step_comparison}
                if step_comparison is not None
                else {}
            ),
            "construction_order": "both",
            "raw_strata": [0, 1],
            "full_mismatch": status == "full_mismatch",
        }
        if left.get("full_gvr2") is not None:
            rep = comparison["representative"]
            combined.update(
                full_gvr2={"median_us": rep["a_median_us"]},
                selective={"median_us": rep["b_median_us"]},
                full_over_selective=rep["ratio"],
            )
        rows.append(combined)
    return rows


"""Benchmark input construction and numerical checks."""


# Seconds between progress lines of the per-row reference check.
_PROGRESS_INTERVAL_S = 15.0


def _quantize(rows: int, columns: int, *, generator: torch.Generator):
    source = (
        torch.randn(
            (rows, columns), device="cuda", dtype=torch.float32, generator=generator
        )
        * 0.1
    )
    amax = source.abs().amax(dim=1).clamp_min(1e-6)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    return (source / scale[:, None]).to(torch.float8_e4m3fn), scale


def _fuse_paged_kv(
    kv: torch.Tensor, scale: torch.Tensor, block_size: int = 128
) -> torch.Tensor:
    """Pack contiguous KV and scales for the paged-logits comparison."""
    head_dim = kv.shape[1]
    valid_rows = kv.shape[0]
    num_blocks = math.ceil(valid_rows / block_size)
    padded_rows = num_blocks * block_size
    if padded_rows != valid_rows:
        padded_kv = torch.zeros(
            (padded_rows, head_dim), device=kv.device, dtype=kv.dtype
        )
        padded_scale = torch.full(
            (padded_rows, *scale.shape[1:]),
            127 if scale.dtype == torch.uint8 else 1,
            device=scale.device,
            dtype=scale.dtype,
        )
        padded_kv[:valid_rows] = kv
        padded_scale[:valid_rows] = scale
        kv, scale = padded_kv, padded_scale
    scale_offset = block_size * head_dim
    fused = torch.empty(
        (num_blocks, block_size * (head_dim + 4)),
        device=kv.device,
        dtype=torch.uint8,
    )
    fused[:, :scale_offset] = (
        kv.view(num_blocks, block_size, head_dim)
        .view(torch.uint8)
        .reshape(num_blocks, scale_offset)
    )
    fused[:, scale_offset:] = (
        scale.contiguous().view(torch.uint8).reshape(num_blocks, block_size * 4)
    )
    return fused.view(num_blocks, block_size, 1, head_dim + 4)


def full_check_failed(value):
    """Find a recorded Full failure, including one that passed its retry."""
    if isinstance(value, dict):
        return (
            value.get("full_mismatch") is True
            or ("attempts" in value and value.get("ok") is False)
            or any(full_check_failed(item) for item in value.values())
        )
    if isinstance(value, (list, tuple)):
        return any(full_check_failed(item) for item in value)
    return False


def full_check_status(checks, *, unchecked=False):
    """Preserve recorded comparator failures in the invocation status."""
    return (
        "unchecked"
        if unchecked
        else "full_mismatch"
        if full_check_failed(checks)
        else "complete"
    )


def record_full_check(check, replay):
    """Keep a Full comparator failure and retry once without dropping timings.

    Only comparator assertions are tolerated. Transport, allocation and launch
    errors still propagate, and the selective arm must use its normal checks.
    """
    attempts = []
    for attempt in range(2):
        try:
            value = check()
            ok = not isinstance(value, dict) or value.get("ok", True)
            attempts.append(dict(ok=bool(ok), result=value))
        except AssertionError as error:
            attempts.append(dict(ok=False, error=str(error)))
        if attempts[-1]["ok"]:
            break
        if attempt == 0:
            replay()

    return dict(
        ok=all(item["ok"] for item in attempts),
        attempts=attempts,
        policy="record Full mismatch, retry once, retain timings",
    )


def _context_capacity(kv_len, max_context_length, compression_ratio):
    """Resolve original-token capacity independently of the live context."""
    capacity = kv_len if max_context_length is None else max_context_length
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("max-context-length must be a positive integer")
    if capacity < kv_len:
        raise ValueError("max-context-length must cover every live KV length")
    if capacity // compression_ratio == 0:
        raise ValueError("max-context-length must include at least one physical key")
    return capacity, capacity // compression_ratio


def positive_head_weights(shape, *, device="cuda", generator=None):
    """FP32 uniform [0, 1) head weights, scale 1, shared by the public prefill API."""
    return torch.rand(shape, device=device, dtype=torch.float32, generator=generator)


def check_topk_equivalence(
    test_idx, ref_idx, q, k, k_scale, weights, row_start, row_end
):
    """Check sets, allowing only cutoff swaps inside an FP32 rounding bound.

    The FP64 oracle bounds D-term dot accumulation, weighted H-term reduction
    and final scaling, with unit roundoff 2**-24 and safety factor two. Only
    swapped keys need FP64 rescoring; structural checks cover every row.
    """
    if test_idx.shape != ref_idx.shape:
        raise AssertionError("TopK output shapes differ")
    failures, ties = [], 0
    counts = (row_end - row_start).clamp(min=0, max=test_idx.shape[1])
    positions = torch.arange(test_idx.shape[1], device=test_idx.device)[None]
    live = positions < counts[:, None]
    ordered = test_idx.sort(dim=1).values
    structural = (
        (live & ((test_idx < row_start[:, None]) | (test_idx >= row_end[:, None])))
        | (~live & (test_idx != -1))
    ).any(dim=1)
    structural |= ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any(
        dim=1
    )
    changed = structural | (ordered != ref_idx.sort(dim=1).values).any(dim=1)
    for row in changed.nonzero().flatten().tolist():
        actual, expected = test_idx[row], ref_idx[row]
        lo, hi = int(row_start[row]), int(row_end[row])
        count = min(test_idx.shape[1], hi - lo)
        valid = actual[actual >= 0].long()
        if (
            valid.numel() != count
            or valid.unique().numel() != count
            or not bool(((valid >= lo) & (valid < hi)).all())
            or not bool((actual[count:] == -1).all())
            or not bool((actual[:count] >= 0).all())
        ):
            failures.append({"row": row, "reason": "invalid index, count or padding"})
            continue
        incoming = sorted(set(valid.tolist()) - set(expected[expected >= 0].tolist()))
        outgoing = sorted(set(expected[expected >= 0].tolist()) - set(valid.tolist()))
        if not incoming and not outgoing:
            continue
        if len(incoming) != len(outgoing):
            failures.append({"row": row, "reason": "reference count mismatch"})
            continue
        keys = torch.tensor(incoming + outgoing, device=k.device, dtype=torch.long)
        query = q[row].float().double()
        weight = weights[row].double()[:, None]
        products = query[:, None, :] * k[keys].float().double()[None, :, :]
        dots = products.sum(-1).clamp_min(0)
        scale = k_scale[keys].double()
        scores = scale * (weight * dots).sum(0)
        heads, dimension = query.shape
        bound = (
            2
            * 2**-24
            * scale.abs()
            * (
                (heads + 3) * (weight.abs() * dots).sum(0)
                + (dimension + 2) * (weight.abs() * products.abs().sum(-1)).sum(0)
            )
        )
        split = len(incoming)
        margin = float(
            (scores[:split] + bound[:split]).min()
            - (scores[split:] - bound[split:]).max()
        )
        if margin < 0:
            failures.append(
                {
                    "row": row,
                    "reason": "cutoff swap exceeds rounding bound",
                    "margin": margin,
                }
            )
        else:
            ties += 1
    return {
        "ok": not failures,
        "rows": len(test_idx),
        "tie_rows": ties,
        "failures": failures,
    }


def build_fp8_tensors(
    batch,
    rows,
    heads,
    head_dim,
    keys,
    seed,
    *,
    distribution="unscaled",
    positive_weights=False,
    model_profile=None,
    weights_before_keys=False,
):
    """Generate one seeded FP8 workload with the requested input distribution."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def quantize(count):
        if distribution == "normalized":
            return _quantize(count, head_dim, generator=generator)
        data = torch.randn(
            (count, head_dim), device="cuda", dtype=torch.float32, generator=generator
        )
        if distribution == "unscaled":
            data.mul_(0.1)
        return data.to(torch.float8_e4m3fn), None

    def head_weights(shape):
        if positive_weights:
            return positive_head_weights(shape, generator=generator)
        return torch.randn(
            shape, device="cuda", dtype=torch.float32, generator=generator
        )

    q, _ = quantize(batch * rows * heads)
    q = q.reshape(batch * rows, heads, head_dim)
    # Preserve the seed stream of the paged decode workloads.
    if weights_before_keys:
        weights = head_weights((batch, rows, heads)).reshape(q.shape[:2])
    kv, scales = [], []
    for _ in range(batch):
        key, scale = quantize(keys)
        if distribution == "model":
            scale = torch.rand(keys, device="cuda", generator=generator) * 0.1 + 0.01
        elif scale is None:
            scale = torch.ones(keys, device="cuda")
        if model_profile == "Qwen3.8-Flash-Next":
            scale.fill_(1)
        kv.append(key)
        scales.append(scale)
    if not weights_before_keys:
        weights = head_weights(q.shape[:2])
    return q, kv, scales, weights


build_prefill_tensors = build_fp8_tensors


def _decode_mxfp4(packed, scales=None):
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float32,
    )
    decoded = torch.stack(
        (values[(packed & 15).long()], values[(packed >> 4).long()]), -1
    ).flatten(-2)
    if scales is not None:
        decoded.mul_(torch.pow(2.0, scales.float() - 127).repeat_interleave(32, -1))
    return decoded


def _model_quantize(rows, columns, *, generator, fp4, full_range=False):
    """Standard-normal model inputs; linear MXFP4 scales use the public encoder."""
    source = torch.randn(
        (rows, columns), device="cuda", dtype=torch.float32, generator=generator
    )
    if full_range:
        source = source * (448.0 / source.abs().amax(dim=1, keepdim=True))
    if not fp4:
        return source.to(torch.float8_e4m3fn), None
    from flashinfer.quantization.fp4_quantization import mxfp4_quantize
    from flashinfer.tllm_enums import SfLayout

    packed, scales = mxfp4_quantize(
        source.to(torch.bfloat16), backend="cuda", sfLayout=SfLayout.layout_linear
    )
    return packed.view(rows, columns // 2), scales.view(rows, columns // 32)


@dataclass(frozen=True)
class _ReferenceGroups:
    """Group query rows within each request. KV ends and offsets count physical keys.
    Each row descriptor holds the output base, valid query count and per-slot ends.
    Padded slots gather a valid row with a zero end and are masked before scoring.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Query row gathered into each slot; padded slots repeat the group's first row.
    gather_rows: tuple
    # Largest compressed KV end among each group's slots.
    group_ends: tuple
    # Per slot, whether it is padding that scoring masks out.
    invalid_queries: tuple
    # Compressed-key offsets of each request.
    physical_prefix: tuple
    # Query-row offsets of each request.
    q_prefix: tuple
    # Query rows per group.
    query_tile: int
    # Original tokens per compressed key.
    ratio: int
    # Compressed KV end of every real query row.
    real_ends: tuple
    # Request of each group.
    request_ids: tuple
    # Per group: output base, valid query count and per-slot KV ends.
    rows: tuple
    # Original-token offsets of each request.
    token_prefix: tuple

    @classmethod
    def build(cls, q_prefix, token_prefix, ratio, query_tile):
        """Build groups from query and original-token prefixes, padding each request separately.
        Query i sees (L - Q + i + 1) // ratio physical keys for a request of L tokens.
        """
        if type(ratio) is not int or ratio not in (1, 2, 4):
            raise ValueError("ratio must be 1, 2 or 4")
        if type(query_tile) is not int or query_tile <= 0:
            raise ValueError("positive integer query tile required")
        q_prefix, token_prefix = tuple(q_prefix), tuple(token_prefix)
        if len(q_prefix) < 2 or len(q_prefix) != len(token_prefix):
            raise ValueError("matching request prefixes required")
        for prefix in (q_prefix, token_prefix):
            if (
                any(type(x) is not int for x in prefix)
                or prefix[0] != 0
                or any(a > b for a, b in zip(prefix, prefix[1:], strict=False))
            ):
                raise ValueError(
                    "nondecreasing integer prefixes starting at zero required"
                )
        rows, maxima, requests, gathers, invalid, real_ends = [], [], [], [], [], []
        physical = [0]
        for req, (qb, qe, kb, ke) in enumerate(
            zip(q_prefix, q_prefix[1:], token_prefix, token_prefix[1:], strict=False)
        ):
            count, tokens = qe - qb, ke - kb
            if tokens < count:
                raise ValueError("original KV length must be at least Q length")
            physical.append(physical[-1] + tokens // ratio)
            ends = tuple((tokens - count + i + 1) // ratio for i in range(count))
            real_ends.extend(ends)
            for first in range(0, count, query_tile):
                valid = min(query_tile, count - first)
                slot_ends = ends[first : first + valid] + (0,) * (query_tile - valid)
                rows.append((qb + first, valid, *slot_ends))
                maxima.append(max(slot_ends))
                requests.append(req)
                # Dummy slots stay within this request/group, then are zeroed.
                gathers.extend(
                    qb + first + t if t < valid else qb + first
                    for t in range(query_tile)
                )
                invalid.extend(t >= valid for t in range(query_tile))
        return cls(
            query_tile=query_tile,
            q_prefix=q_prefix,
            token_prefix=token_prefix,
            ratio=ratio,
            rows=tuple(rows),
            group_ends=tuple(maxima),
            request_ids=tuple(requests),
            gather_rows=tuple(gathers),
            invalid_queries=tuple(invalid),
            real_ends=tuple(real_ends),
            physical_prefix=tuple(physical),
        )


class _FullGVR:
    """Prepare page maps, row bounds and the schedule once per step.
    Each layer replays the public paged FP8 scorer followed by GVR.
    """

    def __init__(
        self,
        q,
        kv_fused,
        weights,
        block_table,
        groups,
        top_k,
        *,
        qo_indptr,
        kv_indptr,
        q_scale=None,
        physical_capacity=None,
    ):
        from flashinfer import top_k_varlen
        from flashinfer.attn_scores import (
            compute_paged_mqa_logits_schedule,
            fp8_paged_mqa_logits,
        )
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

        device = q.device
        width = max(
            b - a
            for a, b in zip(
                groups.physical_prefix, groups.physical_prefix[1:], strict=False
            )
        )
        if physical_capacity is not None:
            if physical_capacity < width:
                raise ValueError("Full capacity must cover the live physical context")
            width = physical_capacity
        rows, heads, dimension = q.shape
        tile = groups.query_tile
        causal_envelope = groups.ratio != 1 and tile > 1
        self.scorer_mode = (
            "ordinary-causal-envelope" if causal_envelope else "ordinary-causal"
        )
        self.scorer_width = width + tile - 1 if width and causal_envelope else width
        self.output = torch.empty((rows, top_k), device=device, dtype=torch.int32)
        self.workspace_owners = ()
        output = self.output
        self.scores = None
        if not width:
            self.step = lambda: None
            self.layer = lambda: output.fill_(-1)
            return
        if rows == 1 and width % 4:
            raise ValueError(
                "public GVR2 requires singleton score width divisible by four"
            )
        columns = max(8192, top_k, ((self.scorer_width + 255) // 256 * 256))
        self.scores = torch.empty((rows, columns), device=device, dtype=torch.float32)
        self.scorer_chunks = []
        scores = self.scores
        logical_scores = scores[:, :width]
        row_ids = torch.arange(rows, device=device, dtype=torch.int32)
        row_ends = torch.empty((rows,), device=device, dtype=torch.int32)
        group_ends = torch.empty((len(groups.rows),), device=device, dtype=torch.int32)
        request_ids = torch.empty((len(groups.rows),), device=device, dtype=torch.int64)
        table_rows = torch.empty(
            (len(groups.rows), block_table.shape[1] + int(causal_envelope)),
            device=device,
            dtype=torch.int32,
        )
        gathered_table = table_rows[:, : block_table.shape[1]]
        if causal_envelope:
            # Page zero is a real pool page. Padding scores are outside GVR's
            # logical prefixes, so its contents never affect the selection.
            table_rows[:, -1].zero_()
        schedule = torch.empty(
            (torch.cuda.get_device_properties(device).multi_processor_count + 1, 2),
            device=device,
            dtype=torch.int32,
        )
        workspace = {
            "gvr2_workspace": torch.zeros(
                workspace_bytes(), device=device, dtype=torch.uint8
            ).view(torch.int32)
        }
        padded_heads = (
            max(8, 1 << (heads - 1).bit_length()) if heads * tile % 8 else heads
        )
        padded_q = torch.zeros(
            (rows, padded_heads, dimension), device=device, dtype=q.dtype
        )
        padded_weights = torch.zeros(
            (rows, padded_heads), device=device, dtype=weights.dtype
        )
        grouped_q = padded_q.view(len(groups.rows), tile, padded_heads, dimension)
        scorer_width = self.scorer_width
        self.workspace_owners = (
            scores,
            logical_scores,
            row_ends,
            group_ends,
            request_ids,
            row_ids,
            table_rows,
            gathered_table,
            schedule,
            workspace,
            self.scorer_chunks,
        )

        def step():
            # These vectorized operations execute on every replay; none of the
            # length-dependent metadata is a host-precomputed graph constant.
            requests = torch.searchsorted(qo_indptr[1:], row_ids, right=True)
            query_starts = qo_indptr[requests]
            query_lengths = qo_indptr[requests + 1] - query_starts
            token_lengths = kv_indptr[requests + 1] - kv_indptr[requests]
            row_ends.copy_(
                torch.div(
                    token_lengths - query_lengths + row_ids - query_starts + 1,
                    groups.ratio,
                    rounding_mode="floor",
                )
            )
            torch.amax(row_ends.view(-1, tile), dim=1, out=group_ends)
            if causal_envelope:
                # Ordinary row t promises original_group_max + t, covering
                # every required physical end <= original_group_max.
                group_ends.add_(tile - 1)
            request_ids.copy_(requests.view(-1, tile)[:, 0])
            torch.index_select(block_table, 0, request_ids, out=gathered_table)
            compute_paged_mqa_logits_schedule(
                group_ends, device=device, next_n=tile, variant="fp8", out=schedule
            )

        def layer():
            padded_q[:, :heads].copy_(q)
            padded_weights[:, :heads].copy_(weights)
            fp8_paged_mqa_logits(
                grouped_q,
                kv_fused,
                padded_weights,
                table_rows,
                group_ends,
                scorer_width,
                output_dtype=torch.float32,
                epi_dtype=torch.float32,
                schedule_meta=schedule,
                out=scores,
            )
            top_k_varlen(
                logical_scores,
                row_ends,
                top_k,
                next_n=1,
                compress_ratio=1,
                backend="gvr_2",
                return_values=False,
                out_indices=output,
                workspace=workspace,
            )
            return output

        self.step, self.layer = step, layer


class _DenseGVR:
    """PyTorch FP32 dense fallback for block-scaled encodings."""

    def __init__(self, q, keys, scales, weights, groups, top_k):
        from flashinfer import top_k_varlen
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

        rows, width = q.shape[0], max(key.shape[0] for key in keys)
        self.output = torch.empty((rows, top_k), device=q.device, dtype=torch.int32)
        self.scores = torch.empty((rows, max(width, top_k, 8192)), device=q.device)
        self.scorer_chunks = []
        self.scorer_width = width
        self.scorer_mode = "pytorch-fp32-dense"
        ends = torch.tensor(groups.real_ends, device=q.device, dtype=torch.int32)
        workspace = {
            "gvr2_workspace": torch.zeros(
                workspace_bytes(), device=q.device, dtype=torch.uint8
            ).view(torch.int32)
        }
        query = q.float()
        key_views = [key.float() for key in keys]
        self.workspace_owners = (ends, workspace, query, key_views)
        self.step = lambda: None

        def layer():
            scores = self.scores[:, :width]
            scores.zero_()
            for i, (key, scale) in enumerate(zip(key_views, scales, strict=True)):
                first, stop = groups.q_prefix[i : i + 2]
                local = scores[first:stop, : key.shape[0]]
                for head in range(query.shape[1]):
                    dots = query[first:stop, head, :] @ key.T
                    local.add_(dots.relu() * weights[first:stop, head, None])
                local.mul_(scale[None, :])
            top_k_varlen(
                self.scores[:, :width],
                ends,
                top_k,
                next_n=1,
                compress_ratio=1,
                backend="gvr_2",
                return_values=False,
                out_indices=self.output,
                workspace=workspace,
            )
            return self.output

        self.layer = layer


def optional_prefill_full(build):
    """Record the public Full output-index limit without replacing its scorer."""
    try:
        return build(), None
    except ValueError as error:
        reason = str(error)
        if not (
            reason.startswith("fp8_paged_mqa_logits: the output would span ")
            and "32-bit" in reason
        ):
            raise
        return None, reason


# Lower-precision producers round at midpoints the FP32 reference can straddle:
# at most one score in 10,000 may miss the tolerance (99.99% agreement).
_PRODUCER_MISSES_PER_10K = 1


_PRODUCER_OUTLIER_FACTOR = 10


def _native_tolerance(fp16_acc):
    # FP16 accumulation rounds each partial sum of a dot before the epilogue.
    return 2.0**-7 if fp16_acc else 2e-3


def _check_reference(
    outputs,
    q,
    kv,
    scales,
    weights,
    groups,
    top_k,
    *,
    atol,
    rtol,
    logits_dtype=None,
    native_scores=None,
    math_mode=None,
    encoding="fp8",
    label="reference check",
    deterministic=False,
    sort=False,
    fp16_acc=False,
    rescale_q=None,
):
    """Check independent FP32 math and exact native-rounded selection per row.

    Independent FP32 reductions can straddle a lower-precision midpoint.
    Validate the dense producer against independent math before using its
    rounded scores as the exact lower-precision selection reference.

    At most ``_PRODUCER_MISSES_PER_10K`` in 10,000 valid scores may miss
    ``atol``/``rtol``. Every valid score must be finite and within
    ``_PRODUCER_OUTLIER_FACTOR`` times that tolerance.

    Returns the largest TopK value error and the recall per output. Recall
    counts returned keys that reach the FP32 cutoff for the original Q.
    """
    maximum_error = {name: 0.0 for name in outputs}
    hits = dict.fromkeys(outputs, 0)
    returned = 0
    native_dtype = {"native_fp16": torch.float16, "native_bf16": torch.bfloat16}.get(
        math_mode
    )
    do_rescale = fp16_acc if rescale_q is None else rescale_q
    rounded_native = logits_dtype not in (None, torch.float32)
    if rounded_native and native_scores is not None:
        if native_scores.dtype != torch.float32:
            raise ValueError("native-rounded checks require FP32 producer scores")
        maximum_error["native_producer_fp32"] = 0.0
    producer_values = producer_misses = 0
    worst_miss = (0.0, None)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    # Each row costs several host synchronizations, so large Q takes minutes.
    total_rows = groups.q_prefix[-1]
    start = last_report = time.perf_counter()
    _LOG.info(
        "%s: %s rows x %d outputs against independent FP32 math",
        label,
        f"{total_rows:,}",
        len(outputs),
    )
    try:
        for request, (qb, qe) in enumerate(
            zip(groups.q_prefix, groups.q_prefix[1:], strict=False)
        ):
            key = kv[request].float()
            scale = scales[request]
            for first in range(qb, qe, 32):
                now = time.perf_counter()
                if first and now - last_report >= _PROGRESS_INTERVAL_S:
                    last_report = now
                    remaining = (now - start) * (total_rows - first) / first
                    _LOG.info(
                        "%s: %s/%s rows (%.0f%%), about %s left",
                        label,
                        f"{first:,}",
                        f"{total_rows:,}",
                        100.0 * first / total_rows,
                        _duration(remaining),
                    )
                stop = min(first + 32, qe)
                query = q[first:stop].float()
                # Match the FP8 filter's requantization of Q for FP16 accumulation.
                if do_rescale:
                    from ...kernels.selective_topk.prefill.native_lowp_math import (
                        FP16_REBALANCE_INV,
                        FP16_REBALANCE_SCALE,
                    )

                    native_query = (query * FP16_REBALANCE_INV).to(
                        torch.float8_e4m3fn
                    ).float() * FP16_REBALANCE_SCALE
                else:
                    native_query = query
                weight = weights[first:stop]
                ends = groups.real_ends[first:stop]
                reference = torch.empty(
                    (stop - first, key.shape[0]), device=q.device, dtype=torch.float32
                )
                native_reference = (
                    torch.empty_like(reference) if native_dtype is not None else None
                )
                for kb in range(0, key.shape[0], 4096):
                    ke = min(kb + 4096, key.shape[0])
                    dots = torch.einsum("qhd,kd->qhk", query, key[kb:ke])
                    dots.relu_()
                    if native_reference is not None:
                        factor = (
                            512
                            if math_mode == "native_fp16"
                            and encoding == "fp8"
                            and not (fp16_acc and not do_rescale)
                            else 1
                        )
                        native_dots = (
                            torch.einsum(
                                "qhd,kd->qhk", native_query, key[kb:ke]
                            ).relu_()
                            if do_rescale
                            else dots
                        )
                        rounded = (native_dots / factor).to(native_dtype).double()
                        w = (weight.float() * factor).to(native_dtype).double()
                        chains = [
                            torch.zeros(
                                (stop - first, ke - kb),
                                device=q.device,
                                dtype=torch.float64,
                            )
                            for _ in range(4)
                        ]
                        for h in range(weight.shape[1]):
                            i = h % 4
                            chains[i] = (
                                (chains[i] + rounded[:, h, :] * w[:, h, None])
                                .to(native_dtype)
                                .double()
                            )
                        left = (chains[0] + chains[2]).to(native_dtype).double()
                        right = (chains[1] + chains[3]).to(native_dtype).double()
                        native_reference[:, kb:ke] = (
                            (
                                (left + right).to(native_dtype).float()
                                * scale[None, kb:ke]
                            ).to(logits_dtype or torch.float32)
                        ).float()
                    dots.mul_(weight.float()[:, :, None])
                    reference[:, kb:ke] = dots.sum(dim=1) * scale[None, kb:ke]
                if rounded_native and native_scores is not None:
                    native = native_scores[first:stop, : key.shape[0]]
                    valid = (
                        torch.arange(key.shape[0], device=q.device)[None, :]
                        < torch.tensor(ends, device=q.device)[:, None]
                    )
                    native_valid, independent_valid = native[valid], reference[valid]
                    difference = (native_valid - independent_valid).abs()
                    tolerance = atol + rtol * independent_valid.abs()
                    gross = (
                        ~torch.isfinite(native_valid)
                        | ~torch.isfinite(independent_valid)
                        | (difference > _PRODUCER_OUTLIER_FACTOR * tolerance)
                    )
                    if bool(gross.any()):
                        raise AssertionError(
                            f"native producer FP32, rows {first}:{stop}: "
                            f"{int(gross.sum())} score(s) non-finite or beyond "
                            f"{_PRODUCER_OUTLIER_FACTOR}x tolerance"
                        )
                    producer_values += native_valid.numel()
                    missed = difference[difference > tolerance]
                    producer_misses += missed.numel()
                    if missed.numel() and float(missed.max()) > worst_miss[0]:
                        worst_miss = (float(missed.max()), (first, stop))
                    if native_valid.numel():
                        maximum_error["native_producer_fp32"] = max(
                            maximum_error["native_producer_fp32"],
                            float(difference.max()),
                        )
                for local, end in enumerate(ends):
                    count = min(top_k, end)
                    returned += count
                    fp32_values = reference[local, :end]
                    if count:
                        cutoff_fp32 = fp32_values.topk(count).values[-1]
                    for name, output in outputs.items():
                        indices = output[first + local, :count].long()
                        if not bool(((indices >= 0) & (indices < end)).all()):
                            raise AssertionError(
                                f"{name}: out-of-bounds row {first + local}"
                            )
                        if indices.unique().numel() != count:
                            raise AssertionError(
                                f"{name}: duplicate indices in row {first + local}"
                            )
                        if not bool((output[first + local, count:] == -1).all()):
                            raise AssertionError(
                                f"{name}: invalid suffix in row {first + local}"
                            )
                        selective = name != "full_gvr2"
                        if selective and sort and (indices[1:] <= indices[:-1]).any():
                            raise AssertionError(
                                f"{name}: unsorted indices in row {first + local}"
                            )
                        if count:
                            hits[name] += int(
                                (fp32_values[indices] >= cutoff_fp32).sum()
                            )
                        values = fp32_values
                        if selective and native_reference is not None:
                            values = native_reference[local, :end]
                        elif selective and rounded_native:
                            values = (
                                native_scores[first + local, :end]
                                if native_scores is not None
                                else reference[local, :end]
                            ).to(logits_dtype)
                        if selective:
                            values = values.masked_fill(values.isnan(), -torch.inf)
                        expected = values.topk(count).values.sort().values.float()
                        actual = values[indices].sort().values.float()
                        if selective and deterministic and 0 < count < end:
                            cutoff = expected[0]
                            ties = (values == cutoff).nonzero().flatten()
                            needed = (expected == cutoff).sum().item()
                            if needed < ties.numel():
                                selected = (
                                    indices[values[indices] == cutoff].sort().values
                                )
                                if not torch.equal(selected, ties[:needed]):
                                    raise AssertionError(
                                        f"{name}: wrong cutoff tie indices in row {first + local}"
                                    )
                        exact_native = (
                            name != "full_gvr2"
                            and rounded_native
                            and native_scores is not None
                            and native_reference is None
                        )
                        torch.testing.assert_close(
                            actual,
                            expected,
                            atol=0
                            if exact_native
                            else (
                                max(atol, _native_tolerance(fp16_acc))
                                if native_reference is not None and name != "full_gvr2"
                                else atol
                            ),
                            rtol=0
                            if exact_native
                            else (
                                max(rtol, _native_tolerance(fp16_acc))
                                if native_reference is not None and name != "full_gvr2"
                                else rtol
                            ),
                            msg=lambda message: (
                                f"{name}, row {first + local}: {message}"
                            ),
                        )
                        if count:
                            maximum_error[name] = max(
                                maximum_error[name],
                                float(
                                    torch.where(
                                        actual == expected, 0, (actual - expected).abs()
                                    ).max()
                                ),
                            )
        if producer_misses * 10_000 > _PRODUCER_MISSES_PER_10K * producer_values:
            raise AssertionError(
                f"native producer FP32: {producer_misses} of {producer_values} "
                f"scores ({producer_misses / producer_values:.4%}) outside "
                f"atol={atol}, rtol={rtol}; at most "
                f"{_PRODUCER_MISSES_PER_10K} in 10,000 may be. Largest miss "
                f"{worst_miss[0]:.3g} in rows {worst_miss[1][0]}:{worst_miss[1][1]}"
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    if producer_misses:
        _LOG.info(
            "%s: %d of %d native producer scores just outside tolerance; "
            "largest miss %.3g in rows %d:%d",
            label,
            producer_misses,
            producer_values,
            worst_miss[0],
            *worst_miss[1],
        )
    _LOG.info(
        "%s: passed in %s; max TopK value error %s",
        label,
        _duration(time.perf_counter() - start),
        ", ".join(f"{name} {error:.3g}" for name, error in maximum_error.items()),
    )
    return maximum_error, {
        name: count / returned if returned else 1.0 for name, count in hits.items()
    }


AUTOTUNE_PROFILE_BUDGET_S = 10
DEFAULT_PAUSE_SECONDS = 1.0


class K2Verdict(str, enum.Enum):
    """Portable K2 comparison labels shared by timing and offline ranking."""

    BASELINE = "baseline"
    FASTER = "faster (>= 1%)"
    SLOWER = "slower (>= 1%)"
    WITHIN = "within 1%"
    IDENTICAL_PREFIX = "identical to "

    @classmethod
    def is_control(cls, verdict):
        return verdict.startswith(cls.IDENTICAL_PREFIX.value)


@contextmanager
def measure_autotune_profiling(enabled):
    """Time PrimsTS tactic profiling, excluding eager and lazy preparation."""
    if not enabled:
        yield None
        return

    from unittest.mock import patch

    from flashinfer.autotuner import autotuner
    from flashinfer.experimental.attn_scores.prims_ts.runner import (
        PrimsTsAttnScoreRunner,
    )

    tuner = autotuner.AutoTuner.get()
    profile = tuner._profile_single_kernel
    profiles = []
    policy = tuner._effective_measure_policy
    report = {
        "cold_l2": policy.cold_l2
        if policy is not None and policy.cold_l2 is not None
        else PrimsTsAttnScoreRunner.tuning_config.use_cold_l2_cache,
        "profiles": profiles,
    }

    def measured(runner, inputs, tactic, tuning_config, **kwargs):
        if not isinstance(runner, PrimsTsAttnScoreRunner):
            return profile(runner, inputs, tactic, tuning_config, **kwargs)

        preparation_seconds = 0.0
        milliseconds = None

        def exclude(call):
            def timed(*args, **kwargs):
                nonlocal preparation_seconds
                begin = time.perf_counter()
                try:
                    return call(*args, **kwargs)
                finally:
                    preparation_seconds += time.perf_counter() - begin

            return timed

        # Event profiling can build or load its delay kernel on the first trial.
        with (
            patch.object(runner, "prepare", exclude(runner.prepare)),
            patch.object(
                autotuner,
                "get_trtllm_utils_module",
                exclude(autotuner.get_trtllm_utils_module),
            ),
        ):
            begin = time.perf_counter()
            try:
                measured_ms = profile(runner, inputs, tactic, tuning_config, **kwargs)
                if math.isfinite(measured_ms):
                    milliseconds = measured_ms
                return measured_ms
            finally:
                index = runner.tactic_indices[max(tactic, 0)]
                profiles.append(
                    {
                        "tactic": index,
                        **runner.profile_observations.get(index, {}),
                        "chain_ms": milliseconds,
                        "cold_l2": tuning_config.use_cold_l2_cache,
                        "cuda_graph": tuning_config.use_cuda_graph,
                        "repeat": tuner._get_profiling_repeat(tuning_config),
                        "seconds": time.perf_counter() - begin - preparation_seconds,
                        "excluded_preparation_seconds": preparation_seconds,
                    }
                )

    with patch.object(tuner, "_profile_single_kernel", measured):
        try:
            yield report
        finally:
            seconds = sum(item["seconds"] for item in profiles)
            report["profiling_seconds"] = seconds
            report["under_budget"] = seconds < AUTOTUNE_PROFILE_BUDGET_S


@contextmanager
def public_chain_autotune(enabled, cache=None):
    """Collect tuning time and force the first legal offer in a cold arm."""
    from flashinfer import autotune

    tuning = nullcontext()
    if enabled is not None:
        tuning = autotune(
            enabled,
            cache=cache if enabled else None,
            skip_ops=None
            if enabled
            else {"prims_ts_decode_chain", "prims_ts_prefill_chain"},
        )
    with measure_autotune_profiling(enabled) as profiling, tuning:
        yield profiling


def _event_pair():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def _record_replays(call, replays, events):
    first, last = events
    first.record()
    for _ in range(replays):
        call()
    last.record()


def _measure_replays(call, replays):
    first, last = events = _event_pair()
    _record_replays(call, replays, events)
    last.synchronize()
    return first.elapsed_time(last) * 1000


def benchmark_block(
    call,
    *,
    warmup_seconds=0.1,
    samples=30,
    pause_seconds=1.0,
    target_seconds=1.0,
    clock_monitor=None,
):
    """Time replay batches, retaining samples, replay counts and clock readings.

    Calibration chooses at least ten replays per sample for the requested
    duration. Events surround each batch, rather than each replay.
    """
    if not math.isfinite(target_seconds) or target_seconds <= 0:
        raise ValueError("target duration must be finite and positive")
    if samples <= 0 or any(
        not math.isfinite(value) or value < 0
        for value in (warmup_seconds, pause_seconds)
    ):
        raise ValueError("samples must be positive and durations nonnegative")
    if clock_monitor is None:
        with GPUClockMonitor() as monitor:
            return benchmark_block(
                call,
                warmup_seconds=warmup_seconds,
                samples=samples,
                pause_seconds=pause_seconds,
                target_seconds=target_seconds,
                clock_monitor=monitor,
            )
    with forbid_jit("timed replay"):
        warmup_start_ns = time.time_ns()
        started = time.monotonic()
        warmup_replays = _warmup_replays(call, warmup_seconds, group=8, start=started)
        warmup_elapsed = time.monotonic() - started
        warmup_end_ns = time.time_ns()
        estimate_us = max(_measure_replays(call, 32) / 32, 1.0)
        inner = max(10, math.ceil(target_seconds * 1e6 / (samples * estimate_us)))
        events = [_event_pair() for _ in range(samples)]
        begin = time.time_ns()
        for pair in events:
            _record_replays(call, inner, pair)
        torch.cuda.synchronize()
        end = time.time_ns()
    clocks = clock_monitor.between(begin, end)
    values = [first.elapsed_time(last) * 1000 / inner for first, last in events]
    pause_start = time.monotonic()
    time.sleep(pause_seconds)
    return {
        **_summarize(values),
        "samples_us": values,
        "inner": inner,
        "replays": inner * samples,
        "measured_seconds": sum(values) * inner / 1e6,
        "target_seconds": target_seconds,
        "start_utc_ns": begin,
        "end_utc_ns": end,
        "warmup_seconds": warmup_seconds,
        "warmup_start_utc_ns": warmup_start_ns,
        "warmup_end_utc_ns": warmup_end_ns,
        "warmup_elapsed_seconds": warmup_elapsed,
        "warmup_replays": warmup_replays,
        "pause_seconds": time.monotonic() - pause_start,
        "clocks": clocks,
    }


def benchmark_pair(call_a, call_b, **block_options):
    """Own A/A floors followed by AB and BA; only two losses >=1% block."""
    with GPUClockMonitor() as monitor:
        return _benchmark_pair(call_a, call_b, clock_monitor=monitor, **block_options)


def _benchmark_pair(call_a, call_b, **block_options):
    calls = {"a": call_a, "b": call_b}

    def block(role):
        return {"arm": role, **benchmark_block(calls[role], **block_options)}

    aa = {role: [block(role), block(role)] for role in calls}
    pairs = {}
    for order in ("ab", "ba"):
        pair = {role: block(role) for role in order}
        pairs[order] = pair
    return _comparison_from_blocks(aa, pairs)


def _timing_order(reverse: bool, pause_seconds: float) -> str:
    first, second = ("BxN", "AxN") if reverse else ("AxN", "BxN")
    pause = format(Decimal(str(0.0 if pause_seconds == 0 else pause_seconds)), "f")
    return f"{first}-{pause}s-{second}-{pause}s"


def _parse_timing_order(order: str) -> tuple[bool, float]:
    """Return (reverse, pause seconds) for an order written by `_timing_order`."""
    parts = order.split("-")
    if len(parts) != 4 or parts[1] != parts[3] or not parts[1].endswith("s"):
        raise ValueError(f"unexpected timing order: {order}")
    if (parts[0], parts[2]) not in (("AxN", "BxN"), ("BxN", "AxN")):
        raise ValueError(f"unexpected timing order: {order}")
    pause_seconds = float(parts[1][:-1])
    if not math.isfinite(pause_seconds) or pause_seconds < 0:
        raise ValueError(f"unexpected timing order: {order}")
    return parts[0] == "BxN", pause_seconds


def _validate_pauses(
    pauses,
    repeats,
    reverse=False,
    settle_seconds=None,
    pause_seconds=DEFAULT_PAUSE_SECONDS,
):
    if len(pauses) != 2 or any(
        pause["after"] != label
        or pause["samples"] != repeats
        or not math.isfinite(pause["elapsed_s"])
        or pause["elapsed_s"] < pause_seconds
        for label, pause in zip(
            ("b", "a") if reverse else ("a", "b"), pauses, strict=True
        )
    ):
        raise ValueError("expected two synchronized arm pauses")
    if settle_seconds is not None:
        if not math.isfinite(settle_seconds) or settle_seconds < 0:
            raise ValueError("settling warmup must be finite and nonnegative")
        for pause in pauses:
            warmup = pause.get("pre_block_warmup", {})
            if (
                warmup.get("route") != pause["after"]
                or warmup.get("requested_s") != settle_seconds
                or not math.isfinite(warmup.get("elapsed_s", float("nan")))
                or warmup["elapsed_s"] < settle_seconds
                or type(warmup.get("replays")) is not int
                or warmup["replays"] < (1 if settle_seconds > 0 else 0)
                or warmup.get("start_utc_ns", -1) <= 0
                or warmup.get("end_utc_ns", -1) < warmup["start_utc_ns"]
                or warmup["end_utc_ns"] > pause["block_start_utc_ns"]
            ):
                raise ValueError("expected same-route warmup before each timed block")


def _paired_events(
    call_a,
    call_b,
    warmups: int,
    repeats: int,
    *,
    reverse=False,
    settle_seconds=2.0,
    label="paired timing",
    names=("A", "B"),
    pause_seconds=DEFAULT_PAUSE_SECONDS,
):
    """After warmup, run A x N, pause, B x N, pause on identical inputs.

    Before each block, replay that block's route for the requested settling
    duration and synchronize it. Each sample times one graph replay with its
    own completed CUDA end event.
    There is no deliberate sleep between samples in an arm. Synchronize before
    each arm's pause, including the final B pause, and return both durations
    separately from GPU latency. Host event/enqueue overhead remains between replays.
    """
    if repeats <= 0:
        raise ValueError("paired measurement requires a positive repeat count")
    if not math.isfinite(settle_seconds) or settle_seconds < 0:
        raise ValueError("settle_seconds must be finite and nonnegative")
    display = dict(zip(("a", "b"), names, strict=True))
    _LOG.info(
        "%s: %d interleaved warmup replays, then per route %.1f s settle, "
        "%d timed replays and a %g s pause (about %.0f s in total)",
        label,
        warmups,
        settle_seconds,
        repeats,
        pause_seconds,
        2 * (settle_seconds + pause_seconds),
    )
    for repeat in range(warmups):
        first, second = (call_a, call_b) if repeat % 2 == 0 else (call_b, call_a)
        first()
        second()
    torch.cuda.synchronize()

    samples_a: list[float] = []
    samples_b: list[float] = []
    pauses: list[dict] = []
    order = (("a", call_a), ("b", call_b))
    if reverse:
        order = tuple(reversed(order))
    for route, (key, call) in enumerate(order, start=1):
        _LOG.info(
            "%s: route %d/2 %s settling for %.1f s",
            label,
            route,
            display[key],
            settle_seconds,
        )
        warmup_start_ns = time.time_ns()
        warmup_start = time.perf_counter()
        with forbid_jit("timed replay"):
            warmup_replays = _warmup_replays(
                call, settle_seconds, clock=time.perf_counter, start=warmup_start
            )
            warmup_elapsed = time.perf_counter() - warmup_start
            warmup_end_ns = time.time_ns()
            block_start_ns = time.time_ns()
            samples = samples_a if key == "a" else samples_b
            for _ in range(repeats):
                samples.append(_measure_replays(call, 1))
            torch.cuda.synchronize()
            block_end_ns = time.time_ns()
        _LOG.info(
            "%s: route %d/2 %s timed %d replays, median %.3f us; pausing %g s",
            label,
            route,
            display[key],
            repeats,
            statistics.median(samples),
            pause_seconds,
        )
        sleep_start = time.perf_counter()
        time.sleep(pause_seconds)
        pauses.append(
            {
                "after": key,
                "samples": repeats,
                "elapsed_s": time.perf_counter() - sleep_start,
                "block_start_utc_ns": block_start_ns,
                "block_end_utc_ns": block_end_ns,
                "pre_block_warmup": {
                    "route": key,
                    "requested_s": settle_seconds,
                    "elapsed_s": warmup_elapsed,
                    "replays": warmup_replays,
                    "start_utc_ns": warmup_start_ns,
                    "end_utc_ns": warmup_end_ns,
                },
            }
        )
    return samples_a, samples_b, pauses


def _activity_stage(name):
    for token, stage in (
        ("DecodeMetadata", "METADATA"),
        ("BalancedCandidateSchedule", "BALANCE"),
        ("primsts_indexer_samp", "K1"),
        ("PrimsTSFP8MQASelectiveLogitsKernel", "K2"),
        ("primsts_indexer_cand_", "K2"),
        ("FP8MQALogitsKernel", "FULL"),
    ):
        if token in name:
            return stage
    return "reset or unclassified"


def _activity_groups(nodes, key):
    """Collect raw, union and exclusive durations for one replay."""
    groups = {}
    for node in nodes:
        name = node[key]
        if name not in groups:
            groups[name] = ([], [0.0, 0.0])
        groups[name][0].append(node["duration_us"])
    boundaries = sorted(
        {point for node in nodes for point in (node["start_us"], node["end_us"])}
    )
    for start, end in zip(boundaries, boundaries[1:], strict=False):
        active = {
            node[key]
            for node in nodes
            if node["start_us"] <= start and node["end_us"] >= end
        }
        for name in active:
            group_times = groups[name][1]
            group_times[0] += end - start
            if len(active) == 1:
                group_times[1] += end - start
    return groups


def _activity_summary(replays):
    def summarize(key):
        by_replay = [_activity_groups(replay["nodes"], key) for replay in replays]
        for name in sorted({name for groups in by_replay for name in groups}):
            values = [groups.get(name, ((), (0.0, 0.0))) for groups in by_replay]
            raw, spans = zip(*values, strict=True)
            common = dict(
                median_union_us=statistics.median(union for union, _ in spans),
                median_exclusive_us=statistics.median(
                    exclusive for _, exclusive in spans
                ),
            )
            if key == "stage":
                yield dict(
                    stage=name,
                    median_raw_interval_sum_us=statistics.median(map(sum, raw)),
                    **common,
                )
                continue
            first = next(
                node
                for replay in replays
                for node in replay["nodes"]
                if node["name"] == name
            )
            yield dict(
                name=name,
                stage=first["stage"],
                calls_per_replay=list(map(len, raw)),
                median_instance_us=statistics.median(t for group in raw for t in group),
                median_total_us=statistics.median(map(sum, raw)),
                **common,
            )

    return dict(
        kernels=list(summarize("name")),
        stages=list(summarize("stage")),
        stage_time_definition="raw intervals include PDL waits; union deduplicates same-stage overlap; exclusive excludes any other active stage",
        median_end_to_end_us=statistics.median(
            replay["end_to_end_us"] for replay in replays
        ),
    )


def _capture_replays(capture, count):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with forbid_jit("graph capture"), torch.cuda.graph(graph):
        for _ in range(count):
            capture()
    return graph


def _warmup_replays(call, seconds, *, group=1, clock=None, start=None):
    clock = time.monotonic if clock is None else clock
    start = clock() if start is None else start
    count = 0
    while clock() - start < seconds:
        for _ in range(group):
            call()
        torch.cuda.synchronize()
        count += group
    return count


def graph_activities(
    replay,
    repeats,
    mode="auto",
    required=("K2",),
    *,
    capture=None,
    replay_batch=1,
    captured_replay_batch=1,
    settle_seconds=0.0,
    diagnostics=None,
    activity_stage=_activity_stage,
):
    """Optional intervals from complete graph replays, preserving PDL overlap.

    ``settle_seconds`` of replays run after CUPTI is enabled and before the
    recorded windows, so its setup does not leave the GPU idle before them.
    """
    if mode == "off":
        return {
            "method": "CUDA events: whole graph only",
            "available": False,
            "reason": "activities disabled",
        }
    try:
        from cupti import cupti
    except ImportError:
        if mode == "required":
            raise ValueError(
                "activities: cupti-python is required by --activities required"
            ) from None
        return {
            "method": "CUDA events: whole graph only",
            "available": False,
            "reason": "cupti-python is not installed",
        }

    batch_graph = None
    if capture is not None and replay_batch > 1:
        batch_graph = _capture_replays(capture, replay_batch)
        replay = batch_graph.replay
        _warmup_replays(replay, 0.1)
    else:
        replay_batch = captured_replay_batch

    kinds = [
        cupti.ActivityKind.CONCURRENT_KERNEL,
        cupti.ActivityKind.MEMCPY,
        cupti.ActivityKind.MEMSET,
    ]
    activities, windows = [], []

    def completed(batch):
        for activity in batch:
            if activity.kind in kinds:
                graph_id = getattr(activity, "graph_id", None)
                node_id = getattr(activity, "graph_node_id", None)
                activities.append(
                    {
                        "name": str(getattr(activity, "name", str(activity.kind))),
                        "start_ns": int(activity.start),
                        "end_ns": int(activity.end),
                        "correlation_id": int(activity.correlation_id),
                        "graph_id": int(graph_id) if graph_id is not None else None,
                        "graph_node_id": int(node_id) if node_id is not None else None,
                        "kind": str(activity.kind),
                    }
                )

    enabled = []
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), completed)
        for kind in kinds:
            cupti.activity_enable(kind)
            enabled.append(kind)
        _warmup_replays(replay, settle_seconds)
        for _ in range(repeats):
            torch.cuda.synchronize()
            begin = int(cupti.get_timestamp())
            replay()
            torch.cuda.synchronize()
            windows.append((begin, int(cupti.get_timestamp())))
        cupti.activity_flush_all(0)
    finally:
        for kind in enabled:
            cupti.activity_disable(kind)
        cupti.finalize()
    if diagnostics is not None:
        diagnostics.update(raw=activities, bounds=windows)
    result = []
    for begin, end in windows:
        nodes = [
            dict(node, stage=activity_stage(node["name"]))
            for node in activities
            if begin <= node["start_ns"] and node["end_ns"] <= end
        ]
        if not set(required) <= {node["stage"] for node in nodes}:
            raise RuntimeError(
                "missing graph activities or unrecognized kernel names: "
                + ", ".join(sorted(set(required) - {node["stage"] for node in nodes}))
            )
        origin = min(node["start_ns"] for node in nodes)
        finish = max(node["end_ns"] for node in nodes)
        for node in nodes:
            node.update(
                start_us=(node["start_ns"] - origin) / 1000,
                end_us=(node["end_ns"] - origin) / 1000,
                duration_us=(node["end_ns"] - node["start_ns"]) / 1000,
            )
        result.append(
            {
                "end_to_end_us": (finish - origin) / 1000,
                "nodes": nodes,
                "sum_node_us": sum(node["duration_us"] for node in nodes),
            }
        )
    summary = _activity_summary(result)
    if replay_batch > 1:
        _per_call_activities(summary, replay_batch)
    return {
        "method": "CUPTI concurrent activities from the complete timed graph",
        "replays_per_capture": replay_batch,
        "summary_normalization": "per logical replay; raw windows retain all nodes",
        "capture_scope": "this process, synchronized replay windows; run without concurrent GPU work",
        "overlap_definition": "node intervals include dependency waits; overlap is not simultaneous compute",
        "replays": result,
        "summary": summary,
        "sum_is_not_elapsed": True,
    }


def _per_call_activities(summary, group):
    """Normalize an activity summary while keeping raw graph windows intact."""
    summary["median_end_to_end_us"] /= group
    for row in summary["kernels"]:
        row["calls_per_capture"] = row["calls_per_replay"]
        row["calls_per_replay"] = [n / group for n in row["calls_per_capture"]]
    for collection, total in (
        ("kernels", "median_total_us"),
        ("stages", "median_raw_interval_sum_us"),
    ):
        for row in summary[collection]:
            for key in (total, "median_union_us", "median_exclusive_us"):
                row[key] /= group


def _diagnostic_clocks(monitor, begin, end):
    """Record absent samples for diagnostics shorter than the sampling period.

    Event-timed blocks still require clock samples. A short CUPTI diagnostic
    can fit between two samples, especially with an explicit zero warmup.
    """
    try:
        return monitor.between(begin, end)
    except RuntimeError as error:
        if not str(error).startswith("measured block has no clock samples for "):
            raise
        return {
            "uuid": monitor.uuid,
            "samples": [],
            "available": False,
            "reason": "diagnostic interval contains no clock sample",
        }


def _time_arm(
    call,
    *,
    warmup_seconds,
    min_seconds,
    clock_monitor,
    replay_batch=64,
    capture=None,
    kernel_samples=None,
    captured_graph=None,
):
    """Warm up, probe once, then collect at least min_seconds of replay batches.

    The probe sizes the first timed batch and is excluded from the samples.
    Capture several launches per host submission to keep short GPU work fed;
    normalize samples and counts back to individual replays. Later batches
    target about a tenth of min_seconds. Callers without a capture callable
    retain the single-replay submission path.

    ``kernel_samples(call)``, when given, returns kernel intervals observed
    over a bounded number of submissions right after the measured window, at
    the clocks that window reached; they become the block's headline and the
    CUDA-event statistics move to ``graph``.
    """
    if replay_batch < 1:
        raise ValueError("replay-batch must be positive")
    # capture must include every per-replay reset as well as the kernel launches.
    # Submit several replays with one host call so event intervals measure GPU
    # execution rather than Python/CUDA graph-launch submission gaps.
    if captured_graph is not None and capture is not None:
        raise ValueError("supply a prepared graph or a capture callback, not both")
    if captured_graph is None and capture is None:
        replay_batch = 1
    if captured_graph is not None:
        call = captured_graph.replay
    elif capture is not None:
        batch_graph = _capture_replays(capture, replay_batch)
        call = batch_graph.replay

    with forbid_jit("timed replay"):
        warmup_replays = _warmup_replays(call, warmup_seconds) * replay_batch

        begin = time.time_ns()
        probe_us = _measure_replays(call, 1) / replay_batch
        inner = max(1, int(min_seconds * 1e5 / max(probe_us * replay_batch, 1e-3)))
        values, batches, measured_us = [], [], 0.0
        while not values or measured_us < min_seconds * 1e6:
            elapsed_us = _measure_replays(call, inner)
            values.append(elapsed_us / (inner * replay_batch))
            batches.append(inner * replay_batch)
            measured_us += elapsed_us
            inner = max(
                1, int(min_seconds * 1e5 / max(values[-1] * replay_batch, 1e-3))
            )
        event_end = time.time_ns()
        intervals = None if kernel_samples is None else kernel_samples(call)
        end = time.time_ns()
    event_clocks = clock_monitor.between(begin, event_end) if clock_monitor else None
    kernel_clocks = (
        _diagnostic_clocks(clock_monitor, event_end, end)
        if clock_monitor and kernel_samples is not None
        else None
    )
    graph = {**_summarize(values), "samples_us": values}
    headline = (
        {**_summarize(intervals), "samples_us": intervals, "graph": graph}
        if intervals
        else graph
    )
    return {
        **headline,
        "batch_replays": batches,
        "replays": sum(batches),
        "probe_us": probe_us,
        "probe_replays": replay_batch,
        "replay_batch": replay_batch,
        "measured_seconds": measured_us / 1e6,
        "warmup_seconds": warmup_seconds,
        "warmup_replays": warmup_replays,
        "start_utc_ns": begin,
        "end_utc_ns": end,
        "clocks": clock_monitor.between(begin, end) if clock_monitor else None,
        "event_clocks": event_clocks,
        "kernel_clocks": kernel_clocks,
        "event_end_utc_ns": event_end,
        **({"kernel_samples": len(intervals)} if intervals else {}),
    }


def _verdict(pct):
    """Verdict of one arm's delta from the baseline; + is faster."""
    if pct <= -1.0:
        return K2Verdict.SLOWER.value
    if pct >= 1.0:
        return K2Verdict.FASTER.value
    return K2Verdict.WITHIN.value


def _time_arms(
    calls,
    *,
    pause_seconds,
    capture_calls=None,
    kernel_samples=None,
    captured_graphs=None,
    baseline_label=None,
    **options,
):
    """Time each arm in its own block, in order; the first arm is the baseline."""
    blocks = {}
    with GPUClockMonitor() as monitor:
        for index, (label, call) in enumerate(calls.items()):
            if index:
                time.sleep(pause_seconds)
            blocks[label] = _time_arm(
                call,
                clock_monitor=monitor,
                capture=(capture_calls or {}).get(label),
                kernel_samples=(kernel_samples or {}).get(label),
                captured_graph=(captured_graphs or {}).get(label),
                **options,
            )
    baseline = baseline_label or next(iter(blocks))
    pct = {
        label: 100 * (1 - block["median_us"] / blocks[baseline]["median_us"])
        for label, block in blocks.items()
    }
    return {
        "blocks": blocks,
        "vs_baseline_pct": pct,
        "verdicts": {
            label: K2Verdict.BASELINE.value
            if label == baseline
            else _verdict(pct[label])
            for label in blocks
        },
    }


def natural_comparison(
    calls,
    *,
    warmup_seconds,
    pause_seconds,
    min_seconds=3.0,
    replay_batch=64,
    capture_calls=None,
    captured_graphs=None,
):
    """Use the scorer benchmark's fixed timer for public full-chain graphs."""
    return _time_arms(
        calls,
        capture_calls=capture_calls,
        captured_graphs=captured_graphs,
        warmup_seconds=warmup_seconds,
        min_seconds=min_seconds,
        pause_seconds=pause_seconds,
        replay_batch=replay_batch,
    )


def add_comparison_options(parser):
    """Common options for the public comparison and decode A/B entry points."""
    parser.add_argument(
        "--autotune",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Tune eligible PrimsTS plans before graph capture.",
    )
    parser.add_argument(
        "--keys",
        type=int,
        nargs="+",
        help="Compressed key counts; alternative to original-token --kv.",
    )
    parser.add_argument(
        "--timing-protocol",
        choices=("block", "natural", "legacy"),
        default="block",
        help="block: own AA + AB/BA (default); natural: one fixed-timer block "
        "per arm, with setup outside prefill layer timing; legacy: prefill only.",
    )
    parser.add_argument(
        "--q",
        "--next-n",
        type=int,
        help="Query rows per request; defaults to 256 for prefill, 1 for decode. "
        "Prefill rows must be a multiple of the wrapper's row alignment "
        "(256 / num_heads, at least 8 at 32 heads).",
    )
    parser.add_argument(
        "--construction-order",
        choices=("both", "a-first", "b-first"),
        default=None,
        help="Block timing defaults to both fresh construction orders for tables and comparisons; a-first/b-first run one process. Legacy prefill defaults to a-first.",
    )
    parser.add_argument(
        "--math-mode",
        choices=("relu_strict", "relu_fast", "native_bf16", "native_fp16"),
        default=None,
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--top-k", type=int, choices=(512, 1024, 2048), default=512)
    parser.add_argument(
        "--compression-ratio",
        type=int,
        choices=(1, 2, 4),
        help="Physical KV compression ratio. Defaults to the model-config ratio, or 1 without a model-config.",
    )
    parser.add_argument(
        "--kv",
        type=int,
        nargs="+",
        help="Original-token lengths; default is 32K compressed keys.",
    )
    parser.add_argument(
        "--max-context-length",
        type=int,
        help="Original-token capacity for every route; defaults to each live --kv length.",
    )
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=None,
        help="Same-route warmup: defaults to 100 ms; explicit legacy prefill defaults to 2 s.",
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--page-size", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING"),
        default="WARNING",
        help="Stderr verbosity (default WARNING): INFO shows stage and timing "
        "and reference progress. PASS lines and the "
        "Markdown table remain on stdout.",
    )
    # Default pause, decode block and natural-timer settings of this comparison.
    parser.add_argument(
        "--min-seconds",
        type=float,
        default=3.0,
        help="Natural protocol: minimum measured seconds per arm.",
    )
    parser.add_argument(
        "--replay-batch",
        type=int,
        default=64,
        help="Natural protocol: launches per host submission.",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=DEFAULT_PAUSE_SECONDS,
        help="Idle pause after each timed block (default 1 s).",
    )
    parser.add_argument(
        "--block-seconds",
        type=float,
        default=1.0,
        help="Target seconds per ordered decode block, including A/A.",
    )


def benchmark_cells(args):
    """Table contexts count compressed keys; legacy --kv counts original tokens."""
    if args.table == "decode":
        shapes = [
            (batch, heads, 1, keys)
            for batch in (8, 32, 128)
            for heads in (4, 8, 32, 64)
            for keys in (2048, 8192, 32768, 131072, 262144)
        ]
    elif args.table == "prefill":
        shapes = [(1, heads, 256, 32768) for heads in (4, 8, 32, 64)]
    else:
        lengths = (
            args.kv
            if args.kv is not None
            else [keys * args.compression_ratio for keys in (args.keys or [32768])]
        )
        return [(copy.copy(args), length) for length in lengths]
    cells = []
    for batch, heads, queries, keys in shapes:
        cell = copy.copy(args)
        cell.batch_size, cell.num_heads, cell.q = batch, heads, queries
        cells.append((cell, keys * args.compression_ratio))
    return cells


def comparison_cells(args):
    """Validate the common comparison contract and expand the requested cells."""
    if args.keys is not None and args.kv is not None:
        raise ValueError("use either --keys (compressed) or --kv (original tokens)")
    if args.table and (args.keys is not None or args.kv is not None):
        raise ValueError("--table supplies its own context lengths")
    if args.q <= 0 or args.batch_size <= 0 or args.warmups < 0:
        raise ValueError("q and batch-size must be positive; warmups nonnegative")
    if args.num_heads <= 0 or getattr(args, "head_dim", 128) <= 0:
        raise ValueError("num-heads and head-dim must be positive")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    for field in ("block_seconds", "min_seconds", "settle_seconds", "pause_seconds"):
        value = getattr(args, field)
        allow_zero = field in ("settle_seconds", "pause_seconds")
        if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
            bound = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{field.replace('_', '-')} must be finite and {bound}")
    if args.replay_batch < 1:
        raise ValueError("min-seconds and replay-batch must be positive")
    cells = benchmark_cells(args)
    args.kv = [length for _, length in cells] if not args.table else None
    if not cells or any(length < cell.q for cell, length in cells):
        raise ValueError("each original KV length must be at least Q per request")
    for cell, length in cells:
        _context_capacity(length, cell.max_context_length, cell.compression_ratio)
    if not args.table and len(set(args.kv)) != len(args.kv):
        raise ValueError("duplicate KV lengths would repeat a comparison")
    return cells


def run_api_strata(argv, args, *, script):
    """Run opposite route-construction orders of ``script`` in fresh processes."""
    if args.output is not None:
        directory = args.output.with_name(args.output.name + ".strata")
        directory.mkdir()
    else:
        directory = Path(tempfile.mkdtemp(prefix="mqa-construction-"))
    try:
        strata = []
        for order in ("a-first", "b-first"):
            destination = Path(directory) / (order + ".json")
            command = [
                sys.executable,
                str(Path(script).resolve()),
                *argv,
                "--construction-order",
                order,
                "--output",
                str(destination),
            ]
            subprocess.run(command, check=True, stdout=sys.stderr)
            strata.append(json.loads(destination.read_text()))
        result = {key: value for key, value in strata[0].items() if key != "rows"}
        result["construction_strata"] = strata
        result["rows"] = _aggregate_decode_rows(strata)
        result["status"] = full_check_status(
            result["rows"], unchecked=any(s["status"] == "unchecked" for s in strata)
        )
        return result
    except BaseException:
        _LOG.error("construction-order outputs: %s", directory)
        for destination in Path(directory).glob("*.json"):
            partial = json.loads(destination.read_text())
            if partial.get("rows"):
                partial["status"] = "failed"
                print(render_decode_result(partial), flush=True)
        raise


def run_cells(args, cells, run_cell, render, *, argv, script):
    """Measure each cell, recording raw rows, and print the rendered report.

    ``run_cell(kv_len, cell)`` measures one row and ``render(result)`` renders
    a result. Construction order "both" runs each order of ``script`` with
    ``argv`` in a fresh process and aggregates the two strata.
    """
    schema = _result_schema(args)
    if args.output is not None:
        # Reserve before CUDA work; never overwrite a prior invocation's data.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(
                {"schema_version": schema, "status": "starting", "rows": []}, output
            )
            output.write("\n")
    if args.construction_order == "both":
        result = run_api_strata(argv, args, script=script)
        if args.output is not None:
            _save_result(args.output, result)
        print(render_decode_result(result))
        return
    importlib.import_module("flashinfer.attn_scores.kernels.fp8_paged_mqa_logits")
    result = {
        "phase": args.phase,
        "schema_version": schema,
        "status": "running",
        "device": {
            "name": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "uuid": str(
                getattr(
                    torch.cuda.get_device_properties(torch.cuda.current_device()),
                    "uuid",
                    "unknown",
                )
            ),
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
            "tvm_ffi": importlib.metadata.version("apache-tvm-ffi"),
        },
        "rows": [],
        "source": source_identity(script=script),
        "protocol": {
            "timing_protocol": args.timing_protocol,
            "warmup_seconds": args.settle_seconds,
            "samples": args.repeats,
            "pause_seconds": args.pause_seconds,
            "warmups_per_route": args.warmups,
            **(
                {"target_seconds": args.block_seconds, "minimum_replays_per_sample": 10}
                if args.phase == "decode" or args.timing_protocol == "block"
                else {"replays_per_sample": 1}
            ),
        },
    }
    if args.timing_protocol == "natural":
        result["protocol"] = dict(
            timing_protocol="natural",
            warmup_seconds=args.settle_seconds,
            min_seconds=args.min_seconds,
            replay_batch=args.replay_batch,
            pause_seconds=args.pause_seconds,
            order="one block per arm, in label order",
        )
    _LOG.info(
        "Device %s (sm_%d%d); torch %s, CUDA %s, CuTe DSL %s",
        result["device"]["name"],
        *result["device"]["capability"],
        result["environment"]["torch"],
        result["environment"]["cuda"],
        result["environment"]["cutlass_dsl"],
    )
    try:
        for index, (cell, kv_len) in enumerate(cells, start=1):
            _LOG.info(
                "=== Context %d/%d: original KV %s ===",
                index,
                len(cells),
                f"{kv_len:,}",
            )
            row = run_cell(kv_len, cell)
            result["rows"].append(row)
            if args.output is not None:
                _save_result(args.output, result)
            print(
                f"{'FULL_MISMATCH' if row.get('full_mismatch') else 'PASS'} "
                f"B {cell.batch_size} H {cell.num_heads} Q {cell.q} CR {cell.compression_ratio} KV {kv_len}",
                flush=True,
            )
            # Release graph owners before the next cell; do not flush L2/cache.
            gc.collect()
        result["status"] = full_check_status(result["rows"])
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        if args.output is not None:
            _save_result(args.output, result)
        if result["rows"]:
            print(render(result), flush=True)
        raise
    if args.output is not None:
        _save_result(args.output, result)
    print(render(result))
