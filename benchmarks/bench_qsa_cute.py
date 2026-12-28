# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Measure the exact official BF16 QSA fixtures through the complete public APIs."""

import argparse
import csv
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import traceback
from importlib.metadata import version
from itertools import product
from pathlib import Path

import torch

ROOT = Path(__file__).absolute().parents[1]
SOURCE = ROOT / "tests/attention/test_qsa.py"


REFERENCE_COMMIT = "9582765eddfe36fcbf605995e4d7137fef9d8588"


def accelerator_mode(props):
    fields = (
        "mig.mode.current",
        "compute_mode",
        "power.limit",
        "clocks.current.sm",
        "clocks.current.memory",
    )
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--id=GPU-" + str(props.uuid).removeprefix("GPU-"),
                "--query-gpu=" + ",".join(fields),
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        values = next(csv.reader(result.stdout.splitlines()))
        return dict(zip(fields, (value.strip() for value in values), strict=True))
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
        return {"status": "unavailable"}


def provenance(package, props):
    location = Path(package.__file__).absolute()
    if not location.is_relative_to(ROOT):
        raise RuntimeError("Benchmark requires FlashInfer imported from this checkout")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).strip()
    )
    files = sorted((ROOT / "flashinfer/experimental/qsa_cute").glob("*.py"))
    files += [ROOT / "flashinfer/qsa.py", Path(__file__).absolute()]
    hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {
        "candidate_commit": revision,
        "candidate_dirty": dirty,
        "candidate_source_sha256": digest,
        "candidate_files_sha256": hashes,
        "import_location": str(location.relative_to(ROOT)),
        "command": list(sys.orig_argv),
        "working_directory": ".",
        "python": sys.version,
        "compute_capability": [props.major, props.minor],
        "sm_count": props.multi_processor_count,
        "accelerator_mode": accelerator_mode(props),
        "clock_snapshot": "benchmark start; clocks are not locked by this runner",
    }


def fixtures():
    spec = importlib.util.spec_from_file_location("official_qsa_fixtures", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases():
    result = []
    for lengths, scale, heads in product(
        ((3, 5, 9), (65, 129), (255, 257), (255, 258)), (1 / 16, 0.0, -0.1), (12, 24)
    ):
        result.append(
            {
                "name": f"bitmap_{'+'.join(map(str, lengths))}_h{heads}_s{scale:g}",
                "indexed": False,
                "lengths": lengths,
                "scale": scale,
                "heads": heads,
            }
        )
    for lengths in ((3, 5, 9), (65, 129)):
        result.append(
            {
                "name": f"indexed_{'+'.join(map(str, lengths))}",
                "indexed": True,
                "lengths": lengths,
                "scale": 1 / 16,
                "heads": 12,
            }
        )
    return result


def reference(data, allowed, scale):
    """Retain the tensors from the official _check_forward math for error reporting."""
    q, k, v = (data[name].float() for name in ("q", "k", "v"))
    k, v = (x.repeat_interleave(q.shape[1] // k.shape[1], dim=1) for x in (k, v))
    scores = torch.einsum("thd,shd->hts", q, k) * scale
    scores.masked_fill_(~allowed[None, :, :], -torch.inf)
    out32 = torch.einsum("hts,shd->thd", scores.softmax(-1).nan_to_num(), v)
    return out32.to(data["q"].dtype), out32, scores.logsumexp(-1)


def errors(actual, expected):
    result = []
    for field, observed, target in zip(
        ("out", "out_fp32", "lse"), actual, expected, strict=True
    ):
        if field == "out_fp32" and observed is None:
            continue
        assert observed.shape == target.shape and observed.dtype == target.dtype
        torch.testing.assert_close(observed, target, atol=0.02, rtol=0.02)
        finite = torch.isfinite(target)
        assert torch.equal(torch.isneginf(observed), torch.isneginf(target))
        delta = observed[finite].double() - target[finite].double()
        relative = (
            delta.norm() / target[finite].double().norm().clamp_min(1e-30)
        ).item()
        result.append(
            {
                "field": field,
                "relative_l2": relative,
                "max_absolute": delta.abs().max().item() if delta.numel() else 0.0,
            }
        )
    return result


def measure(function, *, repeat_iters=7):
    from cupti import cupti  # noqa: F401
    from flashinfer.testing import bench_gpu_time

    assert int(version("cupti-python").split(".")[0]) >= 13
    for _ in range(5):
        function()
    samples = bench_gpu_time(
        function,
        enable_cupti=True,
        use_cuda_graph=True,
        dry_run_iters=3,
        repeat_iters=repeat_iters,
        cold_l2_cache=True,
    )
    assert len(samples) == repeat_iters and all(x > 0 for x in samples)
    return [float(value) * 1000 for value in samples]


@torch.inference_mode()
def main():
    sys.path.insert(0, str(ROOT))
    import flashinfer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("qsa_cute",),
        default="qsa_cute",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--case", action="append", help="Select named cases")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    official = fixtures()
    props = torch.cuda.get_device_properties(0)
    checkout = provenance(flashinfer, props)
    report = {
        "backend": args.backend,
        "source": "tests/attention/test_qsa.py",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "reference_commit": REFERENCE_COMMIT,
        "candidate_provenance": checkout,
        "baseline_provenance": {
            "checkout_commit": checkout["candidate_commit"],
            "checkout_dirty": checkout["candidate_dirty"],
            "import_location": checkout["import_location"],
            "qsa_source_sha256": checkout["candidate_files_sha256"][
                "flashinfer/qsa.py"
            ],
        },
        "fixture": "unmodified _inputs, _indices and _allowed from the pinned official test module",
        "baseline": "flashinfer.qsa_forward / qsa_indexed_forward, backend=cudnn",
        "cudnn_frontend": version("nvidia-cudnn-frontend"),
        "torch": torch.__version__,
        "cutlass_dsl": version("nvidia-cutlass-dsl"),
        "tvm_ffi": version("apache-tvm-ffi"),
        "cupti": version("cupti-python"),
        "gpu": props.name,
        "uuid": str(props.uuid),
        "protocol": "Complete bitmap/indexed API including selection processing, BF16 output, optional FP32 output and FP32 natural-log LSE. CUPTI full GPU span, CUDA graphs, cold L2, median of 7 paired samples with alternating order per round. Compilation, input generation and reference excluded.",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    configs = cases()
    if args.smoke:
        configs = [configs[0], configs[-1]]
    if args.case:
        configs = [c for c in configs if c["name"] in args.case]
        assert configs, "No matching cases"
    for index, config in enumerate(configs):
        print(json.dumps(dict(phase="start", **config)), flush=True)
        row = dict(config)
        try:
            data = official._inputs(lengths=config["lengths"], heads=config["heads"])
            if config["indexed"]:
                indices = official._indices(data)

                def call(backend, data=data, indices=indices, scale=config["scale"]):
                    return flashinfer.qsa_indexed_forward(
                        data["q"],
                        data["k"],
                        data["v"],
                        indices,
                        scale=scale,
                        backend=backend,
                    )
            else:

                def call(backend, data=data, scale=config["scale"]):
                    return flashinfer.qsa_forward(**data, scale=scale, backend=backend)

            baseline, candidate = lambda: call("cudnn"), lambda: call(args.backend)
            expected = reference(data, official._allowed(data), config["scale"])
            row["baseline_errors"] = errors(baseline(), expected)
            row["candidate_errors"] = errors(candidate(), expected)
            sides = [("baseline", baseline), ("candidate", candidate)]
            samples_by_side = {label: [] for label, _ in sides}
            row["measurement_order"] = []
            for sample in range(7):
                order = sides if (index + sample) % 2 == 0 else sides[::-1]
                row["measurement_order"].append([label for label, _ in order])
                for label, function in order:
                    samples_by_side[label].extend(measure(function, repeat_iters=1))
            for label, samples in samples_by_side.items():
                row[label + "_samples_us"] = samples
                row[label + "_us"] = statistics.median(samples)
            row.update(
                status="passed", speedup=row["baseline_us"] / row["candidate_us"]
            )
        except (
            AssertionError,
            RuntimeError,
            ValueError,
            TypeError,
            ImportError,
            KeyError,
        ):
            row.update(status="failed", error=traceback.format_exc())
        report["cases"].append(row)
        ratios = [r["speedup"] for r in report["cases"] if r["status"] == "passed"]
        report.update(
            passed=len(ratios),
            failed=sum(r["status"] != "passed" for r in report["cases"]),
            geomean_speedup=statistics.geometric_mean(ratios) if ratios else None,
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    return int(report["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
