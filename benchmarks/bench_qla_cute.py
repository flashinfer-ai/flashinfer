# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Official FlashInfer GDN prefill matrix: native FlashInfer vs the frozen candidate.

Source matrix and input construction: baseline/flashinfer/benchmarks/bench_gdn_prefill.py
(FlashInfer c15d50bc, HEAD_CONFIGS x SEQ_CONFIGS = 8 x 15 = 120 cases), read-only and
imported unmodified. Per case (torch.manual_seed(42) first, then exactly bench_fi's
tensor construction and RNG order):

  FP16 Q (unnormalized randn) / K (L2-normalized, cast to FP16) / V (randn), linear-space
  FP32 gate alpha = rand.clamp_min(tiny), activated FP32 beta = rand.sigmoid(), FP32
  V-first initial state randn [N, Hv, 128, 128], int64 cu_seqlens, max_seqlen.

Both sides make the identical public call
  chunk_gated_delta_rule(q, k, v, g, beta, None, h0, True, cu_seqlens, False, max_seqlen=...)
native: flashinfer.gdn_prefill.chunk_gated_delta_rule(..., backend="flashinfer") (use_cp
default "auto"); candidate: solution.api.chunk_gated_delta_rule (same positional contract,
every conversion inside the call). No preallocated output / final-state buffers.

Timing uses the native helper for both sides: rotating Q/K/V clones
(get_num_rotating_buffers(iters, q, k, v)), bench_gpu_time(fn, enable_cupti=True,
dry_run_iters=WARMUP, repeat_iters=1, use_cuda_graph=True) with explicit
cold_l2_cache=True; median of ITERS=7 paired samples, with WARMUP=3 per round.
Seven paired sample rounds alternate execution order within each case and record it.
Compilation happens in the correctness call
before timing.

Correctness (both sides, informational for native): output and final state relative L2
<= 0.005 against the independent FP32 torch reference blockwise_delta_rule from the frozen
test tree (baseline/flashinfer/tests/gdn/reference_delta_rule.py) on the same FP16 inputs.

Usage: python benchmarks/bench_qla_cute.py --output results/qla_cute.json [--heads 0,3] [--seqs 5,10]
       [--gate-regime official|near-one]
       [--only-candidate] (default: every case)

The near-one sensitivity matrix retains every official shape and RNG draw, then
sets alpha = exp(-u / 1024), using the official uniform gate draws u. This is a
synthetic slow-decay workload, not model-derived gates.
"""

import argparse
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).absolute().parents[1]
SOURCE = ROOT / "benchmarks/bench_gdn_prefill.py"
REFERENCE = ROOT / "tests/gdn/reference_delta_rule.py"
WARMUP, ITERS = 3, 7
TOLERANCE = 0.005


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_inputs(endpoints, h_qk, h_v, d):
    """bench_fi's tensors, same constructors and RNG order."""
    device = "cuda"
    dtype = torch.float16
    n = len(endpoints)
    t = endpoints[-1]
    cu_seqlens = torch.tensor([0] + list(endpoints), dtype=torch.int64, device=device)
    starts = (0,) + tuple(endpoints[:-1])
    max_seqlen = max(end - start for start, end in zip(starts, endpoints, strict=True))
    q = torch.randn((t, h_qk, d), dtype=dtype, device=device)
    k = F.normalize(
        torch.randn(t, h_qk, d, dtype=torch.float32, device=device), p=2, dim=-1
    ).to(dtype)
    v = torch.randn((t, h_v, d), dtype=dtype, device=device)
    g = torch.rand(t, h_v, dtype=torch.float32, device=device).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    beta = torch.rand(t, h_v, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn((n, h_v, d, d), dtype=torch.float32, device=device)
    return q, k, v, g, beta, h0, cu_seqlens, max_seqlen


def rel_l2(observed, target):
    return (
        (observed.double() - target.double()).norm()
        / target.double().norm().clamp_min(1e-30)
    ).item()


def bench(official, call, q, k, v, *, repeat_iters=ITERS):
    """bench_fi's rotating-buffer timing around `call(q, k, v)`."""
    from cupti import cupti  # noqa: F401
    from importlib.metadata import version
    from flashinfer.testing import bench_gpu_time

    if int(version("cupti-python").split(".")[0]) < 13:
        raise RuntimeError("CUPTI Python >=13 is required")

    num_buffer = official.get_num_rotating_buffers(ITERS, q, k, v)
    qs = [q.clone() for _ in range(num_buffer)]
    ks = [k.clone() for _ in range(num_buffer)]
    vs = [v.clone() for _ in range(num_buffer)]
    index = 0

    def fn(qs=qs, ks=ks, vs=vs):
        nonlocal index
        call(qs[index % num_buffer], ks[index % num_buffer], vs[index % num_buffer])
        index += 1

    times = bench_gpu_time(
        fn,
        enable_cupti=True,
        dry_run_iters=WARMUP,
        repeat_iters=repeat_iters,
        use_cuda_graph=True,
        cold_l2_cache=True,
    )
    del qs, ks, vs
    return float(np.median(times)) * 1000, [float(x) * 1000 for x in times], num_buffer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heads", help="comma-separated HEAD_CONFIGS indices")
    parser.add_argument("--seqs", help="comma-separated SEQ_CONFIGS indices")
    parser.add_argument("--only-candidate", action="store_true")
    parser.add_argument(
        "--gate-regime", choices=("official", "near-one"), default="official"
    )
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(ROOT))
    import flashinfer
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as native
    from functools import partial

    candidate = partial(native, backend="qla_cute")

    official = load(SOURCE, "official_bench_gdn_prefill")
    reference = load(REFERENCE, "gdn_torch_reference")
    heads = (
        [int(x) for x in args.heads.split(",")]
        if args.heads
        else range(len(official.HEAD_CONFIGS))
    )
    seqs = (
        [int(x) for x in args.seqs.split(",")]
        if args.seqs
        else range(len(official.SEQ_CONFIGS))
    )
    report = {
        "matrix": "bench_gdn_prefill.py HEAD_CONFIGS x SEQ_CONFIGS (8 x 15 = 120)",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "reference_commit": "c15d50bcb39317db9d71ad658131693b67b24183",
        "measured_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "measured_source_dirty": bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                    "--",
                    "flashinfer",
                    "benchmarks/bench_qla_cute.py",
                ],
                cwd=ROOT,
                text=True,
            ).strip()
        ),
        "measured_source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(
                [Path(__file__), ROOT / "flashinfer/gdn_prefill.py"]
                + list((ROOT / "flashinfer/experimental/qla_cute").glob("*.py"))
            )
        },
        "command": ["python", str(Path(__file__).relative_to(ROOT)), *sys.argv[1:]],
        "gate_regime": args.gate_regime,
        "gate_distribution": (
            "uniform(0, 1), clamped to FP32 tiny; official RNG construction"
            if args.gate_regime == "official"
            else "exp(-u / 1024), u from official uniform draws; synthetic near-one gates"
        ),
        "flashinfer_import": str(Path(flashinfer.__file__).relative_to(ROOT)),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "baseline": "flashinfer.gdn_prefill.chunk_gated_delta_rule(backend='flashinfer', use_cp='auto')",
        "candidate": "chunk_gated_delta_rule(backend='qla_cute')",
        "contract": "FP16 Q/K/V (unnormalized Q, normalized K), linear FP32 gates, activated FP32 beta, int64 offsets, scale=None, FP32 V-first initial state, output_final_state=True, no output buffers; identical positional call on both sides",
        "protocol": f"bench_fi replica: rotating QKV clones (get_num_rotating_buffers), bench_gpu_time(enable_cupti=True, use_cuda_graph=True, dry_run_iters={WARMUP}, repeat_iters=1, cold_l2_cache=True), median of {ITERS} paired rounds; alternating order within each case; compile in the untimed correctness call",
        "correctness": f"relative L2 <= {TOLERANCE} of output and final state vs blockwise_delta_rule (FP32 torch reference, frozen test tree) on the same FP16 inputs",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        rows = report["cases"]
        passed = [r["speedup"] for r in rows if r.get("status") == "passed"]
        report["total"] = len(rows)
        report["passed"] = len(passed)
        report["failed"] = sum(r.get("status") == "failed" for r in rows)
        report["unsupported"] = sum(r.get("status") == "unsupported" for r in rows)
        report["geomean_speedup"] = (
            statistics.geometric_mean(passed) if passed else None
        )
        report["geomean_denominator"] = f"{len(passed)} passed of {len(rows)} run"
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    for hi in heads:
        h_qk, h_v, d, h_label = official.HEAD_CONFIGS[hi]
        for si in seqs:
            endpoints, s_label = official.SEQ_CONFIGS[si]
            row = {
                "name": f"h{hi}_s{si:02d}",
                "heads": [h_qk, h_v, d],
                "model": h_label,
                "sequence": s_label,
                "endpoints": list(endpoints),
            }
            print(json.dumps({"phase": "start", "name": row["name"]}), flush=True)
            start = time.monotonic()
            try:
                torch.manual_seed(42)
                q, k, v, g, beta, h0, cu, max_seqlen = make_inputs(
                    endpoints, h_qk, h_v, d
                )
                if args.gate_regime == "near-one":
                    g = torch.exp(-g / 1024)
                lengths = [
                    b - a
                    for a, b in zip(
                        (0,) + tuple(endpoints[:-1]), endpoints, strict=True
                    )
                ]

                def call_native(
                    qq, kk, vv, g=g, beta=beta, h0=h0, cu=cu, max_seqlen=max_seqlen
                ):
                    return native(
                        qq,
                        kk,
                        vv,
                        g,
                        beta,
                        None,
                        h0,
                        True,
                        cu,
                        False,
                        backend="flashinfer",
                        max_seqlen=max_seqlen,
                    )

                def call_candidate(
                    qq, kk, vv, g=g, beta=beta, h0=h0, cu=cu, max_seqlen=max_seqlen
                ):
                    return candidate(
                        qq,
                        kk,
                        vv,
                        g,
                        beta,
                        None,
                        h0,
                        True,
                        cu,
                        False,
                        max_seqlen=max_seqlen,
                    )

                ref_out, ref_final = reference.blockwise_delta_rule(
                    q.float(),
                    k.float(),
                    v.float(),
                    lengths,
                    alpha=g,
                    beta=beta,
                    block_size=64,
                    scale_factor=d**-0.5,
                    initial_state=h0.transpose(-1, -2).contiguous(),
                )
                ref_final = ref_final.transpose(-1, -2)
                sides = [("candidate", call_candidate)]
                if not args.only_candidate:
                    sides.insert(0, ("baseline", call_native))
                outputs = {}
                for label, fn in sides:
                    try:
                        out, final = fn(q, k, v)
                        torch.cuda.synchronize()
                    except NotImplementedError as exc:
                        if label == "candidate":
                            row.update(status="unsupported", reason=str(exc))
                            break
                        raise
                    assert (
                        out.shape == q.shape[:1] + v.shape[1:] and out.dtype == q.dtype
                    )
                    assert final.shape == h0.shape and final.dtype == torch.float32
                    finite = bool(
                        torch.isfinite(out).all() and torch.isfinite(final).all()
                    )
                    errs = [rel_l2(out, ref_out), rel_l2(final, ref_final)]
                    row[f"{label}_relative_l2"] = errs
                    row[f"{label}_finite"] = finite
                    outputs[label] = (out, final)
                if row.get("status") != "unsupported":
                    if "baseline" in outputs:
                        row["candidate_vs_native_l2"] = [
                            rel_l2(outputs["candidate"][i], outputs["baseline"][i])
                            for i in (0, 1)
                        ]
                    errs = row["candidate_relative_l2"]
                    ok = row["candidate_finite"] and all(
                        err <= TOLERANCE for err in errs
                    )
                    del outputs, ref_out, ref_final
                    samples_by_side = {label: [] for label, _ in sides}
                    row["measurement_order"] = []
                    for sample in range(ITERS):
                        order = (
                            sides
                            if (len(report["cases"]) + sample) % 2 == 0
                            else sides[::-1]
                        )
                        row["measurement_order"].append([label for label, _ in order])
                        for label, fn in order:
                            _us, samples, nbuf = bench(
                                official, fn, q, k, v, repeat_iters=1
                            )
                            assert len(samples) == 1
                            samples_by_side[label].extend(samples)
                            row["rotating_buffers"] = nbuf
                    for label, samples in samples_by_side.items():
                        row[f"{label}_us"] = statistics.median(samples)
                        row[f"{label}_samples_us"] = samples
                    if "baseline_us" in row:
                        row["speedup"] = row["baseline_us"] / row["candidate_us"]
                    if ok:
                        row["status"] = (
                            "passed" if "speedup" in row else "candidate_only"
                        )
                    else:
                        row.update(
                            status="failed",
                            error=f"candidate finite={row['candidate_finite']}, relative L2={errs}; "
                            f"require finite output/state and relative L2 <= {TOLERANCE}",
                        )
                del q, k, v, g, beta, h0, cu
            except Exception:  # noqa: BLE001
                row.update(status="failed", error=traceback.format_exc())
            row["wall_seconds"] = time.monotonic() - start
            report["cases"].append(row)
            save()
            print(
                json.dumps(
                    {k: v for k, v in row.items() if not k.endswith("samples_us")}
                ),
                flush=True,
            )
            torch.cuda.empty_cache()
    return int(report.get("failed", 1) != 0)


if __name__ == "__main__":
    sys.exit(main())
