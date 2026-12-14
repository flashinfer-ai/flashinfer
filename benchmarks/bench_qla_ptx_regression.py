# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Benchmark the explicit backend against native FlashInfer on identical inputs."""

import argparse
import importlib.util
import json
import math
import statistics
import subprocess
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).absolute().parents[1]
NAME = "qla_ptx"
FAMILY = NAME.split("_")[0]
WORKLOADS = json.loads((Path(__file__).with_suffix(".json")).read_text())


def checkout_provenance():
    result = {}
    for field, args in (
        ("checkout_commit", ("rev-parse", "HEAD")),
        ("checkout_dirty", ("status", "--porcelain", "--untracked-files=no")),
    ):
        try:
            value = subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            result[field] = None
        else:
            result[field] = bool(value) if field == "checkout_dirty" else value
    return result


def inputs(spec):
    torch.manual_seed(42 if FAMILY == "qla" else 2026)
    if FAMILY == "qla":
        t, hq, hv = (spec[key] for key in ("T", "Hq", "Hv"))
        q, k = [
            F.normalize(torch.randn(t, hq, 128, device="cuda"), dim=-1).bfloat16()
            for _ in range(2)
        ]
        v = torch.randn(t, hv, 128, device="cuda", dtype=torch.bfloat16)
        g = F.logsigmoid(torch.randn(t, hv, device="cuda")) / 16
        mask = torch.zeros(hv, dtype=torch.bool, device="cuda")
        mask[: math.ceil(0.75 * hv)] = True
        g[:, ~mask[torch.randperm(hv, device="cuda")]] = 0
        beta = torch.randn(t, hv, device="cuda").sigmoid()
        state = torch.randn(len(spec["lengths"]), hv, 128, 128, device="cuda")
        cu = torch.tensor(spec["cu"], dtype=torch.int32, device="cuda")
        return q, k, v, g, beta, state, cu
    batch = len(spec["lengths"])
    offsets = [0]
    for length in spec["lengths"]:
        offsets.append(offsets[-1] + length)
    q = torch.randn(batch, spec["q_heads"], 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(
        spec.get("capacity", offsets[-1]),
        spec["kv_heads"],
        256,
        device="cuda",
        dtype=q.dtype,
    )
    return (
        q,
        k,
        torch.randn_like(k),
        torch.arange(batch + 1, device="cuda", dtype=torch.int32),
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
    )


def calls(data, spec):
    if FAMILY == "qla":
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        q, k, v, g, beta, state, cu = data
        # Separate destinations prevent the baseline from altering candidate inputs.
        destinations = [
            (torch.empty_like(v), torch.empty_like(state)) for _ in range(2)
        ]

        def call(backend, buffers):
            return chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                scale=128**-0.5,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu,
                gate_domain="log",
                output=buffers[0],
                output_state=buffers[1],
                cu_seqlens_cpu=tuple(spec["cu"]),
                max_seqlen=max(spec["lengths"]),
                backend=backend,
            )

        return lambda: call("flashinfer", destinations[0]), lambda: call(
            NAME, destinations[1]
        )
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper
    from flashinfer.qsa import qsa_packed_forward

    q, k, v, cq, ck = data
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD", backend="auto")
    wrapper.plan(
        cq,
        ck,
        q.shape[1],
        k.shape[1],
        256,
        causal=False,
        q_data_type=q.dtype,
        kv_data_type=k.dtype,
        sm_scale=1 / 16,
    )
    baseline = lambda: wrapper.run(q, k, v)
    baseline.selected_backend = wrapper._backend
    return (
        baseline,
        lambda: qsa_packed_forward(
            q, k, v, cq, ck, spec.get("max_seqlen_k", 2055), backend=NAME
        ),
    )


def reference(data, spec):
    if FAMILY == "qla":
        path = ROOT / "tests/gdn/reference_delta_rule.py"
        loader = importlib.util.spec_from_file_location("gdn_torch_reference", path)
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        q, k, v, g, beta, state, _cu = data
        output, final = module.blockwise_delta_rule(
            q.float(),
            k.float(),
            v.float(),
            spec["lengths"],
            alpha=g.exp(),
            beta=beta,
            block_size=64,
            scale_factor=128**-0.5,
            initial_state=state.transpose(-1, -2).contiguous(),
        )
        return output, final.transpose(-1, -2)
    q, k, v, _cq, _ck = data
    output = torch.empty_like(q)
    begin = 0
    groups = q.shape[1] // k.shape[1]
    for row, length in enumerate(spec["lengths"]):
        keys, values = [
            x[begin : begin + length].float().repeat_interleave(groups, dim=1)
            for x in (k, v)
        ]
        scores = torch.einsum("hd,nhd->hn", q[row].float(), keys) / 16
        output[row] = torch.einsum("hn,nhd->hd", scores.softmax(-1), values)
        begin += length
    return (output,)


def errors(actual, expected):
    if isinstance(actual, torch.Tensor):
        actual = (actual,)
    result = []
    for observed, target in zip(actual, expected, strict=True):
        assert observed.shape == target.shape
        assert torch.isfinite(observed).all() and torch.isfinite(target).all()
        relative = (
            (observed.double() - target.double()).norm()
            / target.double().norm().clamp_min(1e-30)
        ).item()
        result.append(relative)
        assert relative <= 0.005, relative
        if FAMILY == "qsa":
            torch.testing.assert_close(observed, target, atol=0.02, rtol=0.02)
    return result


def measure(fn):
    # Require CUPTI; never silently publish CUDA-event measurements as CUPTI.
    from cupti import cupti  # noqa: F401
    from flashinfer.testing import bench_gpu_time

    assert int(version("cupti-python").split(".")[0]) >= 13
    for _ in range(5):
        fn()
    samples = bench_gpu_time(
        fn,
        enable_cupti=True,
        use_cuda_graph=True,
        dry_run_iters=3,
        repeat_iters=7,
        cold_l2_cache=True,
    )
    assert len(samples) == 7 and all(x > 0 for x in samples)
    return [float(x) * 1000 for x in samples]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case",
        action="append",
        help="Run named cases; default runs the complete matrix",
    )
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(ROOT))
    import flashinfer
    from cuda.bindings import driver

    props = torch.cuda.get_device_properties(0)
    report = {
        "backend": NAME,
        "reference_commit": "c15d50bcb39317db9d71ad658131693b67b24183",
        **checkout_provenance(),
        "flashinfer_import": str(Path(flashinfer.__file__).relative_to(ROOT)),
        "baseline": "chunk_gated_delta_rule(backend='flashinfer', use_cp='auto')"
        if FAMILY == "qla"
        else "BatchPrefillWithRaggedKVCacheWrapper(backend='auto', causal=False)",
        "gpu": props.name,
        "uuid": str(props.uuid),
        "sms": props.multi_processor_count,
        "cuda_runtime": torch.version.cuda,
        "cuda_driver": driver.cuDriverGetVersion()[1],
        "torch": torch.__version__,
        "cutlass_dsl": version("nvidia-cutlass-dsl"),
        "tvm_ffi": version("apache-tvm-ffi"),
        "cupti_python": version("cupti-python"),
        "protocol": "CUPTI full GPU activity span, CUDA graph, cold L2, median of 7 samples; 5 explicit eager warmups, helper warmup and 3 dry-run replays; API layout copies included; planning/compilation/reference excluded",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for spec in WORKLOADS:
        if args.case and spec["name"] not in args.case:
            continue
        start = time.monotonic()
        row = {"name": spec["name"], "workload": spec}
        print(json.dumps({"phase": "start", "name": row["name"]}), flush=True)
        try:
            data = inputs(spec)
            baseline, candidate = calls(data, spec)
            row["baseline_selected_backend"] = getattr(
                baseline, "selected_backend", "flashinfer-native-cp-auto"
            )
            expected = reference(data, spec)
            row["baseline_relative_l2"] = errors(baseline(), expected)
            row["candidate_relative_l2"] = errors(candidate(), expected)
            # Alternate the measurement order to reduce systematic thermal bias.
            for label, function in (
                (("baseline", baseline), ("candidate", candidate))
                if len(report["cases"]) % 2 == 0
                else (("candidate", candidate), ("baseline", baseline))
            ):
                row[label + "_samples_us"] = measure(function)
                row[label + "_us"] = statistics.median(row[label + "_samples_us"])
            row["speedup"] = row["baseline_us"] / row["candidate_us"]
            row["status"] = "passed"
            del data, baseline, candidate, expected
        except (
            AssertionError,
            RuntimeError,
            ValueError,
            TypeError,
            ImportError,
            KeyError,
        ):
            row.update(status="failed", error=traceback.format_exc())
        row["wall_seconds"] = time.monotonic() - start
        report["cases"].append(row)
        passed = [r["speedup"] for r in report["cases"] if r["status"] == "passed"]
        report["passed"] = len(passed)
        report["failed"] = sum(r["status"] != "passed" for r in report["cases"])
        report["geomean_speedup"] = (
            statistics.geometric_mean(passed) if passed else None
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    return int(report.get("failed", 1) != 0)


if __name__ == "__main__":
    sys.exit(main())
