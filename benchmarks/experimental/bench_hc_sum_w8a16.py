# SPDX-License-Identifier: Apache-2.0
"""Steady HC chain sampling for NCU; never reports Python/CUDA-event latency.

Warm first. Profile with --replay-mode application --cache-control none
--clock-control none --nvtx --profile-from-start off --metrics gpu__time_duration.sum.
Sum kernels within each HCW8 NVTX invocation before taking sample medians.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch

from flashinfer.hyperconnection import (
    HCSumRuntime,
    prepare_hc_sum_weights,
    prepare_hc_sum_w8a16_weights,
)


def artifacts(roots):
    result = {}
    for root in roots:
        for p in root.rglob("*"):
            if p.is_file() and (
                p.suffix in (".so", ".cubin", ".ptx", ".o")
                or p.name in ("build.ninja", ".ninja_log")
            ):
                with p.open("rb") as f:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(chunk)
                    result[str(p)] = digest.hexdigest()
    return result


def check_builds(roots, output):
    from flashinfer.experimental.hc_sum_sm100 import weight_only

    source = Path(weight_only.__file__).parent / "csrc"
    digest = hashlib.sha256()
    for name in (
        "weight_only.cuh",
        "weight_only_down_nt.cuh",
        "weight_only_up.cuh",
        "weight_only_binding.cu",
    ):
        digest.update((source / name).read_bytes())
    generation = digest.hexdigest()[:12]
    ninjas = []
    for root in roots:
        for ninja in root.rglob("build.ninja"):
            name = ninja.parent.name
            # Retained, source-keyed native versions and decoder-test modules
            # are not consumers in this benchmark. Still audit their dry runs.
            inactive = name.startswith("hc_fp8_native_decode_test_") or (
                name.startswith("hc_sum_sm100_fp8_mmasync_h")
                and not name.endswith("_" + generation)
            )
            result = subprocess.run(
                ["ninja", "-n", "-C", str(ninja.parent)], capture_output=True, text=True
            )
            ninjas.append(
                {
                    "path": str(ninja),
                    "active": not inactive,
                    "native_generation": generation,
                    "rc": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            )
    (output / "ninja.json").write_text(json.dumps(ninjas, indent=2))
    failures = [
        x["path"]
        for x in ninjas
        if x["active"] and (x["rc"] != 0 or "no work to do" not in x["stdout"])
    ]
    assert not failures, f"Active modules need compilation: {failures}"


def freeze_builds(roots, output):
    check_builds(roots, output)
    # Include historical artifacts too: no binary may change during sampling.
    before = artifacts(roots)
    (output / "artifacts-before.json").write_text(json.dumps(before, indent=2))
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    os.environ["SGLANG_CRASH_ON_JIT_COMPILE"] = "1"

    def forbidden(*a, **kw):
        raise RuntimeError("Compilation attempted inside NCU run phase")

    import cutlass.cute as cute
    from cutlass.cute import experimental as cute_ext
    import flashinfer.jit.core as fi_core

    cute.compile = forbidden
    cute_ext.compile = forbidden
    fi_core.run_ninja = forbidden
    import triton.runtime.jit as tj

    if hasattr(tj.JITFunction, "_do_compile"):
        tj.JITFunction._do_compile = forbidden
    if hasattr(tj, "compile"):
        tj.compile = forbidden
    return before


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--include-sglang", action="store_true")
    p.add_argument("--rows", default="1,2,4,8,16,24,25,64,256,2048,8192")
    p.add_argument("--hidden", type=int, default=2560)
    p.add_argument("--lowrank", type=int, default=320)
    p.add_argument(
        "--weight-distribution", choices=["small", "scaled"], default="scaled"
    )
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_list = [1] if args.pilot else [int(x) for x in args.rows.split(",")]
    iterations = 2 if args.pilot else 12
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    h, lowrank = args.hidden, args.lowrank
    shapes = [(lowrank, 4 * h), (4 * h, lowrank), (4, 4 * h), (4, h)]
    scales = (
        [h**-0.5, 2 * lowrank**-0.5, h**-0.5, 0.15]
        if args.weight_distribution == "scaled"
        else [0.01] * 4
    )
    w = [
        (torch.randn(shape) * scale).bfloat16()
        for shape, scale in zip(shapes, scales, strict=True)
    ]
    bf16 = prepare_hc_sum_weights(*w, device="cuda")
    fp8 = prepare_hc_sum_w8a16_weights(*w, device="cuda")
    plans = {"bf16": bf16, "fp8": fp8}
    memory = {}
    for mode, plan in plans.items():
        tensors = (
            (plan.packed_down, plan.up, plan.norm, plan.up_padded)
            if mode == "bf16"
            else plan._weights
        )
        unique = {
            x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
            for x in tensors
        }
        memory[mode] = sum(unique.values())
    legacy = None
    if args.include_sglang:
        from sglang.srt.layers.hyperconnection import (
            GatedResidual,
            HyperConnectionConfig,
        )

        with torch.device("cuda"):
            legacy = GatedResidual(
                HyperConnectionConfig(
                    hc_count=4,
                    hidden_size=h,
                    hc_lowrank=lowrank,
                    params_dtype=torch.bfloat16,
                    hc_per_branch_norm=True,
                )
            ).bfloat16()
        legacy.input_mix_weight_down.weight.copy_(w[0])
        legacy.input_mix_weight_up.weight.copy_(w[1])
        legacy.block_inject_weight.weight.copy_(w[2])
        legacy.hc_norm.weight.copy_(w[3].flatten())
    cases, numerics = {}, {}
    for rows in rows_list:
        residual = torch.randn(rows, 4 * h, device="cuda", dtype=torch.bfloat16)
        core = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)
        runs, initial = {}, {}
        for mode, plan in plans.items():
            runtime = HCSumRuntime(plan)
            mixed, ctx = runtime.mix(residual)
            state = ctx.apply(core)
            initial[mode] = (mixed, state.residual, ctx.alpha)

            def make(runtime=runtime, current=state, core=core):
                def run():
                    nonlocal current
                    out, ctx = runtime.mix(current.residual, current)
                    current = ctx.apply(core)
                    return out, current.residual

                return run

            runs[mode] = make()
        errors = {}
        for i, name in enumerate(["mixed", "residual", "alpha"]):
            b, q = initial["bf16"][i].float(), initial["fp8"][i].float()
            errors[name] = {
                "max_abs": (b - q).abs().max().item(),
                "relative_rms": (
                    (b - q).square().mean().sqrt()
                    / b.square().mean().sqrt().clamp_min(1e-12)
                ).item(),
            }
            assert torch.isfinite(q).all()
        numerics[rows] = errors
        if legacy is not None:
            _, ctx = legacy.mix(residual)
            out, norm = legacy.combine_and_normalize(core, ctx, legacy.hc_norm)

            def make_main(current=out, normalized=norm, core=core):
                def run():
                    nonlocal current, normalized
                    mixed, ctx = legacy.mix(current, normalized_input=normalized)
                    current, normalized = legacy.combine_and_normalize(
                        core, ctx, legacy.hc_norm
                    )
                    return mixed, current

                return run

            runs["sglang"] = make_main()
        for run in runs.values():
            for _ in range(3):
                run()
        torch.cuda.synchronize()
        cases[rows] = runs
        print("WARMED", rows, errors, flush=True)
    (args.out_dir / "workload.json").write_text(
        json.dumps(
            {
                "h": h,
                "lowrank": lowrank,
                "rows": rows_list,
                "dtype": "bf16",
                "quantization": "symmetric-fp8-per-output-channel",
                "iterations_per_order": iterations,
                "weight_storage_bytes": memory,
                "quantization_error_vs_bf16": numerics,
                "weight_distribution": args.weight_distribution,
                "cache_scenario": "one repeated weight set; explicit warmup, no eviction",
                "l2_cache_bytes": torch.cuda.get_device_properties().L2_cache_size,
            },
            indent=2,
        )
    )
    if not args.profile:
        print("WARM_COMPLETE", flush=True)
        return
    roots = [
        Path(os.environ[k])
        for k in [
            "FLASHINFER_WORKSPACE_BASE",
            "CUTE_DSL_CACHE_DIR",
            "CUTE_EXPERIMENTAL_DSL_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "SGLANG_JIT_CACHE_DIR",
        ]
        if k in os.environ
    ]
    before = freeze_builds(roots, args.out_dir)
    for runs in cases.values():
        for run in runs.values():
            run()
    torch.cuda.synchronize()
    assert before == artifacts(roots)
    for round_ in [1, 2]:
        for rows in rows_list if round_ == 1 else rows_list[::-1]:
            modes = list(cases[rows])
            for mode in modes if round_ == 1 else modes[::-1]:
                run = cases[rows][mode]
                for _ in range(3):
                    run()
                torch.cuda.synchronize()
                print("PROFILE", round_, rows, mode, flush=True)
                torch.cuda.cudart().cudaProfilerStart()
                for iteration in range(iterations):
                    with torch.cuda.nvtx.range(
                        f"HCW8/r{round_}/T{rows}/{mode}/i{iteration}"
                    ):
                        run()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
    after = artifacts(roots)
    (args.out_dir / "artifacts-after.json").write_text(json.dumps(after, indent=2))
    assert before == after
    print("RUN_COMPLETE: unchanged artifacts", len(after), flush=True)


if __name__ == "__main__":
    main()
