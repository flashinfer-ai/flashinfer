# SPDX-License-Identifier: Apache-2.0
"""NCU HC chain with independent weight sets exceeding L2 capacity.

The sets contain identical synthetic values at distinct addresses. This
isolates weight reuse distance, without claiming to model a real checkpoint.
Carried residuals/statistics flow through successive sets. Each measured sweep
follows an unmeasured sweep; producer/consumer caches are not flushed between
kernels. Use the same NCU recipe as bench_hc_sum_w8a16.py.
"""

import argparse
import json
import os
from pathlib import Path

import torch

from bench_hc_sum_w8a16 import artifacts, freeze_builds
from flashinfer.hyperconnection import (
    HCSumRuntime,
    prepare_hc_sum_weights,
    prepare_hc_sum_w8a16_weights,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--include-sglang", action="store_true")
    parser.add_argument("--weight-sets", type=int, default=64)
    parser.add_argument("--rows", default="1,8,16,24,32,48,80,128,1024,8192")
    parser.add_argument("--hidden", type=int, default=2560)
    parser.add_argument("--lowrank", type=int, default=320)
    parser.add_argument(
        "--weight-distribution", choices=["small", "scaled"], default="scaled"
    )
    args = parser.parse_args()
    assert args.weight_sets > 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    h, lowrank = args.hidden, args.lowrank
    rows_list = [int(x) for x in args.rows.split(",")]
    assert rows_list and all(x > 0 for x in rows_list)
    shapes = [(lowrank, 4 * h), (4 * h, lowrank), (4, 4 * h), (4, h)]
    scales = (
        [h**-0.5, 2 * lowrank**-0.5, h**-0.5, 0.15]
        if args.weight_distribution == "scaled"
        else [0.01] * 4
    )
    weights = [
        (torch.randn(shape) * scale).bfloat16()
        for shape, scale in zip(shapes, scales, strict=True)
    ]
    plans = {"bf16": [], "fp8": []}
    models = []
    for _ in range(args.weight_sets):
        plans["bf16"].append(prepare_hc_sum_weights(*weights, device="cuda"))
        plans["fp8"].append(prepare_hc_sum_w8a16_weights(*weights, device="cuda"))
        if args.include_sglang:
            from sglang.srt.layers.hyperconnection import (
                GatedResidual,
                HyperConnectionConfig,
            )

            with torch.device("cuda"):
                model = GatedResidual(
                    HyperConnectionConfig(
                        hc_count=4,
                        hidden_size=h,
                        hc_lowrank=lowrank,
                        params_dtype=torch.bfloat16,
                        hc_per_branch_norm=True,
                    )
                ).bfloat16()
            model.input_mix_weight_down.weight.copy_(weights[0])
            model.input_mix_weight_up.weight.copy_(weights[1])
            model.block_inject_weight.weight.copy_(weights[2])
            model.hc_norm.weight.copy_(weights[3].flatten())
            models.append(model)
    l2 = torch.cuda.get_device_properties().L2_cache_size
    hot_bytes = {}
    for mode, group in plans.items():
        tensors = [
            tensor
            for plan in group
            for tensor in (
                (plan.packed_down, plan.up_padded, plan.norm)
                if mode == "bf16"
                else plan._weights
            )
        ]
        unique = {
            x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
            for x in tensors
        }
        assert len({x.packed_down.data_ptr() for x in group}) == args.weight_sets
        hot_bytes[mode] = sum(unique.values())
        assert hot_bytes[mode] > 2 * l2, (
            "Increase independent weight sets beyond twice L2"
        )
    if models:
        hot_bytes["sglang"] = sum(
            p.numel() * p.element_size() for model in models for p in model.parameters()
        )
        assert hot_bytes["sglang"] > 2 * l2
    modes = list(plans) + (["sglang"] if models else [])
    cases = {}
    for rows in rows_list:
        r = torch.randn(rows, 4 * h, device="cuda", dtype=torch.bfloat16)
        core = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)
        runners, initials = {}, {}
        for mode, group in plans.items():
            runtimes = [HCSumRuntime(plan) for plan in group]
            _, ctx = runtimes[0].mix(r)
            initial = ctx.apply(core)
            holder = [initial]

            def make(runtime, holder=holder, core=core):
                def run():
                    current = holder[0]
                    mixed, ctx = runtime.mix(current.residual, current)
                    holder[0] = ctx.apply(core)
                    return mixed

                return run

            runners[mode] = [make(runtime) for runtime in runtimes]
            initials[mode] = (holder, initial)
        if models:
            _, ctx = models[0].mix(r)
            initial = models[0].combine_and_normalize(core, ctx, models[0].hc_norm)
            holder = [initial]

            def make_sg(model, holder=holder, core=core):
                def run():
                    current, normalized = holder[0]
                    mixed, ctx = model.mix(current, normalized_input=normalized)
                    # Norm values are identical across these independent sets.
                    holder[0] = model.combine_and_normalize(core, ctx, model.hc_norm)
                    return mixed

                return run

            runners["sglang"] = [make_sg(model) for model in models]
            initials["sglang"] = (holder, initial)
        for mode in modes:
            for run in runners[mode]:
                mixed = run()
            assert torch.isfinite(mixed).all()
            holder, initial = initials[mode]
            holder[0] = initial
        torch.cuda.synchronize()
        cases[rows] = (runners, initials)
        print("WARMED_ROTATION", rows, flush=True)
    workload = {
        "h": h,
        "lowrank": lowrank,
        "rows": rows_list,
        "weight_distribution": args.weight_distribution,
        "weight_sets": args.weight_sets,
        "iterations_per_order": args.weight_sets,
        "l2_cache_bytes": l2,
        "hot_weight_working_set_bytes": hot_bytes,
        "cache_scenario": "rotating independent weight sets >2*L2; no cache flush between producers and consumers",
    }
    (args.out_dir / "workload.json").write_text(json.dumps(workload, indent=2))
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
            "TORCHINDUCTOR_CACHE_DIR",
        ]
        if k in os.environ
    ]
    before = freeze_builds(roots, args.out_dir)
    for round_ in [1, 2]:
        for rows in rows_list if round_ == 1 else rows_list[::-1]:
            runners, initials = cases[rows]
            for mode in modes if round_ == 1 else modes[::-1]:
                holder, initial = initials[mode]
                holder[0] = initial
                ordered = runners[mode] if round_ == 1 else runners[mode][::-1]
                for run in ordered:
                    run()
                torch.cuda.synchronize()
                print("PROFILE_ROTATION", round_, rows, mode, flush=True)
                torch.cuda.cudart().cudaProfilerStart()
                for index, run in enumerate(ordered):
                    with torch.cuda.nvtx.range(
                        f"HCW8/r{round_}/T{rows}/{mode}/i{index}"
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
