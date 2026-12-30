# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark of flashinfer.fused_moe.multi_head_latent_moe (route + plan + experts + combine).

Timing: ``flashinfer.testing.bench_gpu_time(enable_cupti=True, use_cuda_graph=True, cold_l2_cache=False)``, median over the
repeat window (warm caches, with expert weights larger than L2 for the MAGI-2 shapes).
TFLOPS = slots * 6 * D * I / t (two GEMMs of 2*D*2I and 2*I*D FLOPs per slot; routing and combine are not counted).
``--sustained`` adds back-to-back blocks (CUDA events) with NVML SM clock and board power sampled every 10 ms, for
power-capped clocks. ``peak_allocated_mib`` is the additional peak PyTorch allocation of one warm eager
call, including the output but excluding the inputs and prepared weights.

Examples::

    python benchmarks/bench_multi_head_latent_moe.py --heads 2 --dim 512 --inter 2048 --experts 256 --top-k 8 --route-scale 5.16 --tokens 25312 58000
    python benchmarks/bench_multi_head_latent_moe.py                                  # T sweep at H=3 (MAGI-2 per-GPU shape)
    python benchmarks/bench_multi_head_latent_moe.py --heads 1 2 3 6 --tokens 115600 --sustained --csv out.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import threading
import time

import torch

from flashinfer.fused_moe import (
    multi_head_latent_moe,
    prepare_multi_head_latent_moe_weights,
)
from flashinfer.testing import bench_gpu_time


def make_inputs(
    tokens, heads, dim, inter, experts, seed=0, *, quantization="bf16", paired=False
):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    groups = heads * experts
    x = randn(tokens, heads, dim, dtype=torch.bfloat16)
    router = randn(heads, experts, dim, scale=dim**-0.5)
    bias = randn(heads, experts, scale=0.01)
    w_gate = randn(groups, dim, inter, scale=dim**-0.5, dtype=torch.bfloat16)
    w_up = randn(groups, dim, inter, scale=dim**-0.5, dtype=torch.bfloat16)
    w_down = randn(groups, inter, dim, scale=inter**-0.5, dtype=torch.bfloat16)
    weights = prepare_multi_head_latent_moe_weights(
        w_gate, w_up, w_down, router, quantization=quantization, paired=paired
    )
    del w_gate, w_up, w_down
    return x, weights, bias


def time_graph(fn, repeat_ms):
    times = bench_gpu_time(
        fn,
        enable_cupti=True,
        use_cuda_graph=True,
        cold_l2_cache=False,
        dry_run_time_ms=50,
        repeat_time_ms=repeat_ms,
    )
    return statistics.median(times)


class ClockPowerSampler:
    """NVML SM clock (MHz) and board power (W) every ~10 ms; disabled without pynvml."""

    def __init__(self):
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            self.nvml = None

    def run(self, work):
        samples, stop = [], threading.Event()

        def loop():
            while not stop.is_set():
                samples.append(
                    (
                        self.nvml.nvmlDeviceGetClockInfo(
                            self.handle, self.nvml.NVML_CLOCK_SM
                        ),
                        self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0,
                    )
                )
                time.sleep(0.01)

        thread = threading.Thread(target=loop) if self.nvml else None
        if thread:
            thread.start()
        try:
            result = work()
        finally:
            stop.set()
            if thread:
                thread.join()
        return result, samples


def time_sustained(fn, ms_estimate, sampler, blocks=5, block_ms=300):
    """Median per-launch ms over ``blocks`` back-to-back blocks of ~``block_ms`` each, and median SM MHz / W during them."""
    n = max(1, int(block_ms / max(ms_estimate, 1e-3)))
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )

    def work():
        per_launch = []
        for _ in range(blocks):
            start.record()
            for _ in range(n):
                fn()
            end.record()
            end.synchronize()
            per_launch.append(start.elapsed_time(end) / n)
        return per_launch

    per_launch, samples = sampler.run(work)
    mhz = statistics.median(s[0] for s in samples) if samples else float("nan")
    watts = statistics.median(s[1] for s in samples) if samples else float("nan")
    return statistics.median(per_launch), mhz, watts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 16, 128, 1024, 4096, 16384, 28906, 115600],
    )
    parser.add_argument(
        "--quantization", choices=("bf16", "fp8", "mxfp8", "nvfp4"), default="bf16"
    )
    parser.add_argument(
        "--paired", action="store_true", help="SM90 D512 paired BF16 schedule"
    )
    parser.add_argument("--heads", type=int, nargs="+", default=[3])
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--inter", type=int, default=1280)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--route-scale", type=float, default=4.9)
    parser.add_argument("--repeat-ms", type=int, default=300)
    parser.add_argument(
        "--sustained",
        action="store_true",
        help="also time back-to-back blocks with SM clock and power",
    )
    parser.add_argument(
        "--csv", type=str, default=None, help="write the rows to this CSV file"
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    print(
        f"# {torch.cuda.get_device_name()} (SM{major}{minor}), torch {torch.__version__}, CUDA {torch.version.cuda}"
    )
    sampler = ClockPowerSampler() if args.sustained else None
    rows = []
    for heads in args.heads:
        for tokens in args.tokens:
            x, weights, bias = make_inputs(
                tokens,
                heads,
                args.dim,
                args.inter,
                args.experts,
                quantization=args.quantization,
                paired=args.paired,
            )

            def op():
                return multi_head_latent_moe(
                    x, weights, bias, top_k=args.top_k, route_scale=args.route_scale
                )

            op()  # compile outside the measured window
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            op()
            torch.cuda.synchronize()
            peak_bytes = torch.cuda.max_memory_allocated() - base
            ms = time_graph(op, args.repeat_ms)
            slots = tokens * heads * args.top_k
            flop = slots * 6 * args.dim * args.inter
            row = dict(
                gpu=torch.cuda.get_device_name(),
                heads=heads,
                tokens=tokens,
                dim=args.dim,
                inter=args.inter,
                experts=args.experts,
                top_k=args.top_k,
                slots=slots,
                op_ms=round(ms, 4),
                op_tflops=round(flop / ms / 1e9, 1),
                peak_allocated_mib=round(peak_bytes / 2**20, 2),
            )
            if sampler is not None:
                s_ms, mhz, watts = time_sustained(op, ms, sampler)
                row.update(
                    sustained_ms=round(s_ms, 4),
                    sustained_tflops=round(flop / s_ms / 1e9, 1),
                    sm_mhz=round(mhz) if math.isfinite(mhz) else None,
                    power_w=round(watts) if math.isfinite(watts) else None,
                )
            print(", ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            rows.append(row)
            torch.cuda.empty_cache()
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
