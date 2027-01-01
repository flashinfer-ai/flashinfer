# SPDX-License-Identifier: Apache-2.0
"""Run the standalone deterministic MoE reduction on one checkout and print CSV.

Use separate processes and distinct FLASHINFER_WORKSPACE_BASE directories for
each checkout. Compare the same method, shape and programmed dependency.
"""

import argparse
import csv
from statistics import median
import sys
import time
import warnings

import torch

from flashinfer.fused_moe.cute_dsl.moe_utils import moe_unpermute
from flashinfer.testing import bench_gpu_time


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hidden-size", type=int, default=2048)
    args = parser.parse_args()
    if args.hidden_size <= 0 or args.hidden_size % 8:
        parser.error("hidden size must be a positive multiple of eight")
    if torch.cuda.get_device_capability() != (9, 0):
        parser.error("This benchmark targets SM90.")
    if args.repeat < 1:
        parser.error("repeat must be positive")
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    writer = csv.writer(sys.stdout)
    writer.writerow(
        ["hidden_size", "tokens", "pdl", "method", "cold_l2", "repeats", "median_us"]
    )
    for t in [*range(1, 10), 16, 64]:
        x = torch.randn(
            (t * 8, args.hidden_size),
            generator=gen,
            device="cuda",
            dtype=torch.bfloat16,
        )
        y = torch.empty_like(x[:t])
        ids = torch.randperm(
            t * 8, generator=gen, dtype=torch.int32, device="cuda"
        ).view(t, 8)
        weights = torch.rand((t, 8), generator=gen, device="cuda", dtype=torch.float32)
        for pdl in (False, True):
            inputs = (x, y, ids, weights, t, 8, pdl, True)
            moe_unpermute(*inputs)
            torch.cuda.synchronize()
            # Include Python, module lookup, FFI and host dispatch in eager timings.
            submit, complete = [], []
            stream = torch.cuda.current_stream()
            for _ in range(args.repeat):
                start = time.perf_counter_ns()
                for _ in range(32):
                    moe_unpermute(*inputs)
                queued = time.perf_counter_ns()
                stream.synchronize()
                complete.append((time.perf_counter_ns() - start) / 32000)
                submit.append((queued - start) / 32000)
            for label, samples in (("submit", submit), ("complete", complete)):
                writer.writerow(
                    [
                        args.hidden_size,
                        t,
                        pdl,
                        label,
                        False,
                        len(samples),
                        median(samples),
                    ]
                )
            for graph, cold in [(True, False), (False, False), (False, True)]:
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    times = bench_gpu_time(
                        moe_unpermute,
                        input_args=inputs,
                        use_cuda_graph=graph,
                        num_iters_within_graph=32,
                        cold_l2_cache=cold,
                        dry_run_iters=10,
                        repeat_iters=args.repeat,
                        enable_cupti=not graph,
                    )
                fallback = any(
                    "Falling back to CUDA events" in str(w.message) for w in seen
                )
                for item in seen:
                    print(item.message, file=sys.stderr)
                method = "events" if fallback else ("graph" if graph else "cupti")
                writer.writerow(
                    [
                        args.hidden_size,
                        t,
                        pdl,
                        method,
                        cold,
                        len(times),
                        1000 * median(times),
                    ]
                )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
