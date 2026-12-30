# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Host time per eager call of ``rmsnorm(batch_invariant=True)`` against the regular ``rmsnorm`` (``backend="auto"``).

Both modes run interleaved in one process: each round makes ``--calls`` back-to-back calls of each mode into a
preallocated ``out``, timed with ``perf_counter`` without synchronization. At decode sizes the kernels take less time
than their launch, so the figure is a call's CPU cost (the median over ``--rounds`` rounds). ``--reverse`` measures the
batch-invariant mode first in each round. GPU kernel time is
``benchmarks/flashinfer_benchmark.py --routine rmsnorm --backends cute-dsl batch_invariant`` (CUPTI); under CUDA-graph
replay the host cost does not apply.

    python benchmarks/bench_batch_invariant_rmsnorm.py --hidden 4096 8192 --rows 1 16 128 [--heads 32] [--csv out.csv]
"""

import argparse
import csv
import statistics
import time

import torch

import flashinfer

MODES = ("regular", "batch_invariant")


def bench(rows, hidden, heads, dtype, calls, rounds, reverse):
    """``{mode: (median us, CV %)}`` of one shape: ``(rows, hidden)``, or ``(rows, heads, hidden)`` with ``heads``."""
    shape = (rows, heads, hidden) if heads else (rows, hidden)
    x = torch.randn(shape, device="cuda").to(dtype)
    w = torch.rand(hidden, device="cuda").add_(0.5).to(dtype)
    y = torch.empty_like(x)
    run = {
        "regular": lambda: flashinfer.rmsnorm(x, w, out=y),
        "batch_invariant": lambda: flashinfer.rmsnorm(
            x, w, out=y, batch_invariant=True
        ),
    }
    order = MODES[::-1] if reverse else MODES
    for mode in order:  # build the graphs and compile the kernels outside the timing
        run[mode]()
        run[mode]()
    samples = {mode: [] for mode in MODES}
    for _ in range(rounds):
        for mode in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(calls):
                run[mode]()
            samples[mode].append((time.perf_counter() - start) * 1e6 / calls)
            torch.cuda.synchronize()
    return {
        mode: (statistics.median(s), statistics.pstdev(s) / statistics.mean(s) * 100)
        for mode, s in samples.items()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 16, 128])
    ap.add_argument(
        "--heads",
        type=int,
        default=0,
        help="rows of (rows, heads, hidden) inputs; 0: 2-D inputs",
    )
    ap.add_argument(
        "--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16"
    )
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--csv", help="also write the results to this CSV file")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    import cudnn

    print(
        f"{torch.cuda.get_device_name(0)}, {args.dtype}, torch {torch.__version__}, cuDNN Frontend {cudnn.__version__}, "
        f"{'batch_invariant' if args.reverse else 'regular'} measured first"
    )
    print(
        "host microseconds per call: rows | heads | hidden | regular | batch_invariant | speedup (regular / batch_invariant)"
    )
    results = []
    for hidden in args.hidden:
        for rows in args.rows:
            r = bench(
                rows, hidden, args.heads, dtype, args.calls, args.rounds, args.reverse
            )
            (reg, reg_cv), (bi, bi_cv) = r["regular"], r["batch_invariant"]
            print(
                f"{rows:5d} | {args.heads:5d} | {hidden:6d} | {reg:7.2f} ({reg_cv:.1f}%) | {bi:7.2f} ({bi_cv:.1f}%) | {reg / bi:.2f}x"
            )
            results.append(
                dict(
                    rows=rows,
                    heads=args.heads,
                    hidden=hidden,
                    regular_us=reg,
                    regular_cv=reg_cv,
                    batch_invariant_us=bi,
                    batch_invariant_cv=bi_cv,
                )
            )
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
