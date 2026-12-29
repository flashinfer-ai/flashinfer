"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import argparse
import hashlib
import json
import time
import warnings
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch

from flashinfer.gemm import gemm_base as gemm
from flashinfer.testing import bench_gpu_time
from flashinfer.testing.utils import get_l2_cache_size
from flashinfer.utils import determine_gemm_backend, make_l2_flush


DESCRIPTION = """Benchmark SM80 SegmentGEMMWrapper with precomputed GPU segment offsets.

Run the same script in separate baseline and candidate processes. Example usage

    python benchmarks/bench_segment_gemm.py --suite screen --cache both --output results.jsonl

All paths use zeroed, caller-provided outputs. Kernel timings exclude metadata
preparation. Eager and graph timings include it. Resets and L2 flushes are
outside the timing windows. Event timings can include launch gaps.
"""


@dataclass
class Case:
    name: str
    lengths: list[int]
    k: int
    n: int
    dtype: torch.dtype
    column_major: bool
    indices: list[int] | None = None


F16, BF16 = torch.float16, torch.bfloat16
SCREEN = [
    Case("single_tile", [1], 1024, 128, BF16, False),
    Case("tiny", [1], 2048, 512, F16, True),
    Case("decode", [1] * 64, 2048, 512, BF16, True),
    Case("row", [8] * 8, 512, 2048, F16, False),
    Case(
        "ragged",
        [0, 1, 17, 128, 129, 3, 0, 49] * 4,
        1024,
        1024,
        BF16,
        False,
        [2, 0, 1, 1, 0, 2, 3, 0] * 4,
    ),
    Case("large_k", [16] * 16, 7168, 2048, F16, True),
    Case("prefill", [128] * 64, 2048, 512, BF16, True),
    Case("many_groups", [4] * 256, 2048, 1024, BF16, False),
    Case("sparse", [0] * 255 + [512], 2048, 512, BF16, True, [0] * 256),
]
# Hold each group's GEMM fixed so the tile count and the host bound both equal
# the group count on either side of the four-tile fast path.
BOUNDARY = [
    Case(f"tiles_{groups}", [4] * groups, 1024, 128, F16, True)
    for groups in (1, 2, 3, 4, 5, 8, 16)
]
FULL = (
    SCREEN
    + BOUNDARY
    + [
        Case("tile_edges", [127, 128, 129, 0], 2048, 1024, BF16, True),
        Case("skewed", [1] * 127 + [3969], 2048, 512, F16, False),
        Case("square", [32] * 16, 4096, 4096, F16, False),
        Case("deep", [64] * 8, 7168, 2048, BF16, False),
        Case("multiwave", [256] * 128, 1024, 512, F16, True),
        Case("long_prefill", [512] * 4, 2048, 1024, BF16, False),
    ]
)


def stats(us):
    return dict(
        median=float(np.median(us)),
        p95=float(np.percentile(us, 95)),
        std=float(np.std(us)),
        samples=list(map(float, us)),
    )


def gpu_times(fn, args, cold):
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings("always", message=".*Falling back to CUDA events.*")
        ms = bench_gpu_time(
            fn,
            dry_run_iters=args.warmup,
            repeat_iters=args.iters,
            enable_cupti=not args.events,
            cold_l2_cache=cold,
        )
    timer = "events" if args.events else "cupti"
    for warning in caught:
        if "Falling back to CUDA events" in str(warning.message):
            timer = "events"
        warnings.warn(str(warning.message), warning.category, stacklevel=2)
    if len(ms) != args.iters or not np.all(np.isfinite(ms)) or min(ms) <= 0:
        raise RuntimeError("Invalid GPU timing samples")
    return dict(timer=timer, **stats(np.asarray(ms) * 1000))


def host_times(fn, out, args, flush):
    stream = torch.cuda.current_stream()
    submit, complete = [], []
    for _ in range(args.warmup + args.iters):
        out.zero_()
        if flush:
            flush()
        stream.synchronize()
        start = time.perf_counter_ns()
        fn()
        queued = time.perf_counter_ns()
        stream.synchronize()
        end = time.perf_counter_ns()
        submit.append((queued - start) / 1000)
        complete.append((end - start) / 1000)
    return dict(
        submit=stats(submit[-args.iters :]), complete=stats(complete[-args.iters :])
    )


def graph_times(fn, out, args, flush):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(args.warmup + args.iters)
    ]
    # Initialize lazy CUDA events before timing short replays.
    for start, stop in pairs:
        start.record()
        stop.record()
    torch.cuda.current_stream().synchronize()
    for start, stop in pairs:
        out.zero_()
        if flush:
            flush()
        start.record()
        graph.replay()
        stop.record()
    torch.cuda.current_stream().synchronize()
    return stats([s.elapsed_time(e) * 1000 for s, e in pairs[-args.iters :]])


def benchmark(case, args, cold):
    device = torch.device("cuda", torch.cuda.current_device())
    scheduled = (
        determine_gemm_backend(device) if args.backend == "auto" else args.backend
    )
    if scheduled != "sm80" or torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError(
            "This benchmark requires the SM80 path. Use --backend sm80 on Hopper."
        )
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    g, rows, k, n = len(case.lengths), sum(case.lengths), case.k, case.n
    col, dt = case.column_major, case.dtype
    indices = case.indices
    nw = g if indices is None else max(indices) + 1
    # bench_gpu_time makes calibration calls before warm-up. Use fresh zeroed
    # C/D for every call so the SM80 beta=1 epilogue never accumulates samples.
    slots = args.iters + args.warmup + 8
    needed = 2 * (nw * k * n + rows * k + rows * n * (slots + 10)) + (512 << 20)
    if needed > torch.cuda.mem_get_info()[0] * 0.8:
        raise RuntimeError(f"Insufficient free memory for {case.name}, reduce --iters")
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    wrapper = gemm.SegmentGEMMWrapper(workspace, backend=args.backend)
    ptr = torch.tensor([0, *accumulate(case.lengths)], device=device)
    ids = torch.tensor(indices, device=device) if indices is not None else None
    x = torch.randn(rows, k, device=device, dtype=dt)
    w = torch.randn((nw, n, k) if col else (nw, k, n), device=device, dtype=dt)
    w.mul_(k**-0.5)
    y = torch.zeros((rows, n), device=device, dtype=dt)

    def eager(out=y):
        return wrapper.run(x, w, g, col, out=out, seg_indptr=ptr, weight_indices=ids)

    eager()
    torch.cuda.synchronize()
    ref = torch.cat(
        [
            a.float() @ (w[i].T if col else w[i]).float()
            for a, i in zip(
                x.split(case.lengths),
                range(g) if indices is None else indices,
                strict=True,
            )
        ]
    )
    tol = 0.002 if dt == F16 else 0.016
    torch.testing.assert_close(y, ref.to(dt), atol=tol, rtol=tol)
    product = y.clone()
    max_error = (product.float() - ref).abs().max().item()
    y.fill_(1)
    eager()
    torch.testing.assert_close(y, (ref + 1).to(dt), atol=tol, rtol=tol)

    module = gemm.get_gemm_module()
    token = torch.empty(0, device=device, dtype=dt)

    def prepare(out):
        meta = gemm.launch_compute_sm80_group_gemm_args(x, w, out, col, g, ptr, ids)
        return (wrapper._int_workspace_buffer, *meta, out, token, col)

    def native(params):
        module.cutlass_segment_gemm(*params)

    params = prepare(y)
    y.zero_()
    native(params)
    torch.testing.assert_close(y, product, rtol=0, atol=0)
    flush = make_l2_flush(2 * get_l2_cache_size(device), device) if cold else None
    eager_host = host_times(eager, y, args, flush)
    native_host = host_times(lambda: native(params), y, args, flush)
    graph = graph_times(eager, y, args, flush)
    torch.testing.assert_close(y, product, rtol=0, atol=0)

    pool = torch.zeros((slots, rows, n), device=device, dtype=dt)

    def measure(fn, inputs):
        used = 0

        def run():
            nonlocal used
            fn(inputs[used])
            used += 1

        times = gpu_times(run, args, cold)
        # Calibration and warm-up also consume slots. Check every timed output
        # after measurement, one at a time to bound validation memory.
        for out in pool[used - args.iters : used]:
            torch.testing.assert_close(out, product, rtol=0, atol=0)
        return times

    outputs = pool.unbind()
    kernel = measure(native, [prepare(out) for out in outputs])
    pool.zero_()
    wrapper_gpu = measure(eager, outputs)
    props = torch.cuda.get_device_properties(device)
    active = min(g, rows)
    return dict(
        case=case.name,
        gpu=props.name,
        sm=f"{props.major}{props.minor}",
        sm_count=props.multi_processor_count,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        requested_backend=args.backend,
        backend=scheduled,
        seed=args.seed,
        warmup=args.warmup,
        cache="cold" if cold else "reuse",
        dtype=str(dt),
        column_major=col,
        groups=g,
        rows=rows,
        k=k,
        n=n,
        lengths=case.lengths,
        indices=indices,
        tiles=sum((m + 127) // 128 for m in case.lengths) * ((n + 127) // 128),
        tile_bound=(active + (rows - active) // 128) * ((n + 127) // 128),
        max_abs_error=max_error,
        output_sha256=hashlib.sha256(
            product.view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        kernel_us=kernel,
        wrapper_gpu_us=wrapper_gpu,
        graph_replay_us=graph,
        wrapper_host_us=eager_host,
        native_host_us=native_host,
        kernel_tflops=2 * rows * k * n / (kernel["median"] * 1e6),
        wrapper_tflops=2 * rows * k * n / (wrapper_gpu["median"] * 1e6),
    )


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--backend", choices=["auto", "sm80"], default="auto")
    suites = {"screen": SCREEN, "boundary": BOUNDARY, "full": FULL}
    parser.add_argument("--suite", choices=suites, default="screen")
    parser.add_argument("--case", choices=[case.name for case in FULL])
    parser.add_argument("--cache", choices=["reuse", "cold", "both"], default="both")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--events", action="store_true", help="Disable CUPTI for external profiling"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.iters, args.warmup) <= 0:
        parser.error("iters and warmup must be positive")
    cases = suites[args.suite]
    if args.case:
        cases = [case for case in FULL if case.name == args.case]
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.output.open("x") as file, torch.cuda.stream(torch.cuda.Stream()):
        for case in cases:
            for cold in (
                [False, True] if args.cache == "both" else [args.cache == "cold"]
            ):
                result = benchmark(case, args, cold)
                print(json.dumps(result), file=file, flush=True)
                print(
                    case.name,
                    result["cache"],
                    result["kernel_us"]["timer"],
                    f"kernel {result['kernel_us']['median']:.3f} us",
                    f"wrapper {result['wrapper_gpu_us']['median']:.3f} us",
                )


if __name__ == "__main__":
    main()
