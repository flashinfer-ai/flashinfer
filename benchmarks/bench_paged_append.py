"""Measure paged append using precomputed device metadata and warm buffers."""

import argparse
import statistics
import time

import torch

import flashinfer
from flashinfer.testing import bench_gpu_time


def prepare(n, heads, page=16):
    batch = min(16, n)
    ids = torch.arange(n, dtype=torch.int32, device="cuda")
    seq = ids % batch
    pos = ids // batch
    pages = (n + batch * page - 1) // (batch * page)
    indices = torch.randperm(batch * pages, device="cuda", dtype=torch.int32)
    ptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * pages
    last = (
        n - torch.arange(batch, device="cuda", dtype=torch.int32) - 1
    ) // batch % page + 1
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    if heads == 0:
        x, y = [torch.randn(n, d, **kwargs) for d in (512, 64)]
        a, b = [torch.empty(indices.numel(), page, d, **kwargs) for d in (512, 64)]
        return lambda: flashinfer.append_paged_mla_kv_cache(
            x, y, seq, pos, a, b, indices, ptr, last
        )

    x, y = torch.randn(2, n, heads, 128, **kwargs)
    cache = torch.empty(indices.numel(), 2, page, heads, 128, **kwargs)
    return lambda: flashinfer.append_paged_kv_cache(
        x, y, seq, pos, cache, indices, ptr, last
    )


def measure(run):
    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(32):
            run()
    ms = bench_gpu_time(g.replay, enable_cupti=True, dry_run_iters=5, repeat_iters=30)
    eager = []
    for _ in range(9):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        for _ in range(100):
            run()
        torch.cuda.synchronize()
        eager.append((time.perf_counter_ns() - t) / 100000)
    return round(statistics.median(ms) * 1000 / 32, 3), round(
        statistics.median(eager), 3
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", nargs="+", type=int, default=[1, 16, 128, 1024, 8192]
    )
    parser.add_argument(
        "--heads",
        nargs="+",
        type=int,
        default=[0, 1, 4, 8, 16, 32, 64],
        help="0 selects MLA",
    )
    args = parser.parse_args()
    torch.manual_seed(1)
    print(torch.cuda.get_device_name(), torch.__version__)
    print("tokens heads graph_us eager_us")
    for n in args.tokens:
        for h in args.heads:
            print(n, h, *measure(prepare(n, h)), flush=True)
