"""Time the experimental SM120 BF16 prefill QSA backend next to the default backend.

A time is the median GPU time of one call from ``flashinfer.testing.bench_gpu_time``. The L2
cache is flushed before each call, because in a prefill step the other layers run between two
calls.

The selection is synthetic. ``--shared`` sets the part of a row's blocks that all rows
have in common. The backend reads a block once for 16 neighbouring rows, so its time
depends on how much those rows share: compare numbers only at the same settings.

    python benchmarks/experimental/bench_sm120_bf16_prefill_qsa.py --shared 0.5 0.9
"""

import argparse
import statistics

import torch

from flashinfer.sparse import qsa_sparse_paged_attention
from flashinfer.testing import bench_gpu_time

PAGE_SIZE, WIDTH, TOPK = 1088, 2051, 512


def make_call(rows, context, shared, backend):
    gen = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=gen, dtype=torch.bfloat16)

    pages = (context + PAGE_SIZE - 1) // PAGE_SIZE
    kv = randn(pages, PAGE_SIZE, 2, 2, 256)
    q, gate = randn(rows, 16, 256), randn(rows, 16, 256)
    selection = torch.full((rows, WIDTH + 1), -1, dtype=torch.int32, device="cuda")
    selection[:, WIDTH] = TOPK * 4
    common = round(TOPK * shared)
    for first in range(0, rows, 1024):
        part = selection[first : first + 1024]
        key = torch.rand(len(part), context // 4, device="cuda", generator=gen)
        key[:, :common] = 2
        blocks = key.topk(TOPK, dim=1).indices.sort(dim=1).values
        tokens = blocks[:, :, None] * 4 + torch.arange(4, device="cuda")
        part[:, : TOPK * 4] = tokens.flatten(1)
    table = torch.randperm(pages, device="cuda", generator=gen).int()[None]
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    def call():
        qsa_sparse_paged_attention(
            q,
            kv[:, :, :, 0],
            kv[:, :, :, 1],
            selection,
            table,
            requests,
            True,
            out,
            output_gate=gate,
            backend=backend,
        )

    return call


def cold_time_us(call, repeats):
    call()  # compiles, and allocates scratch memory
    times = bench_gpu_time(
        call,
        dry_run_iters=3,
        repeat_iters=repeats,
        cold_l2_cache=True,
        enable_cupti=True,
    )
    return statistics.median(times) * 1e3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[2048, 7616])
    parser.add_argument("--context", type=int, default=65280, help="tokens")
    parser.add_argument("--shared", type=float, nargs="+", default=[0.5, 0.9])
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    print("rows,context,shared,default_us,sm120_bf16_prefill_us,ratio")
    for rows in args.rows:
        for shared in args.shared:
            default, ours = (
                cold_time_us(
                    make_call(rows, args.context, shared, backend), args.repeats
                )
                for backend in ("default", "sm120_bf16_prefill")
            )
            print(
                f"{rows},{args.context},{shared},{default:.0f},{ours:.0f},"
                f"{default / ours:.2f}"
            )


if __name__ == "__main__":
    main()
