"""GPU time of the op-level forward of the batch-invariant W4A16 MoE (MXFP4 weights x bf16 activations) against the
bf16 batch-invariant class on the same weights dequantized: ``fused_moe_w4a16`` / ``fused_moe`` (plan, gather, both grouped
GEMMs, combine; no router, no ``MoELayer``), pre-routed random top-k, at the Kimi-K3 expert shape by default (H 3584,
I 3072, top-16, SiTU 4 / 25).

Each forward is captured in a CUDA graph and timed by ``bench_gpu_time(enable_cupti=True, use_cuda_graph=True,
cold_l2_cache=True)``: the L2 is flushed before each replay, a replay's time is the CUPTI span from its first kernel's start
to its last kernel's end. Both backends are compiled and run once before any timing, then timed in ABBA blocks (bf16,
w4a16, w4a16, bf16; ``--repeat`` replays each), so a clock or temperature drift during a shape lands on both backends; the
figure is the median of a backend's replays over its two blocks. ``--raw`` writes every replay with its block position.

    python benchmarks/bench_batch_invariant_w4a16_moe.py --experts 112 56 --tokens 1 4 16 64 256 1024 2048 4096
"""

import argparse
import contextlib
import json
import statistics

import torch

from flashinfer.fused_moe.batch_invariant.api import fused_moe
from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
    MoEWeightsW4A16,
    fused_moe_w4a16,
)
from flashinfer.testing import bench_gpu_time


ABBA = ("bf16", "w4a16", "w4a16", "bf16")


def bench(E, H, I, k, tokens, repeat, raw=None):
    g = torch.Generator().manual_seed(0)
    # random codes with scales around 2^0: every code and the scales' common range, no overflow
    w = MoEWeightsW4A16.from_quantized(
        torch.randint(
            0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8
        ).cuda(),
        torch.randint(
            118, 130, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8
        ).cuda(),
        torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8).cuda(),
        torch.randint(118, 130, (E, H, I // 32), generator=g, dtype=torch.uint8).cuda(),
        act="situ",
        params=(4.0, 25.0, None),
    )
    wb = w.dequantize()
    for T in tokens:
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
        ids = ids.to(torch.int32).cuda()
        sc = torch.rand(T, k, generator=g).cuda()
        sc = (sc / sc.sum(-1, keepdim=True)).float()
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        backends = {"bf16": (fused_moe, wb), "w4a16": (fused_moe_w4a16, w)}
        for op, weights in backends.values():  # compile and warm both before any timing
            op(x, ids, sc, weights)
        torch.cuda.synchronize()
        samples = {name: [] for name in backends}
        for pos, name in enumerate(ABBA):
            op, weights = backends[name]
            times = bench_gpu_time(
                lambda op=op, weights=weights: op(x, ids, sc, weights),
                enable_cupti=True,
                use_cuda_graph=True,
                cold_l2_cache=True,
                repeat_iters=repeat,
                dry_run_iters=3,
            )
            samples[name] += times
            if raw is not None:
                rec = dict(experts=E, tokens=T, block=pos, backend=name, ms=times)
                raw.write(json.dumps(rec) + "\n")
        ms = {name: statistics.median(t) for name, t in samples.items()}
        print(
            f"{E:>7} {T:>6} {ms['bf16']:>12.4f} {ms['w4a16']:>12.4f} "
            f"{ms['bf16'] / ms['w4a16']:>8.3f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--experts", type=int, nargs="+", default=[112, 56])
    p.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024, 2048, 4096]
    )
    p.add_argument("--hidden", type=int, default=3584)
    p.add_argument("--intermediate", type=int, default=3072)
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--repeat", type=int, default=30, help="replays per ABBA block")
    p.add_argument("--raw", help="write every replay's time (JSON lines) to this file")
    a = p.parse_args()
    if min(a.tokens) < 1:
        p.error(f"--tokens {a.tokens} must all be positive")
    if a.repeat < 1:
        p.error(
            f"--repeat {a.repeat} must be positive (the median of each block's replays)"
        )
    if not all(1 <= a.top_k <= E for E in a.experts):
        p.error(
            f"--top-k {a.top_k} must be in [1, E] for every --experts value {a.experts}"
        )
    print(torch.cuda.get_device_name())
    print(
        f"{'experts':>7} {'tokens':>6} {'bf16 bi ms':>12} {'w4a16 bi ms':>12} {'speedup':>8}"
    )
    with open(a.raw, "w") if a.raw else contextlib.nullcontext() as raw:
        for E in a.experts:
            bench(E, a.hidden, a.intermediate, a.top_k, a.tokens, a.repeat, raw)


if __name__ == "__main__":
    main()
