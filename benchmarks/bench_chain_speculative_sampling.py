"""Measure the full chain sampler, including the correction/bonus draw.

Run each revision in a fresh process with its own JIT cache. The timer
flushes L2 before each measured graph replay. The 32 sampler calls within
a replay reuse the same inputs. Timing excludes setup, JIT and graph capture.
"""

import argparse
import itertools
import statistics

import torch

from flashinfer.sampling import chain_speculative_sampling
from flashinfer.testing import bench_gpu_time


def measure(batch, vocab, length):
    draft = torch.rand(batch, length, vocab, device="cuda")
    draft /= draft.sum(-1, keepdim=True)
    ids = torch.randint(vocab, (batch, length), device="cuda", dtype=torch.int32)
    target = torch.rand(batch, length + 1, vocab, device="cuda")
    target /= target.sum(-1, keepdim=True)

    def run():
        return chain_speculative_sampling(draft, ids, target, seed=431, offset=7)

    for mode in ("mixed", "bonus"):
        if mode == "bonus":
            target[:, :length].copy_(draft)
        run()
        graph = torch.cuda.CUDAGraph()
        repeats = 32
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                run()
        times = bench_gpu_time(
            graph.replay, enable_cupti=True, dry_run_iters=5, repeat_iters=30
        )
        us = statistics.median(times) * 1000 / repeats
        print(batch, vocab, length, mode, f"{us:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64])
    parser.add_argument("--vocabs", type=int, nargs="+", default=[32000, 128256])
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 3, 5, 8, 16])
    args = parser.parse_args()
    torch.manual_seed(2)
    print(torch.cuda.get_device_name(), torch.__version__)
    print("batch vocab length mode median_us")
    for case in itertools.product(args.batches, args.vocabs, args.lengths):
        measure(*case)


if __name__ == "__main__":
    main()
