# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Measure full CUTLASS NVFP4 top-10 MoE on SM120.

Run on each revision with python benchmarks/bench_sm120_nvfp4_top10.py.
The timing includes routing, input expansion, both GEMMs, activation and
final reduction. It excludes generating logits, top-k and cache setup.
"""

import argparse
import statistics

import torch

from flashinfer.fused_moe import cutlass_fused_moe
from flashinfer.testing import bench_gpu_time
from flashinfer.utils import is_sm120a_supported


def make_weights(n, k):
    packed = torch.randint(256, (512, n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(32, 56, (512, n, k // 16), device="cuda", dtype=torch.uint8)
    return packed.view(torch.long), scales.view(torch.int32)


def run(rows, w1, w2, s1, s2, profile):
    x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
    scores, indices = torch.randn(rows, 512, device="cuda").topk(10)
    ids = indices.int()
    probabilities = scores.softmax(-1)
    g = torch.full((512,), 256.0, device="cuda")
    d = torch.full_like(g, 1.0 / 16384)

    def moe():
        return cutlass_fused_moe(
            x,
            ids,
            probabilities,
            w1,
            w2,
            torch.bfloat16,
            quant_scales=[g, s1, d, g, s2, d],
            use_fused_finalize=False,
            profile_ids=profile,
            nvfp4_4over6=None,
        )[0]

    y = moe()
    assert y.shape == x.shape and torch.isfinite(y).all() and torch.count_nonzero(y)
    samples = bench_gpu_time(
        moe,
        enable_cupti=True,
        use_cuda_graph=True,
        dry_run_iters=10,
        repeat_iters=61,
        cold_l2_cache=False,
    )
    return statistics.median(samples) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode-profiles", type=int, nargs=2, metavar=("FC1", "FC2"))
    parser.add_argument("--prefill-profiles", type=int, nargs=2, metavar=("FC1", "FC2"))
    args = parser.parse_args()
    if not is_sm120a_supported(torch.device("cuda")):
        parser.error("Requires SM120")
    torch.manual_seed(784)
    with torch.cuda.stream(torch.cuda.Stream()):
        w1, s1 = make_weights(1280, 2560)
        w2, s2 = make_weights(2560, 640)
        print("rows,median_us")
        for rows in (1, 4, 16, 32, 8192):
            profile = args.decode_profiles if rows <= 32 else args.prefill_profiles
            print(f"{rows},{run(rows, w1, w2, s1, s2, profile):.4f}", flush=True)


if __name__ == "__main__":
    main()
