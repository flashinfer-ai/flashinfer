# SPDX-License-Identifier: Apache-2.0
"""Compare fused sampling/log-probabilities with full-row and reduced references.

Example:
    python benchmarks/bench_sampling_selected_logprob.py --cuda-graph --output results.json

Compilation and correctness checks are outside timing. The default timer requests
CUPTI (with the standard CUDA-event fallback); --cuda-graph measures graph replay.
These are sampling-chain measurements, not end-to-end serving results.
"""

import argparse
import json
import statistics

import torch

import flashinfer
from flashinfer.testing import bench_gpu_time


def benchmark(batch, vocab, *, cuda_graph, cold, iters):
    logits = torch.randn(batch, vocab, device="cuda", dtype=torch.float32)
    rng = dict(seed=12345, offset=17)

    def sample(x):
        return flashinfer.sampling_from_logits(x, **rng)

    def fused(x):
        return flashinfer.sampling_from_logits(x, return_logprob=True, **rng)

    def full_row(x):
        tokens = sample(x)
        logprobs = x.log_softmax(-1).gather(1, tokens.long()[:, None]).squeeze(1)
        return tokens, logprobs

    def reduced_row(x):
        tokens = sample(x)
        selected = x.gather(1, tokens.long()[:, None]).squeeze(1)
        return tokens, selected - x.logsumexp(-1)

    expected_tokens, expected_logprobs = full_row(logits)
    tokens, logprobs = fused(logits)
    torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
    torch.testing.assert_close(logprobs, expected_logprobs, rtol=2e-5, atol=2e-5)

    measurements = {}
    for name, fn in (
        ("sample_only", sample),
        ("fused", fused),
        ("log_softmax_gather", full_row),
        ("logsumexp_gather", reduced_row),
    ):
        times = bench_gpu_time(
            fn,
            input_args=(logits,),
            enable_cupti=not cuda_graph,
            use_cuda_graph=cuda_graph,
            cold_l2_cache=cold,
            repeat_iters=iters,
            dry_run_iters=10,
        )
        measurements[name] = statistics.median(times) * 1000
    return {
        "batch": batch,
        "vocab": vocab,
        "median_us": measurements,
        "speedup_over_best_composition": min(
            measurements["log_softmax_gather"], measurements["logsumexp_gather"]
        )
        / measurements["fused"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument(
        "--vocabs", type=int, nargs="+", default=[32000, 128256, 151936]
    )
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    torch.manual_seed(42)
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "flashinfer": flashinfer.__version__,
        "cuda_graph": args.cuda_graph,
        "cold_l2_cache": args.cold,
        "cases": [],
    }
    for batch in args.batches:
        for vocab in args.vocabs:
            case = benchmark(
                batch,
                vocab,
                cuda_graph=args.cuda_graph,
                cold=args.cold,
                iters=args.iters,
            )
            result["cases"].append(case)
            print(json.dumps(case), flush=True)
    if args.output:
        with open(args.output, "w") as output:
            json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
