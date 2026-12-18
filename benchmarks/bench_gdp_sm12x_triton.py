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

Runnable example and latency benchmark for the experimental SM12x Triton GDP
prefill backend (``chunk_gated_delta_product(..., backend="triton_sm12x")``).

  python benchmarks/bench_gdp_sm12x_triton.py [--output results.json]

Reports cold-L2 CUDA-event medians for the Nemotron Shortcut GDP prefill
shapes (n=3, K=128, V=64, BF16), after a warm-up that triggers Triton JIT.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics

import torch

from flashinfer.gdp_prefill import chunk_gated_delta_product

K = 128
V = 64
N_HOUSEHOLDER = 3


def _timeit(fn, flush, warmup=3, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for start, end in events:
        flush.zero_()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) * 1000.0 for start, end in events)


def _make_case(lengths, heads, dtype=torch.bfloat16, device="cuda"):
    total = sum(lengths)
    offsets = [0, *itertools.accumulate(lengths)]
    cu = torch.tensor(offsets, device=device, dtype=torch.int32)
    q = torch.randn(total, heads, K, device=device, dtype=dtype)
    k = torch.randn(total * N_HOUSEHOLDER, heads, K, device=device, dtype=dtype)
    v = torch.randn(total * N_HOUSEHOLDER, heads, V, device=device, dtype=dtype)
    g = torch.rand(total, heads, device=device, dtype=torch.float32) * 0.9 + 0.05
    beta = torch.rand(total * N_HOUSEHOLDER, heads, device=device, dtype=torch.float32)
    init = (
        torch.randn(len(lengths), heads, V, K, device=device, dtype=torch.float32)
        * 0.05
    )
    return q, k, v, g, beta, init, cu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required")
    print(
        "device",
        torch.cuda.get_device_name(0),
        torch.cuda.get_device_capability(0),
        "torch",
        torch.__version__,
        flush=True,
    )
    flush = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.int32)
    cases = [
        ([4096], 12),
        ([8192], 12),
        ([16384], 12),
        ([4096], 24),
        ([512] * 8, 12),
        ([2048] * 8, 12),
    ]
    results = []
    for lengths, heads in cases:
        q, k, v, g, beta, init, cu = _make_case(lengths, heads)
        fn = lambda: chunk_gated_delta_product(
            q,
            k,
            v,
            g=g,
            beta=beta,
            num_householder=N_HOUSEHOLDER,
            initial_state=init,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            backend="triton_sm12x",
        )
        us = _timeit(fn, flush)
        label = (
            f"{len(lengths)}x{lengths[0]}"
            if len(lengths) > 1 and len(set(lengths)) == 1
            else str(sum(lengths))
        )
        row = {"case": label, "heads": heads, "median_us": round(us, 1)}
        print(json.dumps(row), flush=True)
        results.append(row)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
