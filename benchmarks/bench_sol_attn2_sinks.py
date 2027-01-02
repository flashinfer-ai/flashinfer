# Copyright (c) 2027 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Benchmark sink correction, inverse rotation and padding after Sol-Attn2.

Run `python benchmarks/bench_sol_attn2_sinks.py --prefix 0 450`.
Both paths reuse the same inputs without flushing L2. GPU timings exclude
attention, input construction, JIT compilation, memory sampling and validation.
Peak memory is additional live PyTorch allocation including the returned tensor.
"""

import argparse
import math
from functools import partial
from statistics import median

import torch

from flashinfer.diffusion_ops import sol_attn2_apply_sinks
from flashinfer.testing import bench_gpu_time


def torch_reference(output, basis, denominator, sinks, *, prefix, padded_tokens):
    lse = denominator.log().add_(basis, alpha=math.log(2))
    if prefix:
        output = output.roll(-prefix, dims=0)
        lse = lse.roll(-prefix, dims=1)
    scale = torch.sigmoid(lse.T - sinks)
    result = output.new_empty((padded_tokens, *output.shape[1:]))
    # FP32 scale promotes the product. Cast directly into the BF16 destination.
    torch.mul(output, scale.unsqueeze(-1), out=result[: len(output)])
    result[len(output) :].zero_()
    return result


def measure(fn, args):
    fn()  # Trigger any lazy compilation before measuring allocations.
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    times = bench_gpu_time(
        fn,
        enable_cupti=not args.cuda_events,
        dry_run_iters=args.warmup,
        repeat_iters=args.iters,
        cold_l2_cache=False,
        use_cuda_graph=False,
    )
    return median(times), peak / 2**20


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=227250)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--prefix", type=int, nargs="+", default=[0, 450])
    parser.add_argument(
        "--padded-tokens", type=int, help="Default rounds tokens up to a multiple of 8"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--cuda-events", action="store_true", help="Disable CUPTI")
    args = parser.parse_args()
    tokens, heads = args.tokens, args.heads
    padded = (tokens + 7) // 8 * 8 if args.padded_tokens is None else args.padded_tokens
    if min(tokens, heads, args.warmup, args.iters) < 1 or padded < tokens:
        parser.error("sizes and iterations must be positive, padded-tokens >= tokens")
    if any(p < 0 or p > tokens for p in args.prefix):
        parser.error("each prefix must be in [0, tokens]")

    torch.manual_seed(args.seed)
    output = torch.randn(tokens, heads, 128, device="cuda", dtype=torch.bfloat16)
    basis = torch.randn(heads, tokens, device="cuda", dtype=torch.float32)
    denominator = torch.empty_like(basis).uniform_(1, 16)
    sinks = torch.randn(heads, device="cuda", dtype=torch.float32)
    timer = "CUDA events" if args.cuda_events else "CUPTI with CUDA-event fallback"
    print(
        f"GPU={torch.cuda.get_device_name()} torch={torch.__version__} "
        f"CUDA={torch.version.cuda} timer={timer} eager, no L2 flush\n"
        f"tokens={tokens} heads={heads} dim=128 dtype=bf16 padded_tokens={padded} "
        f"seed={args.seed} warmup={args.warmup} iters={args.iters}"
    )
    for prefix in args.prefix:
        inputs = (output, basis, denominator, sinks)
        reference = partial(
            torch_reference, *inputs, prefix=prefix, padded_tokens=padded
        )
        fused = partial(
            sol_attn2_apply_sinks, *inputs, prefix=prefix, padded_tokens=padded
        )
        ref_ms, ref_mib = measure(reference, args)
        fused_ms, fused_mib = measure(fused, args)
        expected, actual = reference(), fused()
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-6)
        if torch.count_nonzero(actual[tokens:]).item():
            raise AssertionError("padding must be exactly zero")
        error = actual[:tokens].float().sub_(expected[:tokens]).abs_()
        print(
            f"prefix={prefix} torch_median_ms={ref_ms:.6f} "
            f"flashinfer_median_ms={fused_ms:.6f} speedup={ref_ms / fused_ms:.3f}x "
            f"torch_peak_MiB={ref_mib:.3f} flashinfer_peak_MiB={fused_mib:.3f} "
            f"max_abs_error={error.max().item():.6g} "
            f"mean_abs_error={error.mean().item():.6g}",
            flush=True,
        )
        del expected, actual, error


if __name__ == "__main__":
    main()
