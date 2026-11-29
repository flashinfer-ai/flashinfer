"""Benchmark SM12x dense NVFP4 GEMM with a GELU + NVFP4 output epilogue.

Usage:
    python benchmarks/bench_mm_fp4_gelu_quantize.py --m 1984 11904 31744

The fixed split path uses the same 128x128x128 cooperative CUTLASS tile and
static scheduler as the fused kernel. The other split paths autotune the
public mm_fp4 backends. FC2 is identical across paths.
"""

import argparse
import functools
import os
import random
import warnings

import numpy as np
import torch
import torch.nn.functional as F

import flashinfer
from flashinfer.gemm.gemm_base import get_gemm_sm120_module_cutlass_fp4
from flashinfer.testing import bench_gpu_time
from flashinfer.utils import SINGLE_KERNEL_TMP_SIZE, is_sm12x_supported


def _quantize(x):
    global_scale = (2688.0 / x.float().abs().amax()).reshape(1)
    q, sf = flashinfer.nvfp4_quantize(x, global_scale, nvfp4_4over6=None)
    return q, sf, global_scale


@torch.compile(fullgraph=True)
def _gelu(x, bias):
    return F.gelu(x.float() + bias.float(), approximate="tanh").bfloat16()


def _make_calls(m, n, k, backends):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)

    def normal(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)

    a, sa, ga = _quantize(normal((m, k)))
    w1, sw1, gw1 = _quantize(normal((n, k)) * k**-0.5)
    w2, sw2, gw2 = _quantize(normal((k, n)) * n**-0.5)
    bias = normal((n,)) * 0.125
    output_scale = torch.full((1,), 512.0, dtype=torch.float32, device=device)
    alpha1 = (ga * gw1).reciprocal()
    alpha2 = (output_scale * gw2).reciprocal()
    inputs = a, w1.T, sa, sw1.T, alpha1
    stage1 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    stage2 = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    workspace = torch.empty(SINGLE_KERNEL_TMP_SIZE, dtype=torch.uint8, device=device)
    runner = get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()
    fixed_args = [*inputs, stage1.dtype, stage1, 16, True, workspace]
    # The unswapped, non-Stream-K CtaShape128x128x64B config. The table
    # omits four narrow tiles on Windows, each with four tactics.
    fixed_tactic = 1 if os.name == "nt" else 17

    def quantize_gelu(gemm):
        return flashinfer.nvfp4_quantize(
            _gelu(gemm(), bias), output_scale, nvfp4_4over6=None
        )

    def fc2(q, sf):
        return flashinfer.mm_fp4(q, w2.T, sf, sw2.T, alpha2, out=stage2, backend="auto")

    calls = {
        "fused": functools.partial(
            flashinfer.mm_fp4_gelu_quantize, *inputs, bias, output_scale
        ),
        "split-fixed": functools.partial(
            quantize_gelu,
            functools.partial(runner, inputs=fixed_args, tactic=fixed_tactic),
        ),
    }
    for backend in backends:
        calls[f"split-{backend}"] = functools.partial(
            quantize_gelu,
            functools.partial(flashinfer.mm_fp4, *inputs, out=stage1, backend=backend),
        )

    with flashinfer.autotune():
        for fn in calls.values():
            fc2(*fn())
    torch.cuda.synchronize()

    pipelines = {f"FC1/{key}": fn for key, fn in calls.items()}
    for key, fn in calls.items():
        pipelines[f"FC1+FC2/{key}"] = lambda fn=fn: fc2(*fn())
    return pipelines


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m", type=int, nargs="+", default=[1984, 11904, 31744])
    parser.add_argument("--n", type=int, default=4352)
    parser.add_argument("--k", type=int, default=1152)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["auto", "cutlass", "b12x", "cute-dsl", "cudnn"],
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")):
        parser.error("an SM120 or SM121 GPU is required")

    warnings.filterwarnings(
        "error", message=r".*Falling back to CUDA events for benchmarking"
    )
    rng = random.Random(42)
    print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}")
    print(
        f"Cold-L2 CUDA Graph, CUPTI, {args.passes} passes × {args.repetitions} samples"
    )
    print("| M | N | K | path | median (us) | p95 (us) |", flush=True)
    print("|---:|---:|---:|---|---:|---:|", flush=True)
    for m in args.m:
        calls = _make_calls(m, args.n, args.k, args.backends)
        samples = {key: [] for key in calls}
        for _ in range(args.passes):
            keys = list(calls)
            rng.shuffle(keys)
            for key in keys:
                ms = bench_gpu_time(
                    calls[key],
                    enable_cupti=True,
                    use_cuda_graph=True,
                    cold_l2_cache=True,
                    dry_run_iters=5,
                    repeat_iters=args.repetitions,
                )
                samples[key].extend(ms)
        for key, ms in samples.items():
            p50, p95 = np.percentile(ms, [50, 95]) * 1000
            print(
                f"| {m} | {args.n} | {args.k} | {key} | {p50:.2f} | {p95:.2f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
