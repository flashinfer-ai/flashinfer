# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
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

"""Benchmark K3.1 D576 sparse MLA decode with 2,048 physical slots per query.

    python benchmarks/bench_k31_nvfp4_sparse_mla_352b.py --csv results.csv
    python benchmarks/bench_k31_nvfp4_sparse_mla_352b.py --heads 12 --tokens 1 4 \
        --splits 0 --cache warm --warmup 3 --iters 10 --csv smoke.csv

A/B compare Prims-TS with 576 B FP8 and 352 B NVFP4 storage. C/D compare
native FP4 QK with FP8 PV ("native") and FP4 PV ("native_nvfp4"). B/C/D
share one packed buffer. All four use identical E4M3 queries by default.

One sample is one CUDA graph replay including any in-kernel quantization,
split reduction, BF16 output and FP32 LSE. --include-q-cast also charges
the BF16 to E4M3 conversion. --native-bf16 feeds BF16 directly to C/D.
KV packing, planning, JIT, warmup and L2 eviction are excluded. Warm
replays reuse addresses. Cold replays evict L2 before each sample.
"""

import argparse
import csv
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from flashinfer import nvfp4_kv_quantize
from flashinfer.testing import bench_gpu_time

TOPK = 2048
QK_DIM, V_DIM = 576, 512
SM_SCALE = QK_DIM**-0.5
NATIVE_PV = {"native": "fp8", "native_nvfp4": "nvfp4"}
BACKENDS = ("prims_fp8", "prims_nvfp4", *NATIVE_PV)
SPLITS = (0, 1, 2, 3, 4, 6, 8, 16)


def _pack_nvfp4(kv):
    """Pack 512 BF16 channels directly to E2M1 and keep the 64-channel FP8 tail."""
    packed, scales = nvfp4_kv_quantize(
        kv[:, :V_DIM].contiguous(), torch.ones(1, dtype=torch.float32, device=kv.device)
    )
    rope = kv[:, V_DIM:].to(torch.float8_e4m3fn).view(torch.uint8)
    # The scale of block b is stored at byte 320 + 8 * (b % 4) + b // 4.
    scales = scales.unflatten(-1, (8, 4)).transpose(-1, -2).flatten(-2)
    return torch.cat((packed, rope, scales), dim=-1)


def _inputs(args, tokens, heads):
    # Reset for each shape so selecting a subset preserves the exact inputs.
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    slots = max(65536, 2 * tokens * TOPK)
    # Disjoint, randomly scattered physical rows model unshared requests.
    perm = torch.randperm(slots, device="cuda", generator=gen, dtype=torch.int32)
    indices = perm[: tokens * TOPK].view(tokens, TOPK)
    if args.index_pattern == "overlap":
        # Four verifier rows share 75% of their live candidates. Each row
        # still has an independent index vector and its own gathered tail.
        prefix = 3 * args.length // 4
        first = torch.arange(tokens, device="cuda") // 4 * 4
        indices[:, :prefix] = indices[first, :prefix]
    lengths = torch.full((tokens,), args.length, dtype=torch.int32, device="cuda")
    opts = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    kv = torch.randn(slots, QK_DIM, **opts).mul_(0.5)
    q = torch.randn(tokens, heads, QK_DIM, **opts).mul_(0.5)
    caches = {}
    if any(name != "prims_fp8" for name in args.backends):
        packed = _pack_nvfp4(kv)
        caches.update(dict.fromkeys((*NATIVE_PV, "prims_nvfp4"), packed))
    if "prims_fp8" in args.backends:
        caches["prims_fp8"] = kv.to(torch.float8_e4m3fn)
    return q, caches, indices, lengths


def _native_runner(q, kv, indices, lengths, out, lse, splits, pv_dtype):
    from flashinfer.experimental.nvfp4_sparse_mla_decode.native_qk import _split_plan
    from flashinfer.mla import (
        nvfp4_sparse_mla_decode_native_qk,
        nvfp4_sparse_mla_native_qk_workspace_size,
    )

    size = nvfp4_sparse_mla_native_qk_workspace_size(*q.shape[:2], num_splits=splits)
    workspace = torch.empty(size, dtype=torch.uint8, device=q.device) if size else None

    def run():
        nvfp4_sparse_mla_decode_native_qk(
            q,
            kv,
            indices,
            lengths,
            sm_scale=SM_SCALE,
            num_splits=splits,
            pv_dtype=pv_dtype,
            workspace=workspace,
            out=out,
            lse=lse,
            return_lse=True,
        )

    prefix, count = _split_plan(q.shape[0], q.shape[1], splits)
    return run, size, count, prefix


def _prims_runner(q, kv, indices, lengths, out, lse):
    from flashinfer.attention.prims_ts import BatchSparseMLADecodePagedTSWrapper

    tokens, heads, _ = q.shape
    query = q.unsqueeze(1)
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        q.device,
        tokens,
        heads,
        max_topk=TOPK,
        q_dtype=query.dtype,
        qk_rope_head_dim=QK_DIM - V_DIM,
        kv_cache_format="nvfp4.fp8rope" if kv.dtype == torch.uint8 else "native",
        return_lse=True,
    )

    def run():
        wrapper.run(
            query,
            kv,
            indices,
            lengths,
            softmax_scale=SM_SCALE,
            out=out.unsqueeze(1),
            lse=lse.unsqueeze(1),
            validate=False,
        )

    # The public plan API does not expose a split-count accessor.
    state = getattr(wrapper, "state", None) or getattr(wrapper, "_state", None) or {}
    return run, wrapper.workspace_size_bytes, state.get("requested_splits")


def _timer(cuda_events):
    if not cuda_events:
        try:
            from cupti import cupti  # noqa: F401

            if int(version("cupti-python").split(".")[0]) >= 13:
                return "cupti"
        except (ImportError, OSError):
            pass
    return "cuda_events"


def _measure(args, timer, run, out, lse, q, cast_from):
    run()  # Initialize JIT modules and runtime state before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if cast_from is not None:
            q.copy_(cast_from)
        run()
    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    graph.replay()
    if not (torch.isfinite(out).all() & torch.isfinite(lse).all()).item():
        raise RuntimeError("Graph replay did not produce finite output and LSE")

    # Capture explicitly so both CUPTI and the event fallback can flush L2
    # between individual replays, even for tensors closed over by the runner.
    for cache in args.cache:
        times_ms = bench_gpu_time(
            graph.replay,
            dry_run_iters=args.warmup,
            repeat_iters=args.iters,
            enable_cupti=timer == "cupti",
            use_cuda_graph=False,
            cold_l2_cache=cache == "cold",
        )
        p50, p95 = np.percentile(times_ms, (50, 95)) * 1000
        yield cache, np.mean(times_ms) * 1000, p50, p95, np.std(times_ms) * 1000


def _benchmark_shape(args, timer, tokens, heads, trial):
    bf16, caches, indices, lengths = _inputs(args, tokens, heads)
    fp8 = bf16.to(torch.float8_e4m3fn)
    out = torch.empty(tokens, heads, V_DIM, dtype=torch.bfloat16, device=bf16.device)
    lse = torch.empty(tokens, heads, dtype=torch.float32, device=bf16.device)
    # Alternate the order across trials to reduce clock and warmup bias.
    backends = args.backends[::-1] if trial % 2 else args.backends
    for backend in backends:
        kv = caches[backend]
        native = backend in NATIVE_PV
        q = bf16 if native and args.native_bf16 else fp8
        cast_from = bf16 if args.include_q_cast and q is fp8 else None
        inputs = (q, kv, indices, lengths, out, lse)
        split_counts = args.splits if native else (None,)
        for splits in split_counts:
            if native:
                run, size, actual, prefix = _native_runner(
                    *inputs, splits, NATIVE_PV[backend]
                )
            else:
                run, size, actual = _prims_runner(*inputs)
                prefix = 0
            for cache, mean, p50, p95, std in _measure(
                args, timer, run, out, lse, q, cast_from
            ):
                yield dict(
                    gpu=torch.cuda.get_device_name(),
                    heads=heads,
                    tokens=tokens,
                    topk=TOPK,
                    live_length=args.length,
                    index_pattern=args.index_pattern,
                    backend=backend,
                    q_dtype=str(q.dtype),
                    pv_dtype=NATIVE_PV.get(backend, "fp8"),
                    kv_bytes=kv.shape[-1],
                    requested_splits=splits,
                    num_splits=actual,
                    unsplit_prefix_tokens=prefix,
                    cache=cache,
                    timer=timer,
                    trial=trial + 1,
                    warmup=args.warmup,
                    iters=args.iters,
                    seed=args.seed,
                    workspace_bytes=size,
                    mean_us=round(mean, 4),
                    p50_us=round(p50, 4),
                    p95_us=round(p95, 4),
                    std_us=round(std, 4),
                    include_q_cast=cast_from is not None,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--heads", type=int, nargs="+", choices=(12, 96), default=(12, 96)
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=(1, 4, 16, 17, 32, 33, 34, 64, 65, 66, 128),
    )
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument(
        "--splits",
        type=int,
        nargs="+",
        choices=SPLITS,
        default=SPLITS,
        help="Native QK split counts (0 selects automatically)",
    )
    parser.add_argument(
        "--cache", nargs="+", choices=("warm", "cold"), default=("warm", "cold")
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--trials", type=int, default=1, help="Alternate backend order across trials"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-q-cast", action="store_true")
    parser.add_argument("--native-bf16", action="store_true")
    parser.add_argument(
        "--index-pattern", choices=("disjoint", "overlap"), default="disjoint"
    )
    parser.add_argument("--length", type=int, default=TOPK, help="Live slots per row")
    parser.add_argument(
        "--cuda-events", action="store_true", help="Disable CUPTI timing"
    )
    parser.add_argument("--csv", type=Path, default=Path("k31_sparse_mla.csv"))
    args = parser.parse_args()
    if min(args.tokens) < 1 or args.iters < 1 or args.trials < 1 or args.warmup < 0:
        parser.error(
            "tokens, iters and trials must be positive and warmup must be nonnegative"
        )

    if not 1 <= args.length <= TOPK:
        parser.error(f"--length must be in [1, {TOPK}]")
    timer = _timer(args.cuda_events)
    print(f"{torch.cuda.get_device_name()}  {timer}  {args.csv}", flush=True)
    with args.csv.open("w", newline="") as stream:
        writer = None
        for heads in args.heads:
            for tokens in args.tokens:
                measurements = (
                    row
                    for trial in range(args.trials)
                    for row in _benchmark_shape(args, timer, tokens, heads, trial)
                )
                for row in measurements:
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(
                        f"H={heads} T={tokens} {row['backend']} "
                        f"prefix={row['unsplit_prefix_tokens']} splits={row['num_splits']} "
                        f"{row['cache']} p50={row['p50_us']:.2f} us p95={row['p95_us']:.2f} us",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
