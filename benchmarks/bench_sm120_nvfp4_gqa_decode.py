# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

# Time the experimental SM120 NVFP4 decode backend against the XQA backend, which
# backend="auto" selects on SM120, and against the paged FA2 wrapper. All read one shared page
# pool in the NHD layout; "xqa_hnd" gives XQA its own copy of the cache in the HND layout.
# FA2 differs in two ways, both in its favor: its wrapper has no mask for the draft block, so every
# query token sees the whole block, and its plan() on the host is not timed.
# To lock the SM clock: sudo nvidia-smi -i <gpu> -lgc 2250,2250
#   python benchmarks/bench_sm120_nvfp4_gqa_decode.py --tokens 4 6 8

import argparse
import hashlib
import json
import pathlib
import statistics
import subprocess
import warnings
from importlib.metadata import version

import torch

import flashinfer
import flashinfer.experimental.sm120_nvfp4_gqa_decode as package
from flashinfer import BatchDecodeWithPagedKVCacheWrapper
from flashinfer.decode import trtllm_batch_decode_with_kv_cache
from flashinfer.experimental.sm120_nvfp4_gqa_decode import (
    PAGE_BYTES,
    page_pool_views,
)
from flashinfer.testing import bench_gpu_time

HEADS, KV_HEADS, DIM, PAGE = 32, 2, 128, 64


def causal_mask(batch, t):
    """XQA's packed draft-block mask: row j sees block tokens 0 to j."""
    words = (t + 31) // 32
    rows = torch.tensor([(2 << j) - 1 for j in range(t)], dtype=torch.int64)
    packed = rows.to(torch.uint32).view(t, words).view(torch.uint16)
    return packed.expand(batch, -1, -1).contiguous().cuda()


def gpu_state(query):
    device = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    smi = subprocess.run(
        ["nvidia-smi", "-i", device, f"--query-gpu={query}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    return smi.stdout.strip()


def environment():
    """What a result depends on besides the arguments."""
    folder = pathlib.Path(package.__file__).parent
    source = b"".join(p.read_bytes() for p in sorted(folder.glob("*.py")))
    return dict(
        flashinfer=flashinfer.__version__,
        backend_sha256=hashlib.sha256(source).hexdigest(),
        gpu=torch.cuda.get_device_name(),
        driver=gpu_state("driver_version"),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        cutlass_dsl=version("nvidia-cutlass-dsl"),
        timer=f"cupti-python {version('cupti-python')}, L2 flushed before each call",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=51)
    parser.add_argument("--length", type=int, default=190_000, help="keys a request")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 6, 8, 16])
    parser.add_argument(
        "--backends", nargs="+", default=["xqa", "xqa_hnd", "fa2", "sm120_cute"]
    )
    parser.add_argument(
        "--spread",
        type=float,
        default=0.0,
        help="request lengths run evenly from (1 - spread) * length to length",
    )
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--output")
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("this benchmark needs an SM120 GPU")
    if args.iters < 2:
        parser.error("--iters must be at least 2")
    if args.length < max(args.tokens) or not 0 <= args.spread <= 1:
        parser.error("--length must cover --tokens, and --spread must be 0 to 1")
    result = dict(environment(), iters=args.iters)
    # Without CUPTI, bench_gpu_time only warns and uses a different timer.
    warnings.filterwarnings("error", message="(?s).*Falling back to CUDA events")

    torch.manual_seed(0)
    batch, pages = args.batch, (args.length + PAGE - 1) // PAGE
    pool = torch.randint(
        0, 256, (batch * pages, PAGE_BYTES), dtype=torch.uint8, device="cuda"
    )
    kv, kv_sf = page_pool_views(pool)
    for scale in kv_sf:
        scale.view(torch.uint8).random_(0x18, 0x38)
    order = torch.randperm(batch * pages, device="cuda", dtype=torch.int32)
    shortest = max(int(args.length * (1 - args.spread)), max(args.tokens))
    host_lengths = torch.linspace(shortest, args.length, batch).round().long()
    host_lengths = host_lengths[torch.randperm(batch)]
    lengths = host_lengths.to(torch.uint32).cuda()
    table = order.view(batch, pages)
    workspace = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")

    rows = []
    for t in args.tokens:
        query = torch.randn(batch * t, HEADS, DIM, device="cuda").to(torch.bfloat16)
        out = torch.empty_like(query)

        def trtllm(
            backend, mask, cache=(kv, kv_sf), layout="NHD", query=query, out=out, t=t
        ):
            return trtllm_batch_decode_with_kv_cache(
                query=query,
                kv_cache=cache[0],
                kv_cache_sf=cache[1],
                workspace_buffer=workspace,
                block_tables=table,
                seq_lens=lengths,
                max_seq_len=pages * PAGE,
                bmm1_scale=DIM**-0.5,
                bmm2_scale=1.0,
                kv_layout=layout,
                q_len_per_req=t,
                mask=mask,
                out=out,
                backend=backend,
            )

        def fa2(query=query, out=out, t=t):
            wrapper = BatchDecodeWithPagedKVCacheWrapper(
                torch.zeros(2 << 30, dtype=torch.uint8, device="cuda"),
                kv_layout="NHD",
                use_tensor_cores=True,
                backend="fa2",
            )
            counts = (host_lengths + PAGE - 1) // PAGE
            indptr = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
            indices = torch.cat([table[b, :c] for b, c in enumerate(counts.tolist())])
            wrapper.plan(
                indptr.int().cuda(),
                indices,
                (host_lengths - (counts - 1) * PAGE).int().cuda(),
                HEADS,
                KV_HEADS,
                DIM,
                PAGE,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.uint8,
                o_data_type=torch.bfloat16,
                sm_scale=DIM**-0.5,
                q_len_per_req=t,
            )
            return lambda: wrapper.run(query, kv, kv_cache_sf=kv_sf, out=out)

        def xqa_hnd(trtllm=trtllm, t=t):
            mask = causal_mask(batch, t) if t > 1 else None
            cache = tuple(
                tuple(x.transpose(1, 2).contiguous() for x in pair)
                for pair in (kv, kv_sf)
            )
            return lambda: trtllm("xqa", mask, cache, "HND")

        mask = causal_mask(batch, t) if t > 1 else None
        runs = {
            "xqa": lambda: lambda: trtllm("xqa", mask),
            "xqa_hnd": xqa_hnd,
            "fa2": fa2,
            "sm120_cute": lambda: lambda: trtllm("sm120_cute", None),
        }
        for name in args.backends:
            fn = runs[name]()
            fn()  # compile
            torch.cuda.synchronize()
            samples = bench_gpu_time(
                fn,
                dry_run_iters=5,
                repeat_iters=args.iters,
                enable_cupti=True,
                cold_l2_cache=True,
            )
            clock = gpu_state("clocks.sm")  # before the GPU goes idle
            q = statistics.quantiles(samples, n=10)
            row = dict(
                backend=name,
                batch=batch,
                length=args.length,
                spread=args.spread,
                tokens=t,
                median_us=round(statistics.median(samples) * 1000, 1),
                p10_us=round(q[0] * 1000, 1),
                p90_us=round(q[-1] * 1000, 1),
                sm_clock=clock,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
            del fn
            torch.cuda.empty_cache()

    if args.output:
        with open(args.output, "w") as f:
            json.dump(dict(result, rows=rows), f, indent=2)


if __name__ == "__main__":
    main()
