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

"""Benchmark the prims-ts QToken-KvBlock-Sparse-Attention decode routes by K/V storage dtype.

One decode step of a sparse-attention layer: each request keeps ``block_topk``
indexer blocks of ``kv_block_size`` tokens plus the causal tail of the block
being filled, read in place from a paged HND cache. The arms plan the same
wrapper on identical block ids and page tables:

* ``bf16``   BF16 Q/K/V (the control).
* ``fp8kv``  BF16 Q over an E4M3 K/V cache (K/V expanded to BF16 in the kernel).
* ``fp8q``   E4M3 Q/K/V (the query quantized with a unit scale).

``--refcheck`` compares every arm with an FP32 reference over the selected
tokens; the ``fp8kv`` arm must also match the ``bf16`` arm planned on the
upcast E4M3 cache within two BF16 ulps of the largest ``bf16`` output
(``UPCAST_MAX_ULPS``). A mismatch does not stop the sweep; any comparison out
of tolerance makes the script exit with status 1 once the sweep ends.
Timing uses ``bench_gpu_time`` (CUPTI when available) with the L2 flushed
before every iteration, so back-to-back launches of these PDL kernels do not
overlap in the measurement.
"""

import argparse
import math
import sys
from importlib.metadata import version

import numpy as np
import torch

from flashinfer.attention.prims_ts import (
    QTokenKvBlockSparsePagedTSWrapper,
    get_q_token_kv_block_sparse_workspace_size,
)
from flashinfer.testing.utils import bench_gpu_time

FP8 = torch.float8_e4m3fn
# --refcheck tolerances against the FP32 reference: the largest absolute error
# as a fraction of the reference's largest magnitude. The output shrinks as
# more tokens are selected, so an absolute bound would be loose for long
# contexts and tight for short ones. BF16 operands carry BF16 output
# rounding; the FP8-query arm also quantizes the query and the probabilities.
# Measured on random problems: up to 0.7 % for bf16 and fp8kv, 3.7 % for fp8q.
REFERENCE_TOLERANCE = {"bf16": 2e-2, "fp8kv": 2e-2, "fp8q": 1e-1}
# The fp8kv arm computes the bf16 arm's function on identical BF16 operands.
# From 17 Q rows per KV head both arms take the Keeps recipe and the outputs
# are bit-identical. Below that the bf16 arm takes a Swaps recipe, which
# rounds intermediate values differently: about half the output elements
# differ, by up to this many BF16 ulps at the largest output magnitude
# (measured on random problems). A wrong exponent or mantissa bit in the E4M3
# expansion moves the output several times further; an error confined to
# E4M3 subnormals does not.
UPCAST_MAX_ULPS = 2


def bf16_ulp(magnitude: float) -> float:
    """Spacing of BF16 values at ``magnitude`` (eight significand bits).

    NaN for a non-finite magnitude: a tolerance built from it fails its
    comparison, so a NaN or infinite output is recorded as a mismatch.
    """
    if not math.isfinite(magnitude):
        return math.nan
    magnitude = max(magnitude, torch.finfo(torch.bfloat16).tiny)
    return 2.0 ** (math.floor(math.log2(magnitude)) - 7)


def cupti_usable() -> bool:
    """Whether ``bench_gpu_time`` times with CUPTI: its own fallback condition."""
    try:
        from cupti import cupti  # noqa: F401

        return int(version("cupti-python").split(".")[0]) >= 13
    except Exception:
        return False


def make_problem(
    batch, heads_q, heads_kv, head_dim, context, block, topk, page, device, seed
):
    g = torch.Generator(device=device).manual_seed(seed)
    k = (
        torch.randn(batch, context, heads_kv, head_dim, device=device, generator=g)
        * 0.5
    ).to(torch.bfloat16)
    v = (
        torch.randn(batch, context, heads_kv, head_dim, device=device, generator=g)
        * 0.5
    ).to(torch.bfloat16)
    q = (torch.randn(batch, heads_q, head_dim, device=device, generator=g) * 0.5).to(
        torch.bfloat16
    )
    pages_per_request = -(-context // page)  # the final page may be partial
    page_of = torch.randperm(
        batch * pages_per_request, device=device, generator=g
    ).view(batch, pages_per_request)
    # The last token is the query: it sees context - 1 K/V tokens, of which
    # seq_len % block are in the open block.
    seq_len = context - 1
    visible = seq_len // block
    ids = torch.full((batch, topk), -1, dtype=torch.int32, device=device)
    for row in range(batch):
        chosen = torch.randperm(visible, device=device, generator=g)[:topk]
        ids[row, : chosen.numel()] = chosen.int()
    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    return dict(
        k=k, v=v, q=q, page_of=page_of, ids=ids, seq_lens=seq_lens, seq_len=seq_len
    )


def paged(logical, page_of, page, dtype):
    """Scatter ``[batch, context, heads, dim]`` K or V into the paged HND cache."""
    batch, context, heads_kv, head_dim = logical.shape
    pages_per_request = page_of.shape[1]
    full_pages = context // page
    cache = torch.empty(
        (batch * pages_per_request, heads_kv, page, head_dim),
        dtype=dtype,
        device=logical.device,
    )
    cache[page_of[:, :full_pages].reshape(-1)] = (
        logical[:, : full_pages * page]
        .reshape(batch, full_pages, page, heads_kv, head_dim)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch * full_pages, heads_kv, page, head_dim)
        .to(dtype)
    )
    tail = context - full_pages * page
    if tail:
        # A partial final page: its storage past the context is zero. It is
        # assembled in BF16, which holds every E4M3 value exactly.
        last = torch.zeros(
            (batch, page, heads_kv, head_dim),
            dtype=torch.bfloat16,
            device=logical.device,
        )
        last[:, :tail] = logical[:, full_pages * page :].to(torch.bfloat16)
        cache[page_of[:, full_pages]] = last.permute(0, 2, 1, 3).to(dtype)
    return cache


def reference(p, k_cache_logical, v_cache_logical, heads_kv, block, scale):
    """FP32 attention over the selected blocks and the causal tail, per KV head."""
    batch, heads_q, head_dim = p["q"].shape
    ratio = heads_q // heads_kv
    out = torch.empty(
        batch, heads_q, head_dim, dtype=torch.float32, device=p["q"].device
    )
    tail = torch.arange(
        (p["seq_len"] // block) * block, p["seq_len"], device=p["q"].device
    )
    for row in range(batch):
        ids = p["ids"][row]
        ids = ids[ids >= 0].long()
        tokens = torch.cat(
            (
                (ids[:, None] * block + torch.arange(block, device=ids.device)).reshape(
                    -1
                ),
                tail,
            )
        )
        for head in range(heads_kv):
            keys = k_cache_logical[row, tokens, head].float()
            values = v_cache_logical[row, tokens, head].float()
            queries = p["q"][row, head * ratio : (head + 1) * ratio].float()
            out[row, head * ratio : (head + 1) * ratio] = (
                queries @ keys.T * scale
            ).softmax(-1) @ values
    return out


def plan_and_run(
    p,
    k_cache,
    v_cache,
    q_dtype,
    kv_dtype,
    heads_q,
    heads_kv,
    head_dim,
    block,
    topk,
    page,
    context,
):
    batch = p["q"].shape[0]
    device = p["q"].device
    q5 = p["q"].view(batch, 1, 1, heads_q, head_dim).contiguous().to(q_dtype)
    table = p["page_of"].to(torch.int32)
    workspace = torch.empty(
        get_q_token_kv_block_sparse_workspace_size(
            q5,
            k_cache,
            table,
            block_topk=topk,
            max_seq_len_kv=context,
            out_dtype=torch.bfloat16,
            group_size=1,
            kv_block_size=block,
            split_kv=True,
        ),
        dtype=torch.uint8,
        device=device,
    )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    wrapper.plan(
        batch,
        heads_q,
        heads_kv,
        head_dim,
        block,
        page,
        topk,
        context,
        device=device,
        workspace_buffer=workspace,
        group_size=1,
        packed_query=False,
        split_kv=True,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=torch.bfloat16,
    )
    out = torch.empty(
        batch, 1, 1, heads_q, head_dim, dtype=torch.bfloat16, device=device
    )
    scale = head_dim**-0.5

    def run():
        return wrapper.run(
            q5,
            (k_cache, v_cache),
            table,
            p["ids"],
            seq_lens=p["seq_lens"],
            sm_scale=scale,
            out=out,
        )

    run()
    torch.cuda.synchronize()
    return run, out.view(batch, heads_q, head_dim)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--batch", default="64,128,256", help="comma-separated request counts"
    )
    parser.add_argument(
        "--heads", default="3/1,6/1,12/1,24/2", help="comma-separated Hq/Hkv pairs"
    )
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--kv-block-size", type=int, default=4)
    parser.add_argument("--block-topk", type=int, default=512)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--arms", default="bf16,fp8kv,fp8q")
    parser.add_argument("--refcheck", action="store_true")
    parser.add_argument("--no-cupti", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup-ms", type=int, default=100)
    parser.add_argument("--measure-ms", type=int, default=1000)
    args = parser.parse_args()
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        raise SystemExit(
            "prims-ts QToken sparse decode requires an SM100, SM103 or SM107 GPU"
        )
    device = torch.device("cuda")
    arms = args.arms.split(",")
    props = torch.cuda.get_device_properties(device)
    timer = "cupti" if not args.no_cupti and cupti_usable() else "cuda-events"
    print(
        f"{props.name}, {props.multi_processor_count} SMs; context {args.context}, block {args.kv_block_size}, "
        f"top-k {args.block_topk}, page {args.page_size}, D{args.head_dim}; median us per decode step (one layer); "
        f"L2 flushed before every iteration, timer {timer}"
    )
    print(
        f"{'Hq/Hkv':>7} {'batch':>6} "
        + " ".join(f"{arm:>10}" for arm in arms)
        + "   bytes(K+V, fp8)   fp8kv/bf16  fp8kv/fp8q"
    )
    failures: list[str] = []
    for heads in args.heads.split(","):
        heads_q, heads_kv = (int(x) for x in heads.split("/"))
        for batch in (int(x) for x in args.batch.split(",")):
            p = make_problem(
                batch,
                heads_q,
                heads_kv,
                args.head_dim,
                args.context,
                args.kv_block_size,
                args.block_topk,
                args.page_size,
                device,
                seed=args.seed + batch,
            )
            k8, v8 = p["k"].to(FP8), p["v"].to(FP8)
            times = {}
            outs = {}
            caches = {}
            for arm in arms:
                if arm == "bf16":
                    caches[arm] = (
                        paged(
                            k8.to(torch.bfloat16),
                            p["page_of"],
                            args.page_size,
                            torch.bfloat16,
                        ),
                        paged(
                            v8.to(torch.bfloat16),
                            p["page_of"],
                            args.page_size,
                            torch.bfloat16,
                        ),
                    )
                    q_dtype, kv_dtype = torch.bfloat16, torch.bfloat16
                elif arm == "fp8kv":
                    caches[arm] = (
                        paged(k8, p["page_of"], args.page_size, FP8),
                        paged(v8, p["page_of"], args.page_size, FP8),
                    )
                    q_dtype, kv_dtype = torch.bfloat16, FP8
                elif arm == "fp8q":
                    caches[arm] = (
                        paged(k8, p["page_of"], args.page_size, FP8),
                        paged(v8, p["page_of"], args.page_size, FP8),
                    )
                    q_dtype, kv_dtype = FP8, FP8
                else:
                    raise SystemExit(f"unknown arm {arm}")
                run, out = plan_and_run(
                    p,
                    *caches[arm],
                    q_dtype,
                    kv_dtype,
                    heads_q,
                    heads_kv,
                    args.head_dim,
                    args.kv_block_size,
                    args.block_topk,
                    args.page_size,
                    args.context,
                )
                measurements = bench_gpu_time(
                    run,
                    dry_run_time_ms=args.warmup_ms,
                    repeat_time_ms=args.measure_ms,
                    enable_cupti=not args.no_cupti,
                )
                times[arm] = float(np.median(measurements)) * 1000.0
                outs[arm] = out.float().clone()
                del run
            if args.refcheck:
                ref = reference(
                    p, k8, v8, heads_kv, args.kv_block_size, args.head_dim**-0.5
                )
                ref_max = ref.abs().max().item()
                # ``not err <= tol`` also catches a NaN error or tolerance.
                for arm, out in outs.items():
                    err = (out - ref).abs().max().item()
                    tol = REFERENCE_TOLERANCE[arm] * ref_max
                    status = "ok" if err <= tol else "MISMATCH"
                    print(
                        f"    refcheck {arm}: max abs error {err:.2e} "
                        f"({status}, tolerance {tol:.2e})"
                    )
                    if not err <= tol:
                        failures.append(
                            f"{heads} batch {batch}: {arm} vs FP32 reference, "
                            f"{err:.2e} > {tol:.2e}"
                        )
                if "bf16" in outs and "fp8kv" in outs:
                    err = (outs["fp8kv"] - outs["bf16"]).abs().max().item()
                    tol = UPCAST_MAX_ULPS * bf16_ulp(outs["bf16"].abs().max().item())
                    status = "ok" if err <= tol else "MISMATCH"
                    print(
                        "    refcheck fp8kv vs bf16 route on the upcast cache: "
                        f"max abs {err:.2e} ({status}, tolerance {tol:.2e} = "
                        f"{UPCAST_MAX_ULPS} BF16 ulps)"
                    )
                    if not err <= tol:
                        failures.append(
                            f"{heads} batch {batch}: fp8kv vs bf16 on the upcast "
                            f"cache, {err:.2e} > {tol:.2e}"
                        )
            selected = min(
                args.block_topk, (p["seq_len"] // args.kv_block_size)
            ) * args.kv_block_size + (
                p["seq_len"] - (p["seq_len"] // args.kv_block_size) * args.kv_block_size
            )
            fp8_bytes = batch * selected * heads_kv * args.head_dim * 2
            ratio_bf16 = (
                times["fp8kv"] / times["bf16"]
                if "fp8kv" in times and "bf16" in times
                else math.nan
            )
            ratio_fp8q = (
                times["fp8kv"] / times["fp8q"]
                if "fp8kv" in times and "fp8q" in times
                else math.nan
            )
            print(
                f"{heads:>7} {batch:>6} "
                + " ".join(f"{times[arm]:>10.1f}" for arm in arms)
                + f"   {fp8_bytes / 1e6:>10.0f} MB   {ratio_bf16:>8.2f}x  {ratio_fp8q:>8.2f}x"
            )
            del caches, outs
            torch.cuda.empty_cache()
    if failures:
        print(
            f"refcheck: {len(failures)} comparison(s) out of tolerance", file=sys.stderr
        )
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
