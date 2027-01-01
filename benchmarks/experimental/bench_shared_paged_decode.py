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
"""

"""Measure prepared, single-layer attention and the reusable on-device plan separately.

Example:
    python benchmarks/experimental/bench_shared_paged_decode.py --workload tree
"""

import argparse
import json
import statistics
from collections import Counter
from importlib import metadata

import torch

from flashinfer import (
    BatchDecodeWithPagedKVCacheWrapper,
    BatchPrefillWithPagedKVCacheWrapper,
    MultiLevelCascadeAttentionWrapper,
)
from flashinfer.cascade import merge_state_in_place, prepare_shared_paged_decode
from flashinfer.testing import bench_gpu_time


# (number of distinct KV intervals, tokens per interval). For 'crossing'
# the first two levels have incompatible request partitions.
def _levels(kind, b):
    return {
        "prefix": [(1, 4096), (b, 128)],
        "families": [(16, 2048), (b, 32)],
        "skewed": [(8, 1024), (16, 1024), (b, 32)],
        "tree": [(1, 4096), (4, 512), (b, 16)],
        "interleaved": [(1, 4096), (4, 512), (b, 16)],
        "staggered": [(1, 4096), (4, (128, 384, 640, 896)), (b, 16)],
        "deep": [(1, 2048), (2, 1024), (4, 512), (8, 256), (16, 128), (b, 16)],
        "unaligned": [(1, 3936), (4, 576), (b, 48)],
        "crossing": [(2, 2048), (2, 2048), (b, 64)],
        "private": [(b, 1024)],
        "private_long": [(b, 4624)],
    }[kind]


def _pack(table, page):
    # All setup and variable-length packing is outside the timed region.
    n = table.size(0)
    live = table >= 0
    return (
        torch.nn.functional.pad(live.sum(1).cumsum(0, dtype=torch.int32), (1, 0)),
        table[live],
        torch.full((n,), page, dtype=torch.int32, device=table.device),
    )


def _family_order(args, device):
    # Independent of KV allocation order. This is also the permutation
    # supplied to the manually routed baseline, outside the timed region.
    generator = torch.Generator(device=device).manual_seed(args.seed)
    return torch.randperm(args.batch_size, device=device, generator=generator)


def _inputs(args):
    b = args.batch_size
    if args.workload == "skewed" and b != 128:
        raise ValueError("skewed requires --batch-size 128")
    spec = [(t,) * g if isinstance(t, int) else t for g, t in _levels(args.workload, b)]
    if any(
        b % len(lengths) or any(t % args.page_size for t in lengths) for lengths in spec
    ):
        raise ValueError(
            "each level must evenly partition the batch and have whole pages"
        )
    pages = sum(sum(lengths) for lengths in spec) // args.page_size
    mapping = torch.randperm(pages, dtype=torch.int32, device="cuda")
    levels = []
    parts = []
    cursor = 0
    for i, lengths in enumerate(spec):
        groups = len(lengths)
        sizes = [t // args.page_size for t in lengths]
        end = cursor + sum(sizes)
        lvl = torch.nn.utils.rnn.pad_sequence(
            mapping[cursor:end].split(sizes), batch_first=True, padding_value=-1
        )
        levels.append(lvl)
        if i == 0 and args.workload == "skewed":
            # Keep 24+8 requests together in each warp. Putting all groups
            # of 24 first (in page-ID order) would break up some of them.
            lvl = lvl[lvl[:, 0].argsort().view(2, 4).T.flatten()]
            levels[-1] = lvl
            counts = torch.tensor([24, 8] * 4, device=lvl.device)
            part = lvl.repeat_interleave(counts, dim=0, output_size=b)
        elif i == 1 and args.workload in ("crossing", "interleaved", "skewed"):
            part = lvl.repeat(b // groups, 1)
        else:
            part = lvl.repeat_interleave(b // groups, dim=0)
        if i == 0 and args.workload == "families":
            part = part[_family_order(args, mapping.device)]
        parts.append(part)
        cursor = end
    table = torch.cat(parts, dim=1)
    if args.workload == "staggered":
        # The private pages immediately follow each variable-length branch.
        perm = (table < 0).int().argsort(dim=1, stable=True)
        table = table.gather(1, perm)
    lens = (table >= 0).sum(1, dtype=torch.int32) * args.page_size
    dtype = getattr(torch, args.dtype)
    q = torch.randn(
        b * args.queries,
        args.kv_heads * args.gqa,
        args.head_dim,
        dtype=dtype,
        device="cuda",
    )
    kv = torch.randn(
        pages,
        2,
        args.page_size,
        args.kv_heads,
        args.head_dim,
        dtype=dtype,
        device="cuda",
    )
    if args.layout == "HND":
        kv = kv.transpose(2, 3).contiguous()
    return q, kv, table, lens, levels


def _native(args, q, kv, table, levels):
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=q.device)
    shape = (q.size(1), args.kv_heads, args.head_dim, args.page_size)
    dtypes = dict(q_data_type=q.dtype, kv_data_type=q.dtype)
    funcs = {}
    if args.queries == 1:
        for tc in (True, False):
            decoder = BatchDecodeWithPagedKVCacheWrapper(
                workspace, args.layout, use_tensor_cores=tc, backend="fa2"
            )
            decoder.plan(*_pack(table, args.page_size), *shape, **dtypes)
            funcs["fa2_tc" if tc else "fa2_cuda"] = lambda w=decoder: w.run(q, kv)
    else:
        prefill = BatchPrefillWithPagedKVCacheWrapper(
            workspace, args.layout, backend="fa2"
        )
        qo = (
            torch.arange(args.batch_size + 1, device=q.device, dtype=torch.int32)
            * args.queries
        )
        prefill.plan(qo, *_pack(table, args.page_size), *shape, causal=True, **dtypes)
        funcs["fa2_verify"] = lambda: prefill.run(q, kv)

    if args.workload.startswith("private"):
        return funcs

    # Supply the exact groups and permutations for free. Only the device
    # gathers, attention and merges are timed, with no host scheduling.
    if args.workload in ("crossing", "interleaved", "families", "skewed"):
        if args.workload == "families":
            order = _family_order(args, q.device).argsort()
        else:
            groups = len(levels[1])
            b = args.batch_size
            order = torch.arange(b, device=q.device).reshape(-1, groups).T.flatten()
        perm = (
            order[:, None] * args.queries + torch.arange(args.queries, device=q.device)
        ).flatten()
        restore = perm.argsort()
        if args.workload in ("interleaved", "families"):
            levels = [*levels[:-1], levels[-1][order]]
    qo = [
        torch.arange(len(t) + 1, device=q.device, dtype=torch.int32)
        * (len(q) // len(t))
        for t in levels
    ]
    ptr, idx, last = map(
        list, zip(*[_pack(t, args.page_size) for t in levels], strict=True)
    )
    if args.workload in ("crossing", "skewed"):
        if args.workload == "skewed":
            qo[0] = (
                torch.tensor(
                    [0, 24, 32, 56, 64, 88, 96, 120, 128],
                    dtype=torch.int32,
                    device=q.device,
                )
                * args.queries
            )
        # One query order cannot make both shared levels contiguous. Run
        # the second level in its own order, restoring rows before merging.
        wrappers = []
        for i in range(len(levels)):
            p = BatchPrefillWithPagedKVCacheWrapper(
                workspace, args.layout, backend="fa2"
            )
            p.plan(
                qo[i],
                ptr[i],
                idx[i],
                last[i],
                *shape,
                causal=args.queries > 1 and i == len(levels) - 1,
                **dtypes,
            )
            wrappers.append(p)

        def routed():
            out, lse = wrappers[-1].run(q, kv, return_lse=True)
            first, a = wrappers[0].run(q, kv, return_lse=True)
            merge_state_in_place(out, lse, first, a)
            second, b = wrappers[1].run(q.index_select(0, perm), kv, return_lse=True)
            merge_state_in_place(
                out, lse, second.index_select(0, restore), b.index_select(0, restore)
            )
            return out

        funcs["routed"] = routed
    else:
        cascade = MultiLevelCascadeAttentionWrapper(len(levels), workspace, args.layout)
        cascade.plan(qo, ptr, idx, last, *shape, causal=args.queries > 1, **dtypes)
        if args.workload in ("interleaved", "families"):
            funcs["routed"] = lambda: cascade.run(
                q.index_select(0, perm), kv
            ).index_select(0, restore)
        else:
            funcs["cascade"] = lambda: cascade.run(q, kv)
    return funcs


def _stage_lower_bound(table, page_size, height):
    """Certify a minimum number of aligned 32-key stages per KV head.

    At logical position t, a physical key used by m requests needs at
    least ceil(m / height) stages. No stage can serve two positions 32
    tokens apart. Find the maximum total demand of such a separated set,
    allowing arbitrary groupings and cuts, even across cohorts.
    """
    # The benchmark only generates whole pages. All positions in a
    # page have identical demand, so consider just the first of each.
    assert 0 < page_size <= 32 and 32 % page_size == 0
    stride = 32 // page_size
    best = [0]
    for column in table.T.cpu().tolist():
        counts = Counter(p for p in column if p >= 0)
        demand = sum((m + height - 1) // height for m in counts.values())
        # Skip this position, or pick it and exclude the preceding
        # stride - 1 pages. Count loads into shared memory, not DRAM.
        prev = best[-stride] if len(best) >= stride else 0
        best.append(max(best[-1], prev + demand))
    return best[-1]


def _require_cold_cache_timer():
    # The CUDA graph fallback rotates input tensors. These callbacks close
    # over their inputs, so the fallback has no buffers to rotate.
    message = "--cold requires cupti-python >= 13 to flush L2 between measurements"
    try:
        from cupti import cupti  # noqa: F401

        installed = metadata.version("cupti-python")
        major = int(installed.split(".", 1)[0])
    except Exception as exc:
        raise RuntimeError(message) from exc
    if major < 13:
        raise RuntimeError(f"{message} (found {installed})")


@torch.inference_mode()
def benchmark(args):
    if args.cold:
        _require_cold_cache_timer()
    torch.manual_seed(args.seed)
    q, kv, table, lens, levels = _inputs(args)
    funcs = _native(args, q, kv, table, levels)
    workspace = None
    if args.workspace_mib:
        workspace = torch.empty(
            args.workspace_mib << 20, dtype=torch.uint8, device=q.device
        )
    csr = getattr(args, "page_table", "dense") == "csr"
    metadata = (_pack(table, args.page_size),) if csr else (table, lens)
    runner = prepare_shared_paged_decode(
        q,
        kv,
        *metadata,
        max_pages_per_seq=table.size(1),
        kv_layout=args.layout,
        q_len_per_req=args.queries,
        workspace_buffer=workspace,
    )

    def plan():
        runner.plan(*metadata)

    def run():
        return runner.run(q, kv)

    def update_and_run():
        plan()
        return run()

    funcs.update(shared=run)
    ref = next(iter(funcs.values()))()
    differences = {}
    for k, fn in funcs.items():
        actual = fn()
        torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2)
        differences[k] = (actual - ref).abs().max().item()
    funcs.update(plan=plan, update_and_run=update_and_run)
    timings = {}
    for name, fn in funcs.items():
        ts = bench_gpu_time(
            fn,
            enable_cupti=True,
            use_cuda_graph=True,
            num_iters_within_graph=1,
            dry_run_iters=3,
            repeat_iters=args.iters,
            cold_l2_cache=args.cold,
        )
        timings[name] = round(1000 * statistics.median(ts), 3)
    # Read back counters only after timing. Count the stages the kernel
    # issues, independent of how many of its loads hit in L2.
    count, headers, _, _, spans = runner._metadata
    tiles = count.item()
    stages = ((headers[:tiles, 2].long() + 31) // 32).sum().item()
    height = min(32, 64 // (args.gqa * args.queries))
    lower = _stage_lower_bound(table, args.page_size, height)
    assert lower <= stages
    return dict(
        vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        context_max=table.size(1) * args.page_size,
        context_min=lens.min().item(),
        levels=_levels(args.workload, args.batch_size),
        workspace_bytes=runner.workspace_bytes,
        logical_tokens=lens.sum().item(),
        tiles=tiles,
        splits=spans.size(1),
        kv_stages_per_head=stages,
        kv_stage_lower_bound_per_head=lower,
        max_abs_diff=differences,
        median_us=timings,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--workload",
        choices=[
            "prefix",
            "families",
            "skewed",
            "tree",
            "interleaved",
            "staggered",
            "deep",
            "unaligned",
            "crossing",
            "private",
            "private_long",
        ],
        default="tree",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--gqa", type=int, choices=[1, 2, 4, 8], default=2)
    p.add_argument("--queries", type=int, choices=range(1, 9), default=1)
    p.add_argument("--layout", choices=["NHD", "HND"], default="NHD")
    p.add_argument("--page-table", choices=["dense", "csr"], default="dense")
    p.add_argument("--page-size", type=int, choices=[1, 2, 4, 8, 16], default=16)
    p.add_argument("--head-dim", type=int, choices=[64, 128], default=128)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--seed", type=int, default=421)
    p.add_argument(
        "--workspace-mib",
        type=int,
        default=0,
        help="Use this much external scratch. Zero selects the internal buffer.",
    )
    p.add_argument(
        "--cold",
        action="store_true",
        help="Flush L2 before each measurement (requires cupti-python >= 13).",
    )
    args = p.parse_args()
    if min(args.batch_size, args.kv_heads, args.iters) <= 0 or args.workspace_mib < 0:
        p.error(
            "positive batch, KV heads and iterations, and nonnegative workspace required"
        )
    print(json.dumps(benchmark(args), indent=2))


if __name__ == "__main__":
    main()
