# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Compare the BF16 selected attention stage on the B12x TP2 decode grid.

Run from a source checkout with CuTe DSL and cupti-python >= 13 installed:
python benchmarks/bench_qsa_cute_decode.py --output decode.json
"""

import argparse
import json
import statistics
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "flashinfer/experimental/b12x/_compat")]

import torch
from b12x.attention.qsa._contract import _target_splits
from b12x.attention.qsa._sparse_gqa import launch_sparse_paged_gqa
from benchmarks.experimental.b12x import benchmark_qsa as b
from flashinfer.qsa import qsa_paged_decode
from flashinfer.testing import bench_gpu_time

DEVICE = torch.device("cuda:0")


def inputs(case, seed):
    """Follow _prepare_case's TP2 BF16 decode RNG order and reference selection."""
    r, d = case.rows, b.INDEX_HEAD_DIM
    caps = b._make_caps(case, DEVICE, kv_dtype=torch.bfloat16)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape):
        return b._random_bf16(shape, generator=rng, device=DEVICE)

    kv = rand(case.main_pages_capacity, 2, case.main_page_size, 1, b.HEAD_DIM)
    table = b._disjoint_page_table(r, case.main_pages_per_request, device=DEVICE)
    comp = rand(case.compressed_pages_capacity, case.compressed_page_size, d)
    slots = caps.raw_ring_capacity
    ring = rand(r, slots, d)
    qw, kw = [torch.randn((d,), generator=rng, device=DEVICE) * 0.05 for _ in range(2)]
    q = rand(r, case.profile.q_heads, b.HEAD_DIM)
    iq = rand(r, b.INDEX_HEADS, d)
    raw = rand(r, d)
    prepared = b.gemma_rmsnorm_reference(iq, qw, caps.rms_norm_eps)
    compressed = comp.view(r, -1, case.compressed_page_size, d)
    b._initialize_selector_dataset(
        prepared_query_by_request=prepared,
        compressed_by_request=compressed,
        raw_ring=ring,
        raw_index_key=raw,
        key_norm_weight=kw,
        rank_prefix_groups=case.rank_prefix_groups,
        group_budget=caps.group_budget,
        generator=rng,
        rms_norm_eps=caps.rms_norm_eps,
    )
    pos = torch.tensor(case.positions, device=DEVICE)
    selections = []
    for i in range(r):
        position = case.positions[i]
        tags = torch.arange(position - slots, position, device=DEVICE)
        tags = tags.roll(position % slots)
        rope = tags[:, None].expand(-1, b.POSITION_AXES).clone()
        group, rep, _ = b.packed_stream_compress_reference(
            raw[i : i + 1],
            pos[i : i + 1],
            pos[i : i + 1, None].expand(-1, b.POSITION_AXES),
            ring[i],
            tags,
            rope,
            prior_interval_start_position=position - 1,
            num_accepted_tokens=1,
            is_prefilling=False,
            compress_ratio=b.COMPRESS_RATIO,
            key_norm_weight=kw,
            eps=caps.rms_norm_eps,
            rope=b._identity_rope,
        )
        data = compressed[i].view(-1, d)
        data[group] = rep
        _, ids = b.score_select_reference(
            prepared[i : i + 1],
            data,
            pos[i : i + 1],
            case.context,
            b.COMPRESS_RATIO,
            b.BUDGET,
        )
        selections.append(ids)
    selected = torch.cat(selections)
    assert (selected[:, b.BUDGET :] == -1).all()
    valid = selected[:, : b.BUDGET]
    ordered = valid.sort(dim=1).values
    assert (ordered[:, 1:] > ordered[:, :-1]).all()
    assert (valid >= 0).all() and (valid <= pos[:, None]).all()
    k, v = kv.unbind(1)
    ref = b.sparse_paged_gqa_reference(
        q, k, v, table, torch.arange(r, dtype=torch.int32, device=DEVICE), selected, pos
    )
    row_ids = torch.arange(r, device=DEVICE)[:, None]
    # Independently recompute LSE on the dense set of selected keys per request.
    ref_k = k[
        table[row_ids, valid.long() // case.main_page_size].long(),
        valid.long() % case.main_page_size,
    ]
    ref_lse = torch.logsumexp(
        torch.einsum("rhd,rkd->rhk", q.float(), ref_k[:, :, 0].float()) / 16, dim=-1
    )
    return q, k, v, table, selected, ref, ref_lse


def b12x_stage(case, q, k, v, selected, table, req, pos):
    caps = b._make_caps(case, DEVICE, kv_dtype=q.dtype)
    n, splits = _target_splits(caps, len(q))
    partial = torch.empty((len(q), splits, 12, 256), device=DEVICE, dtype=torch.float32)
    logs = torch.empty(partial.shape[:3], device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device=DEVICE, dtype=torch.float32)

    def forward():
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k,
            value_cache=v,
            block_table=table,
            request_ids=req,
            query_positions=pos,
            selected_positions=selected,
            softmax_scale=1 / 16,
            block_n=n,
            splits=splits,
            output=out,
            output_lse=lse,
            partial_output=partial,
            partial_lse=logs,
        )
        return out, lse

    return forward


def measure(case, index, seed):
    q, k, v, table, selected, ref, ref_lse = inputs(case, seed)
    req = torch.arange(len(q), device=DEVICE, dtype=torch.int32)
    pos = torch.tensor(case.positions, device=DEVICE, dtype=torch.int64)

    def decode():
        out, lse = qsa_paged_decode(q, k, v, table, req, pos, selected)
        return out, lse.T

    def check(output):
        out, lse = output
        torch.testing.assert_close(out, ref, atol=0.02, rtol=0)
        torch.testing.assert_close(lse, ref_lse, atol=0.02, rtol=0)
        return {
            "out_max_abs": (out.float() - ref.float()).abs().max().item(),
            "lse_max_abs": (lse - ref_lse).abs().max().item(),
        }

    methods = {
        "b12x": b12x_stage(case, q, k, v, selected, table, req, pos),
        "cute": decode,
    }
    row = {"rows": len(q), "context": case.context, "seed": seed, "order": []}
    graphs = {}
    buffers = {}
    for name, fn in methods.items():
        eager = check(fn())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            buffers[name] = fn()
        graph.replay()
        graphs[name] = graph
        row[name] = {"eager": eager, "replay": check(buffers[name]), "samples_us": []}
    for i in range(7):
        order = list(methods)[:: (-1 if (index + i) % 2 else 1)]
        row["order"].append(order)
        for name in order:
            replay = graphs[name].replay
            for _ in range(5):
                replay()
            (ms,) = bench_gpu_time(
                replay,
                enable_cupti=True,
                use_cuda_graph=False,
                cold_l2_cache=True,
                dry_run_iters=3,
                repeat_iters=1,
            )
            if not ms > 0:
                raise RuntimeError("Invalid CUPTI duration")
            row[name]["samples_us"].append(ms * 1000)
    for name in methods:
        check(buffers[name])
        row[name]["median_us"] = statistics.median(row[name]["samples_us"])
    row["speedup"] = row["b12x"]["median_us"] / row["cute"]["median_us"]
    print(
        case.name,
        row["b12x"]["median_us"],
        row["cute"]["median_us"],
        row["speedup"],
        flush=True,
    )
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    result = parser.parse_args().output
    warnings.filterwarnings("error", message=".*Falling back to CUDA events.*")
    torch.backends.cuda.matmul.allow_tf32 = False
    args = b._parse_args(["--contexts", ",".join(map(str, b.FULL_CONTEXTS))])
    report = {
        "gpu": torch.cuda.get_device_name(DEVICE),
        "cupti": version("cupti-python"),
        "method": "Selected attention only. Cold L2 CUDA graph replay with CUPTI. Seven alternating pairs in microseconds.",
        "cases": [],
    }
    with torch.cuda.stream(torch.cuda.Stream(device=DEVICE)):
        for i, case in enumerate(b._resolve_cases(args)):
            report["cases"].append(measure(case, i, args.seed + i * 1009))
    report["geomean_speedup"] = statistics.geometric_mean(
        row["speedup"] for row in report["cases"]
    )
    print("Geometric mean", report["geomean_speedup"])
    result.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
