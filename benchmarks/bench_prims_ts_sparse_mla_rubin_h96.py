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

"""Benchmark Prim-TS sparse MLA with 96 heads, D576 E4M3 Q/KV on SM107.

Each query row (one token's 96 heads) attends to ``--top-k`` selected rows of one E4M3 pool
of ``--batch * --top-k`` rows; the selected rows of a batch are a cyclic shift or a random
permutation of that batch's pool rows. Both arms plan the wrapper with the same
``MLAAttentionTuning(softmax_rescale_threshold_log2=--headroom)`` on identical inputs:

* ``h96``      the plan as dispatched: the SM107 H96 kernel from four rows per SM
  (``--force-h96`` uses it for any row count), the generic schedule below that.
* ``generic``  the same plan with the H96 kernel disabled (the row-threshold test hook set
  out of reach), i.e. the generic Prim-TS sparse schedules.

Timing: ``bench_gpu_time`` (CUPTI when available, else CUDA events) over CUDA-graph replays
of one call, warm L2: the pool is L2-resident by design. ``--refcheck`` compares sampled rows
with an FP64 reference (bound from E4M3 probability rounding).
"""

import argparse
import statistics

import torch

from flashinfer.attention.prims_ts.variants.mla_decode import rubin_h96_sparse
from flashinfer.attention.prims_ts import (
    BatchSparseMLADecodePagedTSWrapper,
    MLAAttentionTuning,
)
from flashinfer.testing.utils import bench_gpu_time

H, D, DV = 96, 576, 512
FP8 = torch.float8_e4m3fn


def make_inputs(batch, queries, top_k, order, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = batch * queries
    q = torch.randn(rows, H, D, device="cuda", generator=g).to(FP8)
    pool = torch.randn(batch * top_k, D, device="cuda", generator=g).to(FP8)
    j = torch.arange(top_k, device="cuda", dtype=torch.int32)
    indices = torch.empty(batch, queries, top_k, device="cuda", dtype=torch.int32)
    for b in range(batch):
        if order == "cyclic":
            pos = torch.arange(queries, device="cuda", dtype=torch.int32)[:, None]
            indices[b] = b * top_k + (pos + j[None, :]) % top_k
        else:
            keys = torch.rand(queries, top_k, device="cuda", generator=g)
            indices[b] = b * top_k + keys.argsort(-1).to(torch.int32)
    lengths = torch.full((rows,), top_k, device="cuda", dtype=torch.int32)
    return q, pool, indices.view(rows, top_k), lengths


def plan(rows, top_k, softmax_scale, output_scale, tuning=None):
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(
        "cuda",
        1,
        H,
        max_topk=top_k,
        max_q_len=rows,
        packed_query=True,
        q_dtype=FP8,
        qk_rope_head_dim=64,
        kv_cache_format="native",
        softmax_scale=softmax_scale,
        output_scale=output_scale,
        tuning=tuning,
    )
    return w


def refcheck(
    out, q, pool, indices, softmax_scale, output_scale, headroom=4.0, samples=16
):
    g = torch.Generator().manual_seed(1)
    worst = -float("inf")
    for r in torch.randint(q.shape[0], (samples,), generator=g).tolist():
        kv = pool[indices[r].long()].double()
        w = ((q[r].double() @ kv.T) * softmax_scale).softmax(-1)
        v = kv[:, :DV]
        ref = (w @ v) * output_scale
        bound = output_scale * (
            (2**-4 + 3 * 2**-8 + 1e-5) * (w @ v.abs())
            + (2**-10 / (448.0 * 2.0**-headroom))
            * w.amax(-1, keepdim=True)
            * v.abs().sum(0)
        )
        worst = max(worst, ((out[r].double() - ref).abs() - bound - 1e-6).max().item())
    return worst <= 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--queries", type=int, default=4096)
    p.add_argument("--top-k", type=int, default=2048)
    p.add_argument(
        "--order", choices=["cyclic", "random"], nargs="+", default=["cyclic", "random"]
    )
    p.add_argument("--softmax-scale", type=float, default=0.75 * 0.5 / 192**0.5)
    p.add_argument("--output-scale", type=float, default=0.5)
    p.add_argument(
        "--arms", nargs="+", choices=["h96", "generic"], default=["h96", "generic"]
    )
    p.add_argument(
        "--rounds", type=int, default=5, help="interleaved timing rounds per arm"
    )
    p.add_argument("--refcheck", action="store_true")
    p.add_argument(
        "--headroom", type=float, default=4.0, help="softmax_rescale_threshold_log2"
    )
    p.add_argument(
        "--force-h96",
        action="store_true",
        help="use the H96 kernel below its row threshold",
    )
    a = p.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU {props.name}, {props.multi_processor_count} SMs, cc {props.major}.{props.minor}"
    )
    rows = a.batch * a.queries
    failed = False
    for order in a.order:
        q, pool, indices, lengths = make_inputs(a.batch, a.queries, a.top_k, order)
        qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
        outs, fns = {}, {}
        tuning = MLAAttentionTuning(softmax_rescale_threshold_log2=a.headroom)
        for arm in a.arms:
            if arm == "generic":
                rubin_h96_sparse.ROW_THRESHOLD_OVERRIDE = 1 << 40
            elif a.force_h96:
                rubin_h96_sparse.ROW_THRESHOLD_OVERRIDE = 1
            try:
                w = plan(rows, a.top_k, a.softmax_scale, a.output_scale, tuning)
            finally:
                rubin_h96_sparse.ROW_THRESHOLD_OVERRIDE = None
            runner = w.state["rubin_h96"]
            if arm == "generic":
                assert runner is None
            elif runner is None or rows < runner.min_rows:
                print(f"  {order:6s} h96 arm: {rows} rows, generic schedule")
            out = torch.empty(rows, H, DV, device="cuda", dtype=torch.bfloat16)
            w.run(q, pool, indices, lengths, qo_indptr=qo_indptr, out=out)

            def fn(w=w, out=out):
                w.run(
                    q,
                    pool,
                    indices,
                    lengths,
                    qo_indptr=qo_indptr,
                    out=out,
                    validate=False,
                )

            fns[arm], outs[arm] = fn, out
            if a.refcheck:
                ok = refcheck(
                    out, q, pool, indices, a.softmax_scale, a.output_scale, a.headroom
                )
                failed |= not ok
                print(f"  {order:6s} {arm:8s} refcheck {'ok' if ok else 'FAILED'}")
        times = {arm: [] for arm in a.arms}
        for r in range(a.rounds):
            for arm in a.arms if r % 2 == 0 else reversed(a.arms):
                t = bench_gpu_time(
                    fns[arm],
                    enable_cupti=True,
                    use_cuda_graph=True,
                    num_iters_within_graph=1,
                    cold_l2_cache=False,
                )
                times[arm].append(statistics.median(t))
        for arm in a.arms:
            ms = statistics.median(times[arm])
            per_tok = ms * 1e3 / rows
            print(
                f"B{a.batch} Q{a.queries} top_k {a.top_k} {order:6s} {arm:8s} {ms:8.3f} ms "
                f"({per_tok:.3f} us/token)"
            )
        if len(a.arms) == 2:
            s = statistics.median(times["generic"]) / statistics.median(times["h96"])
            print(f"  {order:6s} h96 speedup over generic: {s:.2f}x")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
