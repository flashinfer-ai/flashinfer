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

"""Times the FlashInfer routes that can serve a four-head FP8 DSA indexer on SM120.

    sm120_cute  backend="sm120_cute" of dsa_indexer_det_topk
    sm120       backend="sm120", with q and w zero-padded to 32 heads
    b12x        the fused prefill indexer of flashinfer.experimental.b12x, at its
                default tile width and at the widths given by --b12x-tiles

One call selects the top 2,048 keys of --rows queries, the last rows of a prompt
of --keys tokens. Each route is captured in a CUDA graph; a sample is one replay
after an L2 flush, and the routes take turns. The sets of selected scores are
compared with an FP64 reference before timing.

Inputs are random, or a torch.save'd dict of q [T, 4, 128] and k [L, 128]
(float8_e4m3fn), w [T, 4] and k_scale [L] (float32) given by --input. Lock the SM
clock for stable numbers (nvidia-smi --lock-gpu-clocks).

    python benchmarks/bench_dsa_indexer_sm120_cute.py --keys 2816 129536 250624
"""

import argparse
import json
import statistics
import subprocess
import tempfile
import warnings

import torch

from flashinfer.dsa_indexer import dsa_indexer_det_topk

H, D, TOPK, PAGE = 4, 128, 2048, 64


def random_inputs(T, L, weights, seed):
    """The recipe of examples/experimental/sm120_dsa_indexer.py. With normal
    weights and four heads, one row in 16 has no positive weight: its scores tie
    at zero in the thousands."""
    g = torch.Generator("cuda").manual_seed(seed)
    w = torch.randn(T, H, generator=g, device="cuda") * D**-0.5
    return dict(
        q=torch.randn(T, H, D, generator=g, device="cuda").to(torch.float8_e4m3fn),
        k=torch.randn(L, D, generator=g, device="cuda").to(torch.float8_e4m3fn),
        w=w.abs() if weights == "nonnegative" else w,
        k_scale=torch.rand(L, generator=g, device="cuda") + 0.5,
    )


def facade_route(backend, x):
    q, w = x["q"], x["w"]
    T, L = q.shape[0], x["k"].shape[0]
    if backend == "sm120":
        q = torch.nn.functional.pad(q.view(torch.uint8), (0, 0, 0, 32 - H))
        q = q.view(torch.float8_e4m3fn)
        w = torch.nn.functional.pad(w, (0, 32 - H))
    cu_q = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, L], dtype=torch.int32, device="cuda")
    out = torch.empty(T, TOPK, dtype=torch.int32, device="cuda")

    def run():
        dsa_indexer_det_topk(
            q, x["k"], w, cu_q, cu_k, top_k=TOPK, k_scale=x["k_scale"],
            max_seqlen_k=L, indices=out, return_scores=False, backend=backend,
        )  # fmt: skip
        return out

    return run


def b12x_route(tile, x):
    """b12x takes the keys in pages of 64, each followed by its scales, and
    returns the ids unordered."""
    import flashinfer.experimental.b12x  # noqa: F401  (registers `b12x`)
    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation import PreparationSession, PreparedCall

    T, L = x["q"].shape[0], x["k"].shape[0]
    P = L // PAGE
    keys = x["k"].reshape(P, PAGE * D).view(torch.uint8)
    scales = x["k_scale"].reshape(P, PAGE).contiguous().view(torch.uint8)
    pages = torch.arange(P, dtype=torch.int32, device="cuda").repeat(T, 1)
    visible = torch.arange(L - T + 1, L + 1, dtype=torch.int32, device="cuda")
    active = torch.full((1,), L, dtype=torch.int32, device="cuda")
    out = torch.empty(T, TOPK, dtype=torch.int32, device="cuda")
    tensors = dict(
        q_fp8=x["q"],
        query_weights=x["w"],
        index_k_cache=torch.cat([keys, scales], 1),
        output_indices=out,
        output_scores=None,
    )
    caps = dsa.Caps(
        device="cuda:0",
        num_q_heads=H,
        max_q_rows=T,
        max_page_table_width=P,
        topk=TOPK,
        mode="prefill",
        supertile_k=tile,
    )
    ops = dict(tensors, page_table=pages, cache_lengths=visible, active_width=active)
    plan = dsa.plan(caps, invocation=dsa.invocation_from_tensors(caps, **ops))

    def prepare(state):
        (spec,) = state.layout.scratch_specs()
        binding = state.bind(
            scratch=torch.empty(spec.shape, dtype=spec.dtype, device="cuda"),
            real_page_table=pages,
            cache_seqlens_int32=visible,
            active_width=active,
            expected_num_q_heads=H,
            shared_page_table=True,
            output_physical_slots=False,
        )
        return PreparedCall(run=lambda: state.run(binding, **tensors))

    session = PreparationSession(
        device=torch.device("cuda:0"), autotune=False, cache_dir=tempfile.mkdtemp()
    )
    session.__enter__()  # stays open while the route is used
    session.prepare(
        [plan.request(name="bench", prepare_call=prepare, benchmark_call=prepare)]
    )
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device="cuda")
    binding = dsa.bind(plan, scratch=scratch, **ops)

    def run():
        dsa.run(binding)
        return out

    run.keep = (session, scratch, ops)
    return run


def count_wrong_rows(idx, x, step):
    """Rows, of every step-th one, whose ids are not a top TOPK of the FP64
    scores. Scores within 1e-5 of each other count as equal, since the routes
    round differently."""
    T, L = idx.shape[0], x["k"].shape[0]
    k, wrong = x["k"].double(), 0
    for t in range(0, T, step):
        n = L - T + t + 1
        dots = (x["q"][t].double() @ k[:n].T).clamp_min(0)
        s = (x["w"][t].double() @ dots) * x["k_scale"][:n].double()
        want = s.topk(min(TOPK, n)).values
        ids = idx[t].long()
        ids = ids[ids >= 0]
        ok = ids.numel() == want.numel() == ids.unique().numel()
        ok = ok and int(ids.max()) < n
        if ok:
            got = s[ids].sort(descending=True).values
            ok = torch.allclose(got, want, rtol=1e-5, atol=1e-9)
        wrong += not ok
    return wrong


def bench(routes, repeats, rounds):
    """Median GPU time per route in us."""
    # read, not written: written lines would go back to memory in the timed call
    flush = torch.zeros(512 << 20, dtype=torch.uint8, device="cuda")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    graphs = {}
    for name, run in routes.items():
        run()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            run()
    times = {name: [] for name in routes}
    for r in range(rounds + 1):
        for name, graph in graphs.items():
            for _ in range(repeats):
                flush.sum()
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                if r:  # the first round warms up
                    times[name].append(start.elapsed_time(end) * 1e3)
    return {name: statistics.median(t) for name, t in times.items()}


def sm_clock():
    """The SM clock right after the timed replays, as nvidia-smi reports it."""
    uuid = f"GPU-{torch.cuda.get_device_properties('cuda').uuid}"
    query = ["--query-gpu=clocks.sm", "--format=csv,noheader"]
    out = subprocess.run(["nvidia-smi", "-i", uuid, *query], capture_output=True)
    return out.stdout.decode().strip()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--rows", type=int, default=2816)
    p.add_argument("--keys", type=int, nargs="+", default=[2816, 129536, 250624])
    p.add_argument(
        "--weights", nargs="+", default=["normal", "nonnegative"],
        choices=["normal", "nonnegative"], help="head weights of random inputs",
    )  # fmt: skip
    p.add_argument("--input", nargs="+", default=[], help="time these files instead")
    p.add_argument("--b12x-tiles", type=int, nargs="*", default=[131072])
    p.add_argument("--no-b12x", action="store_true")
    p.add_argument("--repeats", type=int, default=10, help="replays per round")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--check-step", type=int, default=97, help="check every n-th row")
    p.add_argument("--output", help="write the results to this JSON file")
    args = p.parse_args()

    if args.input:
        cases = [
            (f, lambda f=f: torch.load(f, map_location="cuda")) for f in args.input
        ]
    else:
        cases = [
            (f"random, {v} weights", lambda n=n, v=v: random_inputs(args.rows, n, v, n))
            for v in args.weights
            for n in args.keys
        ]
    props = torch.cuda.get_device_properties("cuda")
    print(f"{props.name}, torch {torch.__version__}")
    results = []
    for name, load in cases:
        x = load()
        T, L = x["q"].shape[0], x["k"].shape[0]
        if L < T:
            p.error("--keys must be at least --rows")
        routes = {b: facade_route(b, x) for b in ("sm120_cute", "sm120")}
        if not args.no_b12x and L % PAGE == 0:
            routes["b12x"] = b12x_route(0, x)
            for tile in args.b12x_tiles:
                routes[f"b12x, {tile}-key tiles"] = b12x_route(tile, x)
        wrong = {
            b: count_wrong_rows(run(), x, args.check_step) for b, run in routes.items()
        }
        us = bench(routes, args.repeats, args.rounds)
        clock = sm_clock()
        rows_without = int((x["w"] <= 0).all(1).sum())
        print(f"\n{name}: {T:,} rows, {L:,} keys, SM clock {clock}")
        print(f"  rows without a positive head weight: {rows_without}")
        for b, t in us.items():
            print(
                f"  {b:<24}{t:>10.1f} us {t / us['sm120_cute']:>7.2f}x  {wrong[b]} wrong"
            )
        results.append(
            dict(inputs=name, rows=T, keys=L, sm_clock=clock, us=us, wrong_rows=wrong)
        )
        del x, routes
        torch.cuda.empty_cache()
    if args.output:
        with open(args.output, "w") as f:
            meta = dict(gpu=props.name, torch=torch.__version__, cases=results)
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    with torch.inference_mode():
        main()
