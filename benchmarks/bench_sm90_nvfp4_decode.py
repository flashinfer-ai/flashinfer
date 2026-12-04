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

"""Benchmark: experimental SM90 NVFP4 paged decode vs FlashInfer's existing SM90 decode paths, same GPU, same job.

Shapes are (batch, context) with Llama-3.1-8B heads (32 query, 8 kv, head dim 128). Timing replays CUDA graphs
(``bench_gpu_time(use_cuda_graph=True)``), so launch gaps count the way they do in a graph-captured serving step;
with ``--cupti`` (and cupti-python installed) the CUPTI kernel-time column is added. Columns:

- NVFP4 (this API): the whole call (decode, plus the split merge when num_splits > 1), default split rule and, with
  ``--sweep``, the best of 1..32 splits;
- XQA FP8: ``xqa_batch_decode_with_kv_cache`` as vLLM calls it on SM90 (HND FP8 E4M3 cache, bf16 query,
  bmm1_scale = sm_scale, bmm2_scale = 1), best of the page sizes in ``--xqa-pages``, in two columns: the default
  ``enable_pdl`` (on for SM90, as vLLM calls it) and ``enable_pdl=False``. With PDL on, back-to-back XQA calls in
  one graph overlap, which makes XQA slower at some shapes; a decode step whose previous kernel is not XQA does not
  pay that, so the PDL-off column is shown next to the default;
- FA2 FP8 and FA2 NVFP4: ``BatchDecodeWithPagedKVCacheWrapper(backend="fa2")`` (HND, CUDA-graph wrapper, bf16
  query and output; NVFP4 with ``kv_cache_sf`` block scales), best of the page sizes in ``--fa2-pages`` and of
  ``use_tensor_cores`` in {False, True}.

Cache contents are random (timing does not depend on the values). Each shape runs ``--rounds`` rounds (default 4);
the order of the four implementations rotates by one each round, so with 4 rounds each one runs once in every
position. Reported times are medians over rounds; the executed order and per-round times are printed at the end.

    python benchmarks/bench_sm90_nvfp4_decode.py --shapes 1x16384,8x65536,32x16384,128x16384 --sweep
"""

import argparse
import math
import statistics

import torch

from flashinfer.decode import (
    BatchDecodeWithPagedKVCacheWrapper,
    sm90_nvfp4_batch_decode_with_kv_cache,
    xqa_batch_decode_with_kv_cache,
)
from flashinfer.experimental.sm90_nvfp4_decode import layout
from flashinfer.experimental.sm90_nvfp4_decode.backend import (
    default_num_splits,
    workspace_size,
)
from flashinfer.testing import bench_gpu_time

HQ, HKV, D, PAGE = 32, 8, 128, 64
SCALE = 4.0 / 2688
SWEEP = (1, 2, 4, 8, 16, 32)


def _time(fn, cupti):
    graph = statistics.median(bench_gpu_time(fn, use_cuda_graph=True))
    kern = (
        statistics.median(bench_gpu_time(fn, use_cuda_graph=True, enable_cupti=True))
        if cupti
        else float("nan")
    )
    return graph, kern


def bench_nvfp4(b, s, splits_list, cupti):
    dev = "cuda"
    q = torch.randn(b, HQ, D, device=dev, dtype=torch.bfloat16)
    npg = -(-s // PAGE)  # round up: seq_lens = s may end inside the last page
    bt = torch.arange(b * npg, dtype=torch.int32, device=dev).view(b, npg)
    seq_lens = torch.full((b,), s, dtype=torch.int32, device=dev)
    # random E2M1 codes, every E4M3 block scale 1.0
    cache = torch.randint(
        0, 256, (b * npg, HKV, layout.PAGE_BYTES), dtype=torch.uint8, device=dev
    )
    one = torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8).item()
    cache[..., layout.K_SCALE_OFF : layout.V_CODE_OFF] = one
    cache[..., layout.V_SCALE_OFF :] = one
    ws = torch.empty(
        workspace_size(b, HKV, HQ // HKV, max(splits_list)),
        dtype=torch.uint8,
        device=dev,
    )
    out = torch.empty_like(q)
    res = {}
    for sp in splits_list:

        def run(sp=sp):
            sm90_nvfp4_batch_decode_with_kv_cache(
                q, cache, ws, bt, seq_lens, SCALE, SCALE, num_splits=sp, out=out
            )

        run()
        res[sp] = _time(run, cupti)
    return res


def bench_xqa(b, s, page, pdl, xqa_ws, cupti):
    dev = "cuda"
    sm = 1.0 / math.sqrt(D)
    q = torch.randn(b, HQ, D, device=dev, dtype=torch.bfloat16)
    npg = s // page
    kp = torch.randn(b * npg, HKV, page, D, device=dev, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    vp = torch.randn(b * npg, HKV, page, D, device=dev, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    bt = torch.arange(b * npg, dtype=torch.int32, device=dev).view(b, npg)
    sl = torch.full((b,), s, dtype=torch.uint32, device=dev)
    out = torch.empty_like(q)

    def run():
        xqa_batch_decode_with_kv_cache(
            q,
            (kp, vp),
            xqa_ws,
            bt,
            sl,
            s,
            bmm1_scale=sm,
            bmm2_scale=1.0,
            out=out,
            kv_layout="HND",
            enable_pdl=pdl,
        )

    run()
    r = _time(run, cupti)
    return r


def bench_fa2(b, s, fmt, page, tensor_cores, fa2_ws, cupti):
    """FlashInfer's fa2 decode on an FP8 or NVFP4 cache (HND), graph-capturable wrapper."""
    dev = "cuda"
    q = torch.randn(b, HQ, D, device=dev, dtype=torch.bfloat16)
    npg = s // page
    total = b * npg
    shape = (total, HKV, page, D)
    if fmt == "fp8":
        kc = torch.randn(shape, device=dev, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        vc = torch.randn(shape, device=dev, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        kv_dtype, extra = torch.float8_e4m3fn, {}
    else:  # nvfp4: packed E2M1 codes + one E4M3 scale per 16 values
        kc = torch.randint(
            0, 256, shape[:-1] + (D // 2,), device=dev, dtype=torch.uint8
        )
        vc = torch.randint(
            0, 256, shape[:-1] + (D // 2,), device=dev, dtype=torch.uint8
        )
        one = torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8).item()
        sf = shape[:-1] + (D // 16,)
        ksf = torch.full(sf, one, device=dev, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        vsf = torch.full(sf, one, device=dev, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        kv_dtype, extra = torch.uint8, {"kv_cache_sf": (ksf, vsf)}
    indptr = torch.arange(0, total + 1, npg, dtype=torch.int32, device=dev)
    indices = torch.arange(total, dtype=torch.int32, device=dev)
    last = torch.full((b,), page, dtype=torch.int32, device=dev)
    w = BatchDecodeWithPagedKVCacheWrapper(
        fa2_ws,
        "HND",
        use_cuda_graph=True,
        use_tensor_cores=tensor_cores,
        paged_kv_indptr_buffer=indptr,
        paged_kv_indices_buffer=indices,
        paged_kv_last_page_len_buffer=last,
        backend="fa2",
    )
    w.plan(
        indptr,
        indices,
        last,
        HQ,
        HKV,
        D,
        page,
        q_data_type=torch.bfloat16,
        kv_data_type=kv_dtype,
        o_data_type=torch.bfloat16,
    )
    out = torch.empty_like(q)

    def run():
        w.run(q, (kc, vc), k_scale=SCALE, v_scale=SCALE, out=out, **extra)

    run()
    r = _time(run, cupti)
    return r


def _fa2_group(b, s, fmt, fa2_pages, fa2_ws, cupti, rnd, reported):
    """One round of FA2 configs; prints a config's first failure in any round."""
    res = {}
    for pg in fa2_pages:
        # as for XQA: a partial last page would time a shorter context
        if s % pg:
            continue
        for tc in (False, True):
            try:
                res[(pg, tc)] = bench_fa2(b, s, fmt, pg, tc, fa2_ws, cupti)
            # a kernel that is not built for this config must not stop the run
            except Exception as e:
                if (fmt, pg, tc) not in reported:
                    reported.add((fmt, pg, tc))
                    msg = f"{type(e).__name__}: {str(e)[:160]}"
                    print(
                        f"  fa2 {fmt} p{pg} tc={int(tc)} (round {rnd}): {msg}",
                        flush=True,
                    )
    return res


def _median_rounds(rounds):
    """Per config that ran in every round, the median over rounds of (graph ms, cupti ms)."""
    keys = [k for k in rounds[0] if all(k in r for r in rounds)]
    return {
        k: tuple(statistics.median(r[k][i] for r in rounds) for i in (0, 1))
        for k in keys
    }


def _tag(key):
    return f"p{key[0]:3d},tc{int(key[1])}" if key else "  n/a   "


def _best(results):
    """(key, (graph ms, cupti ms)) with the smallest graph time, or (None, (nan, nan)) if nothing ran."""
    if not results:
        return None, (float("nan"), float("nan"))
    k = min(results, key=lambda k: results[k][0])
    return k, results[k]


def _fastest(*times):
    """Smallest of the measured times, skipping NaN (a baseline that did not run); NaN if none ran."""
    ran = [t for t in times if not math.isnan(t)]
    return min(ran) if ran else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--shapes", default="1x16384,1x131072,8x65536,32x16384,16x131072,128x16384"
    )
    p.add_argument("--xqa-pages", default="16,32,64,128")
    p.add_argument("--fa2-pages", default="16,64")
    p.add_argument(
        "--no-fa2", action="store_true", help="skip the fa2 FP8 / NVFP4 columns"
    )
    p.add_argument(
        "--sweep",
        action="store_true",
        help="also time num_splits in 1..32 (batch * kv heads <= 64)",
    )
    p.add_argument(
        "--cupti", action="store_true", help="add the CUPTI kernel-time column"
    )
    p.add_argument(
        "--rounds",
        type=int,
        default=4,
        help="measurement rounds per shape; the implementation order rotates each round, "
        "and every reported time is the median over rounds",
    )
    args = p.parse_args()
    if args.rounds < 1:
        p.error("--rounds must be >= 1")
    torch.manual_seed(0)
    xqa_ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")
    fa2_ws = torch.zeros(256 * 2**20, dtype=torch.uint8, device="cuda")
    print(
        torch.cuda.get_device_name(),
        "| timing: CUDA graph replay" + (" + CUPTI" if args.cupti else ""),
    )
    print(
        f"{'B':>4} {'S':>7} | {'nvfp4 default':>20} | {'nvfp4 best':>20} | {'xqa fp8 (default pdl)':>21} | "
        f"{'xqa fp8 (pdl off)':>21} | {'fa2 fp8 best':>22} | {'fa2 nvfp4 best':>22} | "
        "ours (default) vs xqa default / xqa pdl off / fa2 fp8 / fa2 nvfp4"
    )
    fastest = []  # per shape: fastest FP8 / ours, with XQA at the default PDL and with PDL off
    xqa_pages = [int(x) for x in args.xqa_pages.split(",")]
    fa2_pages = [int(x) for x in args.fa2_pages.split(",")]
    detail = []
    for shape in args.shapes.split(","):
        b, s = map(int, shape.split("x"))
        dflt = default_num_splits(b, HKV, torch.device("cuda"))
        splits = sorted({dflt, *(SWEEP if args.sweep and b * HKV <= 64 else ())})
        # each group returns {config: (graph ms, cupti ms)}; r is the round index
        groups = [
            ("nvfp4", lambda r, b=b, s=s, sp=splits: bench_nvfp4(b, s, sp, args.cupti)),
            (
                "xqa",
                lambda r, b=b, s=s: {
                    (pg, pdl): bench_xqa(b, s, pg, pdl, xqa_ws, args.cupti)
                    for pg in xqa_pages
                    for pdl in (True, False)
                    if s % pg == 0
                },
            ),
        ]
        if not args.no_fa2:
            reported = set()  # FA2 configs whose failure was printed for this shape
            for fmt in ("fp8", "nvfp4"):
                groups.append(
                    (
                        f"fa2 {fmt}",
                        lambda r, b=b, s=s, fmt=fmt, rep=reported: _fa2_group(
                            b, s, fmt, fa2_pages, fa2_ws, args.cupti, r, rep
                        ),
                    )
                )
        # Rotate the order each round, so with rounds = len(groups) every implementation runs once in every
        # position; record the order with the raw times, and report the median over rounds.
        raw = {name: [] for name, _ in groups}
        orders = []
        for r in range(args.rounds):
            k = r % len(groups)
            order = groups[k:] + groups[:k]
            orders.append([name for name, _ in order])
            for name, fn in order:
                raw[name].append(fn(r))
                torch.cuda.empty_cache()  # this group's caches went out of scope with its bench_* call
        med = {name: _median_rounds(rs) if rs[0] else {} for name, rs in raw.items()}
        r4, r8 = med["nvfp4"], med["xqa"]
        fa2 = {fmt: med.get(f"fa2 {fmt}", {}) for fmt in ("fp8", "nvfp4")}
        best = min(r4, key=lambda k: r4[k][0])
        pon, (t_xon, _) = _best({k: v for k, v in r8.items() if k[1]})
        poff, (t_xoff, _) = _best({k: v for k, v in r8.items() if not k[1]})
        k8, (t_f8, _) = _best(fa2["fp8"])
        k4, (t_f4, _) = _best(fa2["nvfp4"])
        t_def, t_best = r4[dflt][0], r4[best][0]
        fastest.append(
            (b, s, _fastest(t_xon, t_f8) / t_def, _fastest(t_xoff, t_f8) / t_def)
        )
        print(
            f"{b:4d} {s:7d} | {t_def:10.4f} ms (sp {dflt:2d}) | {t_best:10.4f} ms (sp {best:2d}) | "
            f"{t_xon:9.4f} ms ({f'p{pon[0]:3d}' if pon is not None else ' n/a'}) | "
            f"{t_xoff:9.4f} ms ({f'p{poff[0]:3d}' if poff is not None else ' n/a'}) | "
            f"{t_f8:9.4f} ms ({_tag(k8)}) | {t_f4:9.4f} ms ({_tag(k4)}) | "
            f"{t_xon / t_def:5.2f}x {t_xoff / t_def:5.2f}x {t_f8 / t_def:5.2f}x {t_f4 / t_def:5.2f}x",
            flush=True,
        )
        detail.append((b, s, r4, r8, fa2, orders, raw))
    print("\nfastest FP8 (xqa, fa2 fp8) / ours (default):")
    for b, s, on, off in fastest:
        print(f"  {b}x{s}: xqa default pdl {on:.2f}x, xqa pdl off {off:.2f}x")
    if fastest:
        ons = [f[2] for f in fastest if not math.isnan(f[2])]
        offs = [f[3] for f in fastest if not math.isnan(f[3])]
        if ons and offs:
            print(
                f"  range: xqa default pdl {min(ons):.2f}-{max(ons):.2f}x, "
                f"xqa pdl off {min(offs):.2f}-{max(offs):.2f}x"
            )
    print(f"\ndetail (median over {args.rounds} rounds, graph ms / cupti kernel ms):")
    for b, s, r4, r8, fa2, _, raw in detail:
        print(
            f"  {b}x{s} nvfp4 "
            + " ".join(f"sp{k}={v[0]:.4f}/{v[1]:.4f}" for k, v in r4.items())
        )
        print(
            f"  {b}x{s} xqa   "
            + " ".join(
                f"p{k[0]},pdl{int(k[1])}={v[0]:.4f}/{v[1]:.4f}" for k, v in r8.items()
            )
        )
        for fmt, r in fa2.items():
            print(
                f"  {b}x{s} fa2 {fmt:5s} "
                + " ".join(
                    f"p{k[0]},tc{int(k[1])}={v[0]:.4f}/{v[1]:.4f}" for k, v in r.items()
                )
            )
            # a config missing from some rounds is left out of the medians: say so
            ran = {k for rr in raw.get(f"fa2 {fmt}", []) for k in rr}
            if ran - set(r):
                left = " ".join(f"p{k[0]},tc{int(k[1])}" for k in sorted(ran - set(r)))
                print(
                    f"  {b}x{s} fa2 {fmt:5s} left out (failed in some rounds): {left}"
                )
    print("\nrounds (executed order; per round, graph ms of each config):")
    for b, s, _, _, _, orders, raw in detail:
        for r, order in enumerate(orders):
            print(f"  {b}x{s} round {r}: {' > '.join(order)}")
            for name in order:
                print(
                    f"    {name:9s} "
                    + " ".join(f"{k}={v[0]:.4f}" for k, v in raw[name][r].items())
                )


if __name__ == "__main__":
    main()
