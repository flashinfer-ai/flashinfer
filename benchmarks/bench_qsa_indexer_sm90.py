"""Benchmark the SM90 QSA indexer (flashinfer.qsa_ops) at Qwen3.8-Flash-Next serving shapes.

Prefill: rows of one 8k chunk (or smaller) over a long cached prefix; decode: B
requests x Q verify rows at long context.  Times are CUDA-graph replays.  With
SGLang importable (its QSA TileLang kernels and fast_topk) the SGLang indexer is
timed on the same inputs as the baseline.

    python benchmarks/bench_qsa_indexer_sm90.py
"""

import argparse
import math

import torch

import flashinfer.qsa_ops as qo


def _graph_time_us(fn, reps=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(3):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (3 * reps) * 1e3


def _prefill_inputs(T, B, prefix):
    ext = [T // B] * B
    ext[0] += T - sum(ext)
    pre = [prefix] + [prefix // (b + 2) // 4 * 4 for b in range(1, B)]
    seqs = [p + e for p, e in zip(pre, ext)]
    nblk = [s // 4 for s in seqs]
    cu = [0]
    for nb in nblk:
        cu.append(cu[-1] + nb)
    q = torch.randn(T, 4, 128, device="cuda").bfloat16()
    k = torch.randn(cu[-1], 128, device="cuda").bfloat16()
    st, en = [], []
    for b in range(B):
        for i in range(ext[b]):
            pos = seqs[b] - ext[b] + i
            st.append(cu[b])
            en.append(cu[b] + min((pos + 1) // 4, nblk[b]))
    return (
        q,
        k,
        torch.tensor(st, dtype=torch.int32, device="cuda"),
        torch.tensor(en, dtype=torch.int32, device="cuda"),
        max(nblk),
    )


def _decode_inputs(B, Q, ctx):
    L = [ctx if b == 0 else max(64, ctx - (b * 40961 + 7919) % (ctx // 2)) for b in range(B)]
    npg = [(x + 63) // 64 for x in L]
    W = 4096
    P = sum(npg) + 8
    perm = torch.randperm(P - 1, device="cuda").int() + 1
    tab = torch.zeros(B, W, dtype=torch.int32, device="cuda")
    o = 0
    for b in range(B):
        tab[b, : npg[b]] = perm[o : o + npg[b]]
        o += npg[b]
    kc = torch.randn(P, 16, 1, 128, device="cuda").bfloat16()
    q8 = torch.zeros(B * Q, 8, 128, device="cuda", dtype=torch.bfloat16)
    q8[:, :4] = torch.randn(B * Q, 4, 128, device="cuda").bfloat16()
    seq = torch.tensor([L[b] - (Q - 1) + i for b in range(B) for i in range(Q)], dtype=torch.int32, device="cuda")
    return q8, kc, tab, torch.tensor(L, dtype=torch.int32, device="cuda"), seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sglang", action="store_true", help="skip the SGLang baseline")
    args = ap.parse_args()
    sg = None
    if not args.no_sglang:
        try:
            from sglang.kernels.ops.attention.fast_topk import fast_topk
            from sglang.srt.layers.attention.qsa import mqa

            sg = (mqa, fast_topk)
        except Exception as e:  # noqa: BLE001
            print(f"SGLang baseline unavailable ({type(e).__name__}); timing FlashInfer only")
    print(torch.cuda.get_device_name())
    print("prefill (rows, requests, cached prefix) -- select = score + top-512")
    for T, B, P in [(8192, 1, 0), (8192, 1, 57344), (8192, 1, 122880), (8192, 1, 172032),
                    (3072, 1, 57344), (640, 1, 143360), (8192, 2, 143360), (8192, 4, 65536)]:
        q, k, st, en, width = _prefill_inputs(T, B, P)
        out = torch.empty((T, 512), dtype=torch.int32, device="cuda")
        ws = torch.empty(min(T, 64 * ((128 << 20) // (qo.prefill_scores_width(width) * 4 * 64))) * qo.prefill_scores_width(width),
                         dtype=torch.float32, device="cuda")
        t_fi = _graph_time_us(lambda: qo.qsa_indexer_select_prefill(q, k, st, en, width, out=out, workspace=ws))
        line = f"  T={T:5d} B={B} P={P:6d}: flashinfer {t_fi:8.1f} us"
        if sg is not None:
            mqa, fast_topk = sg
            lens = en - st
            zeros = torch.zeros_like(st)
            k3 = k.unsqueeze(1)

            if hasattr(mqa, "tilelang_qsa_mqa_prefill_relative"):  # SGLang main (#45791)

                def base():
                    lg = mqa.tilelang_qsa_mqa_prefill_relative(q, k3, st, en, width)
                    return fast_topk(lg, lens, 512, zeros)

            else:  # SGLang <= 0.5.22: absolute columns + mask kernel

                def base():
                    lg = mqa.tilelang_qsa_mqa_prefill(q, k3, st, en)
                    return fast_topk(lg, lens, 512, st)

            t_sg = _graph_time_us(base, reps=5)
            line += f" | sglang {t_sg:8.1f} us | {t_sg / t_fi:.2f}x"
        print(line, flush=True)
    print("decode / target verify (requests, rows per request, context)")
    for B, Q, ctx in [(1, 4, 131072), (4, 4, 131072), (8, 4, 131072), (16, 4, 131072), (32, 4, 131072), (8, 1, 131072)]:
        q8, kc, tab, L, seq = _decode_inputs(B, Q, ctx)
        out = torch.empty((B * Q, 512), dtype=torch.int32, device="cuda")
        sc = torch.empty((B * Q, tab.shape[1] * 16), dtype=torch.float32, device="cuda")
        t_fi = _graph_time_us(lambda: qo.qsa_indexer_select_decode(q8, kc, tab, L, rows_per_seq=Q, out=out, scores=sc))
        line = f"  B={B:2d} Q={Q} ctx={ctx}: flashinfer {t_fi:7.1f} us"
        if sg is not None:
            mqa, fast_topk = sg
            rtab = tab.repeat_interleave(Q, 0).contiguous()
            ctxl = (seq // 4).int()
            mml = rtab.shape[1] * 16

            def base():
                lg = mqa.tilelang_qsa_mqa_decode(q8, kc, rtab, ctxl, mml, min_scored_len=512)
                return fast_topk(lg, ctxl, 512)

            t_sg = _graph_time_us(base)
            line += f" | sglang {t_sg:7.1f} us | {t_sg / t_fi:.2f}x"
        print(line, flush=True)


if __name__ == "__main__":
    main()
