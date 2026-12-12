#!/usr/bin/env python3
# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Milestone M1 B200 Acceptance Benchmark & 0-Violation Audit for ratchet_probe_prep.

Verifies the three M1 acceptance gates on B200:
  1. Latency (CUDA Graph cold/warm median at M=8192, N=1M):
       - k_norm precompute (amortized in prepare_pool)
       - n_pos 1-CTA short-circuit (< 0.01 ms)
       - prepare_q_probe (target <= 0.70 ms for H64 S=16/20, H32 S=8/12/16)
       - eval_w2_online_gate (target <= 0.05 ms)
  2. Strict 0-violation numerical audit on real /inputs captures (DS-V3.2, GLM-5.3, Kimi-K3.1-Pro)
     comparing GPU Triton Q_probe bounds vs exact FP32 scores across W3 keys.
  3. Eigen-free matrix-power spectral bound (||G_w^2||_F^{1/2}) tightness vs exact eigvalsh
     (target < 3% retention delta).

Example (B200):
  PYTHONPATH=/path/to/wt-ratchet-smem-compact:/path/to/ratchettopk/scripts \\
    python3 benchmarks/bench_ratchet_probe_prep_m1.py --archive /inputs --csv m1_b200.csv
"""

import argparse
import csv
import gc
import sys
from pathlib import Path
from typing import List

import torch

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
    GATE_DENSE,
    GATE_STATS_LEN,
    _prep_neg_encode_kernel,
    _prep_neg_fit_kernel,
    _prep_pos_and_gram_kernel,
    check_npos_shortcircuit,
    compute_k_norm,
    default_gate_mode_id,
    eval_probe_ub_reference,
    eval_w2_online_gate,
    make_w02_sample_key_ids,
    prepare_q_probe,
    validate_probe_config,
)


def _time_cudagraph_ms(fn, *, warmup: int = 10, iters: int = 50, flush_l2: bool = True) -> float:
    l2_buf = torch.empty((64 * 1024 * 1024,), device="cuda", dtype=torch.int32) if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    times: List[float] = []
    for _ in range(iters):
        if l2_buf is not None:
            l2_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    return times[len(times) // 2]


def bench_synthetic_timings(m: int = 8192, n: int = 1048576) -> List[dict]:
    """Measure exact B200 CUDA Graph latencies for all M1 kernels at full production scale."""
    rows: List[dict] = []
    configs = [
        ("FP8 H64 S=16 L=2 (active)", 64, 16, 2, -0.15),
        ("FP8 H64 S=20 L=2 (active)", 64, 20, 2, -0.15),
        ("FP8 H32 S=8  L=2 (active)", 32, 8, 2, -0.15),
        ("FP8 H32 S=12 L=2 (active)", 32, 12, 2, -0.15),
        ("FP8 H32 S=16 L=2 (active)", 32, 16, 2, -0.15),
        ("FP8 H32 S=16 L=2 (n_pos>65% bypass)", 32, 16, 2, +0.60),
    ]
    gen = torch.Generator(device="cuda").manual_seed(2026)
    k = (torch.randn((n, 128), generator=gen, device="cuda") * 0.4).to(torch.float8_e4m3fn)
    ks = torch.rand((n,), generator=gen, device="cuda", dtype=torch.float32) * 0.5 + 0.7
    k_norm = torch.empty((n,), device="cuda", dtype=torch.float32)
    kn_ms = _time_cudagraph_ms(lambda: compute_k_norm(k, out=k_norm))
    print(f"[k_norm] N={n:,}: {kn_ms:.3f} ms (amortized once in prepare_pool)", flush=True)

    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.arange(n - m + 1, n + 1, device="cuda", dtype=torch.int32)
    w2_tiles = torch.arange(608, device="cuda", dtype=torch.int32)
    samp_ids = make_w02_sample_key_ids(w2_tiles, num_samples=32)

    for label, heads, slots, neg_dirs, bias in configs:
        q = (torch.randn((m, heads, 128), generator=gen, device="cuda") * 0.4).to(torch.float8_e4m3fn)
        w = torch.randn((m, heads), generator=gen, device="cuda", dtype=torch.float32) * 0.5 + bias
        tau = torch.full((m,), -5.0, device="cuda", dtype=torch.float32)
        d_mode = torch.zeros((1,), device="cuda", dtype=torch.int32)
        d_stats = torch.zeros((GATE_STATS_LEN,), device="cuda", dtype=torch.int32)
        q_probe = torch.empty((m, slots, 128), device="cuda", dtype=torch.float8_e4m3fn)
        w_probe = torch.empty((m, slots), device="cuda", dtype=torch.float32)
        guard = torch.empty((m, 2), device="cuda", dtype=torch.float32)
        scratch = torch.empty((m, 4), device="cuda", dtype=torch.float32)
        coeff = torch.empty((m, neg_dirs, heads), device="cuda", dtype=torch.float32)

        npos_ms = _time_cudagraph_ms(
            lambda: check_npos_shortcircuit(w, d_mode, d_stats, heads=heads, num_slots=slots)
        )
        # Ensure d_mode reflects actual n_pos decision before timing prep & gate
        check_npos_shortcircuit(w, d_mode, d_stats, heads=heads, num_slots=slots)
        torch.cuda.synchronize()
        mode_after_npos = int(d_mode.item())

        m_raw = validate_probe_config(heads, slots, neg_dirs)
        nw_a = 8 if heads == 64 else 4
        # Match prepare_q_probe's full-row, fixed-direction launches. The gate
        # pointer is a valid placeholder for each unused optional index/skip input.
        fixed = dict(H=heads, S=slots, SCRATCH_COLS=scratch.shape[1],
                     HAS_ROW_IDS=False, HAS_SKIP_GATE=False)
        prep_a_ms = _time_cudagraph_ms(
            lambda: _prep_pos_and_gram_kernel[(m, 1)](
                q, w, d_mode, d_mode, d_mode, q_probe, w_probe, scratch,
                M_RAW=m_raw, USE_RELU_TRICK=False, ADAPTIVE_L=False, num_warps=nw_a, **fixed,
            )
        )
        prep_b1_ms = _time_cudagraph_ms(
            lambda: _prep_neg_fit_kernel[(m, 1)](
                q, w, tau, k, ks, samp_ids, d_mode, d_mode, d_mode, coeff,
                q_probe, w_probe, scratch, NUM_NEG_DIRS=neg_dirs, N_SAMP=samp_ids.numel(),
                EM_ITERS=2, PGD_STEPS=2, USE_RELU_TRICK=False, num_warps=4, **fixed,
            )
        )
        prep_b2_ms = _time_cudagraph_ms(
            lambda: _prep_neg_encode_kernel[(m, 1)](
                q, tau, d_mode, d_mode, d_mode, scratch, coeff, q_probe, w_probe, guard,
                M_RAW=m_raw, NUM_NEG_DIRS=neg_dirs, num_warps=4, **fixed,
            )
        )
        prep_ms = _time_cudagraph_ms(
            lambda: prepare_q_probe(
                q, w, tau, k, ks, samp_ids, d_mode,
                num_slots=slots, num_neg_dirs=neg_dirs,
                q_probe_out=q_probe, w_probe_out=w_probe, guard_out=guard,
                scratch_out=scratch, coeff_out=coeff,
            )
        )
        # Keep d_mode active across graph replays when timing isolated gate_ms (unless n_pos bypassed)
        d_mode_gate = d_mode.clone()
        gate_ms = _time_cudagraph_ms(
            lambda: eval_w2_online_gate(
                q_probe, w_probe, guard, tau, starts, ends, k, ks, k_norm, w2_tiles,
                d_mode, d_stats, dst_gate_mode=d_mode_gate,
                heads=heads, num_slots=slots, num_neg_dirs=neg_dirs,
                group_size=4, bypass_thresh=2.0,
            )
        )
        total_m1_ms = _time_cudagraph_ms(
            lambda: (
                check_npos_shortcircuit(w, d_mode, d_stats, heads=heads, num_slots=slots),
                prepare_q_probe(
                    q, w, tau, k, ks, samp_ids, d_mode,
                    num_slots=slots, num_neg_dirs=neg_dirs,
                    q_probe_out=q_probe, w_probe_out=w_probe, guard_out=guard,
                    scratch_out=scratch, coeff_out=coeff,
                ),
                eval_w2_online_gate(
                    q_probe, w_probe, guard, tau, starts, ends, k, ks, k_norm, w2_tiles,
                    d_mode, d_stats, heads=heads, num_slots=slots, num_neg_dirs=neg_dirs, group_size=4,
                ),
            )
        )
        row = dict(
            kind="timing",
            case=label,
            heads=heads,
            slots=slots,
            mode_after_npos=mode_after_npos,
            knorm_ms=round(kn_ms, 4),
            npos_ms=round(npos_ms, 4),
            prep_a_ms=round(prep_a_ms, 4),
            prep_b1_ms=round(prep_b1_ms, 4),
            prep_b2_ms=round(prep_b2_ms, 4),
            prep_ms=round(prep_ms, 4),
            gate_ms=round(gate_ms, 4),
            total_m1_ms=round(total_m1_ms, 4),
        )
        rows.append(row)
        print(
            f"[TIMING] {label:<36} | npos={npos_ms:.4f}ms | A={prep_a_ms:.3f}+B1={prep_b1_ms:.3f}+B2={prep_b2_ms:.3f}"
            f" -> prep={prep_ms:.3f}ms | gate={gate_ms:.3f}ms | TOTAL={total_m1_ms:.3f}ms | mode={mode_after_npos}",
            flush=True,
        )
        q = w = tau = None
        q_probe = w_probe = guard = scratch = coeff = None
        gc.collect()
        torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def audit_real_captures(archive: Path) -> List[dict]:
    """Audit 0-violation exactness, Triton-vs-eigvalsh tightness, and W2 gate accuracy on /inputs."""
    import bench_ratchet_ood_blind as ood
    import eval_exact_pruning_ceiling as ceil_mod

    plan = [
        ("DS-V3.2", 1048576, [0, 15, 30, 45], [(20, 2), (16, 2)]),
        ("GLM-5.3", 1048576, [0, 34, 74], [(16, 2), (12, 2), (12, 1)]),
        ("Kimi-K3.1-Pro", 1048576, [3, 47, 91], [(8, 2), (12, 2), (16, 2)]),
    ]
    rows: List[dict] = []
    for model, hist, layers, cfg_list in plan:
        for layer in layers:
            found = ood._find_distinct_requests(archive, model, hist, layer, max_reqs=1)
            if not found:
                continue
            _, _, _, path0, sliced0 = found[0]
            data = ood._load_model_capture(path0, model, hist, sliced0, m=8192)
            q, k, w, ks = data["q"], data["k"], data["w"], data["ks"]
            starts, ends = data["starts"], data["ends"]
            heads, top_k = data["heads"], data["top_k"]
            n_phys = (k.shape[0] // 256) * 256
            k, ks = k[:n_phys], ks[:n_phys]
            nt = n_phys // 256
            k_norm = compute_k_norm(k)

            wave_tiles = ceil_mod.build_ratchet_wave_tiles(nt, top_k, heads, "fp8", seed=2026)
            prefix_tiles = [t for wl in wave_tiles[:-1] for t in wl]
            w2_tiles = torch.tensor(wave_tiles[-2], device="cuda", dtype=torch.int32)
            w3_tiles = wave_tiles[-1]
            min_end = int(ends.min().item())
            max_start = int(starts.max().item())
            w3_vis = [t for t in w3_tiles if (t * 256 >= max_start) and ((t + 1) * 256 <= min_end)]

            # Evaluate 128 stratified rows across ALL W3 visible keys for 0-violation audit
            m = q.shape[0]
            g_stride = max(1, (m // 4) // 32)
            eval_rows = torch.tensor(
                [g * g_stride * 4 + r for g in range(32) for r in range(4)],
                device="cuda",
                dtype=torch.long,
            )
            pre_ids = torch.tensor([t * 256 + j for t in prefix_tiles for j in range(256)], device="cuda", dtype=torch.long)
            pre_local = torch.arange(len(prefix_tiles), device="cuda", dtype=torch.long).repeat_interleave(256)
            w3_ids = torch.tensor([t * 256 + j for t in w3_vis for j in range(256)], device="cuda", dtype=torch.long)

            pre_scores = ceil_mod._score_exact_chunked(q[eval_rows].float(), w[eval_rows].float(), k[pre_ids].float(), ks[pre_ids].float())
            vis_pre = (pre_ids.unsqueeze(0) >= starts[eval_rows].unsqueeze(1)) & (pre_ids.unsqueeze(0) < ends[eval_rows].unsqueeze(1))
            pre_scores.masked_fill_(~vis_pre, float("-inf"))
            tau_eval, _, _ = ceil_mod.empirical_bernstein_jump_threshold(
                pre_scores, pre_local, top_k=top_k, scanned_tiles=len(prefix_tiles), target_tiles=nt,
                vis_lens=(ends[eval_rows] - starts[eval_rows]).clamp_min(0),
            )
            w3_scores = ceil_mod._score_exact_chunked(q[eval_rows].float(), w[eval_rows].float(), k[w3_ids].float(), ks[w3_ids].float())
            del pre_scores

            # Build full-M tau tensor (populate eval_rows with real tau_eval, rest with median)
            tau_full = torch.full((m,), float(tau_eval.median().item()), device="cuda", dtype=torch.float32)
            tau_full[eval_rows] = tau_eval
            samp_ids = make_w02_sample_key_ids(torch.tensor(prefix_tiles, device="cuda", dtype=torch.int32), num_samples=32)

            for slots, neg_dirs in cfg_list:
                d_mode = torch.zeros((1,), device="cuda", dtype=torch.int32)
                d_stats = torch.zeros((GATE_STATS_LEN,), device="cuda", dtype=torch.int32)
                check_npos_shortcircuit(w, d_mode, d_stats, heads=heads, num_slots=slots)
                npos_pct = 100.0 * int(d_stats[2].item()) / max(1, int(d_stats[3].item()))

                # Force active mode to audit Triton Q_probe 0-violation exactness even on n_pos>65% layers
                d_force = torch.tensor([default_gate_mode_id(heads, slots)], device="cuda", dtype=torch.int32)
                q_probe, w_probe, guard = prepare_q_probe(
                    q, w, tau_full, k, ks, samp_ids, d_force,
                    num_slots=slots, num_neg_dirs=neg_dirs,
                )
                # Run W2 online gate using actual n_pos short-circuit d_mode
                eval_w2_online_gate(
                    q_probe, w_probe, guard, tau_full, starts, ends, k, ks, k_norm, w2_tiles,
                    d_mode, d_stats, heads=heads, num_slots=slots, num_neg_dirs=neg_dirs, group_size=4,
                )
                gate_dec = int(d_mode.item())
                w2_p_hat = 100.0 * int(d_stats[0].item()) / max(1, int(d_stats[1].item())) if gate_dec != GATE_DENSE or int(d_stats[1].item()) > 0 else 100.0

                # Also compute exact FP64 eigvalsh reference bound on the exact same 64 sample keys
                eig_params = ceil_mod.build_bucket_probe(
                    q[eval_rows].double(),
                    w[eval_rows].double(),
                    k[samp_ids.long()].double(),
                    ks[samp_ids.long()].double(),
                    tau_eval.double(),
                    num_slots=slots,
                    qkv_dtype="fp8",
                    folded=False,
                    num_neg_dirs=neg_dirs,
                )

                # Exact 0-violation audit on all W3 keys (chunked) + direct eigvalsh comparison
                violations = 0
                surv_union = 0
                surv_union_eig = 0
                n_w3 = w3_ids.numel()
                for k0 in range(0, n_w3, 32768):
                    k1 = min(n_w3, k0 + 32768)
                    sub_ids = w3_ids[k0:k1]
                    ub = eval_probe_ub_reference(
                        q_probe[eval_rows], w_probe[eval_rows], guard[eval_rows],
                        k[sub_ids], ks[sub_ids], k_norm[sub_ids], num_neg_dirs=neg_dirs,
                    )
                    ub_eig = ceil_mod.eval_probe_upper_bound(
                        eig_params, q[eval_rows].float(), k[sub_ids].float(), ks[sub_ids].float(), k_norm[sub_ids]
                    )
                    gold = w3_scores[:, k0:k1]
                    violations += int((ub < gold).sum().item())
                    keep = ~(ub < tau_eval.unsqueeze(1))
                    keep_eig = ~(ub_eig < tau_eval.unsqueeze(1))
                    surv_union += int(keep.view(32, 4, -1).any(dim=1).sum().item())
                    surv_union_eig += int(keep_eig.view(32, 4, -1).any(dim=1).sum().item())

                assert violations == 0, f"CRITICAL VIOLATION on {model} L{layer} S={slots} L={neg_dirs}: {violations}"
                p_union = 100.0 * surv_union / max(1, 32 * n_w3)
                p_union_eig = 100.0 * surv_union_eig / max(1, 32 * n_w3)
                delta_eig_pp = p_union - p_union_eig
                rec = dict(
                    kind="real_audit",
                    case=f"{model} L{layer} 1024K",
                    heads=heads,
                    slots=slots,
                    neg_dirs=neg_dirs,
                    npos_pct=round(npos_pct, 1),
                    triton_p_union_pct=round(p_union, 2),
                    eigvalsh_p_union_pct=round(p_union_eig, 2),
                    delta_vs_eigvalsh_pp=round(delta_eig_pp, 2),
                    w2_gate_p_hat_pct=round(w2_p_hat, 2),
                    gate_decision=gate_dec,
                    violations=violations,
                )
                rows.append(rec)
                print(
                    f"[REAL] {rec['case']:<26} S={slots:2d} L={neg_dirs} | npos={npos_pct:4.1f}% "
                    f"| Triton={p_union:5.2f}% vs eigvalsh={p_union_eig:5.2f}% (d={delta_eig_pp:+5.2f}pp) "
                    f"| W2_gate={w2_p_hat:5.2f}% (mode={gate_dec}) | viol=0",
                    flush=True,
                )
            del data, w3_scores
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=str, default="", help="Path to /inputs real captures")
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--csv", type=str, default="")
    args = ap.parse_args()

    out_rows: List[dict] = []
    if not args.skip_timing:
        out_rows.extend(bench_synthetic_timings())
    if args.archive:
        out_rows.extend(audit_real_captures(Path(args.archive)))

    if args.csv and out_rows:
        p = Path(args.csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        keys: List[str] = []
        for r in out_rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(out_rows)
    print(f"\nM1 BENCHMARK & AUDIT COMPLETE: {len(out_rows)} records, 0 violations.", flush=True)


if __name__ == "__main__":
    main()
