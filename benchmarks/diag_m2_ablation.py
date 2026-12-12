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
"""Targeted B200 Hardware Ablation for Two-Pass SMEM-Compact K2 (L=1, W2+W3, S16/S20, Overflow).

Head-to-head real DS-V3.2 1M comparison across:
  - L=2 vs L=1 negative directions (+2 raw positive heads in probe!)
  - W3-only vs W2+W3 two-pass coverage (155K keys in W2 + 852K keys in W3)
  - S=20 (splits=3) vs S=16 (splits=2) with L=1
  - cp_async vs gather4
  - Auto-gate (FORCE=0) verification
  - Exact per-wave empirical survival rates (p_real_w2, p_real_w3) and subgroup overflow counts
  - All arms checked against exact 4-chain FP32 oracle (allow_tf32=False).
"""

import argparse
import csv
import gc
import os
from pathlib import Path

import torch

from benchmarks.bench_ratchet_smem_compact_m2a import (
    _align_capture_keys,
    _audit_survivor_banks,
    _bench_cuda_graph,
    _fp32_exact_4chain_oracle_check,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
    RatchetTopK,
)


def _run_arm(label, q, k, w, ks, starts, ends, top_k, base_out, base_ms, base_w2_ms, base_w3_ms, env_ov, iters):
    saved = {}
    for ek, ev in env_ov.items():
        saved[ek] = os.environ.get(ek)
        os.environ[ek] = str(ev)
    try:
        eng = RatchetTopK(q, k, w, starts, ends, k_scale=ks, top_k=top_k, math_mode="relu_fast", pdl=True)
        ms, stages = _bench_cuda_graph(eng, iters=iters)
        k4 = int(eng.recovery_queue[0].item())
        out = eng.output.clone()
        last_w = len(eng.waves) - 1
        w2_idx = last_w - 1

        w2_ms = sum(v for n_s, v in stages.items() if n_s.startswith(f"W{w2_idx}_") and "K2" in n_s)
        w2_p = sum(v for n_s, v in stages.items() if n_s.startswith(f"W{w2_idx}_") and "probe" in n_s)
        w2_g = sum(v for n_s, v in stages.items() if n_s.startswith(f"W{w2_idx}_") and "gather" in n_s)
        w3_ms = sum(v for n_s, v in stages.items() if n_s.startswith(f"W{last_w}") and "K2" in n_s)
        w3_p = sum(v for n_s, v in stages.items() if n_s.startswith(f"W{last_w}") and "probe" in n_s)
        w3_g = sum(v for n_s, v in stages.items() if n_s.startswith(f"W{last_w}") and "gather" in n_s)

        gate_w3 = int(eng._compact_d_gate_mode.item())
        gate_w2 = int(eng._compact_d_gate_w2.item()) if getattr(eng, "_compact_w2_enabled", False) else -1
        if getattr(eng, "_compact_dual_l", False):
            selected_l = (int(eng._compact_d_gate_w3_l1.item() != 0)
                          + 2 * int(eng._compact_d_gate_w3_l2.item() != 0))
        else:
            selected_l = int(env_ov["FLASHINFER_RATCHET_NUM_NEG_DIRS"]) if gate_w3 else 0
        surv3 = int(eng._compact_d_gate_stats[0].item())
        vis3 = int(eng._compact_d_gate_stats[1].item())
        p_hat_w3 = surv3 / vis3 if vis3 > 0 else 1.0
        p_hat_w2 = 0.0
        if getattr(eng, "_compact_w2_enabled", False):
            surv2 = int(eng._compact_d_gate_w2_stats[0].item())
            vis2 = int(eng._compact_d_gate_w2_stats[1].item())
            p_hat_w2 = surv2 / vis2 if vis2 > 0 else 1.0

        bank_stats = _audit_survivor_banks(eng)
        ovf_w2, ovf_w3 = bank_stats["ovf_w2"], bank_stats["ovf_w3"]
        p_real_w2, p_real_w3 = bank_stats["p_real_w2"], bank_stats["p_real_w3"]

        base_bad, cmp_bad, checked, max_err = _fp32_exact_4chain_oracle_check(
            base_out, out, q, k, w, ks, starts, ends, top_k, num_check_rows=64
        )
        print(
            f"  {label:<28} | E2E={ms:5.2f}ms ({base_ms/ms:5.3f}x) | "
            f"W2={w2_ms:5.2f}[{w2_p:4.2f}+{w2_g:4.2f}] | "
            f"W3={w3_ms:5.2f}[{w3_p:5.2f}+{w3_g:5.2f}] | "
            f"pR2={p_real_w2:5.3f} pR3={p_real_w3:5.3f} pH3={p_hat_w3:5.3f} | "
            f"ovf={ovf_w2}/{ovf_w3} g={gate_w2}/{gate_w3} W3_L={selected_l} K4={k4} err={max_err:.0e}",
            flush=True,
        )
        row = dict(
            arm=label, base_ms=f"{base_ms:.4f}", cmp_ms=f"{ms:.4f}",
            e2e_speedup=f"{base_ms/ms:.4f}",
            base_w2_ms=f"{base_w2_ms:.4f}", cmp_w2_ms=f"{w2_ms:.4f}",
            w2_probe_ms=f"{w2_p:.4f}", w2_gather_ms=f"{w2_g:.4f}",
            base_w3_ms=f"{base_w3_ms:.4f}", cmp_w3_ms=f"{w3_ms:.4f}",
            w3_speedup=f"{base_w3_ms/w3_ms:.4f}",
            w3_probe_ms=f"{w3_p:.4f}", w3_gather_ms=f"{w3_g:.4f}",
            p_hat_w2=f"{p_hat_w2:.5f}", p_hat_w3=f"{p_hat_w3:.5f}",
            p_real_w2=f"{p_real_w2:.5f}", p_real_w3=f"{p_real_w3:.5f}",
            ovf_w2=ovf_w2, ovf_w3=ovf_w3,
            gate_w2=gate_w2, gate_w3=gate_w3, k4=k4,
            w3_neg_dirs=selected_l, base_oracle_bad=base_bad, oracle_checked=checked,
            oracle_bad=cmp_bad, max_err=f"{max_err:.3e}",
        )
        del eng, out
        gc.collect()
        torch.cuda.empty_cache()
        return row
    finally:
        for ek, old in saved.items():
            if old is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = old


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=str, default="/inputs")
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--csv", type=str, default="")
    args = parser.parse_args()

    import bench_ratchet_ood_blind as ood

    archive = Path(args.archive)
    cases = []
    for layer in (0, 15):
        found = ood._find_distinct_requests(archive, "DS-V3.2", 1048576, layer, max_reqs=4)
        if not found:
            continue
        _, _, _, p0, s0 = found[0]
        d0 = ood._load_model_capture(p0, "DS-V3.2", 1048576, s0, m=8192)
        cases.append((f"1M_L{layer}_raw", d0))
        if layer == 15:
            if len(found) >= 2:
                _, _, _, p1, s1 = found[1]
                d1 = ood._load_model_capture(p1, "DS-V3.2", 1048576, s1, m=8192)
                cases.append(("1M_L15_niah8k", ood._build_real_niah(d0, d1, needle_keys=8192, frac_pos=0.37)))
            if len(found) >= 4:
                docs = [d0] + [ood._load_model_capture(pi, "DS-V3.2", 1048576, si, m=8192) for _, _, _, pi, si in found[1:4]]
                cases.append(("1M_L15_multidoc4", ood._build_real_multidoc(docs)))

    base_env = dict(
        FLASHINFER_RATCHET_SMEM_COMPACT="1",
        FLASHINFER_RATCHET_SMEM_COMPACT_W3_CHUNKS="3",
    )
    arms = [
        # 1. S20 L=2 W3-only (packed FMUL2+FFMA2, 0 B spill target!)
        ("S20_L2_W3_cpasync", dict(base_env, FLASHINFER_RATCHET_SMEM_COMPACT_FORCE="1", FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS="20", FLASHINFER_RATCHET_NUM_NEG_DIRS="2", FLASHINFER_RATCHET_COMPACT_W2="0", FLASHINFER_RATCHET_PROBE_SPLITS="3", FLASHINFER_RATCHET_GATHER_MODE="cp_async")),
        # 2. S20 L=1 W3-only (packed FADD2+FFMA2, 0 B spill target!)
        ("S20_L1_W3_cpasync", dict(base_env, FLASHINFER_RATCHET_SMEM_COMPACT_FORCE="1", FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS="20", FLASHINFER_RATCHET_NUM_NEG_DIRS="1", FLASHINFER_RATCHET_COMPACT_W2="0", FLASHINFER_RATCHET_PROBE_SPLITS="3", FLASHINFER_RATCHET_GATHER_MODE="cp_async")),
        # 3. S20 dual-L W3-only (layer-adaptive L in {1,2}, ~92 us selection!)
        ("S20_dualL_W3_auto", dict(base_env, FLASHINFER_RATCHET_SMEM_COMPACT_FORCE="0", FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS="20", FLASHINFER_RATCHET_NUM_NEG_DIRS="dual", FLASHINFER_RATCHET_COMPACT_W2="0", FLASHINFER_RATCHET_PROBE_SPLITS="3", FLASHINFER_RATCHET_GATHER_MODE="cp_async")),
        # 4. Production default (FORCE=0 layer-adaptive dual-L + W2+W3 cp_async)
        ("S20_dualL_W2W3_auto", dict(base_env, FLASHINFER_RATCHET_SMEM_COMPACT_FORCE="0", FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS="20", FLASHINFER_RATCHET_NUM_NEG_DIRS="dual", FLASHINFER_RATCHET_COMPACT_W2="1", FLASHINFER_RATCHET_PROBE_SPLITS="3", FLASHINFER_RATCHET_GATHER_MODE="cp_async")),
        # 5. S16 L=1 W2+W3 (0 B spill S16 Probe speed check!)
        ("S16_L1_W2W3_cpasync", dict(base_env, FLASHINFER_RATCHET_SMEM_COMPACT_FORCE="1", FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS="16", FLASHINFER_RATCHET_NUM_NEG_DIRS="1", FLASHINFER_RATCHET_COMPACT_W2="1", FLASHINFER_RATCHET_PROBE_SPLITS="2", FLASHINFER_RATCHET_GATHER_MODE="cp_async")),
        # 6. S16 dual-L W2+W3 auto-gate
        ("S16_dualL_W2W3_auto", dict(base_env, FLASHINFER_RATCHET_SMEM_COMPACT_FORCE="0", FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS="16", FLASHINFER_RATCHET_NUM_NEG_DIRS="dual", FLASHINFER_RATCHET_COMPACT_W2="1", FLASHINFER_RATCHET_PROBE_SPLITS="2", FLASHINFER_RATCHET_GATHER_MODE="cp_async")),
    ]

    all_rows = []
    for cname, d in cases:
        q, k, w, ks, starts, ends, top_k = d["q"], d["k"], d["w"], d["ks"], d["starts"], d["ends"], d["top_k"]
        k, ks, starts, ends = _align_capture_keys(k, ks, starts, ends)

        os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "0"
        eng_b = RatchetTopK(q, k, w, starts, ends, k_scale=ks, top_k=top_k, math_mode="relu_fast", pdl=True)
        base_ms, base_st = _bench_cuda_graph(eng_b, iters=args.iters)
        last_w = len(eng_b.waves) - 1
        w2_idx = last_w - 1
        base_w2_ms = sum(v for n_s, v in base_st.items() if n_s.startswith(f"W{w2_idx}_") and "K2" in n_s)
        base_w3_ms = sum(v for n_s, v in base_st.items() if n_s.startswith(f"W{last_w}") and "K2" in n_s)
        base_out = eng_b.output.clone()
        del eng_b
        gc.collect()
        torch.cuda.empty_cache()

        print(f"\n=== {cname} | BASE E2E={base_ms:.2f}ms (W{w2_idx}={base_w2_ms:.2f}ms, W{last_w}={base_w3_ms:.2f}ms) ===", flush=True)
        for label, env_ov in arms:
            row = _run_arm(label, q, k, w, ks, starts, ends, top_k, base_out, base_ms, base_w2_ms, base_w3_ms, env_ov, args.iters)
            row["case"] = cname
            all_rows.append(row)
        del base_out
        gc.collect()
        torch.cuda.empty_cache()

    if args.csv and all_rows:
        out_p = Path(args.csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fields = ["case"] + [k for k in all_rows[0].keys() if k != "case"]
        with out_p.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(all_rows)
        print(f"\nWrote CSV -> {out_p}")
    if any(r["base_oracle_bad"] or r["oracle_bad"] or r["k4"] for r in all_rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
