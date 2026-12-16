#!/usr/bin/env python3
"""Phase 4A B200 End-to-End Real Kernel Wall-Clock Benchmark (3-Arm Paired L2-Cold CUDA Graph).

Compares on real 1M (and 512K GLM) /inputs captures + Real OOD regimes (NIAH, Multi-Turn, Multi-Doc):
  - Arm 1 (Dense)   : RatchetTopK WITHOUT pruning (FLASHINFER_RATCHET_SMEM_COMPACT=0)
  - Arm 2 (Phase 3) : Production baseline WITH pruning (SMEM_COMPACT=1, PHASE4A=0)
  - Arm 3 (Phase 4A): geom_mean_res + coupled_rho + Dynamic (S, L) + Blind Prefix Router (PHASE4A=1)

Measures paired interleaved L2-cold CUDA Graph latency, per-stage CUDA event breakdown
(metric_fit, k_norm, prep, gate, probe, gather, W_last), real measured survivor rates,
K4 fallback counts, and strict native FP8-MMA 4-chain bit-exact Top-K equivalence on ALL M rows.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import RatchetTopK


def _flush_l2(buf: torch.Tensor) -> None:
    buf.add_(1)


def _time_stages(engine: RatchetTopK) -> Dict[str, float]:
    """Measure per-stage CUDA event latency (ms) on one warmed-up eager execution."""
    engine.run()  # Warmup Triton/CuTe JIT so first case timings reflect steady-state GPU time!
    torch.cuda.synchronize()
    tt = getattr(engine, "_compact_h32_twotier", None)
    if tt is not None:
        engine._thresh_storage[engine._dense_gate_offset : engine._dense_gate_offset + 1].zero_()
        engine._compact_d_gate_stats[:2].zero_()
        tt["small_mode"].zero_()
        tt["small_l1"].zero_()
        tt["small_l2"].zero_()
        tt["large_only"].zero_()
        engine._compact_d_gate_w3_l1.zero_()
        engine._compact_d_gate_w3_l2.zero_()
    events: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
    for name, stage in engine.stages:
        if tt is not None and name == "metric_fit":
            torch.cuda.synchronize()
            if int(tt["d_need_p4a"].item()) == 0:
                continue
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        stage.run()
        ev1.record()
        events.append((name, ev0, ev1))
    torch.cuda.synchronize()

    out = dict(
        metric_fit_ms=0.0, k_norm_ms=0.0, prep_ms=0.0, gate_ms=0.0,
        probe_ms=0.0, gather_ms=0.0, dense_fb_ms=0.0, wlast_ms=0.0, k4_ms=0.0,
    )
    last_w = f"W{len(engine.waves) - 1}"
    for name, e0, e1 in events:
        dt = float(e0.elapsed_time(e1))
        if name == "metric_fit":
            out["metric_fit_ms"] += dt
        elif name in ("k_norm", "k_norm_euc"):
            out["k_norm_ms"] += dt
        elif "prep" in name or "pack_slots" in name:
            out["prep_ms"] += dt
        elif "gate" in name or "select_probe_width" in name or "decide_p4a" in name or "commit_p4a" in name:
            out["gate_ms"] += dt
        elif "_K2_probe" in name or "_K2_zero" in name:
            out["probe_ms"] += dt
        elif "_K2_gather" in name:
            out["gather_ms"] += dt
        elif "_K2_dense_fb" in name:
            out["dense_fb_ms"] += dt
        elif name == "K4":
            out["k4_ms"] += dt
        if name.startswith(last_w) and ("_K2" in name):
            out["wlast_ms"] += dt
    return out


def _capture_graph(engine: RatchetTopK) -> torch.cuda.CUDAGraph:
    engine.run()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        engine.run()
    torch.cuda.synchronize()
    return g


def _run_paired_3arm(
    g_dense: torch.cuda.CUDAGraph,
    g_p3: torch.cuda.CUDAGraph,
    g_p4a: torch.cuda.CUDAGraph,
    l2_buf: torch.Tensor,
    rounds: int = 6,
) -> Tuple[List[float], List[float], List[float]]:
    t_dense, t_p3, t_p4a = [], [], []
    # Warmup 2 rounds
    for _ in range(2):
        for g in (g_dense, g_p3, g_p4a):
            _flush_l2(l2_buf)
            g.replay()
    torch.cuda.synchronize()

    orders = [
        (0, 1, 2), (1, 2, 0), (2, 0, 1),
        (2, 1, 0), (1, 0, 2), (0, 2, 1),
    ]
    graphs = (g_dense, g_p3, g_p4a)
    buckets = (t_dense, t_p3, t_p4a)
    for r in range(rounds):
        order = orders[r % len(orders)]
        for idx in order:
            _flush_l2(l2_buf)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            graphs[idx].replay()
            ev1.record()
            torch.cuda.synchronize()
            buckets[idx].append(float(ev0.elapsed_time(ev1)))
    return t_dense, t_p3, t_p4a


def _gate_diagnostics(engine: RatchetTopK) -> Tuple[int, float, float, int]:
    gate_mode = int(engine._compact_d_gate_mode.item()) if hasattr(engine, "_compact_d_gate_mode") else 0
    if hasattr(engine, "_compact_d_gate_stats"):
        s0 = int(engine._compact_d_gate_stats[0].item())
        s1 = int(engine._compact_d_gate_stats[1].item())
        p_hat = (s0 / float(max(1, s1))) * 100.0
    else:
        p_hat = 100.0
    # Real W_final survivor fraction from live surv_cnt (last chunk)
    if gate_mode != 0 and hasattr(engine, "_compact_surv_cnt"):
        surv_sum = int(engine._compact_surv_cnt.sum().item())
        last_chunks = getattr(engine, "_compact_final_chunks", getattr(engine, "final_wave_chunks", [engine.waves[-1]]))
        tm = getattr(engine, "_compact_tm_final", getattr(engine, "final_tile_mult", 1))
        last_ch_keys = int(last_chunks[-1].shape[1]) * 256 * tm
        ng = engine.output.shape[0] // 4
        p_real = (surv_sum / float(max(1, ng * last_ch_keys))) * 100.0
        ovf = int((engine._compact_surv_cnt > engine._compact_bank_cap).sum().item())
    else:
        p_real = 0.0
        ovf = 0
    return gate_mode, p_hat, p_real, ovf


def _build_engine(data: dict, *, compact: bool, phase4a: bool) -> RatchetTopK:
    os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "1" if compact else "0"
    os.environ["FLASHINFER_RATCHET_PHASE4A"] = "1" if phase4a else "0"
    os.environ.pop("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", None)
    os.environ.pop("FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS", None)
    return RatchetTopK(
        data["q"], data["k"], data["w"],
        data["starts"], data["ends"],
        k_scale=data["ks"],
        top_k=int(data["top_k"]), schedule="safe_jump",
    )


def _verify_exact(eng_d: RatchetTopK, base_out: torch.Tensor, test_out: torch.Tensor, data: dict) -> Tuple[int, float, int]:
    """Check strict native tcgen05 dense equivalence (zero silent error, 0.0 native_err)."""
    from bench_ratchet_smem_compact_m2a import _native_dense_equivalence

    diff_rows = (
        base_out.sort(dim=1).values != test_out.sort(dim=1).values
    ).any(dim=1).nonzero(as_tuple=False).flatten().tolist()
    bad, peak, _ = _native_dense_equivalence(
        eng_d, base_out, test_out, data["starts"], data["ends"], diff_rows,
    )
    return bad, peak, len(diff_rows)


def _align_n256(d: dict) -> dict:
    n_phys = (d["k"].shape[0] // 256) * 256
    if n_phys == d["k"].shape[0]:
        return d
    return {
        **d,
        "k": d["k"][:n_phys].contiguous(),
        "ks": d["ks"][:n_phys].contiguous(),
        "ends": d["ends"].clamp(max=n_phys).contiguous(),
        "starts": d["starts"].clamp(max=n_phys).contiguous(),
        "physical_n": n_phys,
    }


def discover_fp8_cases(archive: Path, panel: str, device: torch.device) -> List[Tuple[str, str, dict]]:
    import bench_ratchet_ood_blind as ood

    cases: List[Tuple[str, str, dict]] = []
    if panel in ("main", "all"):
        plan = [
            ("Kimi-K3.1-Pro", [3, 47, 91]),
            ("DS-V3.2", [45, 30, 15, 0]),
            ("DS-V4-Pro", [2, 16]),
            ("GLM-5.3", [0, 34, 74]),
        ]
        for model, layers in plan:
            for layer in layers:
                found = ood._find_distinct_requests(archive, model, 1048576, layer, max_reqs=1)
                hist = 1048576
                if not found:
                    found = ood._find_distinct_requests(archive, model, 524288, layer, max_reqs=1)
                    hist = 524288
                if not found:
                    continue
                _, _, _, p0, sliced = found[0]
                d = _align_n256(ood._load_model_capture(p0, model, hist, sliced, m=8192))
                cases.append((f"{model} L{layer} {hist // 1024}K raw", "main", d))

    if panel in ("glm512", "all"):
        for layer in (0, 34, 74):
            found = ood._find_distinct_requests(archive, "GLM-5.3", 524288, layer, max_reqs=1)
            if found:
                _, _, _, p0, sliced = found[0]
                d = _align_n256(ood._load_model_capture(p0, "GLM-5.3", 524288, sliced, m=8192))
                cases.append((f"GLM-5.3 L{layer} 512K raw", "glm512", d))

    if panel in ("ood", "all"):
        ood_plan = [
            ("Kimi-K3.1-Pro", 3),
            ("DS-V3.2", 30),
            ("DS-V3.2", 45),
            ("DS-V4-Pro", 2),
            ("DS-V4-Pro", 16),
        ]
        for model, layer in ood_plan:
            found = ood._find_distinct_requests(archive, model, 1048576, layer, max_reqs=4)
            hist = 1048576
            if len(found) < 2:
                found = ood._find_distinct_requests(archive, model, 524288, layer, max_reqs=4)
                hist = 524288
            if len(found) < 2:
                continue
            d0 = ood._load_model_capture(found[0][3], model, hist, found[0][4], m=8192)
            d1 = ood._load_model_capture(found[1][3], model, hist, found[1][4], m=8192)
            cases.append((f"{model} L{layer} {hist // 1024}K real_niah_8k", "ood", _align_n256(ood._build_real_niah(d0, d1, needle_keys=8192))))
            cases.append((f"{model} L{layer} {hist // 1024}K real_multiturn", "ood", _align_n256(ood._build_real_multiturn(d0))))
            if len(found) >= 4:
                docs = [
                    d0,
                    d1,
                    ood._load_model_capture(found[2][3], model, hist, found[2][4], m=8192),
                    ood._load_model_capture(found[3][3], model, hist, found[3][4], m=8192),
                ]
                cases.append((f"{model} L{layer} {hist // 1024}K real_multidoc_4", "ood", _align_n256(ood._build_real_multidoc(docs))))
            del d0, d1
            torch.cuda.empty_cache()
    return cases


def _load_mxfp4_capture(path: Path, device: torch.device, m_max: int = 8192) -> dict:
    root = next((p for p in path.parents if (p / "format.json").is_file()), None)
    if root is None:
        raise ValueError(f"Cannot locate format.json above {path}")
    sys.path.insert(0, str(root))
    try:
        from indexer_inputs import load_snapshot

        x = load_snapshot(path, device="cpu")
    finally:
        sys.path.pop(0)
    meta = x.get("metadata", {})
    top_k = int(meta.get("top_k", 512))
    q_all = x["q"]
    m = min(m_max, (len(q_all) // 8) * 8)
    starts = x["starts"][-m:].to(torch.int32).to(device).contiguous()
    ends = x["ends"][-m:].to(torch.int32).to(device).contiguous()
    w = x["weights"][-m:].float().to(device).contiguous()
    q = q_all[-m:].view(torch.int8).to(device).contiguous()
    qs = x["q_scale"][-m:].view(torch.int32).reshape(m, 32).to(device).contiguous()
    k = x["k"].view(torch.int8).to(device).contiguous()
    ks = x["k_scale"].view(torch.int32).flatten().to(device).contiguous()
    n_phys = (len(k) // 256) * 256
    k = k[:n_phys].contiguous()
    ks = ks[:n_phys].contiguous()
    starts = starts.clamp(max=n_phys).contiguous()
    ends = ends.clamp(max=n_phys).contiguous()
    return dict(
        dtype="mxfp4", q=q, qs=qs, k=k, ks=ks, w=w, starts=starts, ends=ends,
        top_k=top_k, heads=32, physical_n=n_phys, context_tokens=n_phys, captures=(str(path),),
    )


def discover_mxfp4_cases(agent_archive: Optional[Path], device: torch.device) -> List[Tuple[str, str, dict]]:
    if agent_archive is None or not agent_archive.exists():
        return []
    import bench_ratchet_ood_blind as ood

    cases: List[Tuple[str, str, dict]] = []
    req_labels = {"req_01": "pandas", "req_02": "moto", "req_03": "DVC_unseen", "req_04": "MONAI_unseen"}
    plan = [
        (20, ("req_01", "req_02", "req_03", "req_04")),
        (8, ("req_01", "req_02", "req_03", "req_04")),
        (14, ("req_01", "req_03")),
        (2, ("req_01", "req_03")),
    ]
    l20_docs = []
    for layer, reqs in plan:
        for req in reqs:
            p = agent_archive / f"DS-V4.1-Flash/mxfp4/agent_rollout/history_1048576/{req}/layer_{layer:03d}.igemm"
            if p.exists():
                d = _load_mxfp4_capture(p, device)
                cases.append((f"DS-V4.1-Flash L{layer} 1024K {req_labels[req]}", "mxfp4_agent", d))
                if layer == 20:
                    l20_docs.append(d)
    if len(l20_docs) >= 2:
        cases.append(("DS-V4.1-Flash L20 1024K agent_niah_8k", "mxfp4_ood", _align_n256(ood._build_real_niah(l20_docs[0], l20_docs[1], needle_keys=8192))))
        cases.append(("DS-V4.1-Flash L20 1024K agent_multiturn", "mxfp4_ood", _align_n256(ood._build_real_multiturn(l20_docs[0], chunk_keys=2048, repeats=12))))
    if len(l20_docs) >= 4:
        cases.append(("DS-V4.1-Flash L20 1024K agent_multidoc_4", "mxfp4_ood", _align_n256(ood._build_real_multidoc(l20_docs[:4]))))
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--agent-archive", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--panel", choices=["main", "glm512", "ood", "mxfp4", "all"], default="all")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--prefix", type=str, default="phase4a_b200")
    args = ap.parse_args()

    dev = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 256 MiB L2 flush buffer (exceeds B200 128 MiB L2!)
    l2_buf = torch.zeros((64 * 1024 * 1024,), device=dev, dtype=torch.int32)

    cases = discover_fp8_cases(args.archive, args.panel, dev)
    print(f"Discovered {len(cases)} FP8 B200 real captures (panel={args.panel}).", flush=True)

    rows: List[dict] = []
    csv_path = args.out_dir / f"{args.prefix}_results.csv"
    sum_path = args.out_dir / f"{args.prefix}_summary.json"

    for name, panel, data in cases:
        t0 = time.perf_counter()
        eng_d = _build_engine(data, compact=False, phase4a=False)
        eng_p3 = _build_engine(data, compact=True, phase4a=False)
        eng_p4a = _build_engine(data, compact=True, phase4a=True)

        # Eager run + stage breakdown + exact output capture
        st_d = _time_stages(eng_d)
        out_d = eng_d.output.clone()
        k4_d = int(eng_d.recovery_queue[0].item())

        st_p3 = _time_stages(eng_p3)
        out_p3 = eng_p3.output.clone()
        k4_p3 = int(eng_p3.recovery_queue[0].item())
        gm_p3, phat_p3, preal_p3, ovf_p3 = _gate_diagnostics(eng_p3)

        st_p4a = _time_stages(eng_p4a)
        out_p4a = eng_p4a.output.clone()
        k4_p4a = int(eng_p4a.recovery_queue[0].item())
        gm_p4a, phat_p4a, preal_p4a, ovf_p4a = _gate_diagnostics(eng_p4a)

        # Bit-exact Top-K verification against Dense (native tcgen05 equivalence)!
        bad_p3, err_p3, diff_p3 = _verify_exact(eng_d, out_d, out_p3, data)
        bad_p4a, err_p4a, diff_p4a = _verify_exact(eng_d, out_d, out_p4a, data)
        assert bad_p3 == 0, f"Phase 3 EXACTNESS FAILURE on {name}: bad={bad_p3}, err={err_p3}"
        assert bad_p4a == 0, f"Phase 4A EXACTNESS FAILURE on {name}: bad={bad_p4a}, err={err_p4a}"

        # Paired L2-cold CUDA Graph latency benchmark
        g_d = _capture_graph(eng_d)
        g_p3 = _capture_graph(eng_p3)
        g_p4a = _capture_graph(eng_p4a)
        td, tp3, tp4a = _run_paired_3arm(g_d, g_p3, g_p4a, l2_buf, rounds=args.rounds)

        # Also verify post-graph-replay output is still bit-exact!
        bad_p4a_g, _, _ = _verify_exact(eng_d, eng_d.output, eng_p4a.output, data)
        assert bad_p4a_g == 0, f"Phase 4A CUDA GRAPH REPLAY EXACTNESS FAILURE on {name}: bad={bad_p4a_g}"

        med_d = statistics.median(td)
        med_p3 = statistics.median(tp3)
        med_p4a = statistics.median(tp4a)
        sp_p3 = statistics.median([a / b for a, b in zip(td, tp3)])
        sp_p4a = statistics.median([a / b for a, b in zip(td, tp4a)])
        sp_4vs3 = statistics.median([a / b for a, b in zip(tp3, tp4a)])

        rec = dict(
            case=name,
            panel=panel,
            heads=int(data["heads"]),
            m=int(data["q"].shape[0]),
            n=int(data["k"].shape[0]),
            top_k=int(data["top_k"]),
            dense_ms=round(med_d, 4),
            p3_ms=round(med_p3, 4),
            p4a_ms=round(med_p4a, 4),
            p3_speedup=round(sp_p3, 4),
            p4a_speedup=round(sp_p4a, 4),
            p4a_vs_p3=round(sp_4vs3, 4),
            p3_gate=gm_p3,
            p4a_gate=gm_p4a,
            p3_phat_pct=round(phat_p3, 3),
            p4a_phat_pct=round(phat_p4a, 3),
            p3_preal_pct=round(preal_p3, 3),
            p4a_preal_pct=round(preal_p4a, 3),
            p4a_metric_ms=round(st_p4a["metric_fit_ms"], 4),
            p4a_knorm_ms=round(st_p4a["k_norm_ms"], 4),
            p4a_prep_ms=round(st_p4a["prep_ms"], 4),
            p4a_gate_ms=round(st_p4a["gate_ms"], 4),
            p3_prep_ms=round(st_p3["prep_ms"], 4),
            p3_gate_ms=round(st_p3["gate_ms"], 4),
            p4a_probe_ms=round(st_p4a["probe_ms"], 4),
            p4a_gather_ms=round(st_p4a["gather_ms"], 4),
            p4a_wlast_ms=round(st_p4a["wlast_ms"], 4),
            dense_wlast_ms=round(st_d["wlast_ms"], 4),
            p3_wlast_ms=round(st_p3["wlast_ms"], 4),
            k4_dense=k4_d,
            k4_p3=k4_p3,
            k4_p4a=k4_p4a,
            ovf_p3=ovf_p3,
            ovf_p4a=ovf_p4a,
            bad_p3=bad_p3,
            bad_p4a=bad_p4a,
            bad_p4a_graph=bad_p4a_g,
            diff_rows_p4a=diff_p4a,
            max_err_p4a=err_p4a,
        )
        rows.append(rec)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        gmean_p3 = math.exp(sum(math.log(r["p3_speedup"]) for r in rows) / len(rows))
        gmean_p4a = math.exp(sum(math.log(r["p4a_speedup"]) for r in rows) / len(rows))
        with open(sum_path, "w") as f:
            json.dump(
                {
                    "cases_done": len(rows),
                    "total_bad_p4a": sum(r["bad_p4a"] + r["bad_p4a_graph"] for r in rows),
                    "p3_activated": sum(1 for r in rows if r["p3_gate"] != 0),
                    "p4a_activated": sum(1 for r in rows if r["p4a_gate"] != 0),
                    "p3_geomean_speedup": round(gmean_p3, 4),
                    "p4a_geomean_speedup": round(gmean_p4a, 4),
                    "p4a_worst_speedup": round(min(r["p4a_speedup"] for r in rows), 4),
                },
                f,
                indent=2,
            )

        elapsed = time.perf_counter() - t0
        print(
            f"[DONE] {name:<34} ({elapsed:4.1f}s) | Dense={med_d:6.2f}ms | P3={med_p3:6.2f}ms ({sp_p3:.3f}x g={gm_p3}) "
            f"| P4A={med_p4a:6.2f}ms ({sp_p4a:.3f}x g={gm_p4a} p={preal_p4a:4.1f}% met={st_p4a['metric_fit_ms']:.2f} kn={st_p4a['k_norm_ms']:.2f} pr={st_p4a['probe_ms']:.2f} ga={st_p4a['gather_ms']:.2f}) "
            f"| 4A/3={sp_4vs3:.3f}x | bad=0",
            flush=True,
        )

        del g_d, g_p3, g_p4a, eng_d, eng_p3, eng_p4a, out_d, out_p3, out_p4a, data
        gc.collect()
        torch.cuda.empty_cache()

    if args.panel in ("mxfp4", "all") and args.agent_archive is not None:
        mxfp4_cases = discover_mxfp4_cases(args.agent_archive, dev)
        print(f"\n=== STEP 3: DS-V4.1-Flash MXFP4 B200 3-ARM L2-COLD CUDA GRAPH PANEL ({len(mxfp4_cases)} captures, incl. UNSEEN DVC/MONAI + OOD) ===", flush=True)
        mx_rows: List[dict] = []
        mx_csv = args.out_dir / f"{args.prefix}_mxfp4_results.csv"
        for name, panel, data in mxfp4_cases:
            t0 = time.perf_counter()
            os.environ.pop("FLASHINFER_RATCHET_MXFP4_SLOTS", None)
            os.environ.pop("FLASHINFER_RATCHET_MXFP4_WIDE_SLOTS", None)
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "0"
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT_FORCE"] = "0"
            eng_d = RatchetTopK(
                data["q"], data["k"], data["w"], data["starts"], data["ends"],
                k_scale=data["ks"], q_scale=data["qs"], top_k=int(data["top_k"]), schedule="safe_jump",
            )
            # Arm 2: Forced Phase 4A Dual-Group SM100 MXFP4 Two-Pass Pruning (FORCE=1 -> proves 100% bit-exactness, p%, & kernel wall-clock!)
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "1"
            os.environ["FLASHINFER_RATCHET_PHASE4A"] = "1"
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT_FORCE"] = "1"
            eng_act = RatchetTopK(
                data["q"], data["k"], data["w"], data["starts"], data["ends"],
                k_scale=data["ks"], q_scale=data["qs"], top_k=int(data["top_k"]), schedule="safe_jump",
            )
            # Arm 3: Default Phase 4A Blind Online Auto-Router (FORCE=0 -> automatic 1.000x Dense fallback when faster!)
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "1"
            os.environ["FLASHINFER_RATCHET_PHASE4A"] = "1"
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT_FORCE"] = "0"
            eng_auto = RatchetTopK(
                data["q"], data["k"], data["w"], data["starts"], data["ends"],
                k_scale=data["ks"], q_scale=data["qs"], top_k=int(data["top_k"]), schedule="safe_jump",
            )
            os.environ.pop("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", None)

            st_d = _time_stages(eng_d)
            out_d = eng_d.output.clone()
            k4_d = int(eng_d.recovery_queue[0].item())

            st_act = _time_stages(eng_act)
            out_act = eng_act.output.clone()
            k4_act = int(eng_act.recovery_queue[0].item())
            gm_act, phat_act, preal_act, ovf_act = _gate_diagnostics(eng_act)

            _time_stages(eng_auto)
            out_auto = eng_auto.output.clone()
            k4_auto = int(eng_auto.recovery_queue[0].item())
            gm_auto, phat_auto, preal_auto, ovf_auto = _gate_diagnostics(eng_auto)
            torch.cuda.synchronize()

            bad_act, err_act, diff_act = _verify_exact(eng_d, out_d, out_act, data)
            bad_auto, err_auto, diff_auto = _verify_exact(eng_d, out_d, out_auto, data)
            assert bad_act == 0, f"MXFP4 P4A_Active EXACTNESS FAILURE on {name}: bad={bad_act}, err={err_act}"
            assert bad_auto == 0, f"MXFP4 P4A_Auto EXACTNESS FAILURE on {name}: bad={bad_auto}, err={err_auto}"

            g_d = _capture_graph(eng_d)
            g_act = _capture_graph(eng_act)
            g_auto = _capture_graph(eng_auto)
            td, tact, tauto = _run_paired_3arm(g_d, g_act, g_auto, l2_buf, rounds=args.rounds)

            bad_act_g, _, _ = _verify_exact(eng_d, eng_d.output, eng_act.output, data)
            bad_auto_g, _, _ = _verify_exact(eng_d, eng_d.output, eng_auto.output, data)
            assert bad_act_g == 0, f"MXFP4 P4A_Active CUDA GRAPH EXACTNESS FAILURE on {name}: bad={bad_act_g}"
            assert bad_auto_g == 0, f"MXFP4 P4A_Auto CUDA GRAPH EXACTNESS FAILURE on {name}: bad={bad_auto_g}"

            med_d = statistics.median(td)
            med_act = statistics.median(tact)
            med_auto = statistics.median(tauto)
            sp_act = statistics.median([a / b for a, b in zip(td, tact)])
            sp_auto = statistics.median([a / b for a, b in zip(td, tauto)])
            mx_rows.append(dict(
                case=name, panel=panel, heads=32, m=int(data["q"].shape[0]), n=int(data["k"].shape[0]),
                top_k=int(data["top_k"]), dense_mxfp4_ms=round(med_d, 4),
                p4a_active_ms=round(med_act, 4), p4a_active_speedup=round(sp_act, 4),
                p4a_auto_ms=round(med_auto, 4), p4a_auto_speedup=round(sp_auto, 4),
                p4a_active_gate=gm_act, p4a_auto_gate=gm_auto,
                p4a_phat_pct=round(phat_act, 3), p4a_preal_pct=round(preal_act, 3),
                p4a_metric_ms=round(st_act["metric_fit_ms"], 4), p4a_knorm_ms=round(st_act["k_norm_ms"], 4),
                p4a_prep_ms=round(st_act["prep_ms"], 4), p4a_gate_ms=round(st_act["gate_ms"], 4),
                p4a_probe_ms=round(st_act["probe_ms"], 4), p4a_gather_ms=round(st_act["gather_ms"], 4),
                p4a_wlast_ms=round(st_act["wlast_ms"], 4), dense_wlast_ms=round(st_d["wlast_ms"], 4),
                k4_dense=k4_d, k4_active=k4_act, k4_auto=k4_auto, ovf_active=ovf_act,
                bad_active=bad_act, bad_active_graph=bad_act_g, bad_auto=bad_auto, bad_auto_graph=bad_auto_g,
                diff_rows_active=diff_act, max_err_active=err_act,
            ))
            with open(mx_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(mx_rows[0].keys()))
                w.writeheader()
                w.writerows(mx_rows)
            print(
                f"[MXFP4] {name:<36} ({time.perf_counter()-t0:4.1f}s) | Dense={med_d:6.2f}ms "
                f"| P4A_Act={med_act:6.2f}ms ({sp_act:.3f}x g={gm_act} p={preal_act:4.1f}% pr={st_act['probe_ms']:.2f} ga={st_act['gather_ms']:.2f}) "
                f"| P4A_Auto={med_auto:6.2f}ms ({sp_auto:.3f}x g={gm_auto}) | K4={k4_act} | bad=0",
                flush=True,
            )
            del g_d, g_act, g_auto, eng_d, eng_act, eng_auto, out_d, out_act, out_auto, data
            gc.collect()
            torch.cuda.empty_cache()

    print("\n=== ALL PHASE 4A B200 E2E BENCHMARKS PASSED WITH 0 EXACTNESS ERRORS ===", flush=True)


if __name__ == "__main__":
    main()
