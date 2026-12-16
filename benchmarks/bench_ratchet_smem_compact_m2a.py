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
"""Milestone M2a B200 Acceptance Benchmark: FP8 H64 SMEM-Compact K2 (S=16, G=4x4q).

Measures paired L2-cold CUDA Graph latency (dense RatchetTopK baseline vs
FLASHINFER_RATCHET_SMEM_COMPACT=1) on real /inputs DS-V3.2 512K & 1M datasets
(raw, real_niah_8k, real_multiturn, real_multidoc_4), reporting per-stage breakdown,
E2E & W3 speedup, K4 fallback counts, W2 gate decision, and exact 4-chain FP32
(allow_tf32=False) oracle verification on BOTH baseline and compact arms.

Example (B200):
  PYTHONPATH=/path/to/wt-ratchet-smem-compact:/path/to/ratchettopk/scripts \\
    python3 benchmarks/bench_ratchet_smem_compact_m2a.py --archive /inputs --csv m2a_b200.csv
"""

import argparse
import csv
import gc
import os
import statistics
import struct
import sys
from pathlib import Path
from typing import List

import torch
import triton
import triton.language as tl

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
    RatchetTopK,
)



@triton.jit
def _selected_fp8_dots(Q, K, Ids, Rows, Out, H: tl.constexpr, NK: tl.constexpr, N: tl.constexpr):
    batch = tl.program_id(1)
    row = tl.load(Rows + batch)
    key_slot = tl.program_id(0) * 128 + tl.arange(0, 128)
    key = tl.load(Ids + batch * NK + key_slot, mask=key_slot < NK, other=0)
    key = tl.maximum(0, tl.minimum(key, N - 1)).to(tl.int64)
    head = tl.arange(0, H)
    dim = tl.arange(0, 128)
    q = tl.load(Q + (row * H + head[:, None]) * 128 + dim[None, :])
    k = tl.load(K + key[:, None] * 128 + dim[None, :])
    dot = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    tl.store(Out + (batch * H + head[:, None]) * NK + key_slot[None, :], dot,
             mask=key_slot[None, :] < NK)


@torch.no_grad()
def _mma_recompute_equivalence(base, compact, q, k, w, ks, starts, ends, different_rows):
    """Check uniqueness/ranges on all rows and native score multisets on each ID-set change."""
    m, top = base.shape
    ranks = torch.arange(top, device=q.device)
    visible = ranks < (ends - starts).clamp(0, top).unsqueeze(1)
    invalid = torch.zeros(m, device=q.device, dtype=torch.bool)
    for arm in (base, compact):
        ids = arm.sort(1).values
        duplicate = (ids[:, 1:] == ids[:, :-1]) & (ids[:, 1:] >= 0)
        invalid |= duplicate.any(1) | torch.where(
            visible, (arm < starts[:, None]) | (arm >= ends[:, None]), arm != -1
        ).any(1)
    n, heads = k.shape[0], q.shape[1]
    peak = torch.zeros((), device=q.device)
    for lo in range(0, len(different_rows), 32):
        rows = torch.as_tensor(different_rows[lo:lo + 32], device=q.device, dtype=torch.int64)
        ids = torch.cat((base[rows], compact[rows]), dim=1).contiguous()
        nk = ids.shape[1]
        dots = torch.empty((len(rows), heads, nk), device=q.device, dtype=torch.float32)
        _selected_fp8_dots[(triton.cdiv(nk, 128), len(rows))](
            q, k, ids, rows, dots, H=heads, NK=nk, N=n, num_warps=4)
        chains = torch.zeros((len(rows), 4, nk), device=q.device)
        half_w = w[rows] * 0.5
        for h in range(0, heads, 4):
            x = dots[:, h:h + 4]
            chains = torch.addcmul(chains, x + x.abs(), half_w[:, h:h + 4, None])
        scores = (((chains[:, 0] + chains[:, 1]) + chains[:, 2]) + chains[:, 3])
        scores *= ks[ids.clamp(0, n - 1).long()]
        a, b = [v.masked_fill(~visible[rows], -float('inf')).sort(1).values
                for v in scores.chunk(2, dim=1)]
        invalid[rows] |= (a != b).any(1)
        peak = torch.maximum(peak, torch.where(a == b, 0., (a - b).abs()).amax())
    return int(invalid.sum().item()), float(peak.item())


def _bank_scores(packed, banks, wanted, first=0):
    """Read the exact FP32 values emitted by dense K2 from its live candidate banks."""
    found = {}
    span = (len(packed) - 8) // banks
    for bank, cursor in enumerate(packed[:banks]):
        lo = 8 + bank * span
        for word in packed[lo + first:lo + min(max(cursor, first), span)]:
            key = word & 0xffffffff
            if key in wanted:
                found[key] = struct.unpack("<f", struct.pack("<I", (word >> 32) & 0xffffffff))[0]
    return found


@torch.no_grad()
def _native_dense_equivalence(engine, base, compact, starts, ends, different_rows):
    """Score changed keys with the original dense kernel, including keys absent from its final bank."""
    _, top = base.shape
    visible = torch.arange(top, device=base.device) < (ends - starts).clamp(0, top)[:, None]
    invalid = torch.zeros(len(base), device=base.device, dtype=torch.bool)
    for ids in (base, compact):
        sorted_ids = ids.sort(1).values
        invalid |= ((sorted_ids[:, 1:] == sorted_ids[:, :-1]) & (sorted_ids[:, 1:] >= 0)).any(1)
        invalid |= torch.where(visible, (ids < starts[:, None]) | (ids >= ends[:, None]), ids != -1).any(1)
    bad = set(invalid.nonzero().flatten().tolist())
    deltas, scores, rescore = {}, {}, {}
    # K4 reuses the dense candidate arena as scratch, including other rows' banks.
    read_banks = int(engine.recovery_queue[0].item()) == 0
    for row in different_rows:
        if row in bad:
            continue
        a, b = set(base[row].tolist()), set(compact[row].tolist())
        deltas[row] = a - b, b - a
        wanted = a ^ b
        scores[row] = _bank_scores(engine.buf[row].tolist(), engine.num_banks, wanted) if read_banks else {}
        for key in wanted - scores[row].keys():
            rescore.setdefault(key // 256, {}).setdefault(row, set()).add(key)

    if rescore:
        # W1 is the ordinary 256-key dense filter. Preserve its MMA/epilogue and
        # lower only the threshold so all visible keys in the chosen tile are published.
        stage = dict(engine.stages)["W1_K2"]
        # FP8 and MXFP4 share the same trailing arguments after their scale tensors.
        args = list(stage.arguments.args)
        args[-6] = torch.full_like(args[-6], -float("inf"))
        args[-5] = torch.zeros_like(args[-5])
        args[-4] = torch.empty_like(args[-4])
        init_c_rescore = top // engine.num_banks
        for tile, rows in rescore.items():
            args[-3] = torch.tensor([[tile]], dtype=torch.int32, device=base.device)
            args[-5].zero_()
            # W1_K2 uses resume_cursor=True (418b2caf1): initialize bank headers before every tile!
            args[-4][:, :engine.num_banks].fill_(init_c_rescore)
            stage.compiled_fn(*args, **stage.arguments.kwargs)
            for row, keys in rows.items():
                found = _bank_scores(args[-4][row].tolist(), engine.num_banks, keys, top // engine.num_banks)
                if found.keys() != keys:
                    raise RuntimeError(f"Dense W1 scorer did not publish all requested keys for row {row}, tile {tile}")
                scores[row].update(found)

    max_err = 0.0
    for row, (left, right) in deltas.items():
        a = sorted(scores[row][k] for k in left)
        b = sorted(scores[row][k] for k in right)
        if a != b:
            bad.add(row)
            max_err = max(max_err, max(abs(x - y) for x, y in zip(a, b)))
    return len(bad), max_err, len(rescore)


def _decode_mxfp4_vectors(packed, scales):
    """Decode each 32-value E2M1 block with its own UE8M0 exponent."""
    from bench_fp8_mqa_ratchet_vs_selective import _mxfp4_unpack_fp4_e2m1, _ue8m0_to_float
    shape = packed.shape[:-1]
    values = _mxfp4_unpack_fp4_e2m1(packed.contiguous().view(torch.uint8))
    factors = _ue8m0_to_float(scales.contiguous().view(torch.uint8).reshape(*shape, 4))
    return (values.reshape(*shape, 4, 32) * factors.unsqueeze(-1)).reshape(*shape, 128)


@torch.no_grad()
def _fp32_exact_4chain_oracle_check(
    base_indices: torch.Tensor,
    cmp_indices: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    k_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    top_k: int,
    *,
    num_check_rows: int = 128,
    additional_rows=(),
    q_scale=None,
    return_base_max=False,
):
    """Exact 4-chain FP32 oracle (allow_tf32=False) checking BOTH base and cmp arms."""
    m, heads, _ = q.shape
    n = k.shape[0]
    if heads % 4 or heads == 0:
        raise ValueError("four-chain scoring requires a positive multiple of four heads")
    if num_check_rows < 1:
        raise ValueError("num_check_rows must be positive")
    row_ids = (
        list(range(m))
        if m <= num_check_rows
        else sorted({int((i * (m - 1)) // max(1, num_check_rows - 1)) for i in range(num_check_rows)})
    )
    row_ids = sorted(set(row_ids).union(additional_rows))
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if q_scale is None:
            kf = k.float()
            ks = k_scale.float()
        else:
            kf = _decode_mxfp4_vectors(k, k_scale)
            ks = torch.ones(n, device=k.device, dtype=torch.float32)
        chunk = 16
        base_bad = 0
        cmp_bad = 0
        max_cmp_err = 0.0
        max_base_err = 0.0
        for c0 in range(0, len(row_ids), chunk):
            rids = row_ids[c0 : c0 + chunk]
            r_t = torch.tensor(rids, device=q.device, dtype=torch.long)
            qr = q.index_select(0, r_t)
            qf = qr.float() if q_scale is None else _decode_mxfp4_vectors(qr, q_scale.index_select(0, r_t))
            wf = w[r_t].float()
            w_half = wf * 0.5
            b_sz = len(rids)
            scores = torch.empty((b_sz, n), device=q.device, dtype=torch.float32)
            # Exact FP32 matmul (TF32 disabled!) + exact 4-chain relu_fast reduction
            qf_flat = qf.flatten(0, 1)
            for k0 in range(0, n, 65536):
                k1 = min(n, k0 + 65536)
                dots = torch.matmul(qf_flat, kf[k0:k1].t()).reshape(b_sz, heads, k1 - k0)
                chains = torch.zeros((b_sz, 4, k1 - k0), device=q.device, dtype=torch.float32)
                for h_blk in range(0, heads, 4):
                    x4 = dots[:, h_blk : h_blk + 4, :]
                    a4 = x4 + x4.abs()
                    chains = torch.addcmul(chains, a4, w_half[:, h_blk : h_blk + 4].unsqueeze(-1))
                scores[:, k0:k1] = (
                    ((chains[:, 0, :] + chains[:, 1, :]) + chains[:, 2, :]) + chains[:, 3, :]
                ) * ks[k0:k1].unsqueeze(0)

            for bi, r in enumerate(rids):
                s = int(starts[r].item())
                e = int(ends[r].item())
                vis = max(0, e - s)
                row_s = scores[bi, s:e]
                ref_vals, _ = torch.topk(row_s, min(top_k, vis), largest=True, sorted=True)
                for is_cmp, idx_tensor in ((False, base_indices), (True, cmp_indices)):
                    got = idx_tensor[r].tolist()
                    bad = False
                    if vis <= top_k:
                        if set(got[:vis]) != set(range(s, e)) or any(x != -1 for x in got[vis:]):
                            bad = True
                    else:
                        if len(set(got)) != top_k or any(idx < s or idx >= e for idx in got):
                            bad = True
                        else:
                            got_s = scores[bi, torch.tensor(got, device=q.device, dtype=torch.long)]
                            got_sorted = got_s.sort(descending=True).values
                            # With unique, visible IDs, equality of the sorted scores is
                            # necessary and sufficient, including ties at the cutoff.
                            bad = not torch.equal(got_sorted, ref_vals)
                            if bad and (is_cmp or return_base_max):
                                diff = float((got_sorted - ref_vals).abs().max().item())
                                if is_cmp:
                                    max_cmp_err = max(max_cmp_err, diff)
                                else:
                                    max_base_err = max(max_base_err, diff)
                    if bad:
                        if is_cmp:
                            cmp_bad += 1
                        else:
                            base_bad += 1
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    metrics = (base_bad, cmp_bad, len(row_ids), max_cmp_err)
    return (*metrics, max_base_err) if return_base_max else metrics


def _bench_cuda_graph(engine: RatchetTopK, *, warmup: int = 3, iters: int = 10, flush_l2: bool = True):
    """Measure median L2-cold CUDA Graph replay latency (ms) and per-stage eager breakdown (ms)."""
    l2_buf = torch.empty((64 * 1024 * 1024,), device="cuda", dtype=torch.int32) if flush_l2 else None

    for _ in range(2):
        engine.run()
    torch.cuda.synchronize()

    stage_times = {}
    for name, st in engine.stages:
        if l2_buf is not None:
            l2_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        st.run(None)
        ev1.record()
        torch.cuda.synchronize()
        stage_times[name] = ev0.elapsed_time(ev1)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            engine.run()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        engine.run()
    stream.synchronize()

    times = []
    for _ in range(iters):
        with torch.cuda.stream(stream):
            if l2_buf is not None:
                l2_buf.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(stream)
            graph.replay()
            ev1.record(stream)
        stream.synchronize()
        times.append(ev0.elapsed_time(ev1))

    return statistics.median(times), stage_times


def _paired_graph_times(dense_run, compact_run, *, iters: int, rounds: int):
    """Time warmed graphs in alternating order; evict L2 before each replay."""
    if rounds < 2 or rounds % 2:
        raise ValueError("paired timing needs a positive even number of rounds")
    if iters < 1:
        raise ValueError("iters must be positive")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    pairs = []
    with torch.cuda.stream(stream):
        flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        for run in (dense_run, compact_run):
            run()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run()
            graphs.append(graph)
        for repeat in range(rounds):
            times = [0.0, 0.0]
            for arm in (repeat % 2, 1 - repeat % 2):
                events = []
                for _ in range(iters):
                    begin = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    flush.zero_()
                    begin.record(stream)
                    graphs[arm].replay()
                    end.record(stream)
                    events.append((begin, end))
                stream.synchronize()
                times[arm] = statistics.median(begin.elapsed_time(end) for begin, end in events)
            pairs.append(tuple(times))
    return pairs


def _align_capture_keys(k, k_scale, starts, ends):
    n = k.shape[0]
    padding = -n % 256
    k = k.contiguous()
    k_scale = k_scale.contiguous()
    if padding:
        # Ratchet requires aligned storage. Keep each query's original visible keys.
        k = torch.nn.functional.pad(k.view(torch.uint8), (0, 0, 0, padding)).view(k.dtype)
        k_scale = torch.nn.functional.pad(k_scale, (0, padding))
    return k, k_scale, starts.clamp(0, n).contiguous(), ends.clamp(0, n).contiguous()


def _audit_survivor_banks(engine):
    """Inspect each enabled Gather once outside capture and timing, before buffer reuse."""
    last_wave = len(engine.waves) - 1
    stats = {}
    for label in ("w2", "w3"):
        stats.update({f"{name}_{label}": 0 for name in
                      ("gather_chunks", "probe_l1_chunks", "probe_l2_chunks", "ovf",
                       "max_bank_count", "survivors", "key_groups")})
    for name, launch in engine.stages:
        launch.run(None)
        if "_K2_probe" in name and name.endswith(("_l1", "_l2")):
            if int(launch.arguments.args[-3].item()):
                label = "w3" if name.startswith(f"W{last_wave}") else "w2"
                stats[f"probe_{name[-2:]}_chunks_{label}"] += 1
        if not name.endswith(("_K2_gather", "_K2_gather8")):
            continue
        tiles, ids, counts, _, gate, num_rows, _ = launch.arguments.args[-7:]
        if not int(gate.item()):
            continue
        wave = last_wave if name.startswith(f"W{last_wave}") else last_wave - 1
        label = "w3" if wave == last_wave else "w2"
        group_size = 8 if name.endswith("_K2_gather8") else 4
        groups = (num_rows + group_size - 1) // group_size
        banks = engine._compact_num_banks
        bank_capacity = ids.shape[1] // banks
        live_counts = counts[:groups, :banks]
        mult = engine.final_tile_mult if wave >= engine.supertile_from_wave else 1
        stats[f"gather_chunks_{label}"] += 1
        stats[f"ovf_{label}"] += int((live_counts > bank_capacity).any(dim=1).sum().item())
        stats[f"max_bank_count_{label}"] = max(stats[f"max_bank_count_{label}"], int(live_counts.max().item()))
        stats[f"survivors_{label}"] += int(live_counts.sum().item())
        stats[f"key_groups_{label}"] += groups * tiles.shape[1] * 256 * mult
    for label in ("w2", "w3"):
        total = stats[f"key_groups_{label}"]
        stats[f"p_real_{label}"] = stats[f"survivors_{label}"] / total if total else 0.0
    if getattr(engine, "_compact_dual_l", False):
        for label in ("w2", "w3"):
            if stats[f"probe_l1_chunks_{label}"] + stats[f"probe_l2_chunks_{label}"] != stats[f"gather_chunks_{label}"]:
                raise AssertionError(f"{label} selected Probe and Gather chunk counts disagree: {stats}")
    return stats


def _eval_case(
    case_name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    k_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    top_k: int,
    *,
    iters: int,
    oracle_rows: int,
    force_mode: int,
    paired_rounds: int = 0,
    audit_survivors: bool = False,
):
    n_phys = k.shape[0]
    k, k_scale, starts, ends = _align_capture_keys(k, k_scale, starts, ends)

    # 1. Baseline dense RatchetTopK
    os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "0"
    os.environ.pop("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", None)
    eng_base = RatchetTopK(
        q, k, w, starts, ends, k_scale=k_scale, top_k=top_k, math_mode="relu_fast", pdl=True
    )
    base_ms, base_stages = _bench_cuda_graph(eng_base, iters=iters)
    base_k4 = int(eng_base.recovery_queue[0].item())
    base_out = eng_base.output.clone()
    last_w = len(eng_base.waves) - 1
    base_w3_ms = sum(v for n_s, v in base_stages.items() if n_s.startswith(f"W{last_w}") and "K2" in n_s)
    gc.collect()
    torch.cuda.empty_cache()

    # 2. SMEM-Compact RatchetTopK
    os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "1"
    os.environ["FLASHINFER_RATCHET_SMEM_COMPACT_FORCE"] = str(force_mode)
    eng_cmp = RatchetTopK(
        q, k, w, starts, ends, k_scale=k_scale, top_k=top_k, math_mode="relu_fast", pdl=True
    )
    cmp_ms, cmp_stages = _bench_cuda_graph(eng_cmp, iters=iters)
    pairs = []
    if paired_rounds:
        pairs = _paired_graph_times(eng_base.run, eng_cmp.run, iters=iters, rounds=paired_rounds)
        base_out = eng_base.output.clone()
        base_k4 = int(eng_base.recovery_queue[0].item())
    cmp_k4 = int(eng_cmp.recovery_queue[0].item())
    cmp_out = eng_cmp.output.clone()
    gate_mode = 0
    p_hat = float("nan")
    if eng_cmp.use_smem_compact:
        gate_mode = int(eng_cmp._compact_d_gate_mode.item())
        surv_cnt, vis_cnt = eng_cmp._compact_d_gate_stats[:2].tolist()
        p_hat = (surv_cnt / vis_cnt) if vis_cnt > 0 else 1.0
    cmp_w3_ms = sum(v for n_s, v in cmp_stages.items() if n_s.startswith(f"W{last_w}") and "K2" in n_s)
    probe_ms = sum(v for n_s, v in cmp_stages.items() if n_s.startswith(f"W{last_w}") and "probe" in n_s)
    gather_ms = sum(v for n_s, v in cmp_stages.items() if n_s.startswith(f"W{last_w}") and "gather" in n_s)
    prep_ms = sum(
        v
        for name, v in cmp_stages.items()
        if name in ("k_norm", "npos_gate", "w1_gate", "w2_gate", "w2_gate_small",
                    "select_probe_width", "w3_pack_slots", "w2_gate_seed_ids") or name.startswith("q_probe_prep")
    )

    # Different IDs may both be correct at a tie. Check every differing row
    # against the exact oracle in addition to the stratified sample.
    same_set = (base_out.sort(dim=1).values == cmp_out.sort(dim=1).values).all(dim=1)
    different_rows = (~same_set).nonzero().flatten().tolist()
    native_bad, native_err, rescored_tiles = _native_dense_equivalence(
        eng_base, base_out, cmp_out, starts, ends, different_rows)
    mma_bad, mma_err = _mma_recompute_equivalence(
        base_out, cmp_out, q, k[:n_phys], w, k_scale[:n_phys], starts, ends, different_rows)
    base_bad, cmp_bad, checked_rows, max_err, max_base_err = _fp32_exact_4chain_oracle_check(
        base_out, cmp_out, q, k[:n_phys], w, k_scale[:n_phys], starts, ends, top_k,
        num_check_rows=oracle_rows, additional_rows=different_rows, return_base_max=True,
    )
    speedup = base_ms / cmp_ms
    w3_speedup = (base_w3_ms / cmp_w3_ms) if cmp_w3_ms > 0 else 0.0
    print(
        f"{case_name:<32} | M={q.shape[0]:4d} N={n_phys:7d} | "
        f"base={base_ms:6.2f}ms (W{last_w}={base_w3_ms:5.2f}) | "
        f"cmp={cmp_ms:6.2f}ms (prep={prep_ms:4.2f}, W{last_w}={cmp_w3_ms:5.2f} [p={probe_ms:4.1f}+g={gather_ms:4.1f}]) | "
        f"E2E={speedup:4.2f}x W{last_w}={w3_speedup:4.2f}x | gate={gate_mode} p_hat={p_hat:5.3f} | "
        f"K4={base_k4}->{cmp_k4} | oracle(b/c)={checked_rows - base_bad}/{checked_rows} {checked_rows - cmp_bad}/{checked_rows} err(b/c)={max_base_err:.1e}/{max_err:.1e}",
        flush=True,
    )
    row = dict(
        case=case_name,
        M=q.shape[0],
        N=n_phys,
        N_storage=k.shape[0],
        top_k=top_k,
        base_ms=f"{base_ms:.4f}",
        cmp_ms=f"{cmp_ms:.4f}",
        e2e_speedup=f"{speedup:.4f}",
        base_wlast_ms=f"{base_w3_ms:.4f}",
        cmp_wlast_ms=f"{cmp_w3_ms:.4f}",
        probe_ms=f"{probe_ms:.4f}",
        gather_ms=f"{gather_ms:.4f}",
        wlast_speedup=f"{w3_speedup:.4f}",
        prep_ms=f"{prep_ms:.4f}",
        compact_planned=eng_cmp.use_smem_compact,
        gate_mode=gate_mode,
        p_hat=f"{p_hat:.5f}",
        base_k4=base_k4,
        cmp_k4=cmp_k4,
        native_dense_compact_bad=native_bad,
        native_dense_compact_max_err=native_err,
        native_dense_rescored_tiles=rescored_tiles,
        mma_recompute_bad=mma_bad,
        mma_recompute_max_err=mma_err,
        base_oracle_bad=base_bad,
        cmp_oracle_bad=cmp_bad,
        oracle_checked=checked_rows,
        rows_same_set=q.shape[0] - len(different_rows),
        max_cmp_err=f"{max_err:.3e}",
        max_base_err=max_base_err,
    )
    if audit_survivors:
        row.update(_audit_survivor_banks(eng_cmp))
        row["prefix_tiles_256"] = eng_cmp.wave_ranges[-1][0]
        row["final_tiles_256"] = eng_cmp.wave_ranges[-1][1]
    del eng_base, eng_cmp, base_out, cmp_out
    gc.collect()
    torch.cuda.empty_cache()
    if pairs:
        row.update(
            paired_speedup=statistics.median(dense / compact for dense, compact in pairs),
            paired_regression_pct=statistics.median(100 * (compact / dense - 1) for dense, compact in pairs),
            paired_dense_ms=",".join(f"{dense:.6f}" for dense, _ in pairs),
            paired_compact_ms=",".join(f"{compact:.6f}" for _, compact in pairs),
        )
    return row


def _write_csv(csv_path: str, rows: List[dict]):
    if not csv_path or not rows:
        return
    out_p = Path(csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="M2a B200 SMEM-Compact K2 Acceptance Benchmark")
    parser.add_argument("--archive", type=str, default="/inputs", help="Real capture archive directory")
    parser.add_argument("--model", choices=("DS-V3.2", "GLM-5.3", "Kimi-K3.1-Pro"), default="DS-V3.2")
    parser.add_argument("--m", type=int, default=8192, help="Number of queries M (4096 or 8192)")
    parser.add_argument("--histories", nargs="*", type=int, default=[524288, 1048576])
    parser.add_argument("--layers", nargs="*", type=int, default=None)
    parser.add_argument("--include-ood", action="store_true", help="Also benchmark real_niah_8k/multiturn/multidoc_4")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--paired-rounds", type=int, default=0,
                        help="Even number of alternating L2-cold timing rounds (0 disables).")
    parser.add_argument("--oracle-rows", type=int, default=128)
    parser.add_argument("--force-mode", type=int, default=0, help="0=auto gate, 1=force compact")
    parser.add_argument("--audit-survivors", action="store_true",
                        help="Count each active Gather bank and check its capacity outside timing")
    parser.add_argument("--csv", type=str, default="")
    args = parser.parse_args()
    if args.paired_rounds < 0 or args.paired_rounds % 2:
        parser.error("--paired-rounds must be zero or a positive even integer")

    model = args.model
    layers = args.layers if args.layers is not None else {
        "DS-V3.2": (0, 15, 30, 45), "GLM-5.3": (0, 34, 74), "Kimi-K3.1-Pro": (3, 47, 91),
    }[model]
    device = torch.device("cuda")
    print(f"[M2a Bench] GPU: {torch.cuda.get_device_name(device)} | CC: {torch.cuda.get_device_capability(device)}")

    rows_out: List[dict] = []
    archive = Path(args.archive)
    if archive.exists():
        import bench_ratchet_ood_blind as ood

        for hist in args.histories:
            hist_tag = "1M" if hist >= 1000000 else "512K"
            for layer in layers:
                found = ood._find_distinct_requests(archive, model, hist, layer, max_reqs=4)
                if not found:
                    if model != "DS-V3.2":
                        raise FileNotFoundError(f"Missing {model} {hist_tag} L{layer} in {archive}")
                    print(f"[SKIP] {model} {hist_tag} L{layer}: no capture found in {archive}")
                    continue
                _, _, _, p0, s0 = found[0]
                d0 = ood._load_model_capture(p0, model, hist, s0, m=args.m)
                row = _eval_case(
                    f"{model}_{hist_tag}_L{layer}_raw",
                    d0["q"], d0["k"], d0["w"], d0["ks"], d0["starts"], d0["ends"], d0["top_k"],
                    iters=args.iters, oracle_rows=args.oracle_rows, force_mode=args.force_mode, paired_rounds=args.paired_rounds, audit_survivors=args.audit_survivors,
                )
                rows_out.append(row)
                _write_csv(args.csv, rows_out)

                if args.include_ood and hist >= 1000000 and (model != "DS-V3.2" or layer in (0, 15)):
                    if len(found) >= 2:
                        _, _, _, p1, s1 = found[1]
                        d1 = ood._load_model_capture(p1, model, hist, s1, m=args.m)
                        niah = ood._build_real_niah(d0, d1, needle_keys=8192, frac_pos=0.37)
                        row = _eval_case(
                            f"{model}_{hist_tag}_L{layer}_niah8k",
                            niah["q"], niah["k"], niah["w"], niah["ks"], niah["starts"], niah["ends"], niah["top_k"],
                            iters=args.iters, oracle_rows=args.oracle_rows, force_mode=args.force_mode, paired_rounds=args.paired_rounds, audit_survivors=args.audit_survivors,
                        )
                        rows_out.append(row)
                        _write_csv(args.csv, rows_out)
                        del d1, niah
                    mt = ood._build_real_multiturn(d0, chunk_keys=2048, repeats=12)
                    row = _eval_case(
                        f"{model}_{hist_tag}_L{layer}_multiturn",
                        mt["q"], mt["k"], mt["w"], mt["ks"], mt["starts"], mt["ends"], mt["top_k"],
                        iters=args.iters, oracle_rows=args.oracle_rows, force_mode=args.force_mode, paired_rounds=args.paired_rounds, audit_survivors=args.audit_survivors,
                    )
                    rows_out.append(row)
                    _write_csv(args.csv, rows_out)
                    del mt
                    if len(found) >= 4:
                        docs = [d0]
                        for _, _, _, pi, si in found[1:4]:
                            docs.append(ood._load_model_capture(pi, model, hist, si, m=args.m))
                        md = ood._build_real_multidoc(docs)
                        row = _eval_case(
                            f"{model}_{hist_tag}_L{layer}_multidoc4",
                            md["q"], md["k"], md["w"], md["ks"], md["starts"], md["ends"], md["top_k"],
                            iters=args.iters, oracle_rows=args.oracle_rows, force_mode=args.force_mode, paired_rounds=args.paired_rounds, audit_survivors=args.audit_survivors,
                        )
                        rows_out.append(row)
                        _write_csv(args.csv, rows_out)
                        del docs, md
                del d0
                gc.collect()
                torch.cuda.empty_cache()
    else:
        if model != "DS-V3.2":
            raise FileNotFoundError(archive)
        print(f"[M2a Bench] Archive {archive} not found; running synthetic 512K & 1M H64 benchmarks.")
        for n_val, tag in [(524288, "synth_512K"), (1048576, "synth_1M")]:
            gen = torch.Generator(device=device).manual_seed(2026 + n_val)
            q = (torch.randn((args.m, 64, 128), device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
            k = (torch.randn((n_val, 128), device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
            w = -torch.rand((args.m, 64), device=device, generator=gen) * 0.7 - 0.1
            w[:, :24] = torch.rand((args.m, 24), device=device, generator=gen) * 1.0 + 0.3
            ks = torch.rand((n_val,), device=device, generator=gen) * 1.5 + 0.25
            starts = torch.zeros((args.m,), device=device, dtype=torch.int32)
            ends = torch.full((args.m,), n_val, device=device, dtype=torch.int32)
            row = _eval_case(
                f"H64_{tag}_M{args.m}",
                q, k, w, ks, starts, ends, 2048,
                iters=args.iters, oracle_rows=args.oracle_rows, force_mode=args.force_mode, paired_rounds=args.paired_rounds, audit_survivors=args.audit_survivors,
            )
            rows_out.append(row)
            _write_csv(args.csv, rows_out)

    if args.csv and rows_out:
        print(f"[M2a Bench] Final CSV ({len(rows_out)} rows) -> {args.csv}", flush=True)
    if not rows_out or any(r["native_dense_compact_bad"] or r["cmp_k4"] > r["base_k4"] for r in rows_out):
        sys.exit(1)
    if args.audit_survivors and any(
        r["ovf_w2"] or r["ovf_w3"] or (r["gate_mode"] and not r["gather_chunks_w3"]) for r in rows_out
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
