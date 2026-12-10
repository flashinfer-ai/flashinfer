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
"""Benchmark FlashInfer strategy='ratchet' vs strategy='selective' on Blackwell (B200).

Measures CUDA Graph median latency, K4 recovery counts, persistent workspace VRAM,
and verifies exact tie-aware Top-K score-multiset parity across ALL M rows (checking
bounds, uniqueness, and sorted score equivalence vs strategy='selective' using
memory-bounded gathered FP32 scoring, even at N=1,048,576). Real captures also
check both strategies against independent FP32 Top-K over every causal row.
"""

import argparse
import gc
import statistics
import sys

import torch

import flashinfer


def _time_cudagraph(fn, *, warmup=5, iters=30):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn()
    stream.synchronize()

    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _measure_workspace_mib(build_fn):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    obj = build_fn()
    torch.cuda.synchronize()
    used = (torch.cuda.memory_allocated() - base) / (1024 * 1024)
    return obj, used


def _k4_count(wrapper) -> int:
    plan = getattr(wrapper, "_capacity_plan", None)
    eng = getattr(plan, "_engine", None) if plan is not None else None
    if eng is None or getattr(eng, "recovery_queue", None) is None:
        return -1
    return int(eng.recovery_queue[0].item())


def _profile_engine_stages(wrapper, *, warmup=3, iters=10):
    """Per-stage median CUDA Event timings (ms) for an already-primed wrapper engine."""
    plan = getattr(wrapper, "_capacity_plan", None)
    eng = getattr(plan, "_engine", None) if plan is not None else None
    if eng is None or not getattr(eng, "stages", None):
        return {}
    stages = eng.stages
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            for _, st in stages:
                st.run()
    stream.synchronize()

    events = [
        torch.cuda.Event(enable_timing=True, external=True)
        for _ in range(len(stages) + 1)
    ]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        events[0].record()
        for event, (_, stage) in zip(events[1:], stages, strict=True):
            stage.run()
            event.record()

    per_stage = {name: [] for name, _ in stages}
    for _ in range(iters):
        graph.replay()
        torch.cuda.synchronize()
        for i, (name, _) in enumerate(stages):
            per_stage[name].append(events[i].elapsed_time(events[i + 1]))
    return {name: statistics.median(vals) for name, vals in per_stage.items()}


def _format_stage_profile(tag: str, prof: dict[str, float]) -> str:
    parts = [f"{k}={v:.3f}" for k, v in prof.items()]
    total = sum(prof.values())
    k2_sum = sum(v for k, v in prof.items() if k.endswith("_K2") or k == "K2")
    k3_sum = sum(v for k, v in prof.items() if k.endswith("_K3") or k == "K3")
    return (
        f"  [{tag} stages] total={total:.3f}ms (K2_sum={k2_sum:.3f}, K3_sum={k3_sum:.3f}) | "
        + " ".join(parts)
    )


def _mxfp4_unpack_fp4_e2m1(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    out = torch.empty(
        (*packed.shape[:-1], packed.shape[-1] * 2),
        device=packed.device,
        dtype=torch.float32,
    )
    out[..., 0::2] = lut[lo.long()]
    out[..., 1::2] = lut[hi.long()]
    return out


def _ue8m0_to_float(ue8m0_u8: torch.Tensor) -> torch.Tensor:
    exp = ue8m0_u8.to(torch.int32) - 127
    return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)


@torch.no_grad()
def _score_selected_keys(
    q, k, weights, k_scale, indices, *, q_scale=None, qkv_dtype="fp8", row_chunk=64
):
    """Compute exact FP32 MQA scores [M, K] ONLY for the returned indices (O(M*K) RAM)."""
    m, top_k = indices.shape
    out = torch.empty((m, top_k), device=q.device, dtype=torch.float32)
    for r0 in range(0, m, row_chunk):
        r1 = min(m, r0 + row_chunk)
        idx = indices[r0:r1].long()  # [B, K]
        w_b = weights[r0:r1].float()  # [B, H]
        if qkv_dtype == "fp8":
            q_b = q[r0:r1].float()  # [B, H, 128]
            k_b = k[idx].float()  # [B, K, 128]
            ks_b = k_scale[idx].float()  # [B, K]
            dots = torch.einsum("bhd,bkd->bhk", q_b, k_b)
            out[r0:r1] = (torch.relu(dots) * w_b.unsqueeze(-1)).sum(dim=1) * ks_b
        else:
            q_u8 = q[r0:r1].view(torch.uint8)
            q_f = _mxfp4_unpack_fp4_e2m1(q_u8)  # [B, H, 128]
            qs_f = _ue8m0_to_float(
                q_scale[r0:r1].view(torch.uint8).reshape(r1 - r0, q.shape[1], 4)
            )
            q_b = (q_f.view(r1 - r0, q.shape[1], 4, 32) * qs_f.unsqueeze(-1)).reshape(
                r1 - r0, q.shape[1], 128
            )
            k_u8 = k[idx].view(torch.uint8)  # [B, K, 64]
            k_f = _mxfp4_unpack_fp4_e2m1(k_u8)  # [B, K, 128]
            ks_f = _ue8m0_to_float(
                k_scale[idx].view(torch.uint8).reshape(r1 - r0, top_k, 4)
            )
            k_b = (k_f.view(r1 - r0, top_k, 4, 32) * ks_f.unsqueeze(-1)).reshape(
                r1 - r0, top_k, 128
            )
            dots = torch.einsum("bhd,bkd->bhk", q_b, k_b)
            out[r0:r1] = (torch.relu(dots) * w_b.unsqueeze(-1)).sum(dim=1)
    return out


@torch.no_grad()
def _full_row_fp32_oracle(
    q,
    k,
    weights,
    k_scale,
    row_ids,
    starts,
    ends,
    *,
    q_scale=None,
    qkv_dtype="fp8",
    top_k=512,
    key_chunk=16384,
):
    """Scan all causal keys for the given rows using FP32 with TF32 disabled."""
    n = k.shape[0]
    b = len(row_ids)
    idx_t = torch.tensor(row_ids, device=q.device, dtype=torch.long)
    w_b = weights[idx_t].float()  # [B, H]
    if qkv_dtype == "fp8":
        q_b = q[idx_t].float()  # [B, H, 128]
    else:
        q_u8 = q[idx_t].view(torch.uint8)
        q_f = _mxfp4_unpack_fp4_e2m1(q_u8)
        qs_f = _ue8m0_to_float(
            q_scale[idx_t].view(torch.uint8).reshape(b, q.shape[1], 4)
        )
        q_b = (q_f.view(b, q.shape[1], 4, 32) * qs_f.unsqueeze(-1)).reshape(
            b, q.shape[1], 128
        )

    # The caller batches query rows to bound the [rows, heads, keys] temporary.
    running_vals = torch.full(
        (b, top_k), float("-inf"), device=q.device, dtype=torch.float32
    )
    lo = starts[idx_t, None]
    hi = ends[idx_t, None]
    for k0 in range(0, n, key_chunk):
        k1 = min(n, k0 + key_chunk)
        if qkv_dtype == "fp8":
            k_c = k[k0:k1].float()  # [C, 128]
            ks_c = k_scale[k0:k1].float()  # [C]
            dots = torch.einsum("bhd,cd->bhc", q_b, k_c)
            sc = (torch.relu(dots) * w_b.unsqueeze(-1)).sum(dim=1) * ks_c.unsqueeze(0)
        else:
            k_u8 = k[k0:k1].view(torch.uint8)
            k_f = _mxfp4_unpack_fp4_e2m1(k_u8)
            ks_f = _ue8m0_to_float(k_scale[k0:k1].view(torch.uint8).reshape(k1 - k0, 4))
            k_c = (k_f.view(k1 - k0, 4, 32) * ks_f.unsqueeze(-1)).reshape(k1 - k0, 128)
            dots = torch.einsum("bhd,cd->bhc", q_b, k_c)
            sc = (torch.relu(dots) * w_b.unsqueeze(-1)).sum(dim=1)
        pos = torch.arange(k0, k1, device=q.device, dtype=torch.int64).unsqueeze(0)
        sc.masked_fill_((pos < lo) | (pos >= hi), float("-inf"))
        merged = torch.cat([running_vals, sc], dim=1)
        running_vals = torch.topk(
            merged, top_k, dim=1, largest=True, sorted=True
        ).values
    return running_vals


def _max_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> int:
    bits_a = a.view(torch.int32)
    bits_b = b.view(torch.int32)
    same_sign = (bits_a >= 0) == (bits_b >= 0)
    ulp = torch.where(
        same_sign, (bits_a - bits_b).abs(), torch.full_like(bits_a, 1 << 30)
    )
    return int(ulp.max().item())


@torch.no_grad()
def _verify_tie_aware_parity(
    q,
    k,
    weights,
    k_scale,
    out_sel,
    out_rat,
    starts,
    ends,
    *,
    q_scale=None,
    qkv_dtype="fp8",
    deterministic=False,
    tol=0.0,
    oracle_atol=1e-4,
    oracle_rtol=1e-4,
    strict_zero=False,
    oracle_all_rows=False,
):
    """Exact tie-aware Top-K verification across all M rows without O(M*N) memory.

    First checks bounds, uniqueness, and sorted score-multiset equality between
    `out_rat` and `out_sel` across all M rows. For ANY row where `out_rat` and
    `out_sel` differ (e.g. 1-2 ULP K2 vs K4 reduction-order differences), runs
    the full-row independent FP32 oracle (TF32 disabled) over all causal keys
    to decisively measure BOTH `rat_err` and `sel_err` against the FP32 oracle.
    """
    m, top_k = out_rat.shape
    for tag, indices in (("sel", out_sel), ("rat", out_rat)):
        oob_rows = int(
            ((indices < starts[:, None]) | (indices >= ends[:, None]))
            .any(dim=1)
            .sum()
            .item()
        )
        sorted_idx = torch.sort(indices, dim=1).values
        dup_rows = int(
            (sorted_idx[:, 1:] == sorted_idx[:, :-1]).any(dim=1).sum().item()
        )
        if oob_rows or dup_rows:
            return False, f"FAIL({tag}:causal_oob={oob_rows},dup={dup_rows})"

    sc_sel = _score_selected_keys(
        q, k, weights, k_scale, out_sel, q_scale=q_scale, qkv_dtype=qkv_dtype
    )
    sc_rat = _score_selected_keys(
        q, k, weights, k_scale, out_rat, q_scale=q_scale, qkv_dtype=qkv_dtype
    )
    s_sel = torch.sort(sc_sel, dim=1, descending=True).values
    s_rat = torch.sort(sc_rat, dim=1, descending=True).values
    diff = (s_rat - s_sel).abs()
    row_max = diff.max(dim=1).values
    diff_rows = (row_max > tol).nonzero(as_tuple=False).flatten().tolist()
    max_diff = float(diff.max().item())
    max_ulp = _max_ulp_distance(s_rat, s_sel)

    if not diff_rows and not oracle_all_rows:
        if deterministic and torch.equal(out_sel, out_rat):
            return True, f"exact-det(0/{m},max=0.0)"
        if max_diff == 0.0:
            return True, f"exact-0diff(0/{m},max=0.0)"
        return True, f"within-tol(0/{m},max={max_diff:.2e},ulp={max_ulp},tol={tol:.1e})"

    rows = range(m) if oracle_all_rows else diff_rows
    rat_err = sel_err = 0.0
    rat_ulp = sel_ulp = rat_oracle_bad = sel_oracle_bad = 0
    for r0 in range(0, len(rows), 32):
        row_ids = rows[r0 : r0 + 32]
        oracle = _full_row_fp32_oracle(
            q,
            k,
            weights,
            k_scale,
            row_ids,
            starts,
            ends,
            q_scale=q_scale,
            qkv_dtype=qkv_dtype,
            top_k=top_k,
        )
        rat_sub, sel_sub = s_rat[list(row_ids)], s_sel[list(row_ids)]
        rat_err_t = (rat_sub - oracle).abs()
        sel_err_t = (sel_sub - oracle).abs()
        rat_err = max(rat_err, float(rat_err_t.max().item()))
        sel_err = max(sel_err, float(sel_err_t.max().item()))
        rat_ulp = max(rat_ulp, _max_ulp_distance(rat_sub, oracle))
        sel_ulp = max(sel_ulp, _max_ulp_distance(sel_sub, oracle))
        oracle_limit = oracle_atol + oracle_rtol * oracle.abs()
        rat_oracle_bad += int((rat_err_t > oracle_limit).any(dim=1).sum().item())
        sel_oracle_bad += int((sel_err_t > oracle_limit).any(dim=1).sum().item())

    if (
        (strict_zero and diff_rows)
        or rat_oracle_bad
        or (oracle_all_rows and sel_oracle_bad)
    ):
        return (
            False,
            f"FAIL(diff={len(diff_rows)}/{m},oracle_rows={len(rows)},rat_bad={rat_oracle_bad},sel_bad={sel_oracle_bad},ulp={max_ulp},rat_ulp={rat_ulp},sel_ulp={sel_ulp},rat_err={rat_err:.2e},sel_err={sel_err:.2e})",
        )
    if rat_err == 0.0:
        return (
            True,
            f"oracle-exact(diff={len(diff_rows)}/{m},oracle_rows={len(rows)},rat_ulp=0,sel_ulp={sel_ulp},sel_err={sel_err:.2e})",
        )
    return (
        True,
        f"oracle-ok(diff={len(diff_rows)}/{m},oracle_rows={len(rows)},rat_ulp={rat_ulp},sel_ulp={sel_ulp},rat_err={rat_err:.2e},sel_err={sel_err:.2e})",
    )


def _run_pair(
    name,
    q,
    k,
    weights,
    k_scale,
    *,
    q_scale=None,
    qkv_dtype="fp8",
    top_k=512,
    math_mode=None,
    deterministic=False,
    sort=False,
    iters=30,
    tol=0.0,
    oracle_atol=1e-4,
    oracle_rtol=1e-4,
    strict_zero=False,
    profile_stages=False,
    bounds=None,
):
    m, heads = q.shape[0], q.shape[1]
    n = k.shape[0]
    qo_indptr = torch.tensor([0, m], device="cuda", dtype=torch.int32)
    kv_indptr = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    run_kw = {"k_scale": k_scale}
    if q_scale is not None:
        run_kw["q_scale"] = q_scale
    if bounds is None:
        ends = torch.arange(n - m + 1, n + 1, device=q.device, dtype=torch.int32)
        starts = torch.zeros_like(ends)
        context_tokens = n
        compression_ratio = 1
    else:
        starts, ends, context_tokens, compression_ratio = bounds

    def _make(strategy):
        w = flashinfer.FP8MQATopKWrapper(
            max_context_length=context_tokens,
            max_chunk_size=m,
            max_batch_size=1,
            compression_ratio=compression_ratio,
            device="cuda",
            num_heads=heads,
            top_k=top_k,
            qkv_dtype=qkv_dtype,
            math_mode=math_mode,
            strategy=strategy,
            deterministic=deterministic,
            sort=sort,
        )
        if bounds is None:
            w.plan(qo_indptr, kv_indptr, num_query_rows=m)
        else:
            w.plan_ranges(
                starts, ends, qo_indptr=qo_indptr, physical_kv_indptr=kv_indptr
            )
            error = int(w.error.item())
            if error:
                raise ValueError(
                    f"{name}: {strategy} rejected the capture ranges (error={error})"
                )
        w.prepare_pool(k, k_scale=k_scale)
        return w

    def _measure(strategy):
        wrapper, workspace = _measure_workspace_mib(lambda: _make(strategy))

        def run():
            return wrapper.run(q, weights, k, **run_kw)

        out = run().clone()
        torch.cuda.synchronize()
        recoveries = _k4_count(wrapper)
        latency = _time_cudagraph(run, iters=iters)
        profile = _profile_engine_stages(wrapper) if profile_stages else None
        wrapper.clear_pools()
        return out, workspace, recoveries, latency, profile

    out_sel, vram_sel, k4_sel, ms_sel, prof_sel = _measure("selective")
    out_rat, vram_rat, k4_rat, ms_rat, prof_rat = _measure("ratchet")

    ok, parity_msg = _verify_tie_aware_parity(
        q,
        k,
        weights,
        k_scale,
        out_sel,
        out_rat,
        starts,
        ends,
        q_scale=q_scale,
        qkv_dtype=qkv_dtype,
        deterministic=deterministic,
        tol=tol,
        oracle_atol=oracle_atol,
        oracle_rtol=oracle_rtol,
        strict_zero=strict_zero,
        oracle_all_rows=bounds is not None,
    )
    speedup = ms_sel / ms_rat
    vram_ratio = vram_rat / vram_sel if vram_sel > 0 else 0.0
    print(
        f"{name:<40} | sel={ms_sel:7.3f}ms (K4={k4_sel:4d}, {vram_sel:6.1f}MiB) "
        f"| rat={ms_rat:7.3f}ms (K4={k4_rat:4d}, {vram_rat:6.1f}MiB) "
        f"| {speedup:5.2f}x | VRAM={vram_ratio:.2f}x | {parity_msg}",
        flush=True,
    )
    if prof_sel:
        print(_format_stage_profile("sel", prof_sel), flush=True)
    if prof_rat:
        print(_format_stage_profile("rat", prof_rat), flush=True)
    return ok


def _load_capture(
    path: str, *, m_override: int | None = None, top_k_override: int | None = None
):
    """Load a real captured tensor bundle (.pt) with auto-detected FP8/MXFP4 layout."""
    from pathlib import Path

    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported capture format in {path}: expected dict")
    q = raw.get("q", raw.get("Q"))
    k = raw.get("k", raw.get("K", raw.get("kv")))
    w = raw.get("weights", raw.get("w", raw.get("W")))
    k_scale = raw.get("k_scale", raw.get("ks", raw.get("sfk", raw.get("scales"))))
    q_scale = raw.get("q_scale", raw.get("qs", raw.get("sfq")))
    if q is None or k is None or w is None or k_scale is None:
        raise ValueError(
            f"Capture {path} missing required keys (found {list(raw.keys())})"
        )

    is_mxfp4 = q_scale is not None or q.shape[-1] == 64
    qkv_dtype = "mxfp4" if is_mxfp4 else "fp8"
    if is_mxfp4:
        if q_scale is None:
            raise ValueError(f"Capture {path} is missing MXFP4 query scales")
        q = q.contiguous().view(torch.int8)
        k = k.contiguous().view(torch.int8)
        q_scale = q_scale.contiguous().view(torch.int32).reshape(q.shape[:2])
        k_scale = k_scale.contiguous().view(torch.int32).reshape(-1)
    else:
        k_scale = k_scale.float().reshape(-1)

    m, heads = q.shape[:2]
    starts, ends = raw.get("starts"), raw.get("ends")
    if starts is None and ends is None:
        ends = torch.arange(k.shape[0] - m + 1, k.shape[0] + 1, dtype=torch.int32)
        starts = torch.zeros_like(ends)
    if starts is None or ends is None or starts.shape != (m,) or ends.shape != (m,):
        raise ValueError(
            f"Capture {path} must provide matching per-query starts and ends"
        )
    if (starts < 0).any() or (ends < starts).any() or (ends > k.shape[0]).any():
        raise ValueError(f"Capture {path} has invalid causal ranges")

    m = min(m, m_override) if m_override is not None else m
    if m <= 0:
        raise ValueError("Capture query count must be positive")
    # Discard any padding after the visible prefix, then keep its aligned suffix.
    end = int(ends[-m:].max())
    n = min(end, 1048576) // 256 * 256
    origin = end - n
    starts = (starts[-m:] - origin).clamp_min(0).to(torch.int32)
    ends = (ends[-m:] - origin).clamp_min(0).to(torch.int32)
    metadata = raw.get("metadata", {})
    top_k = top_k_override or int(
        raw.get("top_k", metadata.get("top_k", 512 if is_mxfp4 else 2048))
    )
    if starts.any() or ((ends - starts) < top_k).any():
        raise ValueError(
            f"Capture {path} needs a common key start and at least {top_k} visible keys per row"
        )

    # The wrapper validates the captured physical ends against the original-token
    # compression ratio and the phase of the last query within its key group.
    offsets = torch.arange(m - 1, -1, -1, dtype=torch.int32)
    for ratio in (1, 2, 4):
        phase = int((ends[-ratio:] == n).sum()) - 1
        context_tokens = n * ratio + phase
        if phase >= 0 and torch.equal(ends, (context_tokens - offsets) // ratio):
            break
    else:
        raise ValueError(
            f"Capture {path} does not match a supported causal compression ratio"
        )

    label = f"{Path(path).stem} {qkv_dtype.upper()} H{heads} K{top_k} M{m} N={n}"
    q = q[-m:].contiguous().cuda()
    k = k[origin:end].contiguous().cuda()
    w = w[-m:].float().contiguous().cuda()
    k_scale = k_scale[origin:end].contiguous().cuda()
    if q_scale is not None:
        q_scale = q_scale[-m:].contiguous().cuda()
    return (
        label,
        q,
        k,
        w,
        k_scale,
        q_scale,
        qkv_dtype,
        top_k,
        (starts.cuda(), ends.cuda(), context_tokens, ratio),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qkv-dtype", choices=["fp8", "mxfp4", "both"], default="both")
    parser.add_argument("--m", type=int, default=8192)
    parser.add_argument("--m-list", type=int, nargs="+", default=None)
    parser.add_argument(
        "--n-list", type=int, nargs="+", default=[131072, 524288, 1048576]
    )
    parser.add_argument("--tie-list", type=float, nargs="+", default=[0.0, 0.05, 0.20])
    parser.add_argument("--capture", type=str, nargs="+", default=None)
    parser.add_argument("--capture-top-k", type=int, default=None)
    parser.add_argument(
        "--math-mode", choices=["relu_fast", "relu_strict"], default="relu_fast"
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--sort", action="store_true")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--tol", type=float, default=0.0)
    parser.add_argument("--oracle-atol", type=float, default=1e-4)
    parser.add_argument("--oracle-rtol", type=float, default=1e-4)
    parser.add_argument("--strict-zero", action="store_true")
    parser.add_argument("--profile-stages", action="store_true")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    m_list = args.m_list if args.m_list is not None else [args.m]
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | M={m_list} | math={args.math_mode} "
        f"| det={args.deterministic} | sort={args.sort} | strict_zero={args.strict_zero}"
    )
    print("-" * 144)

    failures = 0
    if args.capture:
        for cap_path in args.capture:
            for m_val in m_list:
                label, q, k, w, k_scale, q_scale, qkv_dtype, top_k, bounds = (
                    _load_capture(
                        cap_path, m_override=m_val, top_k_override=args.capture_top_k
                    )
                )
                ok = _run_pair(
                    label,
                    q,
                    k,
                    w,
                    k_scale,
                    q_scale=q_scale,
                    qkv_dtype=qkv_dtype,
                    top_k=top_k,
                    math_mode=args.math_mode,
                    deterministic=args.deterministic,
                    sort=args.sort,
                    iters=args.iters,
                    tol=args.tol,
                    oracle_atol=args.oracle_atol,
                    oracle_rtol=args.oracle_rtol,
                    strict_zero=args.strict_zero,
                    profile_stages=args.profile_stages,
                    bounds=bounds,
                )
                if not ok:
                    failures += 1
                del q, k, w, k_scale, q_scale, bounds
                gc.collect()
                torch.cuda.empty_cache()
    else:
        dtypes = ["mxfp4", "fp8"] if args.qkv_dtype == "both" else [args.qkv_dtype]
        for qkv_dtype in dtypes:
            configs = (
                [(32, 512, args.math_mode)]
                if qkv_dtype == "mxfp4"
                else [
                    (64, 2048, args.math_mode),
                    (32, 512, args.math_mode),
                    (32, 2048, args.math_mode),
                ]
            )
            for heads, top_k, math_mode in configs:
                for m_val in m_list:
                    for n in args.n_list:
                        for tie in args.tie_list:
                            gen = torch.Generator(device="cuda").manual_seed(1234)
                            if qkv_dtype == "mxfp4":
                                q = torch.randint(
                                    0,
                                    256,
                                    (m_val, heads, 64),
                                    generator=gen,
                                    device="cuda",
                                    dtype=torch.uint8,
                                )
                                k = torch.randint(
                                    0,
                                    256,
                                    (n, 64),
                                    generator=gen,
                                    device="cuda",
                                    dtype=torch.uint8,
                                )
                                q_scale = (
                                    torch.full(
                                        (m_val, heads, 4),
                                        127,
                                        device="cuda",
                                        dtype=torch.uint8,
                                    )
                                    .view(torch.int32)
                                    .reshape(m_val, heads)
                                )
                                k_scale = (
                                    torch.full(
                                        (n, 4), 127, device="cuda", dtype=torch.uint8
                                    )
                                    .view(torch.int32)
                                    .reshape(n)
                                )
                                if tie > 0:
                                    ntie = int(n * tie)
                                    k[:ntie] = k[0:1]
                                    k_scale[:ntie] = k_scale[0]
                            else:
                                q = (
                                    torch.randn(
                                        (m_val, heads, 128),
                                        generator=gen,
                                        device="cuda",
                                    )
                                    * 0.5
                                ).to(torch.float8_e4m3fn)
                                k = (
                                    torch.randn((n, 128), generator=gen, device="cuda")
                                    * 0.5
                                ).to(torch.float8_e4m3fn)
                                q_scale = None
                                k_scale = (
                                    torch.rand(
                                        (n,),
                                        generator=gen,
                                        device="cuda",
                                        dtype=torch.float32,
                                    )
                                    * 0.5
                                    + 0.5
                                )
                                if tie > 0:
                                    ntie = int(n * tie)
                                    k[:ntie] = k[0:1]
                                    k_scale[:ntie] = k_scale[0]
                            w = (
                                torch.rand(
                                    (m_val, heads),
                                    generator=gen,
                                    device="cuda",
                                    dtype=torch.float32,
                                )
                                * 0.5
                                + 0.1
                            )
                            label = f"{qkv_dtype.upper()} H{heads} K{top_k} M{m_val} N={n // 1024}K tie={int(tie * 100)}%"
                            ok = _run_pair(
                                label,
                                q,
                                k,
                                w,
                                k_scale,
                                q_scale=q_scale,
                                qkv_dtype=qkv_dtype,
                                top_k=top_k,
                                math_mode=math_mode,
                                deterministic=args.deterministic,
                                sort=args.sort,
                                iters=args.iters,
                                tol=args.tol,
                                oracle_atol=args.oracle_atol,
                                oracle_rtol=args.oracle_rtol,
                                strict_zero=args.strict_zero,
                                profile_stages=args.profile_stages,
                            )
                            if not ok:
                                failures += 1
                            del q, k, w, k_scale, q_scale
                            gc.collect()
                            torch.cuda.empty_cache()

    if failures > 0:
        print(
            f"ERROR: {failures} benchmark point(s) failed tie-aware exactness verification."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
