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

"""Benchmark for flashinfer.sparse.qsa_sparse_paged_attention (NVFP4 prefill).

Measures end-to-end operator latency (including workspace allocation and
materialization) using FlashInfer's bench_gpu_time with L2 cache flush, plus
peak transient scratch allocation and active dispatch path.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

import flashinfer
from flashinfer.sparse import qsa_sparse_paged_attention
from flashinfer.testing.utils import bench_gpu_time


HEAD_DIM = 256
WIDTH = 2051


def _cupti_available() -> bool:
    try:
        from importlib.metadata import version as importlib_metadata_version
        from cupti import cupti  # noqa: F401

        return int(importlib_metadata_version("cupti-python").split(".")[0]) >= 13
    except Exception:
        return False


def _make_nvfp4_cache(
    num_blocks: int,
    page_size: int,
    num_kv_heads: int,
    layout: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    slots = num_blocks * page_size
    k_raw = torch.randn(
        slots,
        num_kv_heads,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    v_raw = (
        torch.randn(
            slots,
            num_kv_heads,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * 1.5
    )
    k_scale = float(k_raw.abs().max().item() / (6.0 * 448.0))
    v_scale = float(v_raw.abs().max().item() / (6.0 * 448.0))
    row_bytes = HEAD_DIM // 2 + HEAD_DIM // 16
    if layout == "NHD_INTERLEAVED":
        buf = torch.empty(
            num_blocks,
            page_size,
            num_kv_heads,
            2 * row_bytes,
            dtype=torch.uint8,
            device="cuda",
        )
        k_full, v_full = buf.split(row_bytes, dim=-1)
        k_data = k_full[..., : HEAD_DIM // 2]
        v_data = v_full[..., : HEAD_DIM // 2]
        k_sf = k_full[..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
        v_sf = v_full[..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            k_raw,
            v_raw,
            torch.arange(slots, device="cuda"),
            (k_data, v_data),
            (k_sf, v_sf),
            k_scale,
            v_scale,
            kv_layout="NHD",
        )
        return k_data, v_data, k_sf, v_sf, k_scale, v_scale
    dims = (num_kv_heads, page_size) if layout == "HND" else (page_size, num_kv_heads)
    buf = torch.empty(num_blocks, 2, *dims, row_bytes, dtype=torch.uint8, device="cuda")
    k_data = buf[:, 0, ..., : HEAD_DIM // 2]
    v_data = buf[:, 1, ..., : HEAD_DIM // 2]
    k_sf = buf[:, 0, ..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
    v_sf = buf[:, 1, ..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k_raw,
        v_raw,
        torch.arange(slots, device="cuda"),
        (k_data, v_data),
        (k_sf, v_sf),
        k_scale,
        v_scale,
        kv_layout=layout,
    )
    if layout == "HND":
        k_data, v_data = k_data.transpose(1, 2), v_data.transpose(1, 2)
        k_sf, v_sf = k_sf.transpose(1, 2), v_sf.transpose(1, 2)
    return k_data, v_data, k_sf, v_sf, k_scale, v_scale


def _make_indices(
    num_rows: int,
    seq_len: int,
    num_requests: int,
    pattern: str,
    group8_overlap: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows_per_req = (num_rows + num_requests - 1) // num_requests
    token_to_req = (
        torch.arange(num_rows, dtype=torch.int32, device="cuda") // rows_per_req
    ).clamp(max=num_requests - 1)
    row_in_req = (
        torch.arange(num_rows, dtype=torch.int32, device="cuda")
        - token_to_req * rows_per_req
    )
    indices = torch.full((num_rows, WIDTH + 1), -1, dtype=torch.int32, device="cuda")
    cr = 4
    blk_budget = WIDTH // cr

    if pattern == "causal_triangle":
        pos = row_in_req.clamp(max=seq_len - 1)
        counts = (pos + 1).clamp(max=WIDTH)
        cols = torch.arange(WIDTH, dtype=torch.int32, device="cuda")[None, :]
        indices[:, :WIDTH] = torch.where(cols < counts[:, None], cols, -1)
        indices[:, -1] = counts
        return indices, token_to_req

    if pattern == "random":
        valid_w = min(WIDTH, seq_len)
        toks = torch.randint(
            0,
            seq_len,
            (num_rows, valid_w),
            dtype=torch.int32,
            device="cuda",
            generator=gen,
        )
        toks, _ = toks.sort(dim=-1)
        indices[:, :valid_w] = toks
        indices[:, -1] = valid_w
        return indices, token_to_req

    num_qsa_blocks = max(seq_len // cr, 1)
    shared_frac = max(0.0, min(0.95, (1.0 - group8_overlap) * (8.0 / 7.0)))
    n_shared = int(round(blk_budget * shared_frac))
    n_unique = blk_budget - n_shared
    num_groups = (num_rows + 7) // 8
    shared_blks = torch.randint(
        0,
        num_qsa_blocks,
        (num_groups, n_shared),
        dtype=torch.int32,
        device="cuda",
        generator=gen,
    ).repeat_interleave(8, dim=0)[:num_rows]
    if n_unique > 0:
        uniq_blks = torch.randint(
            0,
            num_qsa_blocks,
            (num_rows, n_unique),
            dtype=torch.int32,
            device="cuda",
            generator=gen,
        )
        all_blks = torch.cat([shared_blks, uniq_blks], dim=-1)
    else:
        all_blks = shared_blks
    all_blks, _ = all_blks.sort(dim=-1)
    expanded = (
        (
            all_blks[:, :, None] * cr
            + torch.arange(cr, dtype=torch.int32, device="cuda")[None, None, :]
        )
        .reshape(num_rows, blk_budget * cr)
        .clamp(max=seq_len - 1)
    )

    tail = WIDTH - blk_budget * cr
    if pattern == "causal_plus_sparse":
        pos = row_in_req.clamp(max=seq_len - 1)
        counts = (pos + 1).clamp(max=WIDTH)
        cols = torch.arange(WIDTH, dtype=torch.int32, device="cuda")[None, :]
        sparse_full = torch.empty((num_rows, WIDTH), dtype=torch.int32, device="cuda")
        sparse_full[:, : blk_budget * cr] = expanded % (pos + 1).clamp(min=1)[:, None]
        if tail > 0:
            sparse_full[:, blk_budget * cr :] = (
                pos[:, None]
                - torch.arange(tail, dtype=torch.int32, device="cuda")[None, :]
            ).clamp(min=0)
        dense_mask = (pos + 1) <= WIDTH
        dense_row = torch.where(cols < counts[:, None], cols, -1)
        indices[:, :WIDTH] = torch.where(dense_mask[:, None], dense_row, sparse_full)
        indices[:, -1] = counts
    else:
        valid_w = min(WIDTH, seq_len)
        indices[:, : blk_budget * cr] = expanded[:, : min(valid_w, blk_budget * cr)]
        if tail > 0 and valid_w > blk_budget * cr:
            indices[:, blk_budget * cr : valid_w] = torch.randint(
                0,
                seq_len,
                (num_rows, valid_w - blk_budget * cr),
                dtype=torch.int32,
                device="cuda",
                generator=gen,
            )
        indices[:, -1] = valid_w
    return indices, token_to_req


DEFAULT_CASES: list[dict[str, Any]] = [
    # In-domain Qwen4 TP1 (G=8) prefill shapes
    dict(
        id="chunk0_8192_nhd_ps2112",
        rows=8192,
        qo=16,
        kv=2,
        ps=2112,
        seq=8192,
        reqs=1,
        layout="NHD_INTERLEAVED",
        pattern="causal_plus_sparse",
        overlap=0.36,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="deep32k_8192_nhd_ps2112",
        rows=8192,
        qo=16,
        kv=2,
        ps=2112,
        seq=32768,
        reqs=1,
        layout="NHD_INTERLEAVED",
        pattern="deep_sparse",
        overlap=0.55,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="deep64k_8192_nhd_ps2112",
        rows=8192,
        qo=16,
        kv=2,
        ps=2112,
        seq=65536,
        reqs=1,
        layout="NHD_INTERLEAVED",
        pattern="deep_sparse",
        overlap=0.55,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="pool128_32k_8192_nhd",
        rows=8192,
        qo=16,
        kv=2,
        ps=2112,
        seq=32768,
        reqs=1,
        layout="NHD_INTERLEAVED",
        pattern="deep_sparse",
        overlap=0.55,
        pool_blocks=128,
        prefill=True,
    ),
    dict(
        id="batch4_1k_4096_nhd",
        rows=4096,
        qo=16,
        kv=2,
        ps=2112,
        seq=1024,
        reqs=4,
        layout="NHD_INTERLEAVED",
        pattern="causal_triangle",
        overlap=0.13,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="random_8192_nhd_ps64",
        rows=8192,
        qo=16,
        kv=2,
        ps=64,
        seq=32768,
        reqs=2,
        layout="NHD",
        pattern="random",
        overlap=1.0,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="hnd_4096_ps32_scaled",
        rows=4096,
        qo=16,
        kv=2,
        ps=32,
        seq=32768,
        reqs=2,
        layout="HND",
        pattern="deep_sparse",
        overlap=0.50,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="small_512_nhd_ps2112",
        rows=512,
        qo=16,
        kv=2,
        ps=2112,
        seq=8192,
        reqs=2,
        layout="NHD_INTERLEAVED",
        pattern="deep_sparse",
        overlap=0.40,
        pool_blocks=None,
        prefill=True,
    ),
    # Fallback cases (outside fast-path domain)
    dict(
        id="fallback_128k_cap",
        rows=8192,
        qo=16,
        kv=2,
        ps=2112,
        seq=131072,
        reqs=1,
        layout="NHD_INTERLEAVED",
        pattern="deep_sparse",
        overlap=0.58,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="fallback_gqa12_2048",
        rows=2048,
        qo=24,
        kv=2,
        ps=16,
        seq=32768,
        reqs=2,
        layout="NHD",
        pattern="deep_sparse",
        overlap=0.45,
        pool_blocks=None,
        prefill=True,
    ),
    dict(
        id="fallback_decode_64",
        rows=64,
        qo=16,
        kv=2,
        ps=2112,
        seq=32768,
        reqs=64,
        layout="NHD_INTERLEAVED",
        pattern="deep_sparse",
        overlap=0.90,
        pool_blocks=None,
        prefill=False,
    ),
]


def _run_one_case(
    idx: int,
    cfg: dict[str, Any],
    warmup_ms: int,
    measure_ms: int,
    use_cupti: bool,
) -> dict[str, Any]:
    seed = 4200 + idx * 31
    tw = math.ceil(cfg["seq"] / cfg["ps"])
    nb = cfg["pool_blocks"] if cfg["pool_blocks"] is not None else cfg["reqs"] * tw + 4
    k_c, v_c, k_sf, v_sf, k_scale, v_scale = _make_nvfp4_cache(
        nb, cfg["ps"], cfg["kv"], cfg["layout"], seed
    )
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    q = torch.randn(
        cfg["rows"],
        cfg["qo"],
        HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=g,
    )
    gate = torch.randn_like(q)
    out = torch.empty_like(q)
    bt = (
        torch.randperm(nb, device="cuda", generator=g)[: cfg["reqs"] * tw]
        .view(cfg["reqs"], tw)
        .int()
    )
    indices, t2r = _make_indices(
        cfg["rows"],
        cfg["seq"],
        cfg["reqs"],
        cfg["pattern"],
        cfg["overlap"],
        seed + 2,
    )

    def fn() -> torch.Tensor:
        return qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            indices,
            bt,
            t2r,
            cfg["prefill"],
            out,
            k_scale,
            v_scale,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )

    # Warmup and detect dispatch path plus transient scratch bytes.
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    knames = [
        e.key
        for e in prof.events()
        if getattr(e, "device_type", None) == torch.profiler.DeviceType.CUDA
    ]
    dispatch = (
        "sm90_nvfp4_prefill"
        if any("qsa_sparse_paged_sm90" in k for k in knames)
        else "default_generic"
    )

    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    scratch_mib = max(0, torch.cuda.max_memory_allocated() - base_alloc) / (1024 * 1024)

    event_times_ms = bench_gpu_time(
        fn,
        dry_run_time_ms=warmup_ms,
        repeat_time_ms=measure_ms,
        cold_l2_cache=True,
        enable_cupti=False,
    )
    event_med_ms = float(np.median(event_times_ms))

    cupti_med_ms: float | None = None
    cupti_samples = 0
    if use_cupti and _cupti_available():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cupti_times_ms = bench_gpu_time(
                fn,
                dry_run_time_ms=warmup_ms,
                repeat_time_ms=measure_ms,
                cold_l2_cache=True,
                enable_cupti=True,
            )
        fell_back = any(
            "falling back to cuda events" in str(w.message).lower() for w in caught
        )
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        if not fell_back:
            cupti_med_ms = round(float(np.median(cupti_times_ms)), 4)
            cupti_samples = len(cupti_times_ms)

    return {
        "id": cfg["id"],
        "rows": cfg["rows"],
        "qo": cfg["qo"],
        "kv": cfg["kv"],
        "page_size": cfg["ps"],
        "seq_len": cfg["seq"],
        "reqs": cfg["reqs"],
        "layout": cfg["layout"],
        "prefill": cfg["prefill"],
        "dispatch": dispatch,
        "cuda_event_ms": round(event_med_ms, 4),
        "cupti_gpu_ms": cupti_med_ms,
        "scratch_mib": round(scratch_mib, 2),
        "event_samples": len(event_times_ms),
        "cupti_samples": cupti_samples,
    }


def run_benchmark(
    warmup_ms: int,
    measure_ms: int,
    disable_fast_path: bool,
    use_cupti: bool,
) -> dict[str, Any]:
    prev_env = os.environ.get("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL")
    if disable_fast_path:
        os.environ["FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL"] = "1"
    elif "FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL" in os.environ:
        del os.environ["FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL"]

    cupti_enabled = use_cupti and _cupti_available()
    if use_cupti and not cupti_enabled:
        warnings.warn(
            "cupti-python >= 13 is unavailable; omitting CUPTI measurements and "
            "reporting only CUDA event timings.",
            stacklevel=2,
        )

    rows_out: list[dict[str, Any]] = []
    try:
        for idx, cfg in enumerate(DEFAULT_CASES):
            rec = _run_one_case(idx, cfg, warmup_ms, measure_ms, cupti_enabled)
            rows_out.append(rec)
            cupti_str = (
                f"{rec['cupti_gpu_ms']:7.4f} ms"
                if rec["cupti_gpu_ms"] is not None
                else "    n/a   "
            )
            print(
                f"  {rec['id']:26s} | event={rec['cuda_event_ms']:7.4f} ms | "
                f"cupti={cupti_str} | dispatch={rec['dispatch']:18s} | "
                f"scratch={rec['scratch_mib']:6.2f} MiB",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        if prev_env is None:
            os.environ.pop("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", None)
        else:
            os.environ["FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL"] = prev_env

    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "disable_fast_path": disable_fast_path,
        "use_cupti": any(rec["cupti_samples"] > 0 for rec in rows_out)
        if rows_out
        else cupti_enabled,
        "cases": rows_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-ms", type=int, default=100)
    parser.add_argument("--measure-ms", type=int, default=400)
    parser.add_argument("--disable-fast-path", action="store_true")
    parser.add_argument("--no-cupti", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_benchmark(
        args.warmup_ms,
        args.measure_ms,
        args.disable_fast_path,
        use_cupti=not args.no_cupti,
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
