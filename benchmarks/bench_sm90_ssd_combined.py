#!/usr/bin/env python3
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

"""Reproducible Hopper (SM90a) benchmark for Mamba2 SSD prefill (Issue #9563).

Benchmarks ``flashinfer.mamba.ssd_combined_fwd(..., backend="sm90_cuda")``
(or direct ``sm90_ssd_combined_fwd`` if CuTe-DSL is unavailable) against the
in-repo Triton Mamba2 SSD reference across:
  1. Issue #9563 Nemotron-3-Ultra-class shapes (H=32, G=1, D=64, N=128, T=4240/5350/6999)
  2. Nemotron TP scaling shapes (H=16/64/128)
  3. Packed varlen shapes (aligned and mid-chunk splits via ``cu_seqlens``)

Timing methodology:
  - Warm JIT cache (compilation and input allocation excluded).
  - Reports CUPTI GPU kernel time (``bench_gpu_time(..., enable_cupti=True)``)
    and CUDA Graph replay time (``bench_gpu_time(..., use_cuda_graph=True)``)
    separately, using median over repeated iterations.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from flashinfer.api_logging import ExperimentalWarning
from flashinfer.testing.utils import bench_gpu_time
from flashinfer.utils import is_sm90a_supported

BATCHED_CASES: Sequence[Tuple[str, int, int, int, int, int]] = (
    # (label, H, G, D, N, T)
    ("Issue9563-T4240", 32, 1, 64, 128, 4240),
    ("Issue9563-T5350", 32, 1, 64, 128, 5350),
    ("Issue9563-T6999", 32, 1, 64, 128, 6999),
    ("TP8-H16-T5350", 16, 1, 64, 128, 5350),
    ("TP2-H64-T4240", 64, 4, 64, 128, 4240),
    ("TP1-H128-T2048", 128, 8, 64, 128, 2048),
)

VARLEN_CASES: Sequence[Tuple[str, int, int, int, int, Tuple[int, ...]]] = (
    # (label, H, G, D, N, seq_lengths)
    ("Varlen-Aligned-T4240", 32, 1, 64, 128, (1024, 1024, 1024, 1168)),
    ("Varlen-MidChunk-T5350", 32, 1, 64, 128, (1000, 1500, 1350, 1500)),
    ("Varlen-MidChunk-T6999", 32, 1, 64, 128, (1700, 1800, 1750, 1749)),
    ("Varlen-TP2-H64-T4240", 64, 4, 64, 128, (1000, 1100, 1040, 1100)),
    ("Varlen-TP1-H128-T2048", 128, 8, 64, 128, (500, 520, 510, 518)),
)


def _load_sm90_runner():
    try:
        from flashinfer.mamba.ssd_combined import ssd_combined_fwd

        def _run(**kwargs):
            return ssd_combined_fwd(**kwargs, backend="sm90_cuda")

        return "ssd_combined_fwd(backend='sm90_cuda')", _run
    except ImportError:
        from flashinfer.experimental.sm90_ssd_combined import sm90_ssd_combined_fwd

        return "sm90_ssd_combined_fwd", sm90_ssd_combined_fwd


def _load_triton_runner():
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from tests.mamba.triton_reference.ssd_combined import (
            _mamba_chunk_scan_combined_fwd,
        )

        return _mamba_chunk_scan_combined_fwd
    except Exception as exc:
        print(
            f"Warning: could not load Triton reference ({type(exc).__name__}: {exc}). "
            "Skipping Triton comparison (pass --no-triton to silence this warning).",
            file=sys.stderr,
        )
        return None


def _make_triton_varlen_chunk_meta(
    lengths: Tuple[int, ...], chunk_size: int, dev: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build logical chunk_indices and chunk_offsets matching Triton's continuous-batching contract."""
    indices = []
    offsets = []
    pos = 0
    for length in lengths:
        if length == 0:
            continue
        end = pos + length
        cur = pos
        while cur < end:
            ch = cur // chunk_size
            indices.append(ch)
            offsets.append(cur % chunk_size)
            cur = min(end, (ch + 1) * chunk_size)
        pos = end
    return (
        torch.tensor(indices, dtype=torch.int32, device=dev),
        torch.tensor(offsets, dtype=torch.int32, device=dev),
    )


def _make_inputs(
    H: int,
    G: int,
    D: int,
    N: int,
    T: int,
    lengths: Optional[Tuple[int, ...]] = None,
    state_dtype: torch.dtype = torch.float32,
) -> Dict[str, object]:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(42)
    x = (torch.randn((1, T, H, D), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    B = (torch.randn((1, T, G, N), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
    C = (torch.randn((1, T, G, N), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
    dt = torch.randn((1, T, H), generator=gen, device=dev, dtype=torch.float32) - 1.5
    A = -(torch.rand((H,), generator=gen, device=dev, dtype=torch.float32) * 0.5 + 0.1)
    D_t = torch.randn((H,), generator=gen, device=dev).to(torch.bfloat16)
    dt_bias = torch.randn((H,), generator=gen, device=dev, dtype=torch.float32) * 0.3
    out = torch.empty_like(x)
    num_states = len(lengths) if lengths is not None else 1
    fs = torch.empty((num_states, H, D, N), dtype=state_dtype, device=dev)

    kwargs: Dict[str, object] = dict(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        D=D_t,
        dt_bias=dt_bias,
        dt_softplus=True,
        out=out,
        final_states=fs,
        state_dtype=state_dtype,
    )
    if lengths is not None:
        offsets = [0]
        seq_ids = []
        for sid, length in enumerate(lengths):
            offsets.append(offsets[-1] + length)
            seq_ids.extend([sid] * length)
        kwargs["cu_seqlens"] = torch.tensor(offsets, dtype=torch.int32, device=dev)
        kwargs["_seq_idx_for_triton"] = torch.tensor(
            [seq_ids], dtype=torch.int32, device=dev
        )
        c_idx, c_off = _make_triton_varlen_chunk_meta(lengths, 128, dev)
        kwargs["_chunk_indices_for_triton"] = c_idx
        kwargs["_chunk_offsets_for_triton"] = c_off
    return kwargs


def _bench_pair(
    fn, dry_run_iters: int, repeat_iters: int, cold_l2_cache: bool = False
) -> Tuple[float, float]:
    cupti_ms = bench_gpu_time(
        fn,
        dry_run_iters=dry_run_iters,
        repeat_iters=repeat_iters,
        enable_cupti=True,
        cold_l2_cache=cold_l2_cache,
    )
    graph_ms = bench_gpu_time(
        fn,
        dry_run_iters=dry_run_iters,
        repeat_iters=repeat_iters,
        use_cuda_graph=True,
        cold_l2_cache=cold_l2_cache,
    )
    return float(np.median(cupti_ms)) * 1000.0, float(np.median(graph_ms)) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark experimental SM90 Mamba2 SSD prefill backend."
    )
    parser.add_argument("--dry-run-iters", type=int, default=10)
    parser.add_argument("--repeat-iters", type=int, default=50)
    parser.add_argument(
        "--state-dtype",
        choices=("fp32", "bf16", "fp16"),
        default="fp32",
    )
    parser.add_argument(
        "--no-triton",
        action="store_true",
        help="Skip live Triton reference comparison.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print per-kernel CUDA profiler table on H=32, T=5350.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available() or not is_sm90a_supported(torch.device("cuda")):
        raise SystemExit(
            "This benchmark requires an NVIDIA Hopper (SM90a, CUDA >= 12.3) GPU."
        )

    state_dtype_map = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    state_dtype = state_dtype_map[args.state_dtype]

    entry_name, sm90_fn = _load_sm90_runner()
    triton_fn = None if args.no_triton else _load_triton_runner()
    has_cupti = importlib.util.find_spec("cupti") is not None
    eager_timer = "CUPTI" if has_cupti else "Event"

    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"GPU: {gpu_name} | CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}"
    )
    print(
        f"Entry: {entry_name} | state_dtype={args.state_dtype} | "
        f"eager_timer={eager_timer} | warm cache, "
        f"dry_run={args.dry_run_iters}, repeat={args.repeat_iters}\n"
    )

    warnings.simplefilter("ignore", ExperimentalWarning)

    # Warm up JIT once before timing (excluded from all measurements).
    warm = _make_inputs(8, 1, 64, 128, 256, state_dtype=state_dtype)
    sm90_fn(**warm)
    torch.cuda.synchronize()

    eager_col = f"SM90 {eager_timer} (us)"
    header = (
        f"{'Case':<24s} {'H':>3s} {'G':>2s} {'T':>5s} | "
        f"{eager_col:>15s} | {'SM90 Graph (us)':>15s} | "
        f"{'Triton (us) [mode]':>21s} | {'Speedup':>8s}"
    )
    print(header)
    print("-" * len(header))

    def _run_case(
        label: str,
        H: int,
        G: int,
        D: int,
        N: int,
        T: int,
        lengths: Optional[Tuple[int, ...]] = None,
    ) -> None:
        raw = _make_inputs(H, G, D, N, T, lengths=lengths, state_dtype=state_dtype)
        seq_idx_triton = raw.pop("_seq_idx_for_triton", None)
        chunk_indices_triton = raw.pop("_chunk_indices_for_triton", None)
        chunk_offsets_triton = raw.pop("_chunk_offsets_for_triton", None)

        sm90_eager_us, sm90_graph_us = _bench_pair(
            lambda: sm90_fn(**raw),
            args.dry_run_iters,
            args.repeat_iters,
        )

        triton_s = f"{'—':>21s}"
        speedup_s = f"{'—':>8s}"
        if triton_fn is not None:
            triton_kwargs = dict(
                x=raw["x"],
                dt=raw["dt"],
                A=raw["A"],
                B=raw["B"],
                C=raw["C"],
                chunk_size=128,
                D=raw["D"],
                dt_bias=raw["dt_bias"],
                dt_softplus=True,
                state_dtype=state_dtype,
                out=raw["out"],
            )
            if seq_idx_triton is not None:
                triton_kwargs["seq_idx"] = seq_idx_triton
                triton_kwargs["cu_seqlens"] = raw["cu_seqlens"]
                triton_kwargs["chunk_indices"] = chunk_indices_triton
                triton_kwargs["chunk_offsets"] = chunk_offsets_triton
            try:
                triton_ms = bench_gpu_time(
                    lambda: triton_fn(**triton_kwargs),
                    dry_run_iters=args.dry_run_iters,
                    repeat_iters=args.repeat_iters,
                    use_cuda_graph=True,
                    cold_l2_cache=False,
                )
                triton_us = float(np.median(triton_ms)) * 1000.0
                triton_s = f"{triton_us:12.2f} [Graph] "
                speedup_s = f"{triton_us / sm90_graph_us:7.2f}x"
            except Exception:
                triton_ms = bench_gpu_time(
                    lambda: triton_fn(**triton_kwargs),
                    dry_run_iters=args.dry_run_iters,
                    repeat_iters=args.repeat_iters,
                    enable_cupti=True,
                    cold_l2_cache=False,
                )
                triton_us = float(np.median(triton_ms)) * 1000.0
                triton_s = f"{triton_us:12.2f} [{eager_timer:<5s}] "
                speedup_s = f"{triton_us / sm90_eager_us:7.2f}x"

        print(
            f"{label:<24s} {H:3d} {G:2d} {T:5d} | "
            f"{sm90_eager_us:15.2f} | {sm90_graph_us:15.2f} | "
            f"{triton_s} | {speedup_s}"
        )

    for label, H, G, D, N, T in BATCHED_CASES:
        _run_case(label, H, G, D, N, T)

    print("-" * len(header))
    for label, H, G, D, N, lengths in VARLEN_CASES:
        _run_case(label, H, G, D, N, sum(lengths), lengths=lengths)

    if args.profile:
        print("\n--- Per-Kernel CUDA Breakdown (H=32, G=1, D=64, N=128, T=5350) ---")
        inp = _make_inputs(32, 1, 64, 128, 5350, state_dtype=state_dtype)
        for _ in range(5):
            sm90_fn(**inp)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(20):
                sm90_fn(**inp)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))


if __name__ == "__main__":
    main()
