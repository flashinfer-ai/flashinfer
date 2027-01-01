# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke test of benchmarks/bench_gdp_conv_replay.py (few iterations; skipped without CUPTI's Python bindings)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def _capability():
    """flashinfer.utils.get_compute_capability (torch's query if flashinfer is not installed)."""
    try:
        from flashinfer.utils import get_compute_capability
    except ImportError:
        return torch.cuda.get_device_capability()
    return get_compute_capability(torch.device("cuda"))


pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or _capability() not in ((10, 0), (10, 3)),
        reason="needs an sm_100 / sm_103 GPU",
    ),
    pytest.mark.skipif(
        importlib.util.find_spec("cupti") is None, reason="needs cupti-python"
    ),
]
BENCH = Path(__file__).resolve().parents[3] / "benchmarks/bench_gdp_conv_replay.py"


def _bench():
    spec = importlib.util.spec_from_file_location("bench_gdp_conv_replay", BENCH)
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)
    return bench


def test_benchmark_runs():
    bench = _bench()
    timers = ["cupti"] + (["flashinfer"] if bench.have_flashinfer_timer() else [])
    for timer in timers:
        records = bench.main(
            ["--T", "8", "--batches", "1", "16", "--iters", "10", "--timer", timer]
        )
        assert [(r["T"], r["B"]) for r in records] == [(8, 1), (8, 16)]
        assert all(r["timer"] == timer for r in records)
        # layer = in_proj GEMM + op: more than either part alone
        assert all(
            r["layer_us"] > r["op_us"] > 0 and r["layer_us"] > r["gemm_us"] > 0
            for r in records
        )
    assert all(
        r["plan"]["gated_norm"] for r in records
    )  # the gated norm is on by default
    assert all(
        r["inproj"].split()[0] in ("nvfp4", "bf16") for r in records
    )  # NVFP4 by default, BF16 if it cannot run
    separate = bench.main(
        [
            "--T",
            "4",
            "--batches",
            "16",
            "--iters",
            "10",
            "--fused",
            "off",
            "--timer",
            "cupti",
            "--no-gated-norm",
            "--inproj",
            "bf16",
        ]
    )
    assert separate[0]["path"] == "separate" and not separate[0]["plan"]["fused"]
    assert not separate[0]["plan"]["gated_norm"] and separate[0]["inproj"] == "bf16"
    fp8 = bench.main(
        [
            "--T",
            "2",
            "--batches",
            "16",
            "--iters",
            "10",
            "--timer",
            "cupti",
            "--state-dtype",
            "fp8",
        ]
    )
    assert fp8[0]["state_dtype"] == "fp8" and fp8[0]["layer_us"] > fp8[0]["op_us"] > 0


@pytest.mark.skipif(
    importlib.util.find_spec("flashinfer") is None, reason="--baseline needs flashinfer"
)
@pytest.mark.parametrize("baseline", ["cake", "cake-snapshots", "cake-verify"])
def test_benchmark_baseline(baseline):
    """--baseline: the conv + cake_gated_delta_product_mtp arms at T1 (one conv launch) and T2 (one per block);
    cake-verify (with the gated norm): snapshots at T2, in place at T1, plus the standalone norm arm."""
    pytest.importorskip("flashinfer.mamba")
    bench = _bench()
    try:
        records = bench.main(
            [
                "--T",
                "2",
                "1",
                "--batches",
                "4",
                "--heads",
                "4",
                "--iters",
                "8",
                "--draws",
                "2",
                *([] if baseline == "cake-verify" else ["--no-gated-norm"]),
                "--inproj",
                "bf16",
                "--timer",
                "cupti",
                "--baseline",
                baseline,
            ]
        )
    except RuntimeError as e:
        # FlashInfer JIT-builds the baseline ops (causal_conv1d_update, cake) unless they are prebuilt; without a CUDA
        # toolkit its build raises this (flashinfer.jit.cpp_ext.get_cuda_path).
        if "Could not find nvcc" not in str(e):
            raise
        pytest.skip(
            f"the baseline ops need a JIT build and no CUDA toolkit was found ({e})"
        )
    assert [(r["T"], r["B"]) for r in records] == [(2, 4), (1, 4)]
    for r in records:
        assert (
            r["baseline"] == baseline
            and r["baseline_includes"] == bench.BASELINE_NOTE[baseline]
        )
        assert (
            r["baseline_us"] > 0
            and r["baseline_conv_us"] > 0
            and r["baseline_cake_us"] > 0
        )
        assert r["speedup"] == pytest.approx(r["baseline_us"] / r["op_us"])
        assert r["baseline_snapshots"] == (
            baseline == "cake-snapshots" or (baseline == "cake-verify" and r["T"] > 1)
        )
        assert ("baseline_norm_us" in r) == (baseline == "cake-verify") and r.get(
            "baseline_norm_us", 1
        ) > 0
        assert bool(r["plan"]["gated_norm"]) == (baseline == "cake-verify")
