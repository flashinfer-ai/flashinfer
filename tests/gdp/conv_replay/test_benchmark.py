# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke test of benchmarks/bench_gdp_conv_replay.py (few iterations; skipped without CUPTI's Python bindings)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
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
