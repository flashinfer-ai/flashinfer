# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Real two-rank CPU collectives around SM100 MegaMoE sampled_reference failures."""

from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _make_dummy_buffer(rank: int, world_size: int, *, with_shared: bool = False):
    import torch

    hidden = 8
    num_tokens = 10
    shared_expert = SimpleNamespace(kind="nvfp4") if with_shared else None
    cfg = SimpleNamespace(
        rank=rank,
        world_size=world_size,
        experts_per_rank=2,
        quant_kind="nvfp4",
        combine_dtype="bf16",
        gate_up_clamp=None,
        batch_invariant=False,
        apply_routing_weights_before_fc2=False,
        situ_beta=None,
        situ_linear_beta=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        shared_expert=shared_expert,
    )
    l1 = (
        torch.zeros((2, 16, hidden), dtype=torch.uint8),
        torch.zeros((2, 4), dtype=torch.uint8),
    )
    l2 = (
        torch.zeros((2, hidden, 16), dtype=torch.uint8),
        torch.zeros((2, 4), dtype=torch.uint8),
    )
    buf = SimpleNamespace(
        config=cfg,
        x=torch.zeros((num_tokens, hidden), dtype=torch.uint8),
        x_sf=torch.zeros((num_tokens, 2), dtype=torch.uint8),
        topk_idx=torch.zeros((num_tokens, 2), dtype=torch.int32),
        topk_weights=torch.ones((num_tokens, 2), dtype=torch.float32),
        shared_x=torch.zeros((num_tokens, hidden), dtype=torch.uint8),
        shared_x_sf_linear=torch.zeros((num_tokens, 2), dtype=torch.uint8),
        _shared_weights=(l1, l2),
    )
    return buf, l1, l2, num_tokens, hidden


def _rank_worker(rank: int, directory: str) -> None:
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import correctness

    out_dir = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=(out_dir / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    records = []
    try:
        for mode in (
            "routed_source0_fail",
            "routed_source1_fail",
            "shared_fail",
            "healthy",
        ):
            with_shared = mode in ("shared_fail", "healthy")
            buf, l1, l2, num_tokens, hidden = _make_dummy_buffer(
                rank, 2, with_shared=with_shared
            )
            calls = 0

            def fake_ref(x, *_args, **_kwargs):
                nonlocal calls
                call_idx = calls
                calls += 1
                rows = x.shape[0]
                if mode == "routed_source0_fail" and call_idx == 0 and rank == 1:
                    raise KeyError("getpwuid(): uid not found: 10001")
                if mode == "routed_source1_fail" and call_idx == 1 and rank == 1:
                    raise RuntimeError("injected rank-1 routed failure")
                if mode == "shared_fail" and call_idx == 2 and rank == 1:
                    raise RuntimeError("injected rank-1 shared failure")
                val = 0.5 if call_idx == 2 else float(rank + 1)
                return torch.full((rows, hidden), val, dtype=torch.float32)

            err_msg = None
            cause_type = None
            expected_sum = None
            with patch.object(
                correctness, "compute_megamoe_reference_block_scaled", fake_ref
            ):
                try:
                    indices, expected = correctness.sampled_reference(
                        buf, l1, l2, num_tokens, sample_size=5
                    )
                    assert indices.tolist() == [0, 2, 4, 6, 9]
                    assert expected.shape == (5, hidden)
                    assert expected.dtype == torch.bfloat16
                    expected_sum = float(expected.float().mean().item())
                except RuntimeError as exc:
                    err_msg = str(exc)
                    if exc.__cause__ is not None:
                        cause_type = type(exc.__cause__).__name__

            rec = {
                "mode": mode,
                "error": err_msg,
                "cause": cause_type,
                "mean": expected_sum,
            }
            peers = [None, None]
            dist.all_gather_object(peers, rec)
            assert [p["error"] for p in peers] == [err_msg, err_msg]
            if mode == "healthy":
                assert err_msg is None
                assert cause_type is None
                assert expected_sum == pytest.approx(3.5)
            else:
                assert err_msg is not None
                assert "MegaMoE sampled reference failed on EP ranks" in err_msg
                assert "rank 1:" in err_msg
                if rank == 1:
                    expected_cause = (
                        "KeyError" if mode == "routed_source0_fail" else "RuntimeError"
                    )
                    assert cause_type == expected_cause
                else:
                    assert cause_type is None
            records.append(rec)
        (out_dir / f"rank-{rank}.json").write_text(json.dumps(records, indent=2))
    finally:
        dist.destroy_process_group()


def test_two_rank_sampled_reference_rank_local_failure_does_not_hang(tmp_path):
    """A rank-local exception in sampled_reference must fail all EP ranks cleanly."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("requires the CPU Gloo process-group backend")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1")
    environment.pop("MEGA_NO_DIST", None)
    completed = subprocess.run(
        [sys.executable, __file__, "--worker", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[3],
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    for rank in (0, 1):
        results = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert len(results) == 4


if __name__ == "__main__":
    import torch.multiprocessing as mp

    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("use pytest or --worker DIRECTORY")
    mp.spawn(_rank_worker, args=(sys.argv[2],), nprocs=2, join=True)
