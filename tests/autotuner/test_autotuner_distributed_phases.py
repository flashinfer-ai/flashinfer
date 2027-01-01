# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Gloo processes must reject incompatible plans before timing reduces."""

from pathlib import Path
import sys

import pytest

from tests.autotuner.distributed_utils import run_rank_workers


_WORKER = r"""
import datetime, os
import torch
import torch.distributed as dist
import flashinfer.autotuner.autotuner as impl
from flashinfer.autotune_cache import autotune_v2
from flashinfer.autotuner import AutoTuner, DynamicTensorSpec, TunableRunner, TuningConfig, autotune, set_autotune_process_group
from flashinfer.autotuner.autotuner import _TuningGroupError, is_in_profile_measurement

_CANONICAL = {
    0: (60, 13, 16, 1, 0, 0, 0, 0, 0, 41943040),
    1: (60, 15, 17, 2, 1, 1, 0, 0, 0, 41943040),
}
def descriptor(identity, process_tag):
    return (identity, process_tag, 0, 0, 0, 0, 0, 0)


rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
dist.init_process_group("gloo", init_method="file://" + os.environ["STORE"],
    rank=rank, world_size=world, timeout=datetime.timedelta(seconds=25))
torch.cuda.is_current_stream_capturing = lambda: False
torch.cuda.empty_cache = lambda: None
set_autotune_process_group(dist.group.WORLD)
config = TuningConfig(use_cold_l2_cache=False)
calls = []
case = ""
class BrokenIterable:
    def __iter__(self):
        raise RuntimeError("invalid tactic iterator")

class Inner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [] if case == "nested_empty" and rank == 1 else [0, 1]
    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]

class Runner(Inner):
    def get_cache_key_extras(self, inputs):
        return (rank,)
    def get_valid_tactics(self, inputs, profile):
        if case in ("nested_same", "nested_empty") or (case == "nested_different" and rank == 1):
            AutoTuner.get().rank_tactics("inner", [Inner()], config, inputs, k=2)
        if case in ("opaque_identity", "opaque_mismatch") and (case == "opaque_identity" or rank == 0):
            return [descriptor(t, os.getpid()) for t in (0, 1)]
        if case == "opaque_mismatch" and rank == 1:
            return [descriptor(1 if t == 0 else t, os.getpid()) for t in (0, 1)]
        if case == "opaque_order":
            return [descriptor(t, os.getpid()) for t in ((1, 0) if rank else (0, 1))]
        if case == "opaque_duplicate" and rank == 1:
            return [descriptor(0, os.getpid()), descriptor(0, os.getpid() + 1)]
        if case == "opaque_ranking" and rank == 1:
            return [descriptor(t, os.getpid()) for t in (1, 0)]
        if case == "opaque_cache_mismatch":
            return [descriptor(1 if rank else 0, os.getpid())]
        if case == "opaque_cache":
            return [descriptor(0, os.getpid())]
        if rank == 1:
            if case in ("candidates", "ranking_candidates"):
                return [0]
            if case == "candidate_order":
                return [1, 0]
            if case == "empty_candidates":
                return []
            if case == "candidate_error":
                raise ValueError("candidate discovery failed")
            if case == "candidate_encoding":
                return [object()]
            if case == "candidate_iterator":
                return [BrokenIterable()]
        return [0, 1]
    def get_tactic_identity(self, inputs, tactic):
        if case.startswith("opaque_") and tactic != -1:
            if case == "opaque_duplicate" and is_in_profile_measurement():
                return ("cublasLt", (tactic[0], tactic[1]))
            return ("cublasLt", _CANONICAL[tactic[0]])
        return tactic
    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        if rank == 1 and do_preparation and case in ("prepare_error", "ranking_prepare_error"):
            raise ValueError("runner preparation failed")
        return inputs[0]

class Other(Runner):
    pass

def profile(self, runner, inputs, tactic, config, **kwargs):
    calls.append((type(runner).__name__, tactic))
    elapsed = torch.tensor([1.0 + abs(tactic) if isinstance(tactic, int) else 1.0 + tactic[0]], dtype=torch.float64)
    dist.all_reduce(elapsed)
    return elapsed.item() / world

AutoTuner._profile_single_kernel = profile
original_prepare = AutoTuner._prepare_input_tensors
original_profiles = AutoTuner._generate_optimization_profiles

def prepare(self, *args, **kwargs):
    if rank == 1 and case in ("input_error", "ranking_input_error"):
        raise ValueError("input preparation failed")
    return original_prepare(self, *args, **kwargs)

def profiles(self, *args, **kwargs):
    if rank == 1 and case == "profile_error":
        raise ValueError("profile generation failed")
    result = original_profiles(self, *args, **kwargs)
    if rank == 1 and case == "profiles":
        return result + result
    if rank == 1 and case == "ranking_profile_error":
        return []
    return result

AutoTuner._prepare_input_tensors = prepare
AutoTuner._generate_optimization_profiles = profiles
cases = ["op", "runner_order", "skip", "profiles", "profile_error", "policy",
         "candidates", "candidate_order", "empty_candidates", "candidate_error",
         "candidate_encoding", "input_error", "prepare_error", "nested_different",
         "ranking_candidates", "ranking_input_error", "ranking_prepare_error",
         "ranking_profile_error", "candidate_iterator", "nested_empty", "ranking_k",
         "method", "local_shapes", "nested_same", "all_skip",
         "opaque_identity", "opaque_mismatch", "opaque_order", "opaque_duplicate",
        "opaque_ranking", "opaque_cache", "opaque_cache_mismatch"]
try:
    for case in cases:
        tuner = AutoTuner()
        AutoTuner._instance = tuner
        calls.clear()
        inputs = [torch.ones(2 + rank, 4)]
        runners = [Runner()]
        op = "op_other" if case == "op" and rank == 1 else "op"
        if case == "runner_order":
            runners = [Runner(), Other()] if rank == 0 else [Other(), Runner()]
        cfg = TuningConfig(use_cuda_graph=case == "policy" and rank == 1, use_cold_l2_cache=False)
        skipped = {op} if case == "all_skip" or (case == "skip" and rank == 1) else set()
        expected_failure = case not in ("local_shapes", "nested_same", "all_skip", "opaque_identity", "opaque_cache")

        failed = False
        try:
            with autotune(True, skip_ops=skipped):
                if case.startswith("ranking_") or case == "opaque_ranking" or (case == "method" and rank == 1):
                    tuner.rank_tactics(op, runners, cfg, inputs, k=1 if case == "ranking_k" and rank == 1 else 2)
                else:
                    _, tactic = tuner.choose_one(op, runners, cfg, inputs)
                    if case in ("opaque_identity", "opaque_cache"):
                        assert tactic[0] == 0 and tactic[1] == os.getpid()
                    else:
                        assert tactic == (-1 if case == "all_skip" else 0)
                    count = len(calls)
                    assert tuner.choose_one(op, runners, cfg, inputs)[1] == tactic
                    assert len(calls) == count, "warm hit profiled again"
        except _TuningGroupError as exc:
            failed = True
            assert "mismatch" in str(exc) or "failure" in str(exc), str(exc)
            if not expected_failure:
                raise AssertionError((rank, case, str(exc))) from exc
        assert failed == expected_failure, (rank, case, failed)
        if expected_failure or case == "all_skip":
            assert not calls, (rank, case, calls)
        else:
            assert calls
        # Every worker must reach the same next iteration after a rejected plan.
        dist.barrier()
        print("OK", rank, case, flush=True)

    # Exercise a warm sweep with an interior bucket distinct from both the
    # runtime shape and the last profile. Only the last rank changes its cache.
    class BatchRunner(Inner):
        def can_batch_cache_lookups(self):
            return case != "opt_out" or rank != world - 1
        def get_tactic_identity(self, inputs, tactic):
            # A one-shot identity must not be consumed before agreement.
            if case == "conflict":
                return iter([tactic])
            return 0 if tactic == 2 else tactic  # rank-local descriptor for 0
        def validate_tactic_for_profile(self, inputs, tactic, profile):
            return True
        def validate_tactic(self, inputs, tactic):
            return case != "runtime_rejection" or rank != world - 1

    phases = []
    agree = impl._tuning_group_agreement
    def observe(phase, selection, status=0, *args, **kwargs):
        phases.append(phase)
        if case == "legacy" and rank == world - 1 and phase == ("profiles", "batch"):
            status = 0  # A pre-batching rank reports an ordinary plan success.
        return agree(phase, selection, status, *args, **kwargs)
    impl._tuning_group_agreement = observe
    tuner = AutoTuner._instance = AutoTuner()
    runner = BatchRunner()
    inputs = [torch.ones(2, 4)]
    buckets = (2, 4, 8)
    cfg = TuningConfig(use_cold_l2_cache=False, dynamic_tensor_specs=(
        DynamicTensorSpec((0,), (0,), buckets, int),
    ))
    with autotune_v2(cache_root=os.environ["STORE"] + f"-{rank}", tuning_buckets=buckets):
        case = "cold"
        calls.clear()
        assert tuner.choose_one("batch", [runner], cfg, inputs)[1] == 0
        cold = len(calls)
        key = next(k for k in tuner._winner_cache() if k.nearest_profile == ((4, 4),))
        for case in ("remap", "conflict", "opt_out", "legacy", "memory_miss", "runtime_rejection"):
            if rank == world - 1:
                if case in ("remap", "conflict"):
                    tuner._winner_cache()[key] = (2 if case == "remap" else 1, None)
                if case == "memory_miss":
                    del tuner._winner_cache()[key]  # disk still hits
            calls.clear()
            phases.clear()
            _, tactic = tuner.choose_one("batch", [runner], cfg, inputs)
            assert tactic == (-1 if case == "runtime_rejection" else 0), (case, tactic)
            assert (("cache_batch", "batch") in phases) == (case not in ("opt_out", "legacy", "memory_miss"))
            assert phases.count("cache") == (0 if case in ("remap", "runtime_rejection") else 3)
            assert phases[-2:] == [("measured_selection", "batch"), ("final_selection", "batch")]
            assert len(calls) == (cold // 3 if case == "conflict" else 0), (case, calls)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


@pytest.mark.parametrize("world_size", [2, 4])
def test_distributed_phase_checks_and_rank_local_shapes(tmp_path, world_size):
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _WORKER]] * world_size,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
        CUDA_VISIBLE_DEVICES="",
        STORE=str(tmp_path / "rendezvous"),
        FLASHINFER_AUTOTUNER_LOAD_FROM_FILE="0",
        # Lockstep; split mode: tests/cpu/autotuner.
        FLASHINFER_AUTOTUNE_SPLIT="0",
    )
    for rank, output in enumerate(outputs):
        assert f"OK {rank} local_shapes" in output, diagnostic
        assert f"OK {rank} all_skip" in output, diagnostic


_WORKER_RECOVERY = r"""
import datetime
import json
import os

import torch
import torch.distributed as dist

from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune, set_autotune_process_group

rank = int(os.environ["RANK"])
dist.init_process_group(
    "gloo",
    init_method="file://" + os.environ["STORE"],
    rank=rank,
    world_size=int(os.environ["WORLD_SIZE"]),
    timeout=datetime.timedelta(seconds=30),
)
torch.cuda.is_current_stream_capturing = lambda: False
set_autotune_process_group(dist.group.WORLD)
identities = ((60, 13), (60, 15), (60, 17))
calls = []
mode = os.environ["CASE"]
injected = {1}


class Runner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        if mode == "cache-remap" and os.environ["PHASE"] == "reload" and rank == 1:
            return [(9, "rank-local"), (1, 2)]
        return [(0, 1), (1, 2)]

    def get_tactic_identity(self, inputs, tactic):
        if tactic == (9, "rank-local"):
            return ("cublasLt", identities[0])
        if (
            mode == "canonical-failure"
            and os.environ["PHASE"] == "reload"
            and rank in injected
            and tactic == (0, 1)
        ):
            injected.remove(rank)
            raise ValueError("persisted descriptor cannot be canonicalized")
        if mode == "composite":
            return ("grouped", tactic)
        return ("cublasLt", identities[tactic[0]])

    def resolve_tactic(self, inputs, tactic):
        if mode == "cache-miss" and rank in injected:
            # A raw descriptor from another process is valid but this local
            # rematerialization view lacks its canonical identity exactly once.
            injected.remove(rank)
            raise ValueError("cached identity is absent from this rank")
        identity = self.get_tactic_identity(inputs, tactic)
        for candidate in self.get_valid_tactics(inputs, None):
            if self.get_tactic_identity(inputs, candidate) == identity:
                return candidate
        raise ValueError("cached identity is absent from this rank")

    def can_resolve_tactic(self, inputs, tactic):
        return mode == "cache-remap" and os.environ["PHASE"] == "reload"

    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]


def profile(self, runner, inputs, tactic, config, **kwargs):
    calls.append(tactic)
    elapsed = torch.tensor([1.0 + tactic[0]], dtype=torch.float64)
    dist.all_reduce(elapsed)
    return elapsed.item()


AutoTuner._profile_single_kernel = profile
inputs = [torch.ones(4)]
cfg = TuningConfig(use_cold_l2_cache=False)
cache = os.environ["STORE"] + ".json"
runner = Runner()
selected = None
try:
    AutoTuner._instance = AutoTuner()
    with autotune(True, cache=cache):
        os.environ["PHASE"] = "seed"
        if mode == "composite":
            ranked = AutoTuner.get().rank_tactics("op", [runner], cfg, inputs, k=2)
            assert ranked == [(0, 1), (1, 2)]
            count = len(calls)
            assert AutoTuner.get().rank_tactics("op", [runner], cfg, inputs, k=2) == ranked
            assert len(calls) == count
        else:
            _, selected = AutoTuner.get().choose_one("op", [runner], cfg, inputs)
            assert selected == (0, 1)
    if mode != "composite":
        calls.clear()
        AutoTuner._instance = AutoTuner()
        os.environ["PHASE"] = "reload"
        with autotune(True, cache=cache):
            _, selected = AutoTuner.get().choose_one("op", [runner], cfg, inputs)
        expected = (9, "rank-local") if mode == "cache-remap" and rank == 1 else (0, 1)
        assert selected == expected, selected
        count = len(calls)
        with autotune(True, cache=cache):
            assert AutoTuner.get().choose_one("op", [runner], cfg, inputs)[1] == expected
        assert len(calls) == count, "warm cache hit profiled again"
        AutoTuner.get().save_configs(cache)
        assert "rank-local" not in json.dumps(json.loads(open(cache).read()))
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize(
    "case", ["cache-miss", "cache-remap", "canonical-failure", "composite"]
)
def test_distributed_cache_recovery_and_composite_tactics(tmp_path, world_size, case):
    run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _WORKER_RECOVERY]] * world_size,
        timeout=60,
        cwd=Path(__file__).resolve().parents[2],
        CUDA_VISIBLE_DEVICES="",
        STORE=str(tmp_path / "recovery"),
        CASE=case,
        FLASHINFER_AUTOTUNER_LOAD_FROM_FILE="0",
        # The patched profile all-reduces every tactic: lockstep.
        FLASHINFER_AUTOTUNE_SPLIT="0",
    )
