# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Profiling captures must not leave one private pool per profiled tactic."""

import gc

import pytest
import torch

from flashinfer.autotuner import TuningConfig, autotune
from flashinfer.autotuner import _graph_timing
from flashinfer.autotuner._graph_timing import profile_graph_pool

from .utils import DummyRunner, reset_autotuner


class AllocatingRunner(DummyRunner):
    """Allocates during capture, as ops with internal workspaces do."""

    def forward(self, inputs, tactic=-1, **kwargs):
        workspace = torch.empty(1 << 20, dtype=torch.uint8, device=inputs[0].device)
        workspace.fill_(tactic)
        return inputs[0]


def _private_pool_entries() -> int:
    stats = torch._C._cuda_memoryStats(torch.cuda.current_device())
    if "reserved_bytes_by_private_pools" not in stats:
        pytest.skip("this PyTorch does not report reserved_bytes_by_private_pools")
    return len(stats["reserved_bytes_by_private_pools"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [
        TuningConfig(use_cuda_graph=True),
        TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True),
        TuningConfig(use_cuda_graph=True, use_cuda_graph_individual_timing=True),
    ],
    ids=["hot", "cold_l2", "individual"],
)
def test_profiling_captures_share_one_pool(config):
    tuner = reset_autotuner()
    inputs = [torch.zeros(16, device="cuda")]
    runner = AllocatingRunner(valid_tactics=tuple(range(8)))
    before = _private_pool_entries()
    with autotune(tune_mode=True):
        _, tactic = tuner.choose_one(
            "profile_graph_pool_test", [runner], config, inputs
        )
    torch.cuda.synchronize()
    # A fallback tactic or a recorded failure means nothing was measured.
    assert tactic in range(8)
    assert "profile_graph_pool_test" not in tuner.stats.failed_profiling_count
    # Each capture without a shared pool adds one entry per profiled tactic.
    assert _private_pool_entries() - before <= 1


class RetainingRunner(DummyRunner):
    """Keeps a buffer allocated during its first capture alive past that graph,
    as an op that lazily creates a persistent workspace does."""

    def __init__(self, valid_tactics):
        super().__init__(valid_tactics)
        self.retained = []

    def forward(self, inputs, tactic=-1, **kwargs):
        if not self.retained and torch.cuda.is_current_stream_capturing():
            self.retained.append(
                torch.empty(1 << 20, dtype=torch.uint8, device=inputs[0].device)
            )
        return inputs[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [
        TuningConfig(use_cuda_graph=True),
        TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True),
    ],
    ids=["hot", "cold_l2"],
)
def test_shared_pool_outlives_a_retained_capture_allocation(config):
    tuner = reset_autotuner()
    inputs = [torch.zeros(16, device="cuda")]
    runner = RetainingRunner(valid_tactics=tuple(range(4)))
    with autotune(tune_mode=True):
        _, tactic = tuner.choose_one(
            "profile_graph_pool_retained_test", [runner], config, inputs
        )
    torch.cuda.synchronize()
    assert runner.retained
    # Once the first graph is freed, a capture into an unreferenced pool that
    # still holds a live block fails, so every later tactic would fail to profile.
    assert tactic in range(4)
    assert "profile_graph_pool_retained_test" not in tuner.stats.failed_profiling_count


def _pool_segments(pool_id) -> list:
    snapshot = torch.cuda.memory._snapshot()
    return [
        s
        for s in snapshot["segments"]
        if tuple(s.get("segment_pool_id", (0, 0))) == tuple(pool_id)
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_profile_pool_memory_is_returned_when_autotune_exits():
    if torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync":
        pytest.skip("cudaMallocAsync has no private pools")
    tuner = reset_autotuner()
    inputs = [torch.zeros(16, device="cuda")]
    runner = AllocatingRunner(valid_tactics=tuple(range(4)))
    with autotune(tune_mode=True):
        tuner.choose_one(
            "profile_graph_pool_release_test",
            [runner],
            TuningConfig(use_cuda_graph=True),
            inputs,
        )
        pool = profile_graph_pool()
        assert profile_graph_pool() == pool
        # The captures' workspaces stay cached in the pool while tuning.
        assert _pool_segments(pool)
    torch.cuda.synchronize()
    # Exiting the outermost context drops the pool and returns its memory.
    assert not _pool_segments(pool)
    with autotune(tune_mode=True):
        assert profile_graph_pool() != pool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_profile_pool_outlives_a_graph_alive_at_autotune_exit():
    if torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync":
        pytest.skip("cudaMallocAsync has no private pools")
    reset_autotuner()
    x = torch.zeros(16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with autotune(tune_mode=True):
        pool = profile_graph_pool()
        with torch.cuda.graph(graph, pool=pool):
            y = x + 1
    # The graph still uses the pool, so exiting must not destroy it.
    assert any(p.id == pool for p in _graph_timing._RETAINED_PROFILE_POOLS)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, x + 1)
    graph.reset()
    with autotune(tune_mode=True):
        profile_graph_pool()
    # Once the graph is gone, the next pool creation releases the retained one.
    assert all(p.id != pool for p in _graph_timing._RETAINED_PROFILE_POOLS)


class FailingRunner(DummyRunner):
    """Fails while capturing every tactic except 0."""

    def forward(self, inputs, tactic=-1, **kwargs):
        if tactic not in (-1, 0) and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("tactic unsupported")
        return inputs[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_failed_tactic_graph_is_freed_before_autotune_exit():
    if torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync":
        pytest.skip("cudaMallocAsync has no private pools")
    tuner = reset_autotuner()
    inputs = [torch.zeros(16, device="cuda")]
    gc.disable()
    try:
        with autotune(tune_mode=True):
            _, tactic = tuner.choose_one(
                "profile_graph_pool_failing_test",
                [FailingRunner(valid_tactics=tuple(range(4)))],
                TuningConfig(use_cuda_graph=True),
                inputs,
            )
            pool = profile_graph_pool()
    finally:
        gc.enable()
    assert tactic == 0
    # Without a GC pass, no failed tactic's graph still holds the pool.
    assert all(p.id != pool for p in _graph_timing._RETAINED_PROFILE_POOLS)
