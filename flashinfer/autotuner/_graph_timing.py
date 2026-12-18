# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Individual-invocation GPU timing for latency-oriented graph and cold-L2 workloads."""

from contextlib import contextmanager
from statistics import median
from typing import Callable, Iterator, Optional

import torch

from ._resources import get_tuning_resource

_PROFILE_GRAPH_POOLS: dict[
    int, tuple[Optional["torch.cuda.MemPool"], tuple[int, int]]
] = {}
# Pools still used by a live graph at context exit; released by the next
# _new_profile_pool() once that graph is gone.
_RETAINED_PROFILE_POOLS: list["torch.cuda.MemPool"] = []


def _new_profile_pool() -> tuple[Optional["torch.cuda.MemPool"], tuple[int, int]]:
    # Release retained pools whose graphs are gone.
    _RETAINED_PROFILE_POOLS[:] = [
        p for p in _RETAINED_PROFILE_POOLS if p.use_count() > 1
    ]
    if torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync":
        # No private pools on this backend; it ignores the id.
        return None, torch.cuda.graph_pool_handle()
    pool = torch.cuda.MemPool()
    return pool, pool.id


@contextmanager
def _scoped_profile_pool() -> Iterator[tuple[int, int]]:
    # Held until the outermost autotune() exits; dropping the MemPool then
    # returns the pool's cached memory.
    pool, pool_id = _new_profile_pool()
    try:
        yield pool_id
    finally:
        if pool is not None and pool.use_count() > 1:
            # A graph outside the profiler still uses the pool. PyTorch <= 2.9
            # asserts when a MemPool is destroyed while shared, so keep it.
            _RETAINED_PROFILE_POOLS.append(pool)


def profile_graph_pool() -> tuple[int, int]:
    """Return one CUDA graph memory pool per device for profiling captures.

    A capture without ``pool=`` creates a new private pool, and PyTorch keeps a
    per-pool entry in ``torch.cuda.memory_stats()`` after the pool is released.
    Reusing one pool per device within each outermost ``autotune()`` context
    adds one entry per tuning context instead of one per profiled tactic; the
    pool's ownership is released when that context exits, which returns its
    cached memory. Profiling outside a context keeps one pool for the process.
    Profiling graphs on a device must not be captured or replayed concurrently.

    The pool is held by a ``MemPool``: a bare ``graph_pool_handle()`` id is not
    a reference, so once no graph uses the pool, the next capture into the id
    fails PyTorch's pool ``use_count`` assert and every later tactic fails to
    profile.
    """
    device = torch.cuda.current_device()
    pool_id = get_tuning_resource(("profile_graph_pool", device), _scoped_profile_pool)
    if pool_id is None:
        entry = _PROFILE_GRAPH_POOLS.get(device)
        if entry is None:
            entry = _PROFILE_GRAPH_POOLS[device] = _new_profile_pool()
        pool_id = entry[1]
    return pool_id


def profile_individual_graph_calls(
    run_once: Callable[[int], object],
    *,
    repeat: int,
    replays: int = 1,
    record_global_timer: Optional[Callable[[torch.Tensor], None]] = None,
) -> float:
    """Return median GPU milliseconds per call, excluding host submission.

    The caller must warm up every compiled variant before entering this helper.
    Each invocation has timestamp nodes *inside* the captured graph: external
    CUDA events, or a precompiled globaltimer kernel when requested.
    This keeps adjacent independent invocations out of one amortized interval,
    without charging Python/graph submission to a small GPU workload. One
    untimed replay absorbs graph initialization. Inputs and outputs retain their
    normal graph ownership; the helper never caches their pointers.
    """
    if repeat < 1 or replays < 1:
        raise ValueError("repeat and replays must be positive")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Individual graph profiling must run before capture")
    if record_global_timer is not None:
        timestamps = torch.empty((repeat, 2), dtype=torch.int64, device="cuda")
        starts = [timestamps[i, :1] for i in range(repeat)]
        ends = [timestamps[i, 1:] for i in range(repeat)]

        def record_start(index):
            record_global_timer(starts[index])

        def record_end(index):
            record_global_timer(ends[index])

        def synchronize():
            torch.cuda.current_stream().synchronize()

        def elapsed_times():
            return [(end - start) / 1e6 for start, end in timestamps.cpu().tolist()]
    else:
        intervals = [
            (
                torch.cuda.Event(enable_timing=True, external=True),
                torch.cuda.Event(enable_timing=True, external=True),
            )
            for _ in range(repeat)
        ]

        def record_start(index):
            intervals[index][0].record()

        def record_end(index):
            intervals[index][1].record()

        def synchronize():
            intervals[-1][1].synchronize()

        def elapsed_times():
            return [start.elapsed_time(end) for start, end in intervals]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=profile_graph_pool()):
        for index in range(repeat):
            record_start(index)
            run_once(index)
            record_end(index)
    graph.replay()
    synchronize()
    samples: list[float] = []
    for _ in range(replays):
        graph.replay()
        synchronize()
        samples.extend(elapsed_times())
    return median(samples)


class EventSamples:
    """Time each launch with an event pair recorded around it on the stream."""

    def __init__(self, count: int):
        self._intervals = [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(count)
        ]

    def capture(self, run: Callable[[], object]) -> None:
        run()

    def launch(self, index: int, run: Callable[[], object]) -> None:
        start, end = self._intervals[index]
        start.record()
        run()
        end.record()

    def milliseconds(self, count: int) -> list[float]:
        return [start.elapsed_time(end) for start, end in self._intervals[:count]]


class StampSamples:
    """Time each graph replay with ``%globaltimer`` stamps captured around its work."""

    def __init__(
        self,
        count: int,
        record_global_timer: Callable[[torch.Tensor], None],
        device: torch.device,
    ):
        self._record = record_global_timer
        self._latest = torch.zeros(2, dtype=torch.int64, device=device)
        self._kept = torch.zeros((count, 2), dtype=torch.int64, device=device)

    def capture(self, run: Callable[[], object]) -> None:
        self._record(self._latest[:1])
        run()
        self._record(self._latest[1:])

    def launch(self, index: int, run: Callable[[], object]) -> None:
        run()
        self._kept[index].copy_(self._latest)

    def milliseconds(self, count: int) -> list[float]:
        return [(end - start) / 1e6 for start, end in self._kept[:count].tolist()]
