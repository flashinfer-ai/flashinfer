# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
"""CPU unit tests for pool-aware cuDNN Frost CUDA Graph resource retention."""

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from flashinfer.fused_moe.backends.cudnn_frost import cache


class _FakeStorage:
    def __init__(self, ptr: int, nbytes: int = 16):
        self._ptr = ptr
        self._nbytes = nbytes

    def data_ptr(self) -> int:
        return self._ptr

    def nbytes(self) -> int:
        return self._nbytes


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, ptr: int, nbytes: int = 16, dev_idx: int = 0):
        t = torch.Tensor._make_subclass(cls, torch.empty(0, dtype=torch.uint8))
        t._fake_storage = _FakeStorage(ptr, nbytes)
        t._fake_device = torch.device("cuda", dev_idx)
        return t

    @property
    def device(self):
        return self._fake_device

    def untyped_storage(self):
        return self._fake_storage


class _FakeGraph:
    def __init__(self):
        self.retained = []

    def retain_object(self, obj, *, synchronize_before_release=False):
        self.retained.append((obj, synchronize_before_release))


def _patch_cuda_capture(
    monkeypatch,
    *,
    capturing: bool = True,
    graph=None,
    stats_fn=None,
    snapshot_fn=None,
    probe_ptr: int = 0x2000_0000,
):
    cache._POOL_CACHE.clear()
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        torch.cuda.CUDAGraph,
        "get_currently_capturing_graph",
        staticmethod(lambda: graph),
        raising=False,
    )
    if stats_fn is not None:
        monkeypatch.setattr(torch.cuda, "memory_stats", stats_fn)
    if snapshot_fn is not None:
        monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot_fn)

    probe_calls = []
    orig_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        if kwargs.get("device") is not None and kwargs["device"].type == "cuda":
            probe_calls.append((args, kwargs))
            return _FakeCudaTensor(probe_ptr, 1, kwargs["device"].index or 0)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _fake_empty)
    return probe_calls


@pytest.mark.cpu_only
def test_retain_graph_resources_noop_outside_capture(monkeypatch):
    graph = _FakeGraph()
    _patch_cuda_capture(monkeypatch, capturing=False, graph=graph)
    state = SimpleNamespace(workspace=_FakeCudaTensor(0x1000_0000))
    cache.retain_graph_resources(state, [_FakeCudaTensor(0x1000_1000)])
    assert graph.retained == []


@pytest.mark.cpu_only
def test_retain_graph_resources_requires_capturing_graph(monkeypatch):
    _patch_cuda_capture(monkeypatch, capturing=True, graph=None)
    state = SimpleNamespace(workspace=_FakeCudaTensor(0x1000_0000))
    with pytest.raises(RuntimeError, match="CUDAGraph"):
        cache.retain_graph_resources(state, [])


@pytest.mark.cpu_only
def test_retain_graph_resources_keeps_default_pool_inputs_without_probe(monkeypatch):
    graph = _FakeGraph()
    stats = {
        "segment.all.allocated": 3,
        "reserved_bytes.all.allocated": 4096,
        "reserved_bytes.all.current": 4096,
    }
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 0),
            "address": 0x1000_0000,
            "total_size": 0x1000_0000,
        }
    ]
    probe_calls = _patch_cuda_capture(
        monkeypatch,
        capturing=True,
        graph=graph,
        stats_fn=lambda _dev: stats,
        snapshot_fn=lambda: snapshot,
    )

    state = SimpleNamespace(workspace=_FakeCudaTensor(0x1000_0000))
    out = _FakeCudaTensor(0x1000_1000)
    w1 = _FakeCudaTensor(0x1000_2000)
    cache.retain_graph_resources(state, [out, w1])

    assert probe_calls == []
    assert graph.retained == [((state, out, w1), True)]


@pytest.mark.cpu_only
def test_retain_graph_resources_omits_in_pool_transients_and_keeps_external_pools(
    monkeypatch,
):
    graph = _FakeGraph()
    stats = {
        "segment.all.allocated": 5,
        "reserved_bytes.all.allocated": 8192,
        "reserved_bytes.all.current": 8192,
    }
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 0),
            "address": 0x1000_0000,
            "total_size": 0x1000_0000,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 2),
            "address": 0x2000_0000,
            "total_size": 0x0100_0000,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 3),
            "address": 0x3000_0000,
            "total_size": 0x0100_0000,
        },
    ]
    probe_calls = _patch_cuda_capture(
        monkeypatch,
        capturing=True,
        graph=graph,
        stats_fn=lambda _dev: stats,
        snapshot_fn=lambda: snapshot,
        probe_ptr=0x2000_0080,
    )

    state = SimpleNamespace(workspace=_FakeCudaTensor(0x1000_0000))
    out = _FakeCudaTensor(0x2000_1000)
    x = _FakeCudaTensor(0x2000_2000)
    ids = _FakeCudaTensor(0x2000_3000)
    scores = _FakeCudaTensor(0x2000_4000)
    xsf = _FakeCudaTensor(0x2000_5000)
    w1 = _FakeCudaTensor(0x1000_2000)
    other_pool_weight = _FakeCudaTensor(0x3000_1000)

    transient_refs = [weakref.ref(t) for t in (out, x, ids, scores, xsf)]
    cache.retain_graph_resources(
        state, [out, x, ids, scores, w1, xsf, other_pool_weight]
    )

    assert len(probe_calls) == 1
    assert graph.retained == [((state, w1, other_pool_weight), True)]

    del out, x, ids, scores, xsf
    gc.collect()
    assert all(ref() is None for ref in transient_refs)


@pytest.mark.cpu_only
def test_retain_graph_resources_invalidates_cache_on_expandable_segment_growth(
    monkeypatch,
):
    graph = _FakeGraph()
    stats = {
        "segment.all.allocated": 4,
        "reserved_bytes.all.allocated": 0x0020_0000,
        "reserved_bytes.all.current": 0x0020_0000,
    }
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 2),
            "address": 0x2000_0000,
            "total_size": 0x0020_0000,
        }
    ]
    snap_calls = []

    def _snapshot():
        snap_calls.append(1)
        return snapshot

    _patch_cuda_capture(
        monkeypatch,
        capturing=True,
        graph=graph,
        stats_fn=lambda _dev: dict(stats),
        snapshot_fn=_snapshot,
        probe_ptr=0x2000_0040,
    )

    state = SimpleNamespace(workspace=_FakeCudaTensor(0x1000_0000))
    w1 = _FakeCudaTensor(0x1000_1000)
    t1 = _FakeCudaTensor(0x2000_1000)
    cache.retain_graph_resources(state, [t1, w1])
    assert len(snap_calls) == 1
    assert graph.retained[-1] == ((state, w1), True)

    # Steady state: no new snapshot scan when allocator counters are unchanged.
    t2 = _FakeCudaTensor(0x2000_2000)
    cache.retain_graph_resources(state, [t2, w1])
    assert len(snap_calls) == 1
    assert graph.retained[-1] == ((state, w1), True)

    # Simulate expandable_segments in-place growth: segment.all.allocated stays
    # constant while reserved_bytes and segment total_size increase.
    stats["reserved_bytes.all.allocated"] = 0x0040_0000
    stats["reserved_bytes.all.current"] = 0x0040_0000
    snapshot[0]["total_size"] = 0x0040_0000
    t_expanded = _FakeCudaTensor(0x2030_0000)
    cache.retain_graph_resources(state, [t_expanded, w1])

    assert len(snap_calls) == 2
    assert graph.retained[-1] == ((state, w1), True)


@pytest.mark.cpu_only
def test_retain_graph_resources_refreshes_snapshot_across_graphs_after_stats_reset(
    monkeypatch,
):
    stats = {
        "segment.all.allocated": 4,
        "reserved_bytes.all.allocated": 0x0020_0000,
        "reserved_bytes.all.current": 0x0020_0000,
    }
    # First graph capture uses pool (0, 2) at 0x2000_0000.
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 2),
            "address": 0x2000_0000,
            "total_size": 0x0020_0000,
        }
    ]
    snap_calls = []

    def _snapshot():
        snap_calls.append(1)
        return snapshot

    graph1 = _FakeGraph()
    _patch_cuda_capture(
        monkeypatch,
        capturing=True,
        graph=graph1,
        stats_fn=lambda _dev: dict(stats),
        snapshot_fn=_snapshot,
        probe_ptr=0x2000_0040,
    )
    state = SimpleNamespace(workspace=_FakeCudaTensor(0x1000_0000))
    t1 = _FakeCudaTensor(0x2000_1000)
    cache.retain_graph_resources(state, [t1])
    assert len(snap_calls) == 1
    assert graph1.retained == [(state, True)]

    # Second graph capture after stats reset with identical counters, where
    # 0x2000_0000 now belongs to an external pool (0, 9) while the new graph
    # captures into pool (0, 4) at 0x4000_0000.
    snapshot[:] = [
        {
            "device": 0,
            "segment_pool_id": (0, 9),
            "address": 0x2000_0000,
            "total_size": 0x0020_0000,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 4),
            "address": 0x4000_0000,
            "total_size": 0x0020_0000,
        },
    ]
    graph2 = _FakeGraph()
    monkeypatch.setattr(
        torch.cuda.CUDAGraph,
        "get_currently_capturing_graph",
        staticmethod(lambda: graph2),
        raising=False,
    )
    orig_empty = torch.empty

    def _empty_graph2(*args, **kwargs):
        if kwargs.get("device") is not None and kwargs["device"].type == "cuda":
            return _FakeCudaTensor(0x4000_0040, 1, kwargs["device"].index or 0)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _empty_graph2)
    ext_reused = _FakeCudaTensor(0x2000_1000)
    in_graph2 = _FakeCudaTensor(0x4000_1000)
    cache.retain_graph_resources(state, [in_graph2, ext_reused])

    assert len(snap_calls) == 2
    assert graph2.retained == [((state, ext_reused), True)]
