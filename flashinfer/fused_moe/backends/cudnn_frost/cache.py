# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
"""Bound preparation lookups independently of packed-call and graph ownership."""

from __future__ import annotations

import bisect
import weakref
from collections import OrderedDict
from typing import Any

import torch

_DEFAULT_POOL_ID = (0, 0)
_POOL_CACHE: dict[
    int,
    tuple[
        weakref.ReferenceType[Any] | None,
        tuple[int, int, int],
        dict[Any, tuple[tuple[int, int], ...]],
    ],
] = {}


class LRUCache(OrderedDict):
    """Keep recently used preparation records; owners may outlive eviction."""

    def __init__(self, maxsize: int = 32):
        super().__init__()
        if maxsize < 1:
            raise ValueError("cache capacity must be positive")
        self.maxsize = maxsize

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def get(self, key, default=None):
        """Read an entry and refresh its position in the eviction order."""
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        if len(self) > self.maxsize:
            del self[next(iter(self))]


class TensorCache:
    """Cache by tensor identity/version without retaining the source tensor.

    Values are bounded even when a packed view aliases its source. A live
    packed call or CUDA Graph, rather than this lookup, owns evicted resources.
    """

    def __init__(self, maxsize: int = 4):
        self._entries = LRUCache(maxsize)

    def __len__(self):
        return len(self._entries)

    def get(self, tensor: torch.Tensor, version: int | None, *, context=None) -> Any:
        """Return the value only for this tensor, version and numerical contract."""
        entry = self._entries.get((id(tensor), context))
        if entry is not None and entry[0]() is tensor and entry[1] == version:
            return entry[2]
        return None

    def put(
        self, tensor: torch.Tensor, version: int | None, value: Any, *, context=None
    ) -> None:
        """Remember preparation and drop it when an unaliased source dies."""
        key, owner = (id(tensor), context), weakref.ref(self)

        def discard(reference):
            cache = owner()
            if cache is not None:
                entry = cache._entries.get(key)
                if entry is not None and entry[0] is reference:
                    del cache._entries[key]

        self._entries[key] = (weakref.ref(tensor, discard), version, value)

    def clear(self) -> None:
        """Drop lookup ownership; active calls and graphs remain valid."""
        self._entries.clear()


def require_graph_resource_retention() -> None:
    """Require graph ownership before admitting a runner with evictable caches."""
    graph_type = torch.cuda.CUDAGraph
    for name in ("get_currently_capturing_graph", "retain_object"):
        if not callable(getattr(graph_type, name, None)):
            raise NotImplementedError(
                "cuDNN Frost MoE requires PyTorch CUDA Graph resource retention "
                f"(CUDAGraph.{name})"
            )


def _ptr_in_ranges(ptr: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    if ptr == 0 or not ranges:
        return False
    idx = bisect.bisect_right(ranges, (ptr, 1 << 63)) - 1
    if idx < 0:
        return False
    start, end = ranges[idx]
    return start <= ptr < end


def _find_pool_for_ptr(ptr: int, pools: dict[Any, tuple[tuple[int, int], ...]]) -> Any:
    for pool_id, ranges in pools.items():
        if _ptr_in_ranges(ptr, ranges):
            return pool_id
    return None


def _alloc_state_key(dev_idx: int) -> tuple[int, int, int]:
    stats = torch.cuda.memory_stats(dev_idx)
    return (
        int(stats.get("segment.all.allocated", -1)),
        int(stats.get("reserved_bytes.all.allocated", -1)),
        int(stats.get("reserved_bytes.all.current", -1)),
    )


def _snapshot_non_default_pools(
    dev_idx: int,
) -> dict[Any, tuple[tuple[int, int], ...]]:
    by_pool: dict[Any, list[tuple[int, int]]] = {}
    for seg in torch.cuda.memory_snapshot():
        if seg.get("device") != dev_idx:
            continue
        seg_pool = seg.get("segment_pool_id", seg.get("mempool_id"))
        if isinstance(seg_pool, list):
            seg_pool = tuple(seg_pool)
        if seg_pool is None or seg_pool == _DEFAULT_POOL_ID:
            continue
        addr = int(seg["address"])
        size = int(seg["total_size"])
        if size > 0:
            by_pool.setdefault(seg_pool, []).append((addr, addr + size))
    return {pid: tuple(sorted(ranges)) for pid, ranges in by_pool.items()}


def _non_default_pools(
    dev_idx: int, graph: Any, *, force_refresh: bool = False
) -> dict[Any, tuple[tuple[int, int], ...]]:
    key = _alloc_state_key(dev_idx)
    cached = _POOL_CACHE.get(dev_idx)
    if (
        not force_refresh
        and cached is not None
        and cached[0] is not None
        and cached[0]() is graph
        and all(v >= 0 for v in key)
        and cached[1] == key
    ):
        return cached[2]
    pools = _snapshot_non_default_pools(dev_idx)
    try:
        graph_ref = weakref.ref(graph)
    except TypeError:
        graph_ref = None
    _POOL_CACHE[dev_idx] = (graph_ref, key, pools)
    return pools


def _inputs_outside_capturing_pool(
    device: torch.device, inputs, graph: Any
) -> list[Any]:
    """Return input items outside the active allocation pool on the capture stream.

    Tensors allocated in the active pool of the capturing stream (the graph's
    private/shared capture pool, or an active ``torch.cuda.use_mem_pool`` scope
    entered during capture) are owned by that pool and must not be pinned via
    ``CUDAGraph.retain_object``, so the caching allocator can reuse intermediate
    activation buffers across layers and graphs. Pre-capture default-pool
    tensors and tensors from other inactive pools remain retained.
    """
    if device.type != "cuda":
        return list(inputs)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pools = _non_default_pools(dev_idx, graph)

    items: list[tuple[Any, int]] = []
    any_non_default = False
    for item in inputs:
        if not isinstance(item, torch.Tensor) or item.device.type != "cuda":
            items.append((item, -1))
            continue
        storage = item.untyped_storage()
        if storage.nbytes() == 0:
            continue
        ptr = storage.data_ptr()
        items.append((item, ptr))
        if not any_non_default and _find_pool_for_ptr(ptr, pools) is not None:
            any_non_default = True

    if not any_non_default:
        return list(inputs)

    # Identify the active allocation pool on the capturing stream without
    # calling `graph.pool()`, which raises before `capture_end()`. Because at
    # least one input already lives in a non-default pool, probing on the
    # capturing stream reuses an existing pool segment in the common case.
    probe = torch.empty(1, dtype=torch.uint8, device=device)
    probe_ptr = probe.untyped_storage().data_ptr()
    pools = _non_default_pools(dev_idx, graph)
    capturing_pool_id = _find_pool_for_ptr(probe_ptr, pools)
    if capturing_pool_id is None:
        pools = _non_default_pools(dev_idx, graph, force_refresh=True)
        capturing_pool_id = _find_pool_for_ptr(probe_ptr, pools)
    del probe

    if capturing_pool_id is None:
        return list(inputs)
    capturing_ranges = pools[capturing_pool_id]
    return [
        item
        for item, ptr in items
        if ptr < 0 or not _ptr_in_ranges(ptr, capturing_ranges)
    ]


def retain_graph_resources(state, inputs) -> None:
    """Keep captured plans and external tensors alive until their graph releases them.

    Runner-owned ``state`` (compiled executors and workspace) and any inputs
    allocated outside the capturing stream's active memory pool are retained on
    the graph. Transient activations allocated inside the active capturing pool
    are omitted so PyTorch's caching allocator can reuse their buffers across
    layers and graphs sharing that pool.

    Retaining Python objects adds no GPU work. Synchronization happens only
    when the graph releases resources, after any outstanding replay finishes.
    Resources must not reference the graph, which would create a lifetime cycle.
    """
    with torch.cuda.device(state.workspace.device):
        if not torch.cuda.is_current_stream_capturing():
            return
        graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        if graph is None:
            raise RuntimeError("Capture cuDNN Frost MoE with torch.cuda.CUDAGraph")
        external = _inputs_outside_capturing_pool(state.workspace.device, inputs, graph)
        payload = (state, *external) if external else state
        graph.retain_object(payload, synchronize_before_release=True)
