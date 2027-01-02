# Copyright (c) 2026 FlashInfer contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Blackwell dynamic atomic-counter tile scheduler helpers.

Provides both host-side self-resetting counter management (CUDA-graph safe via
a per-device O(1) pre-zeroed capture pool, stream-isolated outside capture, and
thread-lifetime-safe under CU_STREAM_PER_THREAD) and device-side cluster-scoped
2x8 ping-pong broadcast ring primitives shared by Blackwell W4A16 and Swap-AB
CuTe DSL MoE kernels.
"""

from __future__ import annotations

from collections import OrderedDict
import sys
import threading
from typing import Dict, List, Optional, Tuple
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm as _nvvm
from cutlass.cutlass_dsl import Int32, dsl_user_op
import torch


# =============================================================================
# Device 2x8 ping-pong cluster broadcast ring constants & primitives
# =============================================================================

SCHED_BROADCAST_BANK_SIZE = 8
SCHED_BROADCAST_BANKS = 2
SCHED_BROADCAST_SLOTS = SCHED_BROADCAST_BANK_SIZE * SCHED_BROADCAST_BANKS
SCHED_BROADCAST_MBARS = SCHED_BROADCAST_SLOTS + SCHED_BROADCAST_BANKS
assert (SCHED_BROADCAST_BANK_SIZE & (SCHED_BROADCAST_BANK_SIZE - 1)) == 0
assert (SCHED_BROADCAST_SLOTS & (SCHED_BROADCAST_SLOTS - 1)) == 0
_SCHED_BROADCAST_BANK_SHIFT = SCHED_BROADCAST_BANK_SIZE.bit_length() - 1
_SCHED_BROADCAST_SLOTS_SHIFT = SCHED_BROADCAST_SLOTS.bit_length() - 1


@dsl_user_op
def mbarrier_wait_acquire_cluster(
    mbar_ptr: cute.Pointer,
    phase: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Wait on a cluster-scoped mbarrier without invalidating L1.

    Uses a relaxed cluster-scope try_wait followed by an acquire fence
    restricted to ``shared::cluster`` (matching the PTX acquire pattern for
    peer ``st.async`` and ``mbarrier.arrive`` releases without the L1 cache
    invalidation cost of ``.acquire.cluster``).
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "P1, [$0], $1, 10000000;\n\t"
        "@P1 bra.uni DONE;\n\tbra.uni LAB_WAIT;\n\tDONE:\n\t"
        "fence.acquire.sync_restrict::shared::cluster.cluster;\n\t}",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_arrive_release_cluster(
    mbar_ptr: cute.Pointer,
    peer_cta_rank: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Release ``shared::cta`` accesses and arrive on a peer CTA's mbarrier.

    Uses ``fence.release.sync_restrict::shared::cta.cluster`` paired with a
    relaxed cluster-scoped arrive so peer empty-bank signals avoid a full
    GPU-wide memory barrier on Blackwell.
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            Int32(peer_cta_rank).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b32 peer_bar;\n\t"
        "mapa.shared::cluster.u32 peer_bar, $0, $1;\n\t"
        "fence.release.sync_restrict::shared::cta.cluster;\n\t"
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [peer_bar];\n\t}",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def init_sched_broadcast_barriers(
    full_mbar_base: cute.Pointer,
    empty_mbar_base: cute.Pointer,
    cluster_size: cutlass.Constexpr[int],
) -> None:
    """Initialize 16 full mbarriers and 2 ping-pong bank empty mbarriers."""
    for slot in cutlass.range_constexpr(SCHED_BROADCAST_SLOTS):
        cute.arch.mbarrier_init(full_mbar_base + slot, cutlass.Int32(1))
    for bank in cutlass.range_constexpr(SCHED_BROADCAST_BANKS):
        cute.arch.mbarrier_init(empty_mbar_base + bank, cutlass.Int32(cluster_size - 1))


@cute.jit
def claim_next_dynamic_work(
    sched_counter_ptr: cute.Pointer,
    sched_broadcast_ptr: Optional[cute.Pointer],
    sched_broadcast_view,
    full_mbar_base: Optional[cute.Pointer],
    empty_mbar_base: Optional[cute.Pointer],
    sched_claim_idx: Int32,
    num_active_clusters: Int32,
    cluster_size: cutlass.Constexpr[int],
    is_first_cta_in_cluster,
    lane_idx: Int32,
) -> Tuple[Int32, Int32]:
    """Claim the next dynamic linear work unit across the cluster.

    Returns ``(next_linear_idx, next_sched_claim_idx)``.
    """
    if cutlass.const_expr(cluster_size == 1):
        next_off = cutlass.Int32(0)
        if lane_idx == 0:
            next_off = cute.arch.atomic_add(
                sched_counter_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="gpu",
            )
        next_off = cute.arch.shuffle_sync(next_off, 0)
        return num_active_clusters + next_off, sched_claim_idx

    slot = sched_claim_idx & cutlass.Int32(SCHED_BROADCAST_SLOTS - 1)
    bank = (
        sched_claim_idx >> cutlass.Int32(_SCHED_BROADCAST_BANK_SHIFT)
    ) & cutlass.Int32(1)
    in_bank = sched_claim_idx & cutlass.Int32(SCHED_BROADCAST_BANK_SIZE - 1)
    full_mbar = full_mbar_base + slot
    next_off = cutlass.Int32(0)
    if is_first_cta_in_cluster:
        if sched_claim_idx >= cutlass.Int32(
            SCHED_BROADCAST_SLOTS
        ) and in_bank == cutlass.Int32(0):
            empty_phase = (
                (sched_claim_idx >> cutlass.Int32(_SCHED_BROADCAST_SLOTS_SHIFT))
                ^ cutlass.Int32(1)
            ) & cutlass.Int32(1)
            mbarrier_wait_acquire_cluster(empty_mbar_base + bank, empty_phase)
        if lane_idx == 0:
            next_off = cute.arch.atomic_add(
                sched_counter_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="gpu",
            )
        next_off = cute.arch.shuffle_sync(next_off, 0)
        if lane_idx > cutlass.Int32(0) and lane_idx < cutlass.Int32(cluster_size):
            cute.arch.store_async_dsmem(
                sched_broadcast_ptr + slot,
                next_off,
                full_mbar,
                lane_idx,
            )
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_mbar,
                cutlass.Int32(4),
                peer_cta_rank_in_cluster=lane_idx,
                relaxed=True,
                scope=_nvvm.MemScopeKind.CLUSTER,
            )
    else:
        full_phase = (
            sched_claim_idx >> cutlass.Int32(_SCHED_BROADCAST_SLOTS_SHIFT)
        ) & cutlass.Int32(1)
        mbarrier_wait_acquire_cluster(full_mbar, full_phase)
        if lane_idx == 0:
            next_off = sched_broadcast_view[slot]
            if in_bank == cutlass.Int32(SCHED_BROADCAST_BANK_SIZE - 1):
                # Cluster-scoped CTA-restricted release orders all 8 local
                # shared::cta slot reads in this bank before CTA 0 reuses it.
                mbarrier_arrive_release_cluster(
                    empty_mbar_base + bank,
                    cutlass.Int32(0),
                )
        next_off = cute.arch.shuffle_sync(next_off, 0)
    return (
        num_active_clusters + next_off,
        sched_claim_idx + cutlass.Int32(1),
    )


@cute.jit
def finish_dynamic_scheduler(
    sched_counter_ptr: cute.Pointer,
    empty_mbar_base: Optional[cute.Pointer],
    sched_claim_idx: Int32,
    num_active_clusters: Int32,
    cluster_size: cutlass.Constexpr[int],
    is_first_cta_in_cluster,
    lane_idx: Int32,
) -> None:
    """Drain outstanding remote empty-bank arrivals and self-reset counter."""
    if is_first_cta_in_cluster:
        if cutlass.const_expr(cluster_size > 1):
            # Drain any completed bank whose remote peer empty-barrier arrival
            # has not yet been awaited so CTA 0 does not exit while a remote
            # arrive is in flight.
            if sched_claim_idx >= cutlass.Int32(SCHED_BROADCAST_BANK_SIZE) and (
                (sched_claim_idx - cutlass.Int32(SCHED_BROADCAST_BANK_SIZE))
                & cutlass.Int32(SCHED_BROADCAST_SLOTS - 1)
            ) <= cutlass.Int32(SCHED_BROADCAST_BANK_SIZE):
                mbarrier_wait_acquire_cluster(
                    empty_mbar_base,
                    (
                        (sched_claim_idx - cutlass.Int32(SCHED_BROADCAST_BANK_SIZE))
                        >> cutlass.Int32(_SCHED_BROADCAST_SLOTS_SHIFT)
                    )
                    & cutlass.Int32(1),
                )
            if sched_claim_idx >= cutlass.Int32(SCHED_BROADCAST_SLOTS) and (
                (sched_claim_idx - cutlass.Int32(SCHED_BROADCAST_SLOTS))
                & cutlass.Int32(SCHED_BROADCAST_SLOTS - 1)
            ) <= cutlass.Int32(SCHED_BROADCAST_BANK_SIZE):
                mbarrier_wait_acquire_cluster(
                    empty_mbar_base + 1,
                    (
                        (sched_claim_idx - cutlass.Int32(SCHED_BROADCAST_SLOTS))
                        >> cutlass.Int32(_SCHED_BROADCAST_SLOTS_SHIFT)
                    )
                    & cutlass.Int32(1),
                )
        if lane_idx == 0:
            done_ptr = sched_counter_ptr + 1
            old_done = cute.arch.atomic_add(
                done_ptr,
                cutlass.Int32(1),
                sem="acq_rel",
                scope="gpu",
            )
            if old_done == num_active_clusters - 1:
                cute.arch.store(
                    sched_counter_ptr,
                    cutlass.Int32(0),
                    sem="release",
                    scope="gpu",
                )
                cute.arch.store(
                    done_ptr,
                    cutlass.Int32(0),
                    sem="release",
                    scope="gpu",
                )


# =============================================================================
# Host self-resetting counter pool (eager streams, PTDS, and CUDA Graph capture)
# =============================================================================

_SCHED_CAPTURE_POOL_CHUNK = 1024
_SCHED_CAPTURE_POOL_REFILL = 256
_SCHED_CAPTURE_FALLBACK_MAX_THREADS = 64
_sched_counter_lock = threading.RLock()
_sched_counters_by_stream: Dict[Tuple[int, int, int], torch.Tensor] = {}
_sched_per_thread = threading.local()
_retired_sched_counters: List[Tuple[torch.Tensor, torch.cuda.Event]] = []


class _CaptureCounterPool:
    """Per-device O(1) pool of pre-zeroed exclusive counter slots for graphs."""

    __slots__ = (
        "active_chunk",
        "next_idx",
        "ready_chunks",
        "pending_chunks",
        "retired_chunks",
        "capture_fallbacks",
        "remaining",
        "pending_slots",
        "init_stream",
        "_raw_stream",
        "refill_lock",
    )

    def __init__(self) -> None:
        self.active_chunk: Optional[torch.Tensor] = None
        self.next_idx: int = 0
        self.ready_chunks: List[torch.Tensor] = []
        self.pending_chunks: List[Tuple[torch.Tensor, torch.cuda.Event]] = []
        # Keep exhausted backing chunks alive for live captured graphs without
        # ever scanning them on future eager or capture acquisitions.
        self.retired_chunks: List[torch.Tensor] = []
        # Keep fallback capture allocations alive through the active capture so
        # PyTorch's caching allocator cannot recycle their addresses across
        # overlapping PDL kernels inside the same graph. Keyed by calling thread
        # ID -> (capture_id, tensors) so a new capture or an eager call on that
        # thread immediately releases ended-capture references without touching
        # concurrent captures on other threads.
        self.capture_fallbacks: OrderedDict[int, Tuple[int, List[torch.Tensor]]] = (
            OrderedDict()
        )
        self.remaining: int = 0
        self.pending_slots: int = 0
        self.init_stream: Optional[torch.cuda.ExternalStream] = None
        self._raw_stream: Optional[cuda.CUstream] = None
        self.refill_lock = threading.Lock()


_sched_capture_pools: Dict[int, _CaptureCounterPool] = {}


class _PerThreadSchedCounter:
    """Thread-lifetime owner for a CU_STREAM_PER_THREAD scheduler counter."""

    __slots__ = ("counter", "event", "__weakref__")

    def __init__(self, counter: torch.Tensor, event: torch.cuda.Event) -> None:
        self.counter = counter
        self.event = event


def _reap_retired_sched_counters_locked() -> None:
    if not _retired_sched_counters:
        return
    pending = []
    for counter, event in _retired_sched_counters:
        try:
            done = event.query()
        except RuntimeError:
            done = True
        if not done:
            pending.append((counter, event))
    _retired_sched_counters[:] = pending


def _retire_per_thread_sched_counter(
    counter: torch.Tensor, event: torch.cuda.Event
) -> None:
    if sys.is_finalizing():
        return
    try:
        done = event.query()
    except RuntimeError:
        return
    with _sched_counter_lock:
        _reap_retired_sched_counters_locked()
        if not done:
            _retired_sched_counters.append((counter, event))


def _is_stream_capturing(
    device: torch.device,
    dev_idx: Optional[int] = None,
    cur_dev: Optional[int] = None,
) -> bool:
    if not torch.cuda.is_available():
        return False
    if cur_dev is None:
        cur_dev = torch.cuda.current_device()
    if dev_idx is None:
        dev_idx = device.index if device.index is not None else cur_dev
    if dev_idx == cur_dev:
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(dev_idx):
        return torch.cuda.is_current_stream_capturing()


def _promote_pending_chunks_locked(pool: _CaptureCounterPool) -> None:
    """Publish asynchronously zeroed chunks once their refill event completes."""
    if not pool.pending_chunks:
        return
    still_pending: List[Tuple[torch.Tensor, torch.cuda.Event]] = []
    for chunk, event in pool.pending_chunks:
        try:
            done = event.query()
        except RuntimeError:
            done = False
        if done:
            pool.ready_chunks.append(chunk)
            pool.remaining += chunk.size(0)
            pool.pending_slots -= chunk.size(0)
        else:
            still_pending.append((chunk, event))
    pool.pending_chunks = still_pending


def _current_capture_id(device: torch.device, dev_idx: int) -> Optional[int]:
    """Return the active CUDA graph capture ID for ``device``'s current stream."""
    with torch.cuda.device(dev_idx):
        stream_id = torch.cuda.current_stream(device).cuda_stream
        out = cuda.cuStreamGetCaptureInfo(cuda.CUstream(stream_id))
    if (
        out[0] == cuda.CUresult.CUDA_SUCCESS
        and out[1] == cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
        and len(out) >= 3
    ):
        return int(out[2])
    return None


def _ensure_capture_pool(device: torch.device, dev_idx: int) -> None:
    """Keep pre-zeroed exclusive counter slots ready outside graph capture."""
    pool = _sched_capture_pools.get(dev_idx)
    if (
        pool is not None
        and pool.remaining >= _SCHED_CAPTURE_POOL_REFILL
        and not pool.capture_fallbacks
        and not pool.pending_chunks
    ):
        return
    tid = threading.get_ident()
    with _sched_counter_lock:
        pool = _sched_capture_pools.get(dev_idx)
        if pool is None:
            pool = _CaptureCounterPool()
            _sched_capture_pools[dev_idx] = pool
        pool.capture_fallbacks.pop(tid, None)
        _promote_pending_chunks_locked(pool)
        if pool.remaining + pool.pending_slots >= _SCHED_CAPTURE_POOL_REFILL:
            return
    with pool.refill_lock:
        with _sched_counter_lock:
            _promote_pending_chunks_locked(pool)
            if pool.remaining + pool.pending_slots >= _SCHED_CAPTURE_POOL_REFILL:
                return
        # Zero asynchronously on a private non-blocking CUstream outside
        # PyTorch's shared stream pool and gate publication on a completion
        # event so eager callers never stall waiting for refill.
        with torch.cuda.device(device):
            if pool.init_stream is None:
                torch.cuda.current_stream(device)
                err, raw_stream = cuda.cuStreamCreate(
                    cuda.CUstream_flags.CU_STREAM_NON_BLOCKING.value
                )
                if err != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(
                        f"cuStreamCreate failed for scheduler counter pool: {err}"
                    )
                pool._raw_stream = raw_stream
                pool.init_stream = torch.cuda.ExternalStream(
                    int(raw_stream), device=device
                )
            with torch.cuda.stream(pool.init_stream):
                chunk = torch.zeros(
                    (_SCHED_CAPTURE_POOL_CHUNK, 2), dtype=torch.int32, device=device
                )
                ready_event = torch.cuda.Event()
                ready_event.record(pool.init_stream)
        with _sched_counter_lock:
            need_sync = pool.remaining == 0
        if need_sync:
            # Synchronize only the private init stream on initial fill (one 8KB
            # memset, ~5us) so an immediate first graph capture has pre-zeroed
            # slots ready without polling CUDA events during stream capture.
            ready_event.synchronize()
        with _sched_counter_lock:
            if need_sync:
                pool.ready_chunks.append(chunk)
                pool.remaining += chunk.size(0)
            else:
                pool.pending_chunks.append((chunk, ready_event))
                pool.pending_slots += chunk.size(0)
                _promote_pending_chunks_locked(pool)


def _pop_capture_counter(device: torch.device, dev_idx: int) -> torch.Tensor:
    """Claim one exclusive pre-zeroed counter slot for a captured graph launch.

    Never queries CUDA events here: ``cudaEventQuery`` is forbidden during
    thread-local CUDA stream capture and invalidates the active capture.
    """
    with _sched_counter_lock:
        pool = _sched_capture_pools.get(dev_idx)
        if pool is not None and pool.remaining > 0:
            if pool.active_chunk is None or pool.next_idx >= pool.active_chunk.size(0):
                if pool.active_chunk is not None:
                    pool.retired_chunks.append(pool.active_chunk)
                pool.active_chunk = pool.ready_chunks.pop()
                pool.next_idx = 0
            slot = pool.active_chunk[pool.next_idx]
            pool.next_idx += 1
            pool.remaining -= 1
            return slot
    # Fallback when capture occurs before any pre-zeroed refill has completed
    # or exhausts pre-zeroed slots. Retain allocations for the active capture
    # so PyTorch's caching allocator cannot reuse their addresses within the
    # same graph; a new capture or an eager call on this thread releases them.
    fallback = torch.zeros((2,), dtype=torch.int32, device=device)
    capture_id = _current_capture_id(device, dev_idx)
    if capture_id is not None:
        tid = threading.get_ident()
        with _sched_counter_lock:
            pool = _sched_capture_pools.get(dev_idx)
            if pool is None:
                pool = _CaptureCounterPool()
                _sched_capture_pools[dev_idx] = pool
            entry = pool.capture_fallbacks.get(tid)
            if entry is not None and entry[0] == capture_id:
                entry[1].append(fallback)
                pool.capture_fallbacks.move_to_end(tid)
            else:
                pool.capture_fallbacks[tid] = (capture_id, [fallback])
                pool.capture_fallbacks.move_to_end(tid)
                while len(pool.capture_fallbacks) > _SCHED_CAPTURE_FALLBACK_MAX_THREADS:
                    pool.capture_fallbacks.popitem(last=False)
    return fallback


def acquire_sched_counter(
    device: torch.device,
    slot: int = 0,
    cur_dev: Optional[int] = None,
    stream_id: Optional[int] = None,
    is_capturing: Optional[bool] = None,
) -> Tuple[torch.Tensor, Optional[torch.cuda.Event]]:
    """Return a zero-initialized 2-int32 self-resetting scheduler counter and
    optional per-thread completion event.

    ``slot`` separates overlapping PDL phases on the same stream (e.g., 0 for
    FC1 and 1 for FC2). During CUDA Graph capture, every launch claims a fresh
    exclusive pre-zeroed slot from the per-device capture pool, avoiding
    per-replay memset nodes and cross-launch aliasing. Outside capture, each
    ``(device, stream, slot)`` keeps one self-resetting counter; for
    CU_STREAM_PER_THREAD (0x2), counters are bound to thread lifetime via
    ``threading.local`` and retired via completion events on thread exit.
    """
    if cur_dev is None:
        cur_dev = torch.cuda.current_device()
    dev_idx = device.index if device.index is not None else cur_dev
    if is_capturing is None:
        is_capturing = _is_stream_capturing(device, dev_idx, cur_dev)
    if is_capturing:
        return _pop_capture_counter(device, dev_idx), None
    if _retired_sched_counters:
        with _sched_counter_lock:
            _reap_retired_sched_counters_locked()
    if stream_id is None:
        stream_id = torch._C._cuda_getCurrentRawStream(dev_idx)
    if stream_id == 2:
        by_dev_slot: Optional[Dict[Tuple[int, int], _PerThreadSchedCounter]] = getattr(
            _sched_per_thread, "counters", None
        )
        if by_dev_slot is None:
            by_dev_slot = {}
            _sched_per_thread.counters = by_dev_slot
        pt_key = (dev_idx, slot)
        entry = by_dev_slot.get(pt_key)
        if entry is None:
            counter = torch.zeros((2,), dtype=torch.int32, device=device)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            entry = _PerThreadSchedCounter(counter, event)
            finalizer = weakref.finalize(
                entry, _retire_per_thread_sched_counter, counter, event
            )
            finalizer.atexit = False
            by_dev_slot[pt_key] = entry
        _ensure_capture_pool(device, dev_idx)
        return entry.counter, entry.event
    key = (dev_idx, stream_id, slot)
    counter = _sched_counters_by_stream.get(key)
    if counter is None:
        with _sched_counter_lock:
            counter = _sched_counters_by_stream.get(key)
            if counter is None:
                counter = torch.zeros((2,), dtype=torch.int32, device=device)
                _sched_counters_by_stream[key] = counter
    _ensure_capture_pool(device, dev_idx)
    return counter, None
