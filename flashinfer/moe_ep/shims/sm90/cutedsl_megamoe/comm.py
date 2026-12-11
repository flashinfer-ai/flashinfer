# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Hopper distributed bootstrap, symmetric storage and compiled workspaces."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import os
import warnings
from typing import Any, Iterator, Optional, Tuple

import torch


def resolve_gate_up_clamp(
    *,
    gate_up_clamp: Optional[float],
    activation_clamp: Optional[float],
) -> Optional[float]:
    """Return the effective gate-up clamp, rejecting conflicting alias args."""
    if gate_up_clamp is not None and activation_clamp is not None:
        if gate_up_clamp != activation_clamp:
            raise ValueError(
                "gate_up_clamp and activation_clamp disagree "
                f"({gate_up_clamp} vs {activation_clamp}); pass only one."
            )
        warnings.warn(
            "activation_clamp is deprecated; use gate_up_clamp.",
            DeprecationWarning,
            stacklevel=3,
        )
    if gate_up_clamp is not None:
        return gate_up_clamp
    if activation_clamp is not None:
        warnings.warn(
            "activation_clamp is deprecated; use gate_up_clamp.",
            DeprecationWarning,
            stacklevel=3,
        )
        return activation_clamp
    return None


def finalize_dist() -> None:
    """Tear down torch.distributed + NVSHMEM (no-op under ``MEGA_NO_DIST``)."""
    import torch.distributed as dist

    if _no_dist() or not dist.is_initialized():
        return
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.comm.bootstrap import (
        finalize_dist_and_nvshmem,
    )

    finalize_dist_and_nvshmem()


def ensure_not_capturing(what: str) -> None:
    """Fail loudly if ``what`` would run during CUDA graph stream capture.

    Guards host-side compile / symmetric-heap alloc / free paths: silently
    running them mid-capture corrupts the graph (and NVSHMEM collectives
    deadlock ranks that are not capturing). Callers place this AFTER their
    no-op early returns so a steady-state hit inside a capture stays legal.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{what} requires host-side compile/alloc/free and cannot run "
            "during CUDA graph capture. Run one eager forward on ALL EP ranks "
            "first (e.g. MoEEpMegaLayer.warmup()) so compile, workspace "
            "allocation, and autotune complete before capture."
        )


def _no_dist() -> bool:
    # Read at call time, not import time: callers (e.g. single-rank pytest
    # tests) set MEGA_NO_DIST=1 after this module is already imported.
    return bool(int(os.environ.get("MEGA_NO_DIST", "0")))


_RANK_LOCAL = contextvars.ContextVar("mega_rank_local_allocation", default=False)


@contextlib.contextmanager
def rank_local_allocation() -> Iterator[None]:
    """Allocate symmetric storage as plain CUDA memory inside this scope.

    For one-rank sessions that run next to an EP group's sessions in the same
    process (``MoEEpLocalExperts``). Unlike ``MEGA_NO_DIST=1`` it leaves
    torch.distributed, NVSHMEM and the device binding alone, and it covers only
    allocations made inside the scope, including the lazy ones of a first launch.
    """
    token = _RANK_LOCAL.set(True)
    try:
        yield
    finally:
        _RANK_LOCAL.reset(token)


def _plain_alloc() -> bool:
    return _no_dist() or _RANK_LOCAL.get()


def bootstrap_dist():
    """Initialize torch.distributed + NVSHMEM (or single-rank CUDA when ``MEGA_NO_DIST=1``).

    Returns ``(local_rank, rank, world_size, cuda.core.Device)``.
    """
    if _no_dist():
        torch.cuda.set_device(0)
        try:
            from cuda.core.experimental import Device
        except ImportError:
            from cuda.core import Device
        dev = Device(0)
        dev.set_current()
        return 0, 0, 1, dev

    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.comm.bootstrap import (
        init_dist_and_nvshmem,
    )

    return init_dist_and_nvshmem()


def sym_zeros(shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Zero-initialised symmetric-heap tensor (plain CUDA when ``MEGA_NO_DIST=1``
    or inside :func:`rank_local_allocation`)."""
    if _plain_alloc():
        tensor = torch.zeros(shape, dtype=dtype, device="cuda")
        # Tag so free_sym_tensor frees by allocation kind, not by whatever
        # MEGA_NO_DIST happens to be at free time (the env can be flipped
        # back between alloc and free, e.g. by pytest monkeypatch teardown).
        tensor._mega_plain_alloc = True
        return tensor
    import nvshmem.core

    tensor = nvshmem.core.tensor(shape, dtype=dtype)
    tensor.zero_()
    return tensor


def free_sym_tensor(tensor: Optional[torch.Tensor]) -> None:
    """Release an NVSHMEM symmetric tensor; no-op under ``MEGA_NO_DIST=1``."""
    if tensor is None or getattr(tensor, "_mega_plain_alloc", False) or _no_dist():
        return
    import nvshmem.core

    try:
        nvshmem.core.free_tensor(tensor)
    except (RuntimeError, ValueError, TypeError) as exc:
        msg = str(exc).lower()
        if any(token in msg for token in ("already", "freed", "invalid")):
            return
        raise


def _compute_peer_offsets(
    sym_tensor: torch.Tensor,
    world_size: int,
) -> Tuple[int, Tuple[int, ...]]:
    if _no_dist() or getattr(sym_tensor, "_mega_plain_alloc", False):
        local_base = int(sym_tensor.data_ptr())
        return local_base, tuple(0 for _ in range(world_size))
    import nvshmem.core
    from nvshmem.core.interop.torch import tensor_get_buffer

    local_base = int(sym_tensor.data_ptr())
    my_pe = int(nvshmem.core.my_pe())
    buf, _size, _dtype = tensor_get_buffer(sym_tensor)

    def _peer_base(peer: int) -> int:
        # Own rank maps to the local base (nvshmem_ptr identity).  Skipping
        # the get_peer_buffer call for it matters: nvshmem4py resolves the
        # self-peer to the PARENT tracker entry and bumps its ref count, which
        # defers the real nvshmem free from free_tensor() to GC (the "memory
        # was not freed explicitly" finalize warnings).
        if peer == my_pe:
            return local_base
        # Deliberately NOT nvshmem.core.get_peer_tensor(): its
        # ``.view(tensor.shape)`` breaks when the nvshmem heap reuses an
        # address for a smaller allocation while the nvshmem4py tracker still
        # holds a stale larger peer entry (first hit on the SM100 tree when a
        # config change shrank shared_workspace at a reused heap address).
        # Only the peer BASE ADDRESS is needed here, and the nvshmem_ptr
        # address mapping is deterministic, so read it off the peer Buffer.
        peer_buf = nvshmem.core.get_peer_buffer(buf, peer)
        return int(torch.utils.dlpack.from_dlpack(peer_buf).data_ptr())

    peer_offsets_list = tuple(
        _peer_base(peer) - local_base for peer in range(world_size)
    )
    return local_base, peer_offsets_list


@dataclasses.dataclass
class _CompiledMega:
    compiled: Optional[Any]
    kernel: Any
    local_workspace: torch.Tensor
    shared_workspace: torch.Tensor
    symmetric_base: int
    peer_offsets_list: Tuple[int, ...]
    # generate_c (training forward): raw pre-SwiGLU fc1 gate+up output,
    # (pool_token_capacity, 2 * intermediate) BF16, rank-local; None when off.
    fc1_c: Optional[torch.Tensor] = None
    # Launch-kwargs cache: rebuilding the cute tensor views (13x from_dlpack +
    # SymBufferHost) and re-validating inputs costs real host time per launch,
    # and the launch inputs are stable session buffers in steady state.  Keyed
    # on the input data_ptrs + token count + stream; a hit skips validation
    # entirely (the same tensors were validated when the entry was built).
    # Lives here so a recompile naturally drops it.
    launch_key: Optional[tuple] = None
    launch_kwargs: Optional[dict] = None
    launch_output: Optional[torch.Tensor] = None
    # ``(exe_args, adapted_args)`` of the DSL executor for ``launch_kwargs``:
    # converting ~20 kwargs to C pointers on every call costs ~0.1 ms of host
    # time ahead of the launch.  Built on the first launch of a key; the
    # adapted args own what ``exe_args`` points at.
    launch_exe: Optional[tuple] = None
    # MXFP4 split reduce tail: the reducer without / with an output addend.
    reduce_tail: Optional[Any] = None
    reduce_tail_addend: Optional[Any] = None
    # Kept direct-output launches (mxfp4_launch_cache.py).
    direct_launches: Optional[dict] = None


# Local-workspace counters that pair with persistent shared state: the NVLink
# barrier phase (the sense-reversing signal) and, on the internode path,
# ``gin_epoch`` (launch / early-return-phase counts the never-reset GIN flags
# of the node peers compare against).
_PERSISTENT_LOCAL_REGIONS = ("nvlink_barrier_counter", "gin_epoch")


def save_persistent_local_counters(mega: _CompiledMega) -> dict:
    """Device copies of the persistent local counters of ``mega``.

    For a recompile that keeps the shared workspace (internode: the session's
    GIN arena), whose flags and NVLink phase keep counting.  Stream-ordered
    after the launches already queued.
    """
    kernel = mega.kernel
    saved = {}
    for name in _PERSISTENT_LOCAL_REGIONS:
        if name in kernel._local_offsets:
            off = int(kernel._local_offsets[name])
            nbytes = int(kernel._local_region_by_name[name].nbytes)
            saved[name] = mega.local_workspace[off : off + nbytes].clone()
    return saved


def restore_persistent_local_counters(kernel, local_workspace, saved: dict) -> None:
    """Write counters saved by ``save_persistent_local_counters`` into a new
    local workspace (by region name; the layout may differ)."""
    for name, data in saved.items():
        if name in kernel._local_offsets:
            off = int(kernel._local_offsets[name])
            nbytes = int(kernel._local_region_by_name[name].nbytes)
            if nbytes != data.numel():
                raise RuntimeError(
                    f"persistent counter {name!r} changed size across a recompile "
                    f"({data.numel()} -> {nbytes} bytes)."
                )
            local_workspace[off : off + nbytes].copy_(data)


def _zero_local_workspace_preserving_phase(mega: _CompiledMega) -> None:
    """Zero the local workspace except the persistent cross-launch counters.

    ``nvlink_barrier_counter`` (NVLink barrier phase) and, on the internode
    path, ``gin_epoch`` (compared against the never-reset payload flags of the
    node peers) must survive a host reset.  Push-dispatch kernels keep
    ``tail_epoch`` and ``call_sync`` on ``kernel.push_comm``.
    """
    kernel = mega.kernel
    keep = []
    if hasattr(kernel, "push_comm"):
        for name in ("tail_epoch", "call_sync"):
            try:
                off, nbytes, _, _ = kernel.region_view(name, shared=False)
                keep.append((int(off), int(off) + int(nbytes)))
            except KeyError:
                pass
    else:
        for name in _PERSISTENT_LOCAL_REGIONS:
            if name in kernel._local_offsets:
                off = int(kernel._local_offsets[name])
                keep.append((off, off + int(kernel._local_region_by_name[name].nbytes)))
    if not keep:
        mega.local_workspace.zero_()
        return
    keep.sort()
    cursor = 0
    for start, end in keep:
        if start > cursor:
            mega.local_workspace[cursor:start].zero_()
        cursor = max(cursor, end)
    total = mega.local_workspace.numel()
    if cursor < total:
        mega.local_workspace[cursor:].zero_()


def reset_compiled_mega_workspaces(mega: _CompiledMega) -> None:
    """Reset kernel workspaces before a launch (preserves NVLink barrier phase)."""
    kernel = mega.kernel
    if getattr(kernel, "world_size", 1) > 1:
        _zero_local_workspace_preserving_phase(mega)
    else:
        mega.shared_workspace.zero_()
        mega.local_workspace.zero_()


_STREAM_MAX_CLUSTERS_CACHE: dict[tuple[int, int, int, int, int], int] = {}


def _stream_green_ctx_cache_key(stream_ptr: int) -> Optional[Tuple[int, int]]:
    """Return a stable Green-Context identity for ``stream_ptr``, or ``None``.

    Regular streams (including the default stream 0) map to ``(0, 0)`` so
    switching between ordinary PyTorch streams never re-invokes
    ``HardwareInfo`` (whose probe kernel loads a module via ``cuModuleLoadData``
    and implicitly synchronizes the device).  Green Context streams return
    ``(int(gctx), gctx_id)`` so each SM partition gets its own cached entry.
    """
    if stream_ptr == 0:
        return (0, 0)
    try:
        import cuda.bindings.driver as cuda_drv

        err, gctx = cuda_drv.cuStreamGetGreenCtx(cuda_drv.CUstream(stream_ptr))
        if err != cuda_drv.CUresult.CUDA_SUCCESS:
            return None
        gctx_int = int(gctx)
        if gctx_int == 0:
            return (0, 0)
    except Exception:
        return None
    try:
        err_id, gctx_id = cuda_drv.cuGreenCtxGetId(gctx)
        if err_id == cuda_drv.CUresult.CUDA_SUCCESS:
            return (gctx_int, int(gctx_id))
    except Exception:
        pass
    # The handle identifies a partition but may later be reused. Skip caching.
    return (gctx_int, -1)


def get_stream_max_active_clusters(cluster_size: int) -> int:
    """Query occupancy-limited active clusters on the current CUDA stream.

    Passing the current stream handle enables CUDA Green Context SM-partition
    awareness (``cuOccupancyMaxActiveClusters`` reflects the stream's SM
    partition) so persistent Pull and static Push kernels never oversubscribe
    partitioned SMs.  On a standard full-GPU stream (or when stream handle == 0)
    the returned value matches ``stream=None`` identically with zero runtime
    overhead on steady-state cached launches.
    """
    import cutlass.utils as cutlass_utils

    cuda_ready = torch.cuda.is_available() and torch.cuda.is_initialized()
    device_id = torch.cuda.current_device() if cuda_ready else 0
    stream_ptr = int(torch._C._cuda_getCurrentRawStream(device_id)) if cuda_ready else 0
    gc_key = _stream_green_ctx_cache_key(stream_ptr) if cuda_ready else None
    cache_key = (
        (id(cutlass_utils.HardwareInfo), device_id, int(cluster_size), *gc_key)
        if gc_key is not None and gc_key[1] >= 0
        else None
    )
    if cache_key is not None:
        cached = _STREAM_MAX_CLUSTERS_CACHE.get(cache_key)
        if cached is not None:
            return cached

    try:
        hw = cutlass_utils.HardwareInfo(device_id=device_id)
    except TypeError:
        hw = cutlass_utils.HardwareInfo()
    result: Optional[int] = None
    if stream_ptr != 0:
        try:
            import cuda.bindings.driver as cuda_drv

            result = int(
                hw.get_max_active_clusters(
                    cluster_size, stream=cuda_drv.CUstream(stream_ptr)
                )
            )
        except TypeError as exc:
            if gc_key is not None and gc_key[0] != 0:
                raise RuntimeError(
                    "Green Context occupancy requires stream-aware CUTLASS HardwareInfo"
                ) from exc
    if result is None:
        result = int(hw.get_max_active_clusters(cluster_size))
    if cache_key is not None:
        _STREAM_MAX_CLUSTERS_CACHE[cache_key] = result
    return result
