"""NCCL symmetric-memory session for MegaMoE (replaces the NVSHMEM heap).

One session per process. It creates a dedicated EP NCCL communicator through
the host bridge, allocates symmetric arenas with ``ncclMemAlloc`` (via a
private ``torch.cuda.MemPool``), registers them as NCCL windows and exposes
LSA peer offsets in the same ``(local_base, peer_offsets)`` form the kernels
already consume through ``SymBuffer``.

* The P2P arena holds every buffer peers access by direct load/store. All
  ranks allocate it in the same order, so one per-peer offset applies to every
  sub-allocation, exactly like the NVSHMEM symmetric heap.
* An optional network arena (GIN) holds buffers that cross-NUMA peers write
  with GIN puts/signals. It is registered as a second window.

Peers outside the LSA team (cross-NUMA on PCIe hosts) have no P2P mapping;
their offset is 0 and must only be reached through GIN.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .runtime import host_bridge, version_string

_ALIGN = 4096
_ARENA_ALIGN = 2 * 1024 * 1024

# NCCL settings applied only while this session's communicator is created
# (the private libnccl reads them at init). Users can pre-set any of them.
_GIN_ENV_DEFAULTS = {
    "NCCL_P2P_DISABLE": "0",  # LSA needs P2P even if the caller disabled it for torch
    "NCCL_GIN_ENABLE": "1",
    "NCCL_GIN_TYPE": "3",  # GDAKI
    "NCCL_GIN_GDAKI_NIC_HANDLER": "2",
    "NCCL_GIN_GDAKI_QP_DEPTH": "1024",
    "NCCL_IB_MERGE_NICS": "0",
}
_LSA_ENV_DEFAULTS = {"NCCL_P2P_DISABLE": "0", "NCCL_GIN_ENABLE": "0"}
_FORCED = ("NCCL_P2P_DISABLE",)


def _round_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


@contextmanager
def _scoped_env(values: Dict[str, str]):
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _physical_gpu_index(device: int) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    entries = [e.strip() for e in visible.split(",") if e.strip()]
    if entries and device < len(entries) and entries[device].isdigit():
        return int(entries[device])
    return device


class _Arena:
    def __init__(self, tensor: torch.Tensor, window_index: int, limit: int):
        self.tensor = tensor
        self.window_index = window_index
        self.limit = limit
        self.cursor = 0
        self.sizes: List[int] = []

    @property
    def base(self) -> int:
        return int(self.tensor.data_ptr())

    def contains(self, ptr: int) -> bool:
        return self.base <= ptr < self.base + self.cursor

    def zeros(self, shape: Sequence[int], dtype: torch.dtype, what: str) -> torch.Tensor:
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        size = _round_up(max(nbytes, 1), _ALIGN)
        if self.cursor + size > self.limit:
            raise MemoryError(
                f"MegaMoE NCCL {what} arena exhausted: need {self.cursor + size} bytes, "
                f"capacity {self.limit}. Set MEGAMOE_SYMMETRIC_BYTES to a larger value."
            )
        span = self.tensor[self.cursor:self.cursor + size]
        self.cursor += size
        self.sizes.append(nbytes)
        span.zero_()
        return span[:nbytes].view(dtype).reshape(tuple(shape))


class NcclSession:
    """Process-wide NCCL symmetric memory + optional GIN state."""

    def __init__(self, context, p2p_bytes: int, network: bool, lsa_required_mask: Optional[int] = None,
                 shadow=None, reserved_bytes: int = 0, bridge_p2p: bool = False,
                 bridge_probe: bool = False, shadow_segment_bytes: Optional[int] = None):
        self.context = context
        self.rank = context.ep_rank
        self.world = context.ep_size
        self.bridge_p2p = bool(bridge_p2p)
        self.bridge_probe = bool(bridge_probe) and not self.bridge_p2p
        self.bridge_available = False
        self.bridge_peer_offsets: Optional[Tuple[int, ...]] = None
        self.network = False if self.bridge_p2p else bool(network)
        self.bridge = host_bridge()
        lib = self.bridge.lib
        V, I, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong

        uid = ctypes.create_string_buffer(128)
        if self.rank == 0:
            self.bridge.check(lib.megamoe_nccl_unique_id(uid))
        import torch.distributed as dist

        obj = [bytes(uid) if self.rank == 0 else None]
        group = getattr(context, "ep_control_group", None) or context.ep_group
        dist.broadcast_object_list(obj, src=context.ep_global_ranks[0], group=group)
        ctypes.memmove(uid, obj[0], 128)
        self._group = group

        env = dict(_GIN_ENV_DEFAULTS if self.network else _LSA_ENV_DEFAULTS)
        topology = getattr(context, "ep_transport_topology", None)
        if getattr(topology, "p2p_scope", "numa") == "host" or self.bridge_p2p or self.bridge_probe:
            # One P2P domain per host: NCCL must map cross-socket pairs for LSA
            # (P2P_LEVEL=SYS) and must not split the host into one NCCL node
            # per socket joined through the NIC (NET_DISABLE_INTRA; on RTX
            # 6000D its ring search otherwise prefers NIC 48 GB/s over SYS
            # 16 GB/s, giving nNodes=2 and an LSA team of 4).
            env["NCCL_P2P_LEVEL"] = "SYS"
            env["NCCL_NET_DISABLE_INTRA"] = "1"
        _forced = set(_FORCED)
        if self.bridge_p2p:
            _forced.update(("NCCL_P2P_LEVEL", "NCCL_NET_DISABLE_INTRA", "NCCL_GIN_ENABLE"))
        elif self.bridge_probe:
            _forced.update(("NCCL_P2P_LEVEL", "NCCL_NET_DISABLE_INTRA"))
        env = {k: (v if k in _forced else os.environ.get(k, v)) for k, v in env.items()}
        hca_map = os.environ.get("MEGAMOE_GIN_HCA_MAP")
        if self.network and hca_map and "NCCL_IB_HCA" not in os.environ:
            hcas = [h.strip() for h in hca_map.split(",")]
            physical = _physical_gpu_index(torch.cuda.current_device())
            env["NCCL_IB_HCA"] = "=" + hcas[physical] + ":1"
        self.gin_contexts = int(os.environ.get("MEGAMOE_GIN_CONTEXTS", "40"))
        gin_queue_depth = int(os.environ.get("MEGAMOE_GIN_QUEUE_DEPTH", "1024"))
        require_gdaki = 0 if os.environ.get("MEGAMOE_GIN_ALLOW_PROXY") == "1" else 1

        handle, state, info = V(), U(), (I * 6)()
        with _scoped_env(env):
            self.bridge.check(lib.megamoe_nccl_create(
                uid, self.rank, self.world, int(self.network), self.gin_contexts, gin_queue_depth,
                require_gdaki, ctypes.byref(handle), ctypes.byref(state), info))
        self.handle = handle
        self.state_ptr = int(state.value)
        self.info = list(info)
        self._env = env

        allocator = torch.cuda.memory.CUDAPluggableAllocator(
            str(self.bridge.path), "megamoe_nccl_pool_allocate", "megamoe_nccl_pool_free")
        self._allocator = allocator
        self._pool = torch.cuda.MemPool(allocator.allocator())

        capacity = int(os.environ.get("MEGAMOE_SYMMETRIC_BYTES", p2p_bytes))
        if capacity < p2p_bytes:
            raise ValueError(f"MEGAMOE_SYMMETRIC_BYTES={capacity} is smaller than required {p2p_bytes}")
        capacity = _round_up(capacity, _ARENA_ALIGN)
        # Shadow segments (p2p_split): segment 0 = own buffers + reserved
        # control region; segment k mirrors the k-th cross-NUMA peer.
        self.shadow = shadow
        if shadow is not None:
            if not self.network and not self.bridge_p2p:
                raise ValueError("shadow segments need a GIN session or bridge_p2p")
            if shadow.world != self.world or shadow.rank != self.rank:
                raise ValueError("shadow layout does not match the EP world")
            from .shadow import segment_bytes

            # Segment 0 = own buffers + reserved control region; shadows only
            # mirror the peer's buffers (no reserved region), so the reserved
            # memory is not multiplied by the number of shadows.
            # bridge_p2p only needs 1 shadow segment (mirroring its 1-to-1 cross partner).
            if shadow_segment_bytes is not None:
                if shadow_segment_bytes <= 0:
                    raise ValueError(f"shadow_segment_bytes must be positive, got {shadow_segment_bytes}")
                shadow_cap = min(_round_up(int(shadow_segment_bytes), _ALIGN), capacity)
            else:
                shadow_cap = capacity
            self.segment_bytes = shadow_cap
            self.segment0_bytes = segment_bytes(capacity, reserved_bytes, _ALIGN)
            self.reserved_offset = capacity
            self.reserved_bytes = self.segment0_bytes - capacity
            n_shadow_segs = 1 if self.bridge_p2p else shadow.num_cross
            total = _round_up(self.segment0_bytes + self.segment_bytes * n_shadow_segs, _ARENA_ALIGN)
            self.p2p = self._new_arena(total, "p2p")
            self.p2p.limit = capacity  # the allocator never enters the reserved region or shadows
            if lsa_required_mask is None:
                if self.bridge_p2p:
                    lsa_required_mask = (1 << self.world) - 1
                else:
                    lsa_required_mask = ((1 << self.world) - 1) & ~shadow.cross_mask
        else:
            self.segment_bytes = capacity
            self.segment0_bytes = capacity
            self.reserved_offset = capacity
            self.reserved_bytes = 0
            self.p2p = self._new_arena(capacity, "p2p")
        self.net: Optional[_Arena] = None
        self._network_scope = False

        lsa_required = self._lsa_required_mask() if lsa_required_mask is None else int(lsa_required_mask)
        raw_addrs = []
        offsets = []
        for peer in range(self.world):
            address = U()
            self.bridge.check(lib.megamoe_nccl_peer(self.handle, self.p2p.window_index, peer, ctypes.byref(address)))
            if not address.value and (lsa_required >> peer) & 1:
                raise RuntimeError(
                    f"EP peer {peer} is not LSA-reachable from rank {self.rank}; same-NUMA peers need "
                    "NCCL P2P (check NCCL_P2P_DISABLE / topology)")
            raw_addrs.append(int(address.value))
            offsets.append(address.value - self.p2p.base if address.value else 0)
        # NCCL returns an LSA alias even for the local rank; keep the NVSHMEM
        # convention (offset 0 = direct local access) that the kernels assume.
        raw_addrs[self.rank] = self.p2p.base
        offsets[self.rank] = 0
        if shadow is not None and (self.bridge_p2p or self.bridge_probe):
            same_ranks = tuple(sorted(p for p in range(self.world) if not ((shadow.cross_mask >> p) & 1)))
            cross_ranks = tuple(sorted(p for p in range(self.world) if (shadow.cross_mask >> p) & 1))
            sym_ok = (len(same_ranks) == len(cross_ranks) and len(same_ranks) > 0)
            if self.bridge_p2p and not sym_ok:
                raise ValueError(
                    f"bridge_p2p requires symmetric 2-NUMA split, got same={same_ranks} cross={cross_ranks}"
                )
            all_lsa_local = bool(sym_ok and all(raw_addrs[p] != 0 for p in range(self.world)))
            if self.bridge_probe:
                # Collective agreement across all EP ranks before enabling bridge_available.
                ok_t = torch.tensor([1 if all_lsa_local else 0], dtype=torch.int32, device="cuda")
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=self._group)
                all_lsa = bool(int(ok_t.item()) == 1)
            else:
                all_lsa = all_lsa_local
            if all_lsa:
                local_idx = same_ranks.index(self.rank)
                partner = cross_ranks[local_idx]
                self.bridge_available = True
                self.bridge_same_ranks = same_ranks
                self.bridge_cross_ranks = cross_ranks
                self.bridge_local_idx = local_idx
                self.bridge_partner = partner
                self.bridge_partner_base = raw_addrs[partner]
                self.bridge_same_bases = tuple(raw_addrs[p] for p in same_ranks)
                seg1_off = self.segment_offset(1)
                # Cross-NUMA peer p is shadowed in segment 1 of its same-NUMA proxy:
                # proxy(p) = same_ranks[cross_ranks.index(p)] (local HBM if proxy == rank,
                # else same-NUMA P2P).
                b_offsets = list(offsets)
                for c_idx, peer in enumerate(cross_ranks):
                    proxy = same_ranks[c_idx]
                    b_offsets[peer] = (raw_addrs[proxy] + seg1_off) - self.p2p.base
                self.bridge_peer_offsets = tuple(b_offsets)
        if shadow is not None and self.bridge_p2p:
            assert self.bridge_peer_offsets is not None
            self.peer_offsets: Tuple[int, ...] = self.bridge_peer_offsets
        elif shadow is not None:
            # Standard GIN p2p_split: cross-NUMA peers resolve to local shadow segments.
            for peer, segment in shadow.local_segments().items():
                offsets[peer] = self.segment_offset(segment)
            self.peer_offsets = tuple(offsets)
        else:
            self.peer_offsets = tuple(offsets)
        self.closed = False

    # -- topology -------------------------------------------------------
    def _lsa_required_mask(self) -> int:
        topology = getattr(self.context, "ep_transport_topology", None)
        everyone = (1 << self.world) - 1
        if topology is None or not self.network:
            return everyone
        return everyone & ~int(getattr(topology, "force_ibgda_peer_mask", 0))

    # -- arenas ---------------------------------------------------------
    def _new_arena(self, nbytes: int, what: str) -> _Arena:
        with torch.cuda.use_mem_pool(self._pool):
            tensor = torch.empty((nbytes,), dtype=torch.uint8, device="cuda")
        tensor.zero_()
        if tensor.data_ptr() % _ALIGN:
            raise RuntimeError("ncclMemAlloc returned an unaligned arena")
        self.bridge.check(self.bridge.lib.megamoe_nccl_register(self.handle, tensor.data_ptr(), nbytes))
        index = 0 if what == "p2p" else 1
        return _Arena(tensor, index, nbytes)

    def p2p_zeros(self, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        if self._network_scope:
            return self.network_zeros(shape, dtype)
        return self.p2p.zeros(shape, dtype, "p2p")

    @contextmanager
    def network_allocations(self):
        """Route symmetric allocations made inside this scope to the network arena."""

        if self.net is None:
            raise RuntimeError("prepare_network_arena() must run before network allocations")
        previous, self._network_scope = self._network_scope, True
        try:
            yield
        finally:
            self._network_scope = previous

    def prepare_network_arena(self, region_bytes: Sequence[int]) -> None:
        if not self.network:
            raise RuntimeError("network arena requested on an LSA-only session")
        if self.net is not None:
            raise RuntimeError("network arena already allocated")
        needed = sum(_round_up(max(n, 1), _ALIGN) for n in region_bytes)
        self.net = self._new_arena(_round_up(needed, _ARENA_ALIGN), "network")

    def network_zeros(self, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        if self.net is None:
            raise RuntimeError("network arena must be prepared before network buffers")
        return self.net.zeros(shape, dtype, "network")

    def peer_offsets_for(self, tensor: torch.Tensor, *, bridge: bool = False) -> Tuple[int, Tuple[int, ...]]:
        ptr = int(tensor.data_ptr())
        if not self.p2p.contains(ptr):
            raise ValueError("peer offsets are only defined for tensors in the P2P arena")
        if bridge:
            if not self.bridge_available or self.bridge_peer_offsets is None:
                raise RuntimeError("bridge peer offsets requested on a session without bridge_available")
            return ptr, self.bridge_peer_offsets
        return ptr, self.peer_offsets

    def stream_barrier(self, stream) -> None:
        """Stream-ordered EP barrier (graph-capturable NCCL all-reduce on ep_group)."""

        import torch.distributed as dist

        if not hasattr(self, "_barrier_token"):
            self._barrier_token = torch.zeros((1,), dtype=torch.int32, device="cuda")
        with torch.cuda.stream(stream):
            dist.all_reduce(self._barrier_token, group=self.context.ep_group)

    # -- lifecycle ------------------------------------------------------
    def verify_symmetric(self) -> None:
        """All ranks must have allocated identical layouts in the same order."""

        import torch.distributed as dist

        mine = (self.p2p.cursor, self.p2p.sizes, self.net.cursor if self.net else 0, self.net.sizes if self.net else [])
        gathered = [None] * self.world
        dist.all_gather_object(gathered, mine, group=self._group)
        if any(g != gathered[0] for g in gathered):
            raise RuntimeError(f"non-symmetric NCCL allocation across EP ranks: {gathered}")

    def segment_offset(self, segment: int) -> int:
        """Byte offset of a segment inside the P2P arena (same on every rank)."""
        return 0 if segment == 0 else self.segment0_bytes + (segment - 1) * self.segment_bytes

    def reserved_view(self, offset: int, nbytes: int) -> torch.Tensor:
        """Bytes [offset, offset+nbytes) of segment 0's reserved control region."""
        if offset < 0 or offset + nbytes > self.reserved_bytes:
            raise ValueError(f"reserved range [{offset}, {offset + nbytes}) exceeds {self.reserved_bytes} bytes")
        start = self.reserved_offset + offset
        return self.p2p.tensor[start:start + nbytes]

    def segment_base(self, segment: int) -> int:
        return self.p2p.base + self.segment_offset(segment)

    def describe(self) -> dict:
        return dict(
            nccl_version=version_string(self.bridge.version), nccl_library=str(self.bridge.nccl.library),
            host_bridge=str(self.bridge.path), network=self.network, gin_type=self.info[0],
            gin_contexts=self.info[1], gin_connections=self.info[2], rank=self.rank, world=self.world,
            p2p_capacity=self.p2p.limit, p2p_used=self.p2p.cursor,
            segment_bytes=self.segment_bytes, reserved_bytes=self.reserved_bytes,
            shadow_segments=(self.shadow.local_segments() if self.shadow is not None else {}),
            network_capacity=self.net.limit if self.net else 0, network_used=self.net.cursor if self.net else 0,
            peer_offsets=list(self.peer_offsets), env={k: v for k, v in self._env.items()})

    def close(self) -> None:
        if self.closed:
            return
        torch.cuda.synchronize()
        self.bridge.check(self.bridge.lib.megamoe_nccl_destroy(self.handle))
        self.closed = True


_SESSION: Optional[NcclSession] = None


def initialize(context, p2p_bytes: int, network: bool, lsa_required_mask: Optional[int] = None,
               shadow=None, reserved_bytes: int = 0, bridge_p2p: bool = False,
               bridge_probe: bool = False, shadow_segment_bytes: Optional[int] = None) -> NcclSession:
    """``lsa_required_mask``: peers that must be LSA-reachable (default: every
    peer, or every non-network peer when ``network``)."""
    global _SESSION
    if _SESSION is not None and not _SESSION.closed:
        raise RuntimeError("one MegaMoE NCCL session per process")
    _SESSION = NcclSession(
        context, p2p_bytes, network, lsa_required_mask, shadow, reserved_bytes,
        bridge_p2p=bridge_p2p, bridge_probe=bridge_probe,
        shadow_segment_bytes=shadow_segment_bytes,
    )
    out = os.environ.get("MEGAMOE_NCCL_RECEIPT_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        Path(out, f"nccl_session_rank{_SESSION.rank}.json").write_text(json.dumps(_SESSION.describe(), indent=1))
    return _SESSION


def current() -> Optional[NcclSession]:
    return _SESSION if _SESSION is not None and not _SESSION.closed else None


def close() -> None:
    if _SESSION is not None:
        _SESSION.close()


def preload_kernels(compiled_kernels) -> None:
    """Load every function of each compiled library before persistent launches
    (replaces nvshmem.core.library_init for kernels that use the device bridge)."""

    from cuda.bindings import driver as cuda

    def checked(result):
        if int(result[0]):
            raise RuntimeError(f"kernel preload failed: {result}")
        return result[1] if len(result) == 2 else result[1:]

    loaded = set()
    for compiled in compiled_kernels:
        if compiled is None:
            continue
        lib = int(compiled.library)
        if lib in loaded:
            continue
        loaded.add(lib)
        module = checked(cuda.cuLibraryGetModule(cuda.CUlibrary(lib)))
        count = checked(cuda.cuModuleGetFunctionCount(module))
        for fun in checked(cuda.cuModuleEnumerateFunctions(count, module)):
            checked(cuda.cuFuncLoad(fun))


__all__ = ["NcclSession", "close", "current", "initialize", "preload_kernels"]
