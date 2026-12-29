"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import functools
import warnings
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence, cast

import torch
from packaging.version import Version

from .utils import get_compute_capability


SmSplit = Literal["backfill", "strict"]
_SM_SPLITS = ("backfill", "strict")
_DOMAIN_COUNT = 2
_REQUIRED_CUDA_VERSION = Version("13.4")


class LocalityDomainError(RuntimeError):
    """Raised when CUDA locality-domain memory or compute cannot be used."""


@dataclass(frozen=True)
class _DomainPools:
    pools: tuple[Any, Any]
    allocators: tuple[Any, Any]


@dataclass(frozen=True, eq=False)
class LocalityDomainPools:
    """Locality-domain memory pools without green-context compute streams."""

    device: torch.device
    domain_count: int
    pools: tuple[Any, Any]
    _module: Any = field(repr=False, compare=False)
    _allocators: tuple[Any, Any] = field(repr=False, compare=False)

    def empty(
        self,
        domain: int,
        shape: Sequence[int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate a contiguous tensor in one device locality domain."""
        return _empty_in_domain(
            self._module, self.pools, self.device, domain, shape, dtype
        )

    def pointer_domain(self, tensor: torch.Tensor) -> int:
        """Return the CUDA locality-domain ordinal backing ``tensor``."""
        return _tensor_pointer_domain(self._module, self.device, tensor)


@dataclass(frozen=True)
class _LocalizedStreams:
    streams: tuple[torch.cuda.ExternalStream, torch.cuda.ExternalStream]
    sm_counts: tuple[int, int]
    remainder_sm_count: int
    sm_coscheduled_alignment: int


@dataclass(frozen=True, eq=False)
class LocalizedDomains:
    """Matched locality-domain memory pools and green-context streams."""

    device: torch.device
    domain_count: int
    sm_split: SmSplit
    sm_counts: tuple[int, int]
    remainder_sm_count: int
    sm_coscheduled_alignment: int
    streams: tuple[torch.cuda.ExternalStream, torch.cuda.ExternalStream]
    pools: tuple[Any, Any]
    _module: Any = field(repr=False, compare=False)
    _allocators: tuple[Any, Any] = field(repr=False, compare=False)

    def empty(
        self,
        domain: int,
        shape: Sequence[int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate a contiguous tensor in one device locality domain."""
        return _empty_in_domain(
            self._module, self.pools, self.device, domain, shape, dtype
        )

    def pointer_domain(self, tensor: torch.Tensor) -> int:
        """Return the CUDA locality-domain ordinal backing ``tensor``."""
        return _tensor_pointer_domain(self._module, self.device, tensor)


def _empty_in_domain(
    module: Any,
    pools: tuple[Any, Any],
    device: torch.device,
    domain: int,
    shape: Sequence[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    if domain not in range(_DOMAIN_COUNT):
        raise ValueError(f"locality domain must be 0 or 1, got {domain}")
    try:
        with _use_mem_pool()(pools[domain], device=device):
            return torch.empty(tuple(shape), dtype=dtype, device=device)
    except torch.OutOfMemoryError as exc:
        detail = str(module.last_error())
        suffix = f": {detail}" if detail else ""
        raise LocalityDomainError(
            f"allocation in CUDA locality domain {domain} failed{suffix}"
        ) from exc


def _tensor_pointer_domain(
    module: Any, device: torch.device, tensor: torch.Tensor
) -> int:
    if tensor.device != device:
        raise ValueError(f"tensor must be on {device}, got {tensor.device}")
    return int(module.pointer_domain(tensor.data_ptr()))


def _cuda_pluggable_allocator():
    return getattr(torch.cuda.memory, "CUDAPluggableAllocator", None)


def _mem_pool():
    return getattr(torch.cuda, "MemPool", None)


def _use_mem_pool():
    return getattr(torch.cuda, "use_mem_pool", None)


def _allocator_backend() -> str:
    get_backend = getattr(torch.cuda, "get_allocator_backend", None)
    if get_backend is None:
        get_backend = getattr(torch.cuda.memory, "get_allocator_backend", None)
    if get_backend is None:
        raise LocalityDomainError(
            "the installed PyTorch does not expose torch.cuda.get_allocator_backend"
        )
    try:
        return str(get_backend())
    except Exception as exc:
        raise LocalityDomainError(
            f"failed to query PyTorch's CUDA allocator backend: {exc}"
        ) from exc


def _get_cuda_version() -> Version:
    from .jit.cpp_ext import get_cuda_version

    return get_cuda_version()


def _normalize_device(device: torch.device | str | int | None) -> torch.device:
    if device is None:
        if not torch.cuda.is_available():
            raise LocalityDomainError("CUDA locality domains require a CUDA device")
        index = torch.cuda.current_device()
    else:
        resolved = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if resolved.type != "cuda":
            raise LocalityDomainError(
                f"CUDA locality domains require a CUDA device, got {resolved}"
            )
        index = (
            torch.cuda.current_device()
            if resolved.index is None
            else int(resolved.index)
        )
    return torch.device("cuda", index)


def _validate_sm_split(sm_split: str) -> SmSplit:
    if sm_split not in _SM_SPLITS:
        raise ValueError(f"sm_split must be one of {_SM_SPLITS}, got {sm_split!r}")
    return cast(SmSplit, sm_split)


def _preflight(device: torch.device) -> None:
    # Resolve the device before compiling, so invalid ordinals fail cleanly.
    try:
        major, minor = get_compute_capability(device)
    except Exception as exc:
        raise LocalityDomainError(f"cannot access CUDA device {device}: {exc}") from exc
    if (major, minor) != (10, 7):
        raise LocalityDomainError(
            "CUDA locality domains are only supported on SM107 (Rubin); "
            f"device {device} is SM{major}{minor}"
        )
    if _cuda_pluggable_allocator() is None:
        raise LocalityDomainError(
            "the installed PyTorch does not expose "
            "torch.cuda.memory.CUDAPluggableAllocator"
        )
    if _mem_pool() is None or _use_mem_pool() is None:
        raise LocalityDomainError(
            "the installed PyTorch does not expose torch.cuda.MemPool and "
            "torch.cuda.use_mem_pool"
        )
    backend = _allocator_backend()
    if backend != "native":
        raise LocalityDomainError(
            "localized MemPool allocation requires PyTorch's native CUDA allocator; "
            f"the active backend is {backend!r}. Remove "
            "PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync"
        )
    try:
        cuda_version = _get_cuda_version()
    except Exception as exc:
        raise LocalityDomainError(
            f"cannot determine the CUDA toolkit version: {exc}"
        ) from exc
    if cuda_version < _REQUIRED_CUDA_VERSION:
        raise LocalityDomainError(
            "CUDA locality domains require CUDA 13.4 toolkit headers for JIT "
            f"compilation, but found CUDA {cuda_version}"
        )


@functools.cache
def _load_locality_module(device_index: int) -> tuple[Any, Path]:
    device = torch.device("cuda", device_index)
    _preflight(device)
    from .jit.locality_domain import gen_locality_domain_module

    spec = gen_locality_domain_module()
    try:
        module = spec.build_and_load()
    except Exception as exc:
        raise LocalityDomainError(
            "failed to JIT-build CUDA locality-domain support; CUDA 13.4 "
            f"toolkit headers and a working compiler are required: {exc}"
        ) from exc

    try:
        reason = str(module.probe(device_index))
    except Exception as exc:
        raise LocalityDomainError(
            f"CUDA locality-domain support probe failed: {exc}"
        ) from exc
    if reason:
        raise LocalityDomainError(reason)
    return module, spec.get_library_path().resolve()


@functools.cache
def _domain_pools(device_index: int) -> _DomainPools:
    module, library_path = _load_locality_module(device_index)
    device = torch.device("cuda", device_index)
    allocator_type = _cuda_pluggable_allocator()
    pool_type = _mem_pool()
    assert allocator_type is not None and pool_type is not None

    try:
        allocators = tuple(
            allocator_type(
                str(library_path),
                f"flashinfer_locality_domain{domain}_alloc",
                "flashinfer_locality_domain_free",
            )
            for domain in range(_DOMAIN_COUNT)
        )
        pools = tuple(pool_type(allocator.allocator()) for allocator in allocators)
    except Exception as exc:
        raise LocalityDomainError(
            f"failed to create locality-domain CUDA MemPools: {exc}"
        ) from exc

    # Verify the actual placement, not merely that the driver accepted the VMM
    # allocation property.
    for domain, pool in enumerate(pools):
        try:
            with _use_mem_pool()(pool, device=device):
                probe = torch.empty(1, dtype=torch.uint8, device=device)
        except torch.OutOfMemoryError as exc:
            detail = str(module.last_error())
            suffix = f": {detail}" if detail else ""
            raise LocalityDomainError(
                f"locality-domain {domain} allocation smoke test failed{suffix}"
            ) from exc
        try:
            actual_domain = int(module.pointer_domain(probe.data_ptr()))
        except Exception as exc:
            raise LocalityDomainError(
                f"failed to verify locality-domain {domain} allocation: {exc}"
            ) from exc
        if actual_domain != domain:
            raise LocalityDomainError(
                f"locality-domain {domain} allocation was placed in domain "
                f"{actual_domain}"
            )

    return _DomainPools(
        pools=cast(tuple[Any, Any], pools),
        allocators=cast(tuple[Any, Any], allocators),
    )


@functools.cache
def _localized_streams(
    device_index: int,
    sm_split: SmSplit,
) -> _LocalizedStreams:
    module, _ = _load_locality_module(device_index)
    try:
        values = tuple(
            int(value)
            for value in module.create_localized_streams(
                device_index, sm_split == "backfill"
            )
        )
    except Exception as exc:
        raise LocalityDomainError(
            f"failed to create {sm_split} locality-domain green contexts: {exc}"
        ) from exc
    if len(values) != 6:
        raise LocalityDomainError(
            "locality-domain stream setup returned invalid metadata"
        )
    stream0, stream1, sm0, sm1, remainder, sm_alignment = values
    device = torch.device("cuda", device_index)
    try:
        streams = (
            torch.cuda.ExternalStream(stream0, device=device),
            torch.cuda.ExternalStream(stream1, device=device),
        )
    except Exception as exc:
        raise LocalityDomainError(
            f"failed to wrap {sm_split} locality-domain CUDA streams: {exc}"
        ) from exc
    return _LocalizedStreams(
        streams=streams,
        sm_counts=(sm0, sm1),
        remainder_sm_count=remainder,
        sm_coscheduled_alignment=sm_alignment,
    )


def _query_domain_count(module: Any, device_index: int) -> int:
    try:
        domain_count = int(module.domain_count(device_index))
    except Exception as exc:
        raise LocalityDomainError(
            f"failed to query CUDA locality-domain count: {exc}"
        ) from exc
    if domain_count < 0:
        detail = str(module.last_error())
        suffix = f": {detail}" if detail else ""
        raise LocalityDomainError(f"failed to query CUDA locality-domain count{suffix}")
    if domain_count < _DOMAIN_COUNT:
        detail = str(module.last_error())
        suffix = f": {detail}" if detail else ""
        raise LocalityDomainError(
            f"device {device_index} exposes only {domain_count} locality domains"
            f"{suffix}"
        )
    return domain_count


@functools.cache
def _get_localized_domains(
    device_index: int,
    sm_split: SmSplit,
) -> LocalizedDomains:
    module, _ = _load_locality_module(device_index)
    domain_count = _query_domain_count(module, device_index)
    streams = _localized_streams(device_index, sm_split)
    pools = _domain_pools(device_index)
    return LocalizedDomains(
        device=torch.device("cuda", device_index),
        domain_count=domain_count,
        sm_split=sm_split,
        sm_counts=streams.sm_counts,
        remainder_sm_count=streams.remainder_sm_count,
        sm_coscheduled_alignment=streams.sm_coscheduled_alignment,
        streams=streams.streams,
        pools=pools.pools,
        _module=module,
        _allocators=pools.allocators,
    )


def get_localized_domains(
    device: torch.device | str | int | None = None,
    *,
    sm_split: SmSplit = "backfill",
) -> LocalizedDomains:
    """Return process-lifetime locality-domain pools and compute streams.

    The default ``backfill`` split uses every SM, accepting stitch traffic for
    SMs borrowed from the other locality domain. ``strict`` uses only the SMs
    local to each domain and can leave the device's remainder SMs idle.
    """

    resolved = _normalize_device(device)
    split = _validate_sm_split(sm_split)
    assert resolved.index is not None
    return _get_localized_domains(resolved.index, split)


@functools.cache
def _get_locality_domain_pools(device_index: int) -> LocalityDomainPools:
    module, _ = _load_locality_module(device_index)
    domain_count = _query_domain_count(module, device_index)
    pools = _domain_pools(device_index)
    return LocalityDomainPools(
        device=torch.device("cuda", device_index),
        domain_count=domain_count,
        pools=pools.pools,
        _module=module,
        _allocators=pools.allocators,
    )


def get_locality_domain_pools(
    device: torch.device | str | int | None = None,
) -> LocalityDomainPools:
    """Return process-lifetime locality-domain pools without creating streams."""
    resolved = _normalize_device(device)
    assert resolved.index is not None
    return _get_locality_domain_pools(resolved.index)


def locality_domain_unsupported_reason(
    device: torch.device | str | int | None = None,
    *,
    sm_split: SmSplit = "backfill",
) -> str | None:
    """Return why locality-domain support is unavailable, or ``None``."""

    try:
        get_localized_domains(device, sm_split=sm_split)
    except (LocalityDomainError, ValueError) as exc:
        return str(exc)
    return None


# ---------------------------------------------------------------------------
# Split allocations and the SM-to-die map
# ---------------------------------------------------------------------------
#
# A kernel that runs one launch over both dies, each die reading data homed in
# its own memory, needs memory cut between the two domains in one virtual
# address range (split_empty), the domain of an address (pointer_domain) and the
# die of every SM (sm_die_map). The allocation, the pointer query and the
# domain count call the CUDA driver (libcuda) directly through ctypes, so that
# they need no cuda-bindings (its locality-domain enums came only with 13.4);
# the probe compiles one small CuTe DSL kernel on first use. They serve every
# GPU whose driver reports two locality domains: SM107, and SM100 / SM103
# parts such as B300.
# Where that support is missing they give -1 or None, and the caller keeps its
# ordinary path.

SM_ID_LIMIT = 256  # SM ids covered by SmDieMap.mask
_PROBE_HOPS = 48  # dependent loads per die and SM
_PROBE_SLOT = 65536  # bytes between the chain's loads
_PROBE_SLOTS = 512  # slots per die buffer (32 MiB)
_PROBE_ATTEMPTS = 3
# The other die's latency over the own die's, at least, for every SM.
_PROBE_MIN_RATIO = 1.2


# CUDA driver values (cuda.h) of the calls below
_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT = 149
_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL = 22
_MEM_LOCATION_TYPE_DEVICE = 1
_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN = 6
_MEM_ALLOCATION_TYPE_PINNED = 1
_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1
_MEM_ACCESS_FLAGS_PROT_READWRITE = 3


class _MemLocation(ctypes.Structure):
    """``CUmemLocation``; a locality-domain location packs its device and domain
    into the bytes of ``id`` (``localized.deviceId``, then
    ``localized.localityDomainId``)."""

    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemAllocationProp(ctypes.Structure):
    """``CUmemAllocationProp`` (``allocFlags``: 8 bytes of flags)."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _MemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_uint64),
    ]


class _MemAccessDesc(ctypes.Structure):
    """``CUmemAccessDesc``."""

    _fields_ = [("location", _MemLocation), ("flags", ctypes.c_int)]


class _Driver:
    """The CUDA driver calls of this module, on ``libcuda`` through ctypes: a
    driver with locality domains can run with a cuda-bindings older than the
    enums and the localized memory location they need, or with none. A call
    that fails raises RuntimeError."""

    def __init__(self) -> None:
        cu = ctypes.CDLL("libcuda.so.1")
        p, i32, u64, size = (
            ctypes.POINTER,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_size_t,
        )
        for name, args in {
            "cuInit": (ctypes.c_uint,),
            "cuDriverGetVersion": (p(i32),),
            "cuDeviceGetAttribute": (p(i32), i32, i32),
            "cuPointerGetAttribute": (p(i32), i32, u64),
            "cuMemGetAllocationGranularity": (p(size), p(_MemAllocationProp), i32),
            "cuMemAddressReserve": (p(u64), size, size, u64, u64),
            "cuMemCreate": (p(u64), size, p(_MemAllocationProp), u64),
            "cuMemMap": (u64, size, size, u64, u64),
            "cuMemSetAccess": (u64, size, p(_MemAccessDesc), size),
            "cuMemUnmap": (u64, size),
            "cuMemRelease": (u64,),
            "cuMemAddressFree": (u64, size),
        }.items():
            f = getattr(cu, name)
            f.argtypes, f.restype = args, i32
        self._cu = cu
        self.call("cuInit", 0)

    def call(self, name: str, *args: Any) -> None:
        result = getattr(self._cu, name)(*args)
        if result != 0:
            raise RuntimeError(f"{name} failed: CUDA driver error {result}")

    def out(self, name: str, ctype: Any, *args: Any) -> int:
        """The value a call writes to its first argument (of type ``ctype``)."""
        value = ctype()
        self.call(name, ctypes.byref(value), *args)
        return int(value.value)


@functools.cache
def _driver() -> _Driver:
    return _Driver()


def _index(device: torch.device | str | int | None) -> int:
    """The CUDA ordinal of ``device`` (:func:`_normalize_device`: a device that
    is not CUDA is a LocalityDomainError, not the CUDA device of its index)."""
    return int(_normalize_device(device).index)


def _require_cuda(device: torch.device | str | int | None) -> None:
    """LocalityDomainError for a ``device`` that is not CUDA, without a CUDA
    call, so also where no CUDA driver is loaded (None and an integer name CUDA
    devices)."""
    if device is not None and not isinstance(device, int):
        if torch.device(device).type != "cuda":
            raise LocalityDomainError(
                f"CUDA locality domains require a CUDA device, got {device}"
            )


def _domain_count(index: int) -> int | None:
    """The locality domains of device ``index``
    (``CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT``, at least 1), or None where
    the query fails (no driver library, a driver without the attribute, or
    another driver error): unknown, not to be remembered as one domain."""
    try:
        attr = _DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT
        return max(1, _driver().out("cuDeviceGetAttribute", ctypes.c_int, attr, index))
    except Exception:  # noqa: BLE001 - unknown for now: the caller's ordinary path
        return None


def pointer_domain(ptr: int) -> int:
    """The locality domain of the memory at address ``ptr``
    (``CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL``): -1 for memory not homed
    in one domain (ordinary allocations interleave both), or where the attribute
    cannot be read."""
    try:
        attr = _POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL
        return _driver().out("cuPointerGetAttribute", ctypes.c_int, attr, int(ptr))
    except Exception:  # noqa: BLE001
        return -1


class _Pending:
    """A mapping to release, in steps: a device synchronize (``sync``: kernels
    may still read it) and the unmaps (``ranges``, by default the whole address
    range), its physical allocations (``handles``), then its address range
    (``reserved``); each step is removed once done. A step that raises leaves the
    remaining ones for a later attempt. ``split_empty`` undoes a failed
    allocation through one too (``ranges``: the parts it mapped; no
    synchronize)."""

    __slots__ = ("device_index", "va", "size", "sync", "ranges", "handles", "reserved")

    def __init__(
        self, device_index, va, size, handles, ranges=None, reserved=True, sync=True
    ):
        self.device_index, self.va, self.size = device_index, va, size
        self.sync, self.reserved = sync, reserved
        self.ranges = [(va, size)] if ranges is None else list(ranges)
        self.handles = list(handles)

    def release(self) -> None:
        cu = _driver()
        if self.ranges and self.sync:
            torch.cuda.synchronize(self.device_index)
        while self.ranges:
            cu.call("cuMemUnmap", *self.ranges[0])
            self.ranges.pop(0)
        while self.handles:
            cu.call("cuMemRelease", self.handles[0])
            self.handles.pop(0)
        if self.reserved:
            cu.call("cuMemAddressFree", self.va, self.size)
            self.reserved = False


# _Pending mappings whose tensors are gone, released by release_deferred: one
# queue per device, so that draining one device never takes another device's
# mappings out of reach of a drain of that device running meanwhile (another
# thread's split_empty). No lock: a finalizer can run on a thread in the middle
# of the queues' own operations (a garbage collection at any bytecode), so
# _free only appends (and creates a queue with setdefault) and release_deferred
# only pops from the left, each atomic.
_DEFERRED: dict[int, collections.deque] = {}


def _queue(device_index: int) -> collections.deque:
    """The release queue of device ``device_index``."""
    return _DEFERRED.setdefault(device_index, collections.deque())


def _capturing(device_index: int) -> bool:
    """Whether the current stream of device ``device_index`` captures a CUDA graph."""
    with torch.cuda.device(device_index):
        return torch.cuda.is_current_stream_capturing()


def release_deferred(device: torch.device | str | int | None = None) -> None:
    """Release the memory of :func:`split_empty` allocations whose tensors are
    gone (queued by their finalizers) on ``device`` (None: every device): a
    device synchronize, then the unmap and the frees.

    Call it where no CUDA graph capture is underway on that device (every device
    with queued memory, for None), on any stream or thread: a device synchronize
    while any of its streams captures breaks that capture, and only the current
    stream's capture state can be queried (a mapping whose device's current
    stream captures stays queued). :func:`split_empty` calls it for its device
    first; otherwise freed allocations stay mapped until this is called. A
    mapping whose release fails goes back to the queue with its remaining steps
    (then a warning), and the others are still released; never raises, except
    LocalityDomainError for a ``device`` that is not CUDA."""
    if device is not None:
        indices = [_index(device)]
    else:
        while True:  # a finalizer may add a device's queue meanwhile
            try:
                indices = list(_DEFERRED)
                break
            except RuntimeError:
                continue
    errors: list = []
    for idx in indices:
        errors += _drain(_queue(idx))
    for err in errors:
        # after the requeue; a warning filter that raises does not escape
        with contextlib.suppress(Exception):
            warnings.warn(
                f"releasing locality-domain memory failed, kept for a retry: {err}",
                stacklevel=2,
            )


def _drain(q: collections.deque) -> list:
    """Release the mappings queued in ``q`` (one device's) now; a mapping queued
    meanwhile (on another thread, or by a finalizer on this one) waits. One that
    fails, or whose device's current stream captures, goes back to the queue
    with its remaining steps. The errors."""
    errors: list = []
    for _ in range(len(q)):
        try:
            p = q.popleft()
        except IndexError:  # another thread took the rest
            break
        try:
            if _capturing(p.device_index):
                q.append(p)
            else:
                p.release()
        except Exception as exc:  # noqa: BLE001 - kept for a retry
            q.append(p)
            errors.append(exc)
        except BaseException:  # an interrupt: kept, then raised
            q.append(p)
            raise
    return errors


def _free(device_index, va, size, handles) -> None:
    """Finalizer of a mapping (its tensors are gone): queued for
    :func:`release_deferred`. Not released here: a finalizer runs wherever the
    last tensor dies, possibly while another stream or thread captures a CUDA
    graph, which the release's device synchronize would break."""
    _queue(device_index).append(_Pending(device_index, va, size, handles))


class _Mapping:
    """The owner of a mapping: ``torch.as_tensor`` keeps it while any tensor over
    the memory lives. :meth:`own` (once the tensor exists) makes its finalizer
    queue the mapping (``_free``); until then a failure undoes it instead."""

    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }

    def own(self, device_index, va, size, handles) -> None:
        weakref.finalize(self, _free, device_index, va, size, handles)


def _prop(device_index: int, domain: int) -> _MemAllocationProp:
    """Pinned memory of device ``device_index`` homed in locality ``domain``."""
    location = _MemLocation(
        _MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN, device_index | domain << 8
    )
    return _MemAllocationProp(type=_MEM_ALLOCATION_TYPE_PINNED, location=location)


def _granularity(device_index: int) -> int:
    prop = ctypes.byref(_prop(device_index, 0))
    option = _MEM_ALLOC_GRANULARITY_RECOMMENDED
    return _driver().out("cuMemGetAllocationGranularity", ctypes.c_size_t, prop, option)


def split_empty(
    first: int, second: int, device: torch.device | str | int | None = None
) -> torch.Tensor | None:
    """An uninitialized uint8 tensor of ``first + second`` bytes whose bytes
    ``[0, first)`` are in locality domain 0's memory and ``[first, first +
    second)`` in domain 1's (``second`` 0: all in domain 0; ``first`` 0: all in
    domain 1), or None where that cannot be allocated or the placement reads back
    otherwise (:func:`pointer_domain`).

    One virtual address range, so the two parts are one contiguous tensor for any
    ``first``: the data starts ``(-first) mod granularity`` bytes into the range,
    so that the cut falls on a page boundary and no byte is in the wrong domain
    (at most two pages of padding). Driver memory, not PyTorch's caching
    allocator: once the last tensor over it is freed it is queued for
    :func:`release_deferred` (called first here for this device, or by the
    caller); a CUDA graph that reads it must not outlive its tensors. A failed
    allocation (the tensor's creation included) is undone; a step of that which
    fails is queued for :func:`release_deferred` with the ones after it.
    LocalityDomainError for a ``device`` that is not CUDA, also where no CUDA
    driver is loaded."""
    _require_cuda(device)
    try:
        cu = _driver()
    except Exception:  # noqa: BLE001 - no CUDA driver: the caller's ordinary path
        return None
    idx = _index(device)
    handles: list = []
    mapped: list = []
    va = 0
    size = 0
    try:
        release_deferred(idx)
        g = _granularity(idx)
        off = (-first) % g if first and second else 0
        size = -(-(off + first + second) // g) * g
        cut = off + first  # a multiple of g when both parts are present
        if first and second:
            parts = [(0, cut, 0), (cut, size - cut, 1)]
        else:
            parts = [(0, size, 0 if first else 1)]
        va = cu.out("cuMemAddressReserve", ctypes.c_uint64, size, 0, 0, 0)
        for start, n, dom in parts:
            prop = ctypes.byref(_prop(idx, dom))
            h = cu.out("cuMemCreate", ctypes.c_uint64, n, prop, 0)
            handles.append(h)
            cu.call("cuMemMap", va + start, n, 0, h, 0)
            mapped.append((va + start, n))
        access = _MemAccessDesc(
            _MemLocation(_MEM_LOCATION_TYPE_DEVICE, idx),
            _MEM_ACCESS_FLAGS_PROT_READWRITE,
        )
        cu.call("cuMemSetAccess", va, size, ctypes.byref(access), 1)
        ptr = va + off
        checks = [(ptr, 0), (ptr + first - 1, 0)] if first else []
        checks += [(ptr + first, 1), (ptr + first + second - 1, 1)] if second else []
        if any(pointer_domain(p) != d for p, d in checks):
            raise RuntimeError("placement")
        owner = _Mapping(ptr, first + second)
        tensor = torch.as_tensor(owner, device=torch.device("cuda", idx))
    except Exception:  # noqa: BLE001 - no locality-domain memory: the caller's ordinary path
        # undone in steps (nothing has used the memory: no synchronize); what
        # fails is left for release_deferred
        undo = _Pending(idx, va, size, handles, mapped, reserved=bool(va), sync=False)
        try:
            undo.release()
        except Exception:  # noqa: BLE001
            _queue(idx).append(undo)
        return None
    # the tensor exists: from now on its owner's finalizer releases the mapping
    owner.own(idx, va, size, handles)
    return tensor


@dataclass(frozen=True)
class SmDieMap:
    """The die of every SM of one device (:func:`sm_die_map`).

    ``dies[sm]`` is the die (0 or 1) of SM id ``sm`` (PTX ``%smid``), -1 for an
    id no SM has; ``counts`` are the SMs of die 0 and die 1; ``near_cycles`` and
    ``far_cycles`` are the median clocks of one dependent load that misses L2,
    from the SM's own die's memory and from the other die's.
    """

    dies: tuple[int, ...]
    counts: tuple[int, int]
    near_cycles: float
    far_cycles: float

    def die(self, sm: int) -> int:
        """The die of SM id ``sm``, -1 for an id no SM has."""
        return self.dies[sm] if 0 <= sm < len(self.dies) else -1

    def rank(self, sm: int) -> int:
        """The rank of SM id ``sm`` among its die's SMs, in SM id order."""
        d = self.die(sm)
        if d < 0:
            raise ValueError(f"no SM has id {sm}")
        return self.dies[:sm].count(d)

    def mask(self) -> tuple[int, ...]:
        """``SM_ID_LIMIT // 32`` words: bit ``b`` of word ``i`` set when SM id
        ``32 i + b`` is on die 1 (the form a kernel takes as constants)."""
        words = [0] * (SM_ID_LIMIT // 32)
        for sm, d in enumerate(self.dies):
            if d == 1:
                words[sm // 32] |= 1 << (sm % 32)
        return tuple(words)


_SM_DIE_MAPS: dict[int, SmDieMap | None] = {}


def sm_die_map(device: torch.device | str | int | None = None) -> SmDieMap | None:
    """The :class:`SmDieMap` of ``device``, probed once per process and device.

    One CTA per SM times chains of dependent loads from memory of each domain
    (:func:`split_empty`) after writing twice the L2's size elsewhere, so the
    loads miss L2; an SM's own die answers in 0.6-0.7x the time of the other.
    None where the device does not report two locality domains, or where the
    probe does not classify every SM (each SM's other die at least
    ``_PROBE_MIN_RATIO`` times slower, both dies present, SM ids below
    ``SM_ID_LIMIT``); both are cached. Also None, but not cached, so that a later
    call asks again: where the domain count cannot be queried, while the
    device's current stream captures a CUDA graph, or where the probe cannot
    run (its memory cannot be allocated, or it raises). The probe's memory is
    released before this returns (:func:`release_deferred`). The probe and that
    release synchronize the device, so call this where no CUDA graph capture is
    underway on the device, on any stream (only the current stream's capture
    can be queried). LocalityDomainError for a device that is not CUDA.
    """
    idx = _index(device)
    if idx in _SM_DIE_MAPS:
        return _SM_DIE_MAPS[idx]
    count = _domain_count(idx)
    if count is None:  # unknown for now: a later call queries again
        return None
    if count != _DOMAIN_COUNT:
        _SM_DIE_MAPS[idx] = None
        return None
    if _capturing(idx):
        return None
    failed = False
    try:
        with torch.cuda.device(idx):
            result = _probe(idx)
    except Exception:  # noqa: BLE001 - no map for now: the caller's ordinary path
        failed = True
    # the probe's chains and L2 flush (over 128 MiB) are gone with its frame;
    # no capture is underway on this device (checked above)
    release_deferred(idx)
    if failed:
        return None
    _SM_DIE_MAPS[idx] = result
    return result


def _chain(buf: torch.Tensor) -> None:
    """Fill ``buf`` (``_PROBE_SLOTS`` slots of ``_PROBE_SLOT`` bytes) with the
    chase: every 8-byte word of slot s holds the address of the same word in slot
    (s + 97) % _PROBE_SLOTS."""
    words = _PROBE_SLOT // 8
    s = torch.arange(_PROBE_SLOTS, device=buf.device, dtype=torch.int64)
    nxt = (s + 97) % _PROBE_SLOTS
    w = torch.arange(words, device=buf.device, dtype=torch.int64) * 8
    v = buf.data_ptr() + (nxt * _PROBE_SLOT).view(-1, 1) + w.view(1, -1)
    buf.view(torch.int64).copy_(v.view(-1))


def _median(values: list) -> float:
    return sorted(values)[len(values) // 2]


def _probe(idx: int) -> SmDieMap | None:
    """The map, or None where the timings do not classify every SM; raises
    where the probe cannot run (e.g. its memory cannot be allocated)."""
    from .locality_domain_probe import probe_latency

    nbytes = _PROBE_SLOT * _PROBE_SLOTS
    bufs = [split_empty(nbytes, 0, idx), split_empty(0, nbytes, idx)]
    if bufs[0] is None or bufs[1] is None:
        raise RuntimeError("no memory for the probe's chains")
    for b in bufs:
        _chain(b)
    props = torch.cuda.get_device_properties(idx)
    sms = props.multi_processor_count
    # The chains' lines must come from memory: the L2 keeps lines of the other
    # die too (written lines read back in about the same time from either die),
    # so every attempt first writes twice the L2's size elsewhere.
    half = max(props.L2_cache_size, 64 << 20)
    flush = split_empty(half, half, idx)
    if flush is None:
        raise RuntimeError("no memory for the probe's L2 flush")
    seen: dict = {}
    for i in range(_PROBE_ATTEMPTS):
        flush.fill_(i)
        rows = probe_latency(bufs[0], bufs[1], sms, _PROBE_HOPS, _PROBE_SLOT)
        for sm, t0, t1 in rows:
            seen.setdefault(sm, []).append((t0, t1))
        if len(seen) >= sms:
            break
    if len(seen) != sms or max(seen) >= SM_ID_LIMIT:
        return None
    dies = [-1] * (max(seen) + 1)
    counts = [0, 0]
    near, far = [], []
    for sm, ts in seen.items():
        t0 = _median([t[0] for t in ts])
        t1 = _median([t[1] for t in ts])
        if max(t0, t1) < _PROBE_MIN_RATIO * min(t0, t1):
            return None
        d = int(t1 < t0)
        dies[sm] = d
        counts[d] += 1
        near.append(min(t0, t1))
        far.append(max(t0, t1))
    if min(counts) == 0:
        return None
    return SmDieMap(tuple(dies), (counts[0], counts[1]), _median(near), _median(far))


# ---------------------------------------------------------------------------
# The %locality_domain_id register
# ---------------------------------------------------------------------------
#
# PTX %locality_domain_id gives the locality domain of the SM a thread runs on.
# ptxas knows it from CUDA 13.5, so a kernel that reads it
# (flashinfer.locality_domain_device.locality_domain_id) needs a CuTe DSL built
# with CUDA 13.5 or newer, and a driver of that version to load it.

_LOCALITY_DOMAIN_ID_TOOLKIT = (13, 5)
_LOCALITY_DOMAIN_ID_DRIVER = 13050


@functools.cache
def _dsl_cuda_version() -> tuple[int, int]:
    """The CUDA toolkit the CuTe DSL was built with, (0, 0) where unknown."""
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return int(CUDA_VERSION.major), int(CUDA_VERSION.minor)
    except (ImportError, AttributeError, TypeError, ValueError):
        return (0, 0)


@functools.cache
def _driver_version() -> int:
    """``cuDriverGetVersion`` (e.g. 13050), 0 where it cannot be read."""
    try:
        return _driver().out("cuDriverGetVersion", ctypes.c_int)
    except Exception:  # noqa: BLE001 - no driver library, or the call failed
        return 0


def _locality_domain_id_toolkit_reason() -> str | None:
    """Why a kernel reading ``%locality_domain_id`` cannot be compiled, or None."""
    toolkit = _dsl_cuda_version()
    if toolkit >= _LOCALITY_DOMAIN_ID_TOOLKIT:
        return None
    found = f"{toolkit[0]}.{toolkit[1]}" if toolkit != (0, 0) else "unknown"
    return (
        "%locality_domain_id requires a CUTLASS DSL built with CUDA 13.5 "
        f"or newer, but found {found}"
    )


def locality_domain_id_unsupported_reason(
    device: torch.device | str | int | None = None,
) -> str | None:
    """Why a kernel reading ``%locality_domain_id`` cannot run on ``device``, or
    None: it needs a CuTe DSL built with CUDA 13.5 or newer, a CUDA 13.5 driver,
    and a device that reports two locality domains. Unlike
    :func:`locality_domain_unsupported_reason`, this compiles nothing and
    creates no streams."""
    reason = _locality_domain_id_toolkit_reason()
    if reason is not None:
        return reason
    driver = _driver_version()
    if driver < _LOCALITY_DOMAIN_ID_DRIVER:
        found = str(driver) if driver else "unknown"
        return (
            "%locality_domain_id requires a CUDA 13.5-compatible driver "
            f"(cuDriverGetVersion >= {_LOCALITY_DOMAIN_ID_DRIVER}), but found {found}"
        )
    try:
        count = _domain_count(_index(device))
    except (RuntimeError, ValueError) as exc:
        return str(exc)
    if count is None:
        return "cannot query the CUDA locality-domain count"
    if count < _DOMAIN_COUNT:
        return (
            "%locality_domain_id scheduling requires at least two locality "
            f"domains, but the device exposes {count}"
        )
    return None


__all__ = [
    "LocalizedDomains",
    "LocalityDomainPools",
    "LocalityDomainError",
    "SM_ID_LIMIT",
    "SmDieMap",
    "SmSplit",
    "get_localized_domains",
    "get_locality_domain_pools",
    "locality_domain_id_unsupported_reason",
    "locality_domain_unsupported_reason",
    "pointer_domain",
    "release_deferred",
    "sm_die_map",
    "split_empty",
]
