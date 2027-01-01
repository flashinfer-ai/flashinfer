# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Code imported from TensorRT-LLM/tensorrt_llm/_mnnvl_utils.py
import ctypes
import logging
import os
import socket
import threading

from dataclasses import dataclass
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING
import pynvml

logger = logging.getLogger(__name__)

import torch

try:
    # cuda-python >= 12.9 (has cuda.bindings.driver)
    from cuda.bindings import driver as cuda
except ImportError:
    try:
        # cuda-python < 12.9 (no cuda.bindings.driver, use cuda as driver)
        # from cuda import cuda is not available in cuda-python >= 13.0
        from cuda import cuda
    except ImportError as e:
        raise ImportError(
            "Could not import the 'cuda' module. "
            "Please install cuda-python that matches your CUDA version."
        ) from e

from ..cuda_utils import checkCudaErrors
from .dlpack_utils import create_dlpack_capsule, pack_strided_memory
from .mapping import Mapping

from .abstractions import CommBackend
from .comm_backend import (  # noqa: F401
    MPIBackend,
    MpiComm,
    TorchDistBackend,
)
from .fd_exchange import broadcast_fd, exchange_fds

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

# mpi4py only exports MPI_COMM_TYPE_SHARED, so we define OMPI_COMM_TYPE_HOST here
OMPI_COMM_TYPE_HOST = 9

# Constants from C++ header
SIGNAL_PAD_SIZE = 2048  # kSIGNAL_PAD_SIZE from header

MNNVL_DEBUG = False


def round_up(val: int, gran: int) -> int:
    """Efficient implementation assuming gran is a power of 2"""
    return (val + gran - 1) & ~(gran - 1)


def create_tensor_from_cuda_memory(
    ptr: int, shape: tuple, dtype: torch.dtype, device_id: int
) -> torch.Tensor:
    r"""Wrap a CUDA memory allocation as a PyTorch tensor via DLPack.

    Parameters
    ----------
    ptr : int
        CUDA memory pointer (device address) as an integer.
    shape : tuple
        Desired tensor shape.
    dtype : torch.dtype
        Element dtype of the resulting tensor.
    device_id : int
        CUDA device ID hosting ``ptr``.

    Returns
    -------
    torch.Tensor
        A tensor that views the provided device memory.
    """
    # Calculate total size in elements
    numel = 1
    for dim in shape:
        numel *= dim

    # Get element size in bytes
    element_size = torch.tensor([], dtype=dtype).element_size()

    # Create DLPack capsule for contiguous memory (stride = element_size, num_segments = numel)
    capsule_wrapper = create_dlpack_capsule(
        ptr, element_size, element_size, numel, dtype, device_id
    )

    # Convert to tensor and reshape
    tensor = torch.utils.dlpack.from_dlpack(capsule_wrapper.capsule)
    tensor._capsule_wrapper = capsule_wrapper  # Keep reference to prevent GC

    # Reshape to desired shape
    return tensor.view(shape)


def test_cuda_memory_access(ptr: int, size: int, device_id: int) -> bool:
    """
    Test if CUDA memory at ptr is accessible by trying to read/write a small amount.

    Args:
        ptr: CUDA memory pointer
        size: Size of memory region
        device_id: CUDA device ID

    Returns:
        True if memory is accessible, False otherwise
    """
    try:
        # Test with a small 4-byte read/write
        test_size = min(4, size)
        host_data = bytearray(test_size)

        # Try to copy from device to host
        checkCudaErrors(cuda.cuMemcpyDtoH(host_data, ptr, test_size))

        # Try to copy back from host to device
        checkCudaErrors(cuda.cuMemcpyHtoD(ptr, host_data, test_size))

        logger.debug("Memory access test PASSED for ptr=0x%x", ptr)
        return True
    except Exception as e:
        logger.debug("Memory access test FAILED for ptr=0x%x: %s", ptr, e)
        return False


def alloc_and_copy_to_cuda(host_ptr_array: List[int]) -> Optional[int]:
    r"""Allocate a device buffer holding the supplied host pointer array.

    The host pointers are packed into a ``uint64`` array, copied to device,
    and the resulting device pointer is returned.

    Parameters
    ----------
    host_ptr_array : list[int]
        Sequence of host-side pointer values (interpreted as ``uint64``).

    Returns
    -------
    Optional[int]
        Device pointer to the packed array, or ``None`` if
        ``host_ptr_array`` is empty.
    """
    if not host_ptr_array:
        return None

    ArrayType = ctypes.c_uint64 * len(host_ptr_array)
    c_array = ArrayType(*host_ptr_array)
    size_in_bytes = ctypes.sizeof(c_array)

    device_ptr: cuda.CUdeviceptr = checkCudaErrors(cuda.cuMemAlloc(size_in_bytes))
    checkCudaErrors(
        cuda.cuMemcpyHtoD(device_ptr, ctypes.addressof(c_array), size_in_bytes)
    )
    # c_array should be freed by GC

    return int(device_ptr)


@dataclass
class MnnvlConfig:
    """Configuration for MNNVL memory management"""

    comm_backend: Optional[CommBackend] = None
    allocation_granularity: int = 0
    fabric_page_size: int = 1 << 29  # 512MB


@dataclass
class _MnnvlAllocationRecord:
    comm: CommBackend
    comm_size: int
    comm_rank: int
    aligned_size: int
    mem_handles: List[Any]
    start_address: int
    rank_stride: int
    address_offset: int
    # CUmemAllocationHandleType the allocation is shared through.
    handle_type: Any
    mapped: bool = True


class MnnvlMemory:  # type: ignore[no-redef]
    initialized: bool = False

    current_mem_offset: int = 0
    current_rank_stride: int = 0  # stride for ranks and also address space size.
    current_comm_size: int = 0  # number of rank segments in the current reservation
    current_start_address: int = 0

    # allocation granularity
    allocation_granularity: int = 0

    # fabric address page size (512 MB)
    fabric_page_size: int = 1 << 29

    # MPI communicator
    comm: Optional[CommBackend] = None

    dev_id: int = None

    allocated_map: Dict[int, Any] = {}
    address_refcnt: Dict[int, Any] = {}
    # Callers serialize collective opens. The last local owner can still
    # disappear mid-vote; never hold this lock across a collective.
    _arena_lock = threading.RLock()
    # Failed unmaps block reuse. Only reservations with no live users may be
    # retried on the next open; remember their original byte extent.
    _pending_unmaps: Dict[int, List[Tuple[int, int, Any]]] = {}
    _pending_releases: List[Any] = []
    _orphaned_reservations: Dict[int, int] = {}

    config: Optional[MnnvlConfig] = None

    def __init__(self, mapping: Mapping, size: int):
        self.mapping = mapping
        self.segment_size = size
        self.ptr, self.rank_stride = MnnvlMemory.open_mnnvl_memory(self.mapping, size)

    def __del__(self):
        if not sys.is_finalizing():
            # When open_mnnvl_memory fails, self.ptr may not be set. In that case, we should not call close_mnnvl_memory.
            if hasattr(self, "ptr"):
                MnnvlMemory.close_mnnvl_memory(self.ptr)

    @property
    def mapped(self) -> bool:
        return MnnvlMemory.allocated_map[self.ptr].mapped

    @property
    def fabric_handles(self) -> bool:
        """True if the allocation is shared through FABRIC handles, False for
        POSIX file descriptors."""
        return MnnvlMemory.allocated_map[self.ptr].handle_type == _FABRIC_HANDLE

    @property
    def local_mem_handle(self) -> int:
        """This rank's ``CUmemGenericAllocationHandle`` backing the allocation."""
        record = MnnvlMemory.allocated_map[self.ptr]
        return int(record.mem_handles[record.comm_rank])

    def as_torch_strided_tensor(self, dtype):
        num_segments = MnnvlMemory.allocated_map[self.ptr].comm_size
        return pack_strided_memory(
            self.ptr,
            self.segment_size,
            self.rank_stride,
            num_segments,
            dtype,
            MnnvlMemory.dev_id,
            owner=self,
        )

    @staticmethod
    def initialize():
        if not MnnvlMemory.initialized:
            # use a dummy torch CUDA tensor to trigger CUDA context initialization
            _ = torch.empty(1, device="cuda")
            # ensure nvml is initialized.
            try:
                pynvml.nvmlDeviceGetCount()
            except pynvml.NVMLError_Uninitialized:
                pynvml.nvmlInit()
            MnnvlMemory.initialized = True

    @staticmethod
    def set_comm_from_config(mapping: Mapping, config: MnnvlConfig = None):
        MnnvlMemory.config = config or MnnvlConfig(comm_backend=MPIBackend())  # type: ignore[attr-defined]
        comm = config.comm_backend.Split(
            mapping.pp_rank * mapping.cp_size + mapping.cp_rank, mapping.tp_rank
        )
        MnnvlMemory.comm = comm  # type: ignore[assignment]

    @staticmethod
    def get_comm(mapping: Mapping):
        if MnnvlMemory.comm is not None:
            return MnnvlMemory.comm
        comm = MpiComm().Split(
            mapping.pp_rank * mapping.cp_size + mapping.cp_rank, mapping.tp_rank
        )
        MnnvlMemory.comm = comm
        return comm

    @staticmethod
    def uses_fabric_handles(comm: CommBackend, dev_id: int) -> bool:
        """Return True if MNNVL memory shared over ``comm`` starts with FABRIC
        handles.

        Collective over ``comm``. This is the precheck of
        :func:`choose_mnnvl_handle_type`: a FABRIC allocation that fails on a
        single host still falls back to POSIX file descriptors (see
        :func:`allocate_mnnvl_handles`), so :attr:`fabric_handles` of an
        allocation tells what it uses.
        """
        return choose_mnnvl_handle_type(comm, dev_id)[0] == _FABRIC_HANDLE

    @staticmethod
    def get_allocation_prop(dev_id: int, handle_type: Any):
        location = cuda.CUmemLocation()
        location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        location.id = dev_id
        allocation_prop = cuda.CUmemAllocationProp()
        allocation_prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        allocation_prop.location = location
        allocation_prop.requestedHandleTypes = handle_type
        return allocation_prop

    @staticmethod
    def get_allocation_granularity(dev_id: int):
        """Return the recommended granularity of both FABRIC and POSIX file
        descriptor allocations, so an allocation keeps its size when it falls
        back from one handle type to the other."""
        if MnnvlMemory.allocation_granularity != 0:
            return MnnvlMemory.allocation_granularity
        option = cuda.CUmemAllocationGranularity_flags(
            cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        )
        granularity = 1
        for handle_type in (_FABRIC_HANDLE, _POSIX_FD_HANDLE):
            allocation_prop = MnnvlMemory.get_allocation_prop(dev_id, handle_type)
            try:
                handle_granularity = checkCudaErrors(
                    cuda.cuMemGetAllocationGranularity(
                        prop=allocation_prop, option=option
                    )
                )
            except RuntimeError:
                # The driver does not support this handle type.
                continue
            # Granularities are powers of two, so the larger is a multiple of both.
            granularity = max(granularity, handle_granularity)
        MnnvlMemory.allocation_granularity = granularity
        return MnnvlMemory.allocation_granularity

    @staticmethod
    def _create_and_map_handles(
        comm: CommBackend,
        aligned_size: int,
        start_address: int,
        rank_stride: int,
        address_offset: int,
    ) -> Tuple[List[Any], Any]:
        """Back and map every rank's segment; return the handles and their type.

        Collective over ``comm``.
        """
        dev = checkCudaErrors(cuda.cuCtxGetDevice())
        dev_id = int(dev)
        assert dev_id == MnnvlMemory.dev_id, (
            f"Different dev_id found dev_id={dev_id} but "
            f"MnnvlMemory.dev_id={MnnvlMemory.dev_id}"
        )
        mem_handles, handle_type = allocate_mnnvl_handles(
            comm,
            dev_id,
            lambda handle_type: (
                MnnvlMemory.get_allocation_prop(dev_id, handle_type),
                aligned_size,
            ),
        )

        mapped = []
        error = None
        try:
            try:
                madesc = cuda.CUmemAccessDesc()
                prop = MnnvlMemory.get_allocation_prop(dev_id, handle_type)
                madesc.location = prop.location
                madesc.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                for i, handle in enumerate(mem_handles):
                    ptr = start_address + rank_stride * i + address_offset
                    checkCudaErrors(cuda.cuMemMap(ptr, aligned_size, 0, handle, 0))
                    mapped.append(ptr)
                    checkCudaErrors(cuda.cuMemSetAccess(ptr, aligned_size, [madesc], 1))
            except Exception as exc:
                error = repr(exc)

            errors = comm.allgather(error)
            if any(errors):
                raise RuntimeError(
                    "MNNVL mapping failed:\n" + _format_rank_errors(errors)
                )
        except BaseException:
            # Unmap before the outer rollback releases the VA, even on interruption.
            with MnnvlMemory._arena_lock:
                for i, handle in enumerate(mem_handles):
                    if i < len(mapped):
                        MnnvlMemory._discard_segment(
                            start_address, mapped[i], aligned_size, handle
                        )
                    else:
                        MnnvlMemory._release_handle(handle)
            raise
        return mem_handles, handle_type

    @staticmethod
    def _reserve_address(comm_size: int, size: int) -> Tuple[int, int]:
        page_count = (
            size + MnnvlMemory.fabric_page_size - 1
        ) // MnnvlMemory.fabric_page_size
        current_rank_stride = page_count * MnnvlMemory.fabric_page_size
        logging.info(
            f"[MnnvlMemory] creating address with stride={current_rank_stride}"
        )
        address_size = current_rank_stride * comm_size
        ptr = checkCudaErrors(
            cuda.cuMemAddressReserve(address_size, MnnvlMemory.fabric_page_size, 0, 0)
        )
        return int(ptr), current_rank_stride

    @staticmethod
    def new_mnnvl_memory_address(mapping: Mapping, size: int):
        comm_size = MnnvlMemory.get_comm(mapping).Get_size()
        start, stride = MnnvlMemory._reserve_address(comm_size, size)
        MnnvlMemory.current_start_address = start
        MnnvlMemory.current_rank_stride = stride
        MnnvlMemory.current_comm_size = comm_size
        MnnvlMemory.current_mem_offset = 0

    @staticmethod
    def _release_handle(handle: Any) -> None:
        try:
            checkCudaErrors(cuda.cuMemRelease(handle))
        except Exception as exc:
            MnnvlMemory._pending_releases.append(handle)
            logger.warning("MNNVL cleanup: cannot release handle: %s", str(exc))

    @staticmethod
    def _retry_releases() -> None:
        # A failed release owns a handle, but no longer needs the VA.
        handles, MnnvlMemory._pending_releases = MnnvlMemory._pending_releases, []
        for handle in handles:
            MnnvlMemory._release_handle(handle)

    @staticmethod
    def _discard_segment(start: int, ptr: int, size: int, handle: Any) -> None:
        try:
            checkCudaErrors(cuda.cuMemUnmap(ptr, size))
        except Exception as exc:
            MnnvlMemory._pending_unmaps.setdefault(start, []).append(
                (ptr, size, handle)
            )
            logger.warning("MNNVL cleanup: cannot unmap %#x: %s", ptr, str(exc))
            return
        MnnvlMemory._release_handle(handle)

    @staticmethod
    def _release_reservation(start: int, extent: int, *, retry: bool = True):
        """Reclaim an unused VA, retaining only failed work for the next open."""
        pending = MnnvlMemory._pending_unmaps
        orphans = MnnvlMemory._orphaned_reservations
        if retry:
            for ptr, size, handle in pending.pop(start, []):
                MnnvlMemory._discard_segment(start, ptr, size, handle)
        # CUDA forbids freeing a VA range with any remaining mappings.
        if start in pending:
            orphans[start] = extent
            return
        try:
            checkCudaErrors(cuda.cuMemAddressFree(cuda.CUdeviceptr(start), extent))
        except Exception as exc:
            orphans[start] = extent
            logger.warning("MNNVL cleanup: cannot free %#x: %s", start, str(exc))
        else:
            orphans.pop(start, None)

    @staticmethod
    def open_mnnvl_memory(mapping: Mapping, size: int):
        dev = checkCudaErrors(cuda.cuCtxGetDevice())
        dev_id = int(dev)
        if MnnvlMemory.dev_id is None:
            MnnvlMemory.dev_id = dev_id
        assert dev_id == MnnvlMemory.dev_id, (
            f"Different dev_id found dev_id={dev_id} but MnnvlMemory.dev_id={MnnvlMemory.dev_id}"
        )
        comm = MnnvlMemory.get_comm(mapping)
        comm_rank = comm.Get_rank()
        comm_size = comm.Get_size()
        granularity = MnnvlMemory.get_allocation_granularity(dev_id)
        aligned_size = (size + granularity - 1) // granularity * granularity

        with MnnvlMemory._arena_lock:
            MnnvlMemory._retry_releases()
            for start, extent in list(MnnvlMemory._orphaned_reservations.items()):
                MnnvlMemory._release_reservation(start, extent)
            start = MnnvlMemory.current_start_address
            stride = MnnvlMemory.current_rank_stride
            offset = MnnvlMemory.current_mem_offset
            reuse = (
                comm_size == MnnvlMemory.current_comm_size
                and offset + aligned_size <= stride
                and start not in MnnvlMemory._pending_unmaps
            )
            if reuse:
                # Pin before the first allgather. On success the allocation
                # takes over this reference; on failure we drop it below.
                MnnvlMemory.address_refcnt[start] = (
                    MnnvlMemory.address_refcnt.get(start, 0) + 1
                )
        reserved = False
        error = None
        if not reuse:
            try:
                start, stride = MnnvlMemory._reserve_address(comm_size, aligned_size)
                offset = 0
                reserved = True
            except Exception as exc:
                error = repr(exc)

        try:
            # Reusing ranks must join this check too, before handle exchange.
            sizes, errors = zip(*comm.allgather((size, error)), strict=True)
            if any(errors):
                raise RuntimeError(
                    "MNNVL reservation failed:\n" + _format_rank_errors(errors)
                )
            if len(sizes) != comm_size or any(s != size for s in sizes):
                raise ValueError("MNNVL allocation sizes must match across ranks.")
            mem_handles, handle_type = MnnvlMemory._create_and_map_handles(
                comm, aligned_size, start, stride, offset
            )
        except BaseException:
            with MnnvlMemory._arena_lock:
                if reserved:
                    MnnvlMemory._release_reservation(
                        start, comm_size * stride, retry=False
                    )
                elif reuse:
                    MnnvlMemory._drop_reference(start, comm_size * stride)
            raise

        ptr = start + offset
        record = _MnnvlAllocationRecord(
            comm=comm,
            comm_size=comm_size,
            comm_rank=comm_rank,
            aligned_size=aligned_size,
            mem_handles=mem_handles,
            start_address=start,
            rank_stride=stride,
            address_offset=offset,
            handle_type=handle_type,
        )
        with MnnvlMemory._arena_lock:
            MnnvlMemory.allocated_map[ptr] = record
            if reserved:
                MnnvlMemory.address_refcnt[start] = 1
            MnnvlMemory.current_start_address = start
            MnnvlMemory.current_rank_stride = stride
            MnnvlMemory.current_comm_size = comm_size
            MnnvlMemory.current_mem_offset = offset + aligned_size
        return ptr, stride

    @staticmethod
    def _unmap_and_release_handles(record: _MnnvlAllocationRecord) -> None:
        for i in range(record.comm_size):
            rank_ptr = (
                record.start_address + i * record.rank_stride + record.address_offset
            )
            checkCudaErrors(cuda.cuMemUnmap(rank_ptr, record.aligned_size))
            checkCudaErrors(cuda.cuMemRelease(record.mem_handles[i]))

    @staticmethod
    def close_mnnvl_memory(ptr: int):
        with MnnvlMemory._arena_lock:
            MnnvlMemory._retry_releases()
            record = MnnvlMemory.allocated_map.pop(ptr)
            if record.mapped:
                # Unlike a checkpoint unmap, close must relinquish ownership
                # even when the driver rejects cleanup of one segment.
                for i, handle in enumerate(record.mem_handles):
                    MnnvlMemory._discard_segment(
                        record.start_address,
                        ptr + i * record.rank_stride,
                        record.aligned_size,
                        handle,
                    )
            MnnvlMemory._drop_reference(
                record.start_address, record.comm_size * record.rank_stride
            )

    @staticmethod
    def _drop_reference(start: int, extent: int) -> None:
        MnnvlMemory.address_refcnt[start] -= 1
        if MnnvlMemory.address_refcnt[start] == 0:
            MnnvlMemory.address_refcnt.pop(start)
            if start == MnnvlMemory.current_start_address:
                MnnvlMemory.current_start_address = 0
                MnnvlMemory.current_rank_stride = 0
                MnnvlMemory.current_comm_size = 0
                MnnvlMemory.current_mem_offset = 0
            MnnvlMemory._release_reservation(start, extent)

    @staticmethod
    def support_nvlink(need_all_up: bool = True):
        dev_id = torch.cuda.current_device()
        # NVML initialization is reference-counted, so this pair is safe
        # whether or not the caller has already initialized NVML.
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev_id)
            link_count = pynvml.NVML_NVLINK_MAX_LINKS
            active_links = 0
            available_links = 0
            for link_idx in range(link_count):
                try:
                    if pynvml.nvmlDeviceGetNvLinkCapability(
                        handle, link_idx, pynvml.NVML_NVLINK_CAP_P2P_SUPPORTED
                    ):
                        is_active = pynvml.nvmlDeviceGetNvLinkState(handle, link_idx)
                        available_links += 1
                        if is_active:
                            active_links += 1
                except (
                    pynvml.NVMLError_NotSupported,
                    pynvml.NVMLError_InvalidArgument,
                ):
                    # Link indices beyond the device's link count raise
                    # InvalidArgument on some platforms (e.g. B200).
                    continue
        finally:
            pynvml.nvmlShutdown()
        return (
            active_links == available_links and available_links > 0
            if need_all_up
            else available_links > 0
        )

    @staticmethod
    def supports_mnnvl() -> bool:
        # TODO:
        # We check if it has all NVLink up now.
        # But it is not equivalent to MNNVL support.
        # May need better support check.
        support_nvlink_and_all_up = MnnvlMemory.support_nvlink(True)
        return support_nvlink_and_all_up


def is_mnnvl_fabric_supported(device_idx: int) -> bool:
    fabric_handle_supported = checkCudaErrors(
        cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
            device_idx,
        )
    )
    if fabric_handle_supported == 0:
        return False

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
        fabric_info = pynvml.c_nvmlGpuFabricInfoV_t()
        pynvml.nvmlDeviceGetGpuFabricInfoV(handle, ctypes.byref(fabric_info))
        return (
            fabric_info.state >= pynvml.NVML_GPU_FABRIC_STATE_COMPLETED
            # A binary UUID may start with zero; only an all-zero UUID is absent.
            and any(fabric_info.clusterUuid)
        )
    finally:
        pynvml.nvmlShutdown()


def is_multicast_supported(device_idx: int) -> bool:
    """Return True if the device supports NVLink multicast (cuMulticastCreate; SM90+ NVLink)."""
    try:
        multicast_supported = checkCudaErrors(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
                device_idx,
            )
        )
        return multicast_supported != 0
    except Exception:
        return False


def all_ranks_agree(comm: CommBackend, local: bool) -> bool:
    """AND-reduce a per-rank boolean over the group (True iff every rank is True)."""
    return all(comm.allgather(local))


def all_ranks_support_mnnvl(
    local_supported: bool,
    world_size: int,
    comm_backend: CommBackend | None = None,
    group: "ProcessGroup | None" = None,
) -> bool:
    """Return True only if every rank supports MNNVL.

    All ranks must build the same workspace type or the collective rendezvous
    deadlocks, so we AND-reduce the per-rank probe. Must be called on every rank
    unconditionally.
    """
    if world_size <= 1:
        return local_supported

    comm = comm_backend
    if comm is None:
        import torch.distributed as dist

        comm = TorchDistBackend(group=group) if dist.is_initialized() else MPIBackend()

    comm_size = comm.Get_size()
    if comm_size != world_size:
        logger.warning(
            "[MNNVL] capability-vote comm size %d != world_size %d; disabling "
            "MNNVL auto-selection. Pass a comm_backend/group scoped to the "
            "workspace ranks to enable it.",
            comm_size,
            world_size,
        )
        return False

    return all_ranks_agree(comm, local_supported)


_FABRIC_HANDLE = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
_POSIX_FD_HANDLE = (
    cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
)
_IMEX_HINT = (
    "FABRIC handles need IMEX channel 0 (/dev/nvidia-caps-imex-channels/channel0; pass it "
    "into containers with --device or NVIDIA_IMEX_CHANNELS=0) and, across hosts, the "
    "nvidia-imex service on every node of the NVLink domain."
)


# Warn about a FABRIC fallback once per process; later fallbacks log at debug level.
_fabric_fallback_warned = False


def _local_fabric_status(dev_id: int) -> Tuple[Optional[str], bytes]:
    """Return why this GPU cannot use FABRIC handles (``None`` if it can) and
    its NVML fabric cluster UUID (empty unless the fabric state is completed)."""
    try:
        supported = checkCudaErrors(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                dev_id,
            )
        )
    except RuntimeError as exc:
        return f"querying the FABRIC handle attribute failed: {exc}", b""
    if not supported:
        return "the driver does not support FABRIC handles", b""
    try:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev_id)
            fabric_info = pynvml.c_nvmlGpuFabricInfoV_t()
            pynvml.nvmlDeviceGetGpuFabricInfoV(handle, ctypes.byref(fabric_info))
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return None, b""
    if fabric_info.state < pynvml.NVML_GPU_FABRIC_STATE_COMPLETED:
        return None, b""
    return None, bytes(fabric_info.clusterUuid)


def choose_mnnvl_handle_type(comm: CommBackend, dev_id: int) -> Tuple[Any, bool]:
    """Choose FABRIC handles or POSIX file descriptors for MNNVL memory shared
    over ``comm``; return the handle type and whether the group is on a single
    host.

    Collective over ``comm``; every rank gets the same answer, which depends
    only on what the ranks report now. On one host, FABRIC is chosen when
    every GPU reports FABRIC support and POSIX file descriptors otherwise.
    Across hosts, every GPU must support FABRIC handles and report the same
    non-zero NVML fabric cluster UUID; otherwise this raises with each rank's
    reason, since file descriptors cannot cross hosts.
    """
    reason, cluster_uuid = _local_fabric_status(dev_id)
    status = comm.allgather((socket.gethostname(), reason, cluster_uuid))
    if len({host for host, _, _ in status}) == 1:
        if all(reason is None for _, reason, _ in status):
            return _FABRIC_HANDLE, True
        return _POSIX_FD_HANDLE, True
    problems = []
    for rank, (host, reason, uuid) in enumerate(status):
        if reason is not None:
            problems.append(f"rank {rank} on {host}: {reason}")
        elif not any(uuid):
            problems.append(
                f"rank {rank} on {host}: the GPU is not in a completed NVLink "
                "fabric cluster (NVML clusterUuid unset)"
            )
    if not problems and len({uuid for _, _, uuid in status}) > 1:
        problems = [
            f"rank {rank} on {host}: NVLink fabric cluster {uuid.hex()}"
            for rank, (host, _, uuid) in enumerate(status)
        ]
        problems.insert(0, "the ranks are in different NVLink domains")
    if problems:
        raise RuntimeError(
            "[MNNVL] memory shared across hosts needs FABRIC handles within one "
            "NVLink domain:\n  " + "\n  ".join(problems) + "\n" + _IMEX_HINT
        )
    return _FABRIC_HANDLE, False


def _create_and_import_handles(
    comm: CommBackend, prop: Any, size: int, local_error: Optional[str] = None
) -> Tuple[Optional[List[Any]], List[Optional[str]]]:
    """Make one attempt to back ``size`` bytes on every rank and import every
    peer's allocation.

    Collective over ``comm``. Returns the per-rank allocation handles (this
    rank's own at its index) and each rank's error, which is ``None`` on
    success. When any rank fails, the handles are ``None`` and everything this
    rank created or imported is released, so the caller can retry. A
    ``local_error`` (this rank could not prepare the attempt) skips the
    allocation and is gathered as this rank's error, so every rank still makes
    the same collective calls.
    """
    rank, size_of_group = comm.Get_rank(), comm.Get_size()
    handle_type = prop.requestedHandleTypes if prop is not None else None
    local_handle = None
    exported = None
    error = local_error
    if error is None:
        try:
            local_handle = checkCudaErrors(cuda.cuMemCreate(size, prop, 0))
            exported = checkCudaErrors(
                cuda.cuMemExportToShareableHandle(local_handle, handle_type, 0)
            )
        except RuntimeError as exc:
            error = f"creating or exporting the allocation failed: {exc}"
    errors = list(comm.allgather(error))
    if any(errors):
        if exported is not None and handle_type == _POSIX_FD_HANDLE:
            os.close(int(exported))
        if local_handle is not None:
            checkCudaErrors(cuda.cuMemRelease(local_handle))
        return None, errors

    if handle_type == _FABRIC_HANDLE:
        shareable: Sequence[Any] = comm.allgather(exported.data)
    else:
        # The exchange returns this rank's own fd (not a dup) at its index, so
        # closing every returned fd below closes it exactly once.
        try:
            shareable = exchange_fds(comm, int(exported))
        except BaseException:
            os.close(int(exported))
            checkCudaErrors(cuda.cuMemRelease(local_handle))
            raise
    handles: List[Any] = [None] * size_of_group
    handles[rank] = local_handle
    error = None
    try:
        for peer in range(size_of_group):
            if peer != rank:
                try:
                    handles[peer] = checkCudaErrors(
                        cuda.cuMemImportFromShareableHandle(
                            shareable[peer], handle_type
                        )
                    )
                except RuntimeError as exc:
                    error = f"importing the allocation of rank {peer} failed: {exc}"
                    break
    finally:
        if handle_type == _POSIX_FD_HANDLE:
            for fd in shareable:
                os.close(int(fd))
    errors = list(comm.allgather(error))
    if any(errors):
        for handle in handles:
            if handle is not None:
                checkCudaErrors(cuda.cuMemRelease(handle))
        return None, errors
    return handles, errors


def _format_rank_errors(errors: Sequence[Optional[str]]) -> str:
    return "\n".join(
        f"  rank {rank}: {error}" for rank, error in enumerate(errors) if error
    )


def _make_prop_or_error(
    make_prop: Callable[[Any], Tuple[Any, int]], handle_type: Any
) -> Tuple[Any, int, Optional[str]]:
    """``make_prop(handle_type)``, with a failure returned as this rank's error
    for :func:`_create_and_import_handles` instead of raised before the
    exchange its peers enter."""
    try:
        prop, size = make_prop(handle_type)
        return prop, size, None
    except Exception as exc:  # noqa: BLE001 - gathered with the allocation errors
        return (
            None,
            0,
            f"querying the allocation properties failed: {type(exc).__name__}: {exc}",
        )


def allocate_mnnvl_handles(
    comm: CommBackend,
    dev_id: int,
    make_prop: Callable[[Any], Tuple[Any, int]],
) -> Tuple[List[Any], Any]:
    """Back MNNVL memory on every rank and import every peer's allocation.

    ``make_prop(handle_type)`` returns the ``CUmemAllocationProp`` and the size
    to allocate with that handle type. Collective over ``comm``. Returns the
    per-rank allocation handles (this rank's own at its index) and the handle
    type used: the one :func:`choose_mnnvl_handle_type` picks or, when FABRIC
    handles fail on a single host (e.g. without an IMEX channel), POSIX file
    descriptors. Each call decides on its own, so every allocation over a host
    without usable FABRIC handles tries them first. A ``make_prop`` failure on
    one rank is gathered like an allocation failure, so every rank retries or
    raises alike.
    """
    global _fabric_fallback_warned
    handle_type, single_host = choose_mnnvl_handle_type(comm, dev_id)
    prop, size, local_error = _make_prop_or_error(make_prop, handle_type)
    handles, errors = _create_and_import_handles(comm, prop, size, local_error)
    if handles is not None:
        return handles, handle_type
    failure = _format_rank_errors(errors)
    if handle_type == _FABRIC_HANDLE and single_host:
        log = logger.debug if _fabric_fallback_warned else logger.warning
        _fabric_fallback_warned = True
        log(
            "[MNNVL] FABRIC handles failed on this host; using POSIX file "
            "descriptors instead:\n%s\n%s",
            failure,
            _IMEX_HINT,
        )
        handle_type = _POSIX_FD_HANDLE
        prop, size, local_error = _make_prop_or_error(make_prop, handle_type)
        handles, errors = _create_and_import_handles(comm, prop, size, local_error)
        if handles is not None:
            return handles, handle_type
        failure = _format_rank_errors(errors)
    kind = "FABRIC" if handle_type == _FABRIC_HANDLE else "POSIX file descriptor"
    hint = "\n" + _IMEX_HINT if handle_type == _FABRIC_HANDLE else ""
    raise RuntimeError(
        f"[MNNVL] allocating memory shared through {kind} handles failed:\n"
        f"{failure}{hint}"
    )


@dataclass(frozen=True)
class HandleExchanger:
    """Exchanges CUDA shareable memory handles across ranks.

    ``handle_type`` is the tag that selects the transport: FABRIC handles ride
    the ``CommBackend`` object collectives; POSIX file descriptors ride AF_UNIX
    SCM_RIGHTS sockets (see :mod:`.fd_exchange`).
    """

    comm: CommBackend
    rank: int
    size: int
    handle_type: "cuda.CUmemAllocationHandleType"


def _handle_is_fabric(ex: HandleExchanger) -> bool:
    return ex.handle_type == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC


def handle_allgather(ex: HandleExchanger, local_handle) -> Sequence[Any]:
    """All-gather shareable handles from every rank (indexed by rank).

    Returns a tuple for FABRIC handles and a list for POSIX fds; callers only
    index and iterate. For POSIX fds the returned sequence owns real
    descriptors (``entry[own_rank]`` is the caller's own fd); close each
    returned fd exactly once (see :func:`.fd_exchange.exchange_fds`).
    """
    if _handle_is_fabric(ex):
        return ex.comm.allgather(local_handle.data)
    return exchange_fds(ex.comm, int(local_handle))


def handle_broadcast(ex: HandleExchanger, handle, root: int):
    """Broadcast one shareable handle from ``root`` to every rank."""
    if _handle_is_fabric(ex):
        return ex.comm.bcast(handle.data if handle else None, root=root)
    return broadcast_fd(ex.comm, int(handle) if handle is not None else None, root)


def handle_cleanup(ex: HandleExchanger, handle) -> None:
    """Release a shareable handle: FABRIC needs none; a POSIX fd is closed."""
    if not _handle_is_fabric(ex) and handle is not None:
        os.close(int(handle))


def handle_close(ex: HandleExchanger | None) -> None:
    """Release transport resources. Sockets are self-managed per exchange, so
    this is a no-op kept for symmetry with the previous interface."""
    return None


# TODO: This class follows similar logic with MnnvlMemory, but the latter use single instance mode to manage the memory allocation.
class SymmDeviceMemory:
    """Python port of SymmDeviceMemory from TensorRT-LLM"""

    def __init__(
        self,
        buf_size: int,
        group_size: int,
        group_rank: int,
        device_idx: int,
        comm_backend_for_handle_transfer: Optional[CommBackend] = None,
        enable_multicast: bool = True,
        allocate_signal_pads: bool = True,
    ):
        cu_device = checkCudaErrors(cuda.cuDeviceGet(device_idx))

        primary_ctx = checkCudaErrors(cuda.cuDevicePrimaryCtxRetain(cu_device))
        checkCudaErrors(cuda.cuCtxSetCurrent(primary_ctx))

        # Set CUDA device
        # Check if cuda.cudart is available and import accordingly
        from flashinfer.utils import has_cuda_cudart

        if has_cuda_cudart():
            # cuda-python <= 12.9
            import cuda.cudart as cudart
        else:
            # cuda-python >= 13.0
            import cuda.bindings.runtime as cudart

        checkCudaErrors(cudart.cudaSetDevice(device_idx))

        self.device_idx = device_idx
        self.group_size = group_size
        self.group_rank = group_rank
        self.buf_size = buf_size
        self.signal_pad_offset = 0
        self.allocation_size = 0
        self.comm_backend = comm_backend_for_handle_transfer or MPIBackend()
        self._enable_multicast = enable_multicast

        # CUDA memory handles and pointers
        self.mc_ptr = 0  # CUdeviceptr mMcPtr
        self.uc_ptrs: List[int] = []  # std::vector<CUdeviceptr> mUcPtrs
        self.signal_pads: List[int] = []  # mSignalPads
        self.signal_pads_dev = 0  # std::vector<CUdeviceptr> mSignalPadsDev
        self.uc_ptrs_dev = 0
        self.mc_handle = 0  # CUmemGenericAllocationHandle mMcHandle
        self.uc_handles: List[
            int
        ] = []  # std::vector<CUmemGenericAllocationHandle> mUcHandles
        self._mapped = False

        # Signal pad constants
        self.SIGNAL_PAD_ALIGNMENT = 16
        self.SIGNAL_PAD_SIZE = SIGNAL_PAD_SIZE

        # Check if device supports multicasting
        if self._enable_multicast and not is_multicast_supported(device_idx):
            raise RuntimeError(
                "[SymmDeviceMemory] Device does not support multicasting."
            )

        # Calculate signal pad offset with alignment (matching C++ exactly)
        self.signal_pad_offset = round_up(buf_size, self.SIGNAL_PAD_ALIGNMENT)

        logging.info(
            f"[SymmDeviceMemory] Rank: {group_rank}, Group size: {group_size}, "
            f"device_idx: {device_idx}, "
            f"Signal pad offset: {self.signal_pad_offset}"
        )

        self._exchanger: Optional[HandleExchanger] = None
        self._create_and_map_handles(self.comm_backend)

        if allocate_signal_pads:
            # Initialize signal pads
            self.signal_pads = [0] * self.group_size
            for i in range(self.group_size):
                self.signal_pads[i] = self.uc_ptrs[i] + self.signal_pad_offset
                if i == self.group_rank:
                    checkCudaErrors(
                        cuda.cuMemsetD8(self.signal_pads[i], 0, self.SIGNAL_PAD_SIZE)
                    )

            self.signal_pads_dev = alloc_and_copy_to_cuda(self.signal_pads)
        self.uc_ptrs_dev = alloc_and_copy_to_cuda(self.uc_ptrs)

    def __del__(self):
        """Destructor - cleanup allocated memory"""

        if hasattr(self, "_exchanger") and self._exchanger is not None:
            handle_close(self._exchanger)

        # Skip cleanup during Python finalization to avoid segfaults
        # Especially cause the CUDA context could be destroyed at this point.
        if sys.is_finalizing():
            return

        # Verify CUDA context is still valid
        try:
            cuda.cuCtxGetCurrent()
        except Exception as e:
            logger.warning("Destructor: CUDA context invalid, skipping cleanup: %s", e)
            return

        # Free device pointers
        if self.signal_pads_dev:
            checkCudaErrors(cuda.cuMemFree(self.signal_pads_dev))
        if self.uc_ptrs_dev:
            checkCudaErrors(cuda.cuMemFree(self.uc_ptrs_dev))

        # Unmap UC regions and release their handles
        if hasattr(self, "uc_handles") and self.uc_handles:
            for rank in range(self.group_size):
                if self.uc_handles[rank] != 0:
                    try:
                        # Release the handle
                        checkCudaErrors(cuda.cuMemRelease(self.uc_handles[rank]))
                        # Unmap the vmem
                        if rank < len(self.uc_ptrs) and self.uc_ptrs[rank]:
                            checkCudaErrors(
                                cuda.cuMemUnmap(
                                    self.uc_ptrs[rank], self.allocation_size
                                )
                            )
                    except Exception as e:
                        logger.warning(
                            "Destructor: Failed to release UC handle for rank %d: %s",
                            rank,
                            e,
                        )

            # Free the UC address space
            if hasattr(self, "uc_base_ptr") and self.uc_base_ptr:
                checkCudaErrors(
                    cuda.cuMemAddressFree(self.uc_base_ptr, self.total_uc_size)
                )

        # Release MC handle
        if hasattr(self, "mc_handle") and self.mc_handle and self.mc_handle != 0:
            try:
                checkCudaErrors(cuda.cuMemUnmap(self.mc_ptr, self.allocation_size))
                checkCudaErrors(
                    cuda.cuMemAddressFree(self.mc_ptr, self.allocation_size)
                )
                checkCudaErrors(cuda.cuMemRelease(self.mc_handle))
            except Exception as e:
                logger.warning("Destructor: Failed to release MC handle: %s", e)
        elif hasattr(self, "mc_ptr") and self.mc_ptr:
            checkCudaErrors(cuda.cuMemAddressFree(self.mc_ptr, self.allocation_size))

    def get_signal_pad_ptrs_host(self) -> List[int]:
        """Get the raw array of signal pad pointers to all ranks (including self)"""
        return self.signal_pads

    def get_buffer_ptrs_host(self) -> List[int]:
        """Get the raw array of unicast pointers to all ranks (including self)"""
        return self.uc_ptrs

    def get_signal_pad_ptrs_dev(self) -> int:
        """Get the raw array of signal pad pointers to all ranks (including self)"""
        return self.signal_pads_dev

    def get_buffer_ptrs_dev(self) -> int:
        """Get the raw array of unicast pointers to all ranks (including self)"""
        return self.uc_ptrs_dev

    def get_unicast_ptr(self, rank: int) -> int:
        """Get the raw unicast pointer to a given rank"""
        if rank >= len(self.uc_ptrs):
            raise ValueError(f"Rank {rank} out of range (0-{len(self.uc_ptrs) - 1})")

        data_ptr = self.uc_ptrs[rank]
        # Note: In C++, this would call tensorrt_llm::common::registerMcastDevMemBuffer
        # For Python port, we skip this registration for now
        return data_ptr

    def get_multicast_ptr(self) -> int:
        """Get the raw multicast pointer"""
        # Note: In C++, this would call tensorrt_llm::common::registerMcastDevMemBuffer
        # For Python port, we skip this registration for now
        return int(self.mc_ptr)

    def get_rank(self) -> int:
        """Get the rank of this device in the group"""
        return self.group_rank

    def get_world_size(self) -> int:
        """Get the total number of devices in the group"""
        return self.group_size

    def get_allocation_size(self) -> int:
        """Get the total allocation size (including signal pad)"""
        return self.allocation_size

    def get_usable_buffer_size(self) -> int:
        """Get the usable buffer size (excluding signal pad)"""
        return self.allocation_size - self.SIGNAL_PAD_SIZE

    @property
    def mapped(self) -> bool:
        return self._mapped

    def _create_and_map_handles(self, comm: CommBackend) -> None:
        """Create physical backing and map it at the reserved addresses."""
        self._verify_cuda_context()

        # Allocate and exchange the unicast buffers; this settles the handle
        # type, which the multicast object then shares.
        mc_props: Dict[Any, Any] = {}

        def make_prop(handle_type):
            allocation_prop, mc_props[handle_type] = self._get_allocation_prop(
                self.buf_size, handle_type
            )
            return allocation_prop, self.allocation_size

        self.uc_handles, handle_type = allocate_mnnvl_handles(
            comm, self.device_idx, make_prop
        )
        self._exchanger = HandleExchanger(
            comm=comm,
            rank=self.group_rank,
            size=self.group_size,
            handle_type=handle_type,
        )
        mc_prop = mc_props[handle_type]
        self._map_unicast_buffers()

        # Setup multicast object, exchange handles, map and bind memory
        if self._enable_multicast:
            self._setup_multicast(mc_prop)

        self.comm_backend = comm
        self._mapped = True

    def _unmap_and_release_handles(self) -> None:
        """Unmap and release physical backing while retaining reserved addresses."""
        # Drain local work, then align ranks before changing shared mappings.
        cuda.cuCtxSynchronize()
        self.comm_backend.barrier()

        if self._enable_multicast:
            checkCudaErrors(
                cuda.cuMulticastUnbind(
                    self.mc_handle, self.device_idx, 0, self.allocation_size
                )
            )
            checkCudaErrors(cuda.cuMemUnmap(self.mc_ptr, self.allocation_size))

        for ptr in self.uc_ptrs:
            checkCudaErrors(cuda.cuMemUnmap(ptr, self.allocation_size))

        if self._enable_multicast:
            checkCudaErrors(cuda.cuMemRelease(self.mc_handle))
            self.mc_handle = 0
        for handle in self.uc_handles:
            checkCudaErrors(cuda.cuMemRelease(handle))

        handle_close(self._exchanger)
        self.uc_handles = [0] * self.group_size
        self._exchanger = None
        self._mapped = False

    def _verify_cuda_context(self):
        """Verify CUDA context is set to the correct device."""
        try:
            current_device = checkCudaErrors(cuda.cuCtxGetDevice())
            if int(current_device) != self.device_idx:
                logger.warning(
                    "CUDA context device mismatch! Current: %s, Expected: %s",
                    current_device,
                    self.device_idx,
                )
        except Exception as e:
            logger.warning("Error checking CUDA context: %s", e)

    def _get_allocation_prop(self, buf_size: int, handle_type: Any):
        """Compute allocation size and return allocation/multicast properties."""
        allocation_prop = cuda.CUmemAllocationProp()
        allocation_prop.requestedHandleTypes = handle_type
        allocation_prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        allocation_prop.location = cuda.CUmemLocation()
        allocation_prop.location.type = (
            cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        )
        allocation_prop.location.id = self.device_idx
        allocation_prop.allocFlags.gpuDirectRDMACapable = 1

        # Get allocation granularity
        alloc_granularity = checkCudaErrors(
            cuda.cuMemGetAllocationGranularity(
                allocation_prop,
                cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        )

        self.allocation_size = round_up(
            buf_size + self.SIGNAL_PAD_SIZE, alloc_granularity
        )

        self._mc_granularity = alloc_granularity
        mc_prop = None
        if self._enable_multicast:
            # Set up multicast properties
            mc_prop = cuda.CUmulticastObjectProp()
            mc_prop.numDevices = self.group_size
            mc_prop.size = self.allocation_size
            mc_prop.handleTypes = handle_type

            # Get multicast granularity and adjust allocation size
            self._mc_granularity = checkCudaErrors(
                cuda.cuMulticastGetGranularity(
                    mc_prop,
                    cuda.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED,
                )
            )
            self.allocation_size = round_up(self.allocation_size, self._mc_granularity)

        return allocation_prop, mc_prop

    def _map_unicast_buffers(self):
        """Map every rank's unicast buffer at the reserved addresses."""
        # Reserve address space for UC pointers
        if not self.uc_ptrs:
            self.uc_ptrs = [0] * self.group_size
            total_uc_size = self.allocation_size * self.group_size
            self.total_uc_size = total_uc_size
            uc_base_ptr = checkCudaErrors(
                cuda.cuMemAddressReserve(total_uc_size, self._mc_granularity, 0, 0)
            )
            self.uc_base_ptr = uc_base_ptr
            for i in range(self.group_size):
                offset = self.allocation_size * i
                self.uc_ptrs[i] = int(uc_base_ptr) + offset

        # Map UC memory
        for i in range(self.group_size):
            checkCudaErrors(
                cuda.cuMemMap(
                    self.uc_ptrs[i], self.allocation_size, 0, self.uc_handles[i], 0
                )
            )

        # Set memory access permissions for UC
        access_desc = self._get_mem_access_desc()
        checkCudaErrors(
            cuda.cuMemSetAccess(self.uc_base_ptr, self.total_uc_size, [access_desc], 1)
        )

    def _setup_multicast(self, mc_prop):
        """Create multicast object, exchange handle, map memory, and bind."""
        # Rank 0 creates the multicast object
        if self.group_rank == 0:
            self.mc_handle = checkCudaErrors(cuda.cuMulticastCreate(mc_prop))
            shareable_mc_handle = checkCudaErrors(
                cuda.cuMemExportToShareableHandle(
                    self.mc_handle,
                    self._exchanger.handle_type,
                    0,
                )
            )
        else:
            shareable_mc_handle = None

        # Broadcast multicast handle from rank 0
        shareable_mc_handle = handle_broadcast(
            self._exchanger, shareable_mc_handle, root=0
        )
        cuda.cuCtxSynchronize()

        # Import multicast handle for non-root ranks
        if self.group_rank != 0:
            self.mc_handle = checkCudaErrors(
                cuda.cuMemImportFromShareableHandle(
                    shareable_mc_handle,
                    self._exchanger.handle_type,
                )
            )
        handle_cleanup(self._exchanger, shareable_mc_handle)

        # Add device to multicast
        checkCudaErrors(cuda.cuMulticastAddDevice(self.mc_handle, self.device_idx))

        # Reserve and map MC pointer
        if not self.mc_ptr:
            self.mc_ptr = checkCudaErrors(
                cuda.cuMemAddressReserve(
                    self.allocation_size, self._mc_granularity, 0, 0
                )
            )
        checkCudaErrors(
            cuda.cuMemMap(self.mc_ptr, self.allocation_size, 0, self.mc_handle, 0)
        )
        access_desc = self._get_mem_access_desc()
        checkCudaErrors(
            cuda.cuMemSetAccess(self.mc_ptr, self.allocation_size, [access_desc], 1)
        )

        # Bind local memory to multicast
        checkCudaErrors(
            cuda.cuMulticastBindMem(
                self.mc_handle,
                0,  # mcOffset
                self.uc_handles[self.group_rank],
                0,  # memOffset
                self.allocation_size,
                0,  # flags
            )
        )

    def _get_mem_access_desc(self):
        """Create memory access descriptor for this device."""
        access_desc = cuda.CUmemAccessDesc()
        access_desc.location = cuda.CUmemLocation()
        access_desc.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access_desc.location.id = self.device_idx
        access_desc.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        return access_desc

    def lamport_initialize(self, rank: int, dtype: torch.dtype):
        if dtype == torch.bfloat16 or dtype == torch.float16:
            neg_zero = 0x8000
            dsize = 2
            memset_func = cuda.cuMemsetD16
        elif dtype == torch.float32:
            neg_zero = 0x80000000
            dsize = 4
            memset_func = cuda.cuMemsetD32
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")

        # Calculate number of elements that fit in allocation_size; We don't want to include the signal pad.
        num_elements = (self.allocation_size - self.SIGNAL_PAD_SIZE) // dsize

        checkCudaErrors(
            memset_func(int(self.uc_ptrs[self.group_rank]), neg_zero, num_elements)
        )


class McastGPUBuffer:
    """
    Wrapper class for SymmDeviceMemory to facilitate PyTorch tensor creation.
    It manages a buffer accessible via unicast or multicast for multi-node communication.

    Python port of McastGPUBuffer from TensorRT-LLM
    """

    def __init__(
        self,
        buf_size: int,
        group_size: int,
        group_rank: int,
        device: torch.device,
        comm_backend_for_handle_transfer: Optional[CommBackend] = None,
    ):
        """
        Constructor for McastGpuBuffer.

        Args:
            buf_size: The requested size of the buffer in bytes. The actual usable size may differ due to alignment requirements.
            group_size: The number of ranks in the communication group
            group_rank: The rank of the local process within the group
            device: The CUDA device for buffer allocation
            mn_nvlink: Flag indicating if multi-node NVLink is used
            comm_backend_for_handle_transfer: Communication backend for handle transfer
        """
        self.mcast_device_memory = SymmDeviceMemory(
            buf_size,
            group_size,
            group_rank,
            device.index,
            comm_backend_for_handle_transfer,
        )
        # Update buf_size to reflect the actual usable buffer size after allocation
        self.buf_size = self.mcast_device_memory.get_usable_buffer_size()
        self.local_device = device

    def lamport_initialize(self, rank: int, dtype: torch.dtype):
        self.mcast_device_memory.lamport_initialize(rank, dtype)

    def get_multicast_buffer(
        self, sizes: tuple, dtype: torch.dtype, storage_offset: int = 0
    ) -> torch.Tensor:
        """
        Returns a PyTorch tensor view of the multicast buffer portion.

        Args:
            sizes: The desired shape (dimensions) of the tensor
            dtype: The data type of the tensor elements
            storage_offset: The offset in elements from the start of the buffer

        Returns:
            A PyTorch tensor wrapping the multicast buffer section
        """

        # FIXME: Is this needed? As the behavior of reading from mc_ptr is undefined.
        raise NotImplementedError("Not implemented yet")

    def get_unicast_buffer(
        self, sizes: tuple, dtype: torch.dtype, storage_offset: int = 0
    ) -> torch.Tensor:
        """
        Returns a PyTorch tensor view of the unicast buffer portion.
        """

        # TODO: How can I warp a raw pointer to a tensor in python level?
        raise NotImplementedError("Not implemented yet")

    def get_multicast_ptr(self) -> int:
        """Get the raw multicast pointer"""
        return self.mcast_device_memory.get_multicast_ptr()

    def get_unicast_ptr(self, rank: int) -> int:
        """Get the raw unicast pointer to a given rank"""
        return self.mcast_device_memory.get_unicast_ptr(rank)

    def get_buffer_ptrs_dev(self) -> int:
        """Get the buffer pointers device array"""
        return self.mcast_device_memory.get_buffer_ptrs_dev()
