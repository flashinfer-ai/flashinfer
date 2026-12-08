"""CUDA IPC views of the expert-rank FC2 rows retained by one forward workspace."""

import ctypes
import socket

import torch
import torch.distributed as dist
from cuda.bindings import driver

# CUipcMemHandle has a fixed 64-byte representation across CUDA Python versions.
_IPC_HANDLE_SIZE = 64
_LAZY_ENABLE_PEER_ACCESS = 1


def _checked(result):
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA IPC returned {status}")
    return values


class PeerWorkspace:
    """Keep the source storage alive until peer reads and mapping teardown finish."""

    def __init__(self, owner, pointers, imports):
        self._owner = owner
        self.pointers = pointers
        self._imports = imports

    @classmethod
    def open(cls, owner, view_offset):
        """Collectively export the selected byte offset on each EP rank."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        try:
            address, length = _checked(driver.cuMemGetAddressRange(owner.data_ptr()))
            base = int(address)
            offset = owner.data_ptr() - base + view_offset
            if view_offset < 0 or view_offset >= owner.nbytes or not 0 <= offset < length:
                raise ValueError("FC2 address is outside its CUDA allocation")
            (handle,) = _checked(driver.cuIpcGetMemHandle(address))
            descriptor = (
                socket.gethostname(),
                str(torch.cuda.get_device_properties(owner.device).uuid),
                ctypes.string_at(handle.getPtr(), _IPC_HANDLE_SIZE),
                offset,
            )
            local = (descriptor, None)
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            local = (None, str(exc))
        records = [None] * world
        dist.all_gather_object(records, local)
        failures = [f"rank {i}: {r[1]}" for i, r in enumerate(records) if r[1] is not None]
        if failures:
            raise RuntimeError("Could not export FC2 storage: " + ", ".join(failures))
        descriptors = [r[0] for r in records]
        if (
            len({host for host, _, _, _ in descriptors}) != 1
            or len({uid for _, uid, _, _ in descriptors}) != world
        ):
            raise ValueError("FC2 peer access requires distinct CUDA devices on one node")

        imports = []
        addresses = []
        problem = None
        pointers = None
        try:
            for peer, (_, _, data, offset) in enumerate(descriptors):
                peer_base = base
                if peer != rank:
                    handle = driver.CUipcMemHandle()
                    ctypes.memmove(handle.getPtr(), data, len(data))
                    (mapping,) = _checked(driver.cuIpcOpenMemHandle(handle, _LAZY_ENABLE_PEER_ACCESS))
                    imports.append(mapping)
                    peer_base = int(mapping)
                addresses.append(peer_base + offset)
            pointers = torch.tensor(addresses, dtype=torch.int64, device=owner.device)
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            problem = str(exc)
        failures = [None] * world
        dist.all_gather_object(failures, problem)
        if any(f is not None for f in failures):
            cls(owner, None, imports).close()
            raise RuntimeError("Could not map FC2 storage: " + str(failures))
        return cls(owner, pointers, imports)

    def close(self):
        """All ranks finish reading before any allocator can recycle FC2 storage."""
        if self._owner is None:
            return
        torch.cuda.synchronize(self._owner.device)
        dist.barrier()
        errors = []
        still_mapped = []
        for mapping in self._imports:
            (status,) = driver.cuIpcCloseMemHandle(mapping)
            if status != driver.CUresult.CUDA_SUCCESS:
                errors.append(str(status))
                still_mapped.append(mapping)
        self._imports = still_mapped
        failures = [None] * dist.get_world_size()
        dist.all_gather_object(failures, errors)
        if any(failures):
            # A retry must not close already-released mappings. Keep every
            # exporting allocation alive if any peer could not close its view.
            raise RuntimeError("Could not close FC2 mappings: " + str(failures))
        self._owner = None
        self.pointers = None
