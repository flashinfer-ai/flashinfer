"""
Copyright (c) 2025 by FlashInfer team.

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

import ctypes
import os
import platform
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch.distributed as dist
from torch.distributed import ProcessGroup

# NOTE(Zihao): we should use cuda-python instead of ctypes cuda runtime bindings.
# However, cuda-python's API is not stable yet, so we use ctypes bindings instead.
# which is copied from vllm codebase.

cudaError_t = ctypes.c_int
cudaMemcpyKind = ctypes.c_int


class cudaIpcMemHandle_t(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 128)]


@dataclass
class Function:
    name: str
    restype: Any
    argtypes: List[Any]


def _is_library_filename(maps_line: str, lib_name: str) -> bool:
    """Whether a /proc/self/maps line maps ``lib_name`` itself, not a differently-named library.

    ``lib_name in line`` alone matches any path that merely contains the name, so a library such
    as ``libcudart_stub.so`` is indistinguishable from ``libcudart.so``. Binding the wrong object
    is silent until the first symbol lookup, which then fails with an opaque
    ``undefined symbol: cudaDeviceReset``.

    The whole filename is validated, not a prefix: the name must be ``lib_name``, optionally
    followed by a ``-<hash>`` build suffix of hexadecimal characters, then ``.so`` and zero or more
    numeric version components. Checking only the part before ``.so`` is not enough, because ``.so``
    also occurs inside names like ``libcudart.something``, and a trailing ``.backup`` would
    otherwise be ignored. The suffix is restricted to hex rather than any text, so a hyphenated
    stub such as ``libcudart-stub.so`` is rejected alongside ``libcudart_stub.so``.

    Accepts the forms the loader produces -- ``libcudart.so``, ``libcudart.so.12``,
    ``libcudart.so.11.0`` and the wheel-mangled ``libcudart-d0da41ae.so.11.0``. Rejects everything
    else, including paths where the name appears only in a directory component.
    """
    if "/" not in maps_line:
        return False
    filename = maps_line.strip().rsplit("/", 1)[-1]
    return (
        re.fullmatch(
            rf"{re.escape(lib_name)}(?:-[0-9a-fA-F]+)?\.so(?:\.\d+)*", filename
        )
        is not None
    )


def find_loaded_library(lib_name) -> Optional[str]:
    """
    According to according to https://man7.org/linux/man-pages/man5/proc_pid_maps.5.html,
    the file `/proc/self/maps` contains the memory maps of the process, which includes the
    shared libraries loaded by the process. We can use this file to find the path of the
    a loaded library.
    """  # noqa
    if platform.system() == "Windows":
        import torch.version as torch_version

        if os.environ.get("CUDA_HOME"):
            cuda_path = os.environ.get("CUDA_HOME")
        elif os.environ.get("CUDA_ROOT"):
            cuda_path = os.environ.get("CUDA_ROOT")
        elif os.environ.get("CUDA_PATH"):
            cuda_path = os.environ.get("CUDA_PATH")
        elif os.environ.get("CUDA_LIB_PATH"):
            cuda_path = os.path.abspath(
                os.path.join(os.environ.get("CUDA_LIB_PATH"), "..", "..")
            )
        else:
            cuda_path = f"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v{torch_version.cuda}"

        if cuda_path and os.path.exists(cuda_path):
            cudart_version = torch_version.cuda.split(".")[0]
            if cudart_version < "12":
                cudart_version += "0"
            cuda_arch = (
                "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
            )
            arch_bin_path = os.path.join(cuda_path, "bin", cuda_arch)
            dll_bin_path = (
                arch_bin_path
                if os.path.exists(arch_bin_path)
                else os.path.join(cuda_path, "bin")
            )
            return os.path.join(dll_bin_path, f"cudart64_{cudart_version}.dll")
        else:
            raise ValueError(
                "CUDA_LIB_PATH is not set. "
                "CUDA_LIB_PATH need to be set with the absolute path "
                "to CUDA root folder on Windows (for example, set "
                "CUDA_LIB_PATH=C:\\CUDA\\v12.4)"
            )
    found = False
    with open("/proc/self/maps") as f:
        for line in f:
            if lib_name in line and _is_library_filename(line, lib_name):
                found = True
                break
    if not found:
        # the library is not loaded in the current process
        return None
    # if lib_name is libcudart, we need to match a line with:
    # address /path/to/libcudart-hash.so.11.0
    start = line.index("/")
    path = line[start:].strip()
    filename = path.split("/")[-1]
    assert filename.rpartition(".so")[0].startswith(lib_name), (
        f"Unexpected filename: {filename} for library {lib_name}"
    )
    return path


class CudaRTLibrary:
    """CudaRTLibrary"""

    exported_functions = [
        # ​cudaError_t cudaSetDevice ( int  device )
        Function("cudaSetDevice", cudaError_t, [ctypes.c_int]),
        # cudaError_t   cudaDeviceSynchronize ( void )
        Function("cudaDeviceSynchronize", cudaError_t, []),
        # ​cudaError_t cudaDeviceReset ( void )
        Function("cudaDeviceReset", cudaError_t, []),
        # const char*   cudaGetErrorString ( cudaError_t error )
        Function("cudaGetErrorString", ctypes.c_char_p, [cudaError_t]),
        # ​cudaError_t    cudaMalloc ( void** devPtr, size_t size )
        Function(
            "cudaMalloc",
            cudaError_t,
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t],
        ),
        # ​cudaError_t    cudaFree ( void* devPtr )
        Function("cudaFree", cudaError_t, [ctypes.c_void_p]),
        # ​cudaError_t cudaMemset ( void* devPtr, int  value, size_t count )
        Function(
            "cudaMemset", cudaError_t, [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        ),
        # ​cudaError_t cudaMemcpy ( void* dst, const void* src, size_t count, cudaMemcpyKind kind ) # noqa
        Function(
            "cudaMemcpy",
            cudaError_t,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, cudaMemcpyKind],
        ),
        # cudaError_t cudaIpcGetMemHandle ( cudaIpcMemHandle_t* handle, void* devPtr ) # noqa
        Function(
            "cudaIpcGetMemHandle",
            cudaError_t,
            [ctypes.POINTER(cudaIpcMemHandle_t), ctypes.c_void_p],
        ),
        # ​cudaError_t cudaIpcOpenMemHandle ( void** devPtr, cudaIpcMemHandle_t handle, unsigned int  flags ) # noqa
        Function(
            "cudaIpcOpenMemHandle",
            cudaError_t,
            [ctypes.POINTER(ctypes.c_void_p), cudaIpcMemHandle_t, ctypes.c_uint],
        ),
        # ​cudaError_t cudaIpcCloseMemHandle ( void* devPtr )
        Function("cudaIpcCloseMemHandle", cudaError_t, [ctypes.c_void_p]),
    ]

    # class attribute to store the mapping from the path to the library
    # to avoid loading the same library multiple times
    path_to_library_cache: Dict[str, Any] = {}

    # class attribute to store the mapping from library path
    #  to the corresponding dictionary
    path_to_dict_mapping: Dict[str, Dict[str, Any]] = {}

    def __init__(self, so_file: Optional[str] = None):
        if so_file is None:
            so_file = find_loaded_library("libcudart")
            assert so_file is not None, "libcudart is not loaded in the current process"
        if so_file not in CudaRTLibrary.path_to_library_cache:
            lib = ctypes.CDLL(so_file)
            CudaRTLibrary.path_to_library_cache[so_file] = lib
        self.lib = CudaRTLibrary.path_to_library_cache[so_file]

        if so_file not in CudaRTLibrary.path_to_dict_mapping:
            _funcs = {}
            for func in CudaRTLibrary.exported_functions:
                f = getattr(self.lib, func.name)
                f.restype = func.restype
                f.argtypes = func.argtypes
                _funcs[func.name] = f
            CudaRTLibrary.path_to_dict_mapping[so_file] = _funcs
        self.funcs = CudaRTLibrary.path_to_dict_mapping[so_file]

    def CUDART_CHECK(self, result: cudaError_t) -> None:
        if result != 0:
            error_str = self.cudaGetErrorString(result)
            raise RuntimeError(f"CUDART error: {error_str}")

    def cudaGetErrorString(self, error: cudaError_t) -> str:
        return self.funcs["cudaGetErrorString"](error).decode("utf-8")

    def cudaSetDevice(self, device: int) -> None:
        self.CUDART_CHECK(self.funcs["cudaSetDevice"](device))

    def cudaDeviceSynchronize(self) -> None:
        self.CUDART_CHECK(self.funcs["cudaDeviceSynchronize"]())

    def cudaDeviceReset(self) -> None:
        self.CUDART_CHECK(self.funcs["cudaDeviceReset"]())

    def cudaMalloc(self, size: int) -> ctypes.c_void_p:
        devPtr = ctypes.c_void_p()
        self.CUDART_CHECK(self.funcs["cudaMalloc"](ctypes.byref(devPtr), size))
        return devPtr

    def cudaFree(self, devPtr: ctypes.c_void_p) -> None:
        self.CUDART_CHECK(self.funcs["cudaFree"](devPtr))

    def cudaMemset(self, devPtr: ctypes.c_void_p, value: int, count: int) -> None:
        self.CUDART_CHECK(self.funcs["cudaMemset"](devPtr, value, count))

    def cudaMemcpy(
        self, dst: ctypes.c_void_p, src: ctypes.c_void_p, count: int
    ) -> None:
        cudaMemcpyDefault = 4
        kind = cudaMemcpyDefault
        self.CUDART_CHECK(self.funcs["cudaMemcpy"](dst, src, count, kind))

    def cudaIpcGetMemHandle(self, devPtr: ctypes.c_void_p) -> cudaIpcMemHandle_t:
        handle = cudaIpcMemHandle_t()
        self.CUDART_CHECK(
            self.funcs["cudaIpcGetMemHandle"](ctypes.byref(handle), devPtr)
        )
        return handle

    def cudaIpcOpenMemHandle(self, handle: cudaIpcMemHandle_t) -> ctypes.c_void_p:
        cudaIpcMemLazyEnablePeerAccess = 1
        devPtr = ctypes.c_void_p()
        self.CUDART_CHECK(
            self.funcs["cudaIpcOpenMemHandle"](
                ctypes.byref(devPtr), handle, cudaIpcMemLazyEnablePeerAccess
            )
        )
        return devPtr

    def cudaIpcCloseMemHandle(self, devPtr: ctypes.c_void_p) -> None:
        self.CUDART_CHECK(self.funcs["cudaIpcCloseMemHandle"](devPtr))


class _LazyCudaRTLibrary:
    _library: Optional[CudaRTLibrary] = None

    def _get_library(self) -> CudaRTLibrary:
        if self._library is None:
            self._library = CudaRTLibrary()
        return self._library

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_library(), name)


cudart = _LazyCudaRTLibrary()


def joint_check(
    group: ProcessGroup,
    world_size: int,
    local: dict,
    what: str,
    *,
    collective_name: str,
    require_identical: bool = True,
) -> List[dict]:
    """Exchange outcomes before any rank takes a collective-dependent branch."""
    gathered: List[Optional[dict]] = [None] * world_size
    dist.all_gather_object(gathered, local, group=group)
    entries = [entry for entry in gathered if entry is not None]
    failed = {
        rank: entry["error"] for rank, entry in enumerate(entries) if entry.get("error")
    }
    if failed:
        raise ValueError(f"{collective_name} failed while {what}: {failed}")

    mismatched = {
        key: [entry[key] for entry in entries]
        for key in local
        if require_identical
        and key != "error"
        and len({repr(entry[key]) for entry in entries}) > 1
    }
    if mismatched:
        raise ValueError(
            "every rank must use identical collective arguments, "
            f"but these differ: {mismatched}"
        )
    return entries


def create_shared_buffer(
    size_in_bytes: int, group: Optional[ProcessGroup] = None
) -> List[int]:
    r"""Allocate a buffer and share it across the process group via CUDA IPC.

    The local rank performs ``cudaMalloc`` followed by
    ``cudaIpcGetMemHandle``; other ranks open the resulting handle to obtain
    a pointer mapped into their address space. Local setup failures are agreed
    before the next collective, and successful allocations/mappings are rolled
    back. A rollback failure is reported collectively and requires retiring the
    participating processes; this function does not recover a faulty CUDA context.

    Parameters
    ----------
    size_in_bytes : int
        Size of the buffer to allocate per rank.
    group : torch.distributed.ProcessGroup, optional
        Process group to exchange IPC handles across.  Defaults to
        ``dist.group.WORLD``.

    Returns
    -------
    list[int]
        Per-rank device pointers (rank-local at position ``rank``, IPC-mapped
        for the others).
    """
    if group is None:
        group = dist.group.WORLD
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    pointer, handle, error = None, None, None
    try:
        pointer = cudart.cudaMalloc(size_in_bytes)
        handle = cudart.cudaIpcGetMemHandle(pointer)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        entries = joint_check(
            group,
            world_size,
            {"error": error, "handle": handle},
            "allocating and exporting memory",
            collective_name="CUDA IPC buffer creation",
            require_identical=False,
        )
    except ValueError:
        cleanup_error = None
        try:
            if pointer is not None:
                cudart.cudaFree(pointer)
        except Exception as exc:
            cleanup_error = f"{type(exc).__name__}: {exc}"
        joint_check(
            group,
            world_size,
            {"error": cleanup_error},
            "rolling back local allocation",
            collective_name="CUDA IPC buffer creation",
        )
        raise
    assert pointer is not None
    handles = [entry["handle"] for entry in entries]
    pointers = [0] * world_size
    pointers[rank] = pointer.value
    error = None
    try:
        for peer, exported in enumerate(handles):
            if peer != rank:
                pointers[peer] = cudart.cudaIpcOpenMemHandle(exported).value
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        joint_check(
            group,
            world_size,
            {"error": error},
            "opening peer mappings",
            collective_name="CUDA IPC buffer creation",
        )
    except ValueError:
        free_shared_buffer(pointers, group=group)
        raise
    return pointers


def free_shared_buffer(
    pointers: List[int], group: Optional[ProcessGroup] = None
) -> None:
    r"""Free a shared buffer previously created by :func:`create_shared_buffer`.

    Collective: every rank in the group must call this together. Callers must
    ensure no kernel is still using the buffers (synchronize the streams that
    touched them) before calling.

    Teardown order matters for CUDA IPC: every rank first closes the peer
    mappings it opened with ``cudaIpcOpenMemHandle``, an agreement confirms all
    mappings are closed everywhere, and only then does each rank ``cudaFree``
    its own allocation — freeing memory still IPC-mapped in a peer process is
    undefined behavior.

    Parameters
    ----------
    pointers : list[int]
        Per-rank pointer list returned by :func:`create_shared_buffer`. Entries
        are set to ``0`` after successful close/free. Keep this same list on
        failure and retry collectively; completed releases are not repeated.
    group : torch.distributed.ProcessGroup, optional
        Process group used during allocation.  Defaults to
        ``dist.group.WORLD``.
    """
    if group is None:
        group = dist.group.WORLD
    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)
    error = None
    try:
        for i, ptr in enumerate(pointers or []):
            if i != rank and ptr:
                cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
                pointers[i] = 0
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    joint_check(
        group,
        world_size,
        {"error": error},
        "closing peer mappings",
        collective_name="CUDA IPC buffer release",
    )
    error = None
    try:
        if pointers and len(pointers) > rank and pointers[rank]:
            cudart.cudaFree(ctypes.c_void_p(pointers[rank]))
            pointers[rank] = 0
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    joint_check(
        group,
        world_size,
        {"error": error},
        "freeing local allocations",
        collective_name="CUDA IPC buffer release",
    )
