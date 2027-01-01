"""CPU unit tests for CUDA IPC shared buffer lifecycle in flashinfer.comm.cuda_ipc.

Verifies that create_shared_buffer cleans up local allocations and previously
opened peer IPC handles on partial failure, and that free_shared_buffer closes
remaining peer handles, frees the local allocation, and completes both
collective barriers even when a close or free call raises.
"""

import ctypes
from typing import Any, List, Optional

import pytest

import flashinfer.comm.cuda_ipc as cuda_ipc


class _FakeCudaRT:
    def __init__(
        self,
        *,
        fail_get_handle: bool = False,
        fail_open_on_call: Optional[int] = None,
        fail_close_ptrs: Optional[set[int]] = None,
        fail_free: bool = False,
    ) -> None:
        self.fail_get_handle = fail_get_handle
        self.fail_open_on_call = fail_open_on_call
        self.fail_close_ptrs = fail_close_ptrs or set()
        self.fail_free = fail_free
        self._open_calls = 0
        self.malloced: List[int] = []
        self.freed: List[int] = []
        self.opened: List[int] = []
        self.closed: List[int] = []

    def cudaMalloc(self, size: int) -> ctypes.c_void_p:
        ptr = 0x1000 + len(self.malloced) * 0x100
        self.malloced.append(ptr)
        return ctypes.c_void_p(ptr)

    def cudaFree(self, dev_ptr: ctypes.c_void_p) -> None:
        val = dev_ptr.value
        assert val is not None
        self.freed.append(val)
        if self.fail_free:
            raise RuntimeError("CUDART error: cudaFree failed")

    def cudaIpcGetMemHandle(self, dev_ptr: ctypes.c_void_p) -> Any:
        if self.fail_get_handle:
            raise RuntimeError("CUDART error: cudaIpcGetMemHandle failed")
        return f"handle:{dev_ptr.value}"

    def cudaIpcOpenMemHandle(self, handle: Any) -> ctypes.c_void_p:
        call_idx = self._open_calls
        self._open_calls += 1
        if self.fail_open_on_call is not None and call_idx == self.fail_open_on_call:
            raise RuntimeError(
                f"CUDART error: cudaIpcOpenMemHandle failed at {call_idx}"
            )
        ptr = 0x5000 + call_idx * 0x100
        self.opened.append(ptr)
        return ctypes.c_void_p(ptr)

    def cudaIpcCloseMemHandle(self, dev_ptr: ctypes.c_void_p) -> None:
        val = dev_ptr.value
        assert val is not None
        self.closed.append(val)
        if val in self.fail_close_ptrs:
            raise RuntimeError(
                f"CUDART error: cudaIpcCloseMemHandle failed for {hex(val)}"
            )


class _FakeDist:
    class group:
        WORLD = object()

    def __init__(
        self,
        *,
        rank: int = 1,
        world_size: int = 4,
        fail_all_gather: bool = False,
        fail_barrier: bool = False,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.fail_all_gather = fail_all_gather
        self.fail_barrier = fail_barrier
        self.barrier_calls: List[Any] = []

    def get_world_size(self, group: Any = None) -> int:
        return self.world_size

    def get_rank(self, group: Any = None) -> int:
        return self.rank

    def all_gather_object(
        self, out_list: list[Any], obj: Any, group: Any = None
    ) -> None:
        if self.fail_all_gather:
            raise RuntimeError("dist all_gather_object failed")
        for i in range(self.world_size):
            out_list[i] = obj if i == self.rank else f"peer_handle_{i}"

    def barrier(self, group: Any = None) -> None:
        self.barrier_calls.append(group)
        if self.fail_barrier:
            raise RuntimeError("dist barrier failed")


def test_create_shared_buffer_frees_local_ptr_when_get_handle_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rt = _FakeCudaRT(fail_get_handle=True)
    fake_dist = _FakeDist()
    monkeypatch.setattr(cuda_ipc, "cudart", fake_rt)
    monkeypatch.setattr(cuda_ipc, "dist", fake_dist)

    with pytest.raises(RuntimeError, match="cudaIpcGetMemHandle failed"):
        cuda_ipc.create_shared_buffer(4096)

    assert fake_rt.freed == fake_rt.malloced


def test_create_shared_buffer_frees_local_ptr_when_all_gather_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rt = _FakeCudaRT()
    fake_dist = _FakeDist(fail_all_gather=True)
    monkeypatch.setattr(cuda_ipc, "cudart", fake_rt)
    monkeypatch.setattr(cuda_ipc, "dist", fake_dist)

    with pytest.raises(RuntimeError, match="all_gather_object failed"):
        cuda_ipc.create_shared_buffer(4096)

    assert fake_rt.freed == fake_rt.malloced


def test_create_shared_buffer_closes_opened_peers_and_frees_local_on_open_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 4 ranks, local rank=1; open succeeds for peer 0 and peer 2, fails on peer 3 (call 2).
    fake_rt = _FakeCudaRT(fail_open_on_call=2)
    fake_dist = _FakeDist(rank=1, world_size=4)
    monkeypatch.setattr(cuda_ipc, "cudart", fake_rt)
    monkeypatch.setattr(cuda_ipc, "dist", fake_dist)

    with pytest.raises(RuntimeError, match="cudaIpcOpenMemHandle failed at 2"):
        cuda_ipc.create_shared_buffer(4096)

    assert fake_rt.opened == [0x5000, 0x5100]
    assert fake_rt.closed == [0x5000, 0x5100]
    assert fake_rt.freed == fake_rt.malloced


def test_free_shared_buffer_completes_cleanup_and_barriers_on_close_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rt = _FakeCudaRT(fail_close_ptrs={0x2000})
    fake_dist = _FakeDist(rank=1, world_size=4)
    monkeypatch.setattr(cuda_ipc, "cudart", fake_rt)
    monkeypatch.setattr(cuda_ipc, "dist", fake_dist)

    ptrs = [0x2000, 0x1000, 0x3000, 0x4000]
    with pytest.raises(RuntimeError, match="cudaIpcCloseMemHandle failed for 0x2000"):
        cuda_ipc.free_shared_buffer(ptrs)

    # Every peer handle must still be closed, local allocation freed, and both
    # collective barriers reached so peer ranks cannot deadlock.
    assert fake_rt.closed == [0x2000, 0x3000, 0x4000]
    assert fake_rt.freed == [0x1000]
    assert len(fake_dist.barrier_calls) == 2


def test_free_shared_buffer_runs_final_barrier_on_cuda_free_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rt = _FakeCudaRT(fail_free=True)
    fake_dist = _FakeDist(rank=0, world_size=2)
    monkeypatch.setattr(cuda_ipc, "cudart", fake_rt)
    monkeypatch.setattr(cuda_ipc, "dist", fake_dist)

    with pytest.raises(RuntimeError, match="cudaFree failed"):
        cuda_ipc.free_shared_buffer([0x1000, 0x2000])

    assert fake_rt.closed == [0x2000]
    assert fake_rt.freed == [0x1000]
    assert len(fake_dist.barrier_calls) == 2
