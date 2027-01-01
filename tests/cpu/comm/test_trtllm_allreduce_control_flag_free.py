"""The TRT-LLM allreduce fusion control-flag buffer must be freed on destroy.

`trtllm_create_ipc_workspace_for_all_reduce_fusion` allocates a 5-int32 control
buffer with `cudaMalloc` and only stores the pointer as an integer. These tests
run the real create and destroy code on the host by replacing the CUDA runtime,
the symmetric-memory allocation and the collectives with fakes, and check that
every destroy path calls `cudaFree` on that buffer exactly once.

Run with: pytest tests/cpu/comm/test_trtllm_allreduce_control_flag_free.py -vv
"""

import ctypes
from types import SimpleNamespace

import pytest
import torch

import flashinfer.comm.allreduce as ar
import flashinfer.comm.trtllm_ar as trtllm_ar


class _FakeCudaRT:
    def __init__(self):
        self._next = 0x100000
        self.allocated: dict[int, int] = {}
        self.freed: list[int] = []

    def cudaMalloc(self, size):
        ptr = self._next
        self._next += 0x1000
        self.allocated[ptr] = size
        return ctypes.c_void_p(ptr)

    def cudaFree(self, ptr):
        self.freed.append(ptr.value)

    def cudaMemset(self, ptr, value, count):
        pass

    def cudaMemcpy(self, *args):
        pass


class _FakeSymmDeviceMemory:
    _next = 0x10000000

    def __init__(self, **kwargs):
        self._base = _FakeSymmDeviceMemory._next
        _FakeSymmDeviceMemory._next += 0x100000
        self.mapped = True

    def get_buffer_ptrs_host(self):
        return [self._base, self._base + 0x10000]


@pytest.fixture
def fake_rt(monkeypatch):
    rt = _FakeCudaRT()
    monkeypatch.setattr(trtllm_ar, "cudart", rt)
    monkeypatch.setattr(trtllm_ar, "SymmDeviceMemory", _FakeSymmDeviceMemory)
    monkeypatch.setattr(
        trtllm_ar,
        "_alloc_symm_buffer_bytes",
        lambda size, tp_size, dtype, device, group_name: (
            [0x20000000, 0x20010000],
            object(),
            object(),
        ),
    )
    monkeypatch.setattr(trtllm_ar, "trtllm_lamport_initialize", lambda *a, **k: None)
    monkeypatch.setattr(
        trtllm_ar, "dist", SimpleNamespace(barrier=lambda group=None: None)
    )
    had_world = hasattr(torch.distributed.group, "WORLD")
    old_world = getattr(torch.distributed.group, "WORLD", None)
    torch.distributed.group.WORLD = SimpleNamespace(group_name="world")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)

    real_tensor = torch.tensor

    def host_tensor(data, dtype=None, device=None):
        return real_tensor(data, dtype=dtype)

    monkeypatch.setattr(torch, "tensor", host_tensor)
    monkeypatch.setattr(trtllm_ar, "_control_flag_ptrs", {}, raising=False)
    yield rt
    trtllm_ar._symm_workspace_refs.clear()
    if had_world:
        torch.distributed.group.WORLD = old_world


def _create(use_symm_dev_mem: bool):
    return trtllm_ar.trtllm_create_ipc_workspace_for_all_reduce_fusion(
        tp_rank=0,
        tp_size=2,
        max_token_num=16,
        hidden_dim=64,
        group=SimpleNamespace(group_name="g"),
        create_metadata=True,
        comm_backend=SimpleNamespace(barrier=lambda: None),
        use_symm_dev_mem=use_symm_dev_mem,
    )


def _flag_ptr(created) -> int:
    # The control-flag pointer is the last entry of the workspace tensor.
    return int(created[1][-1].item())


@pytest.mark.parametrize("use_symm_dev_mem", [False, True])
def test_create_allocates_one_control_flag_buffer(fake_rt, use_symm_dev_mem):
    created = _create(use_symm_dev_mem)
    flag = _flag_ptr(created)
    assert fake_rt.allocated == {flag: 5 * 4}


@pytest.mark.parametrize("use_symm_dev_mem", [False, True])
@pytest.mark.parametrize(
    "destroy",
    [
        trtllm_ar.trtllm_destroy_ipc_workspace_for_all_reduce_fusion,
        trtllm_ar.trtllm_destroy_ipc_workspace_for_all_reduce,
    ],
)
def test_legacy_destroy_frees_control_flag_buffer(fake_rt, use_symm_dev_mem, destroy):
    created = _create(use_symm_dev_mem)
    flag = _flag_ptr(created)
    destroy(created[0])
    assert fake_rt.freed == [flag]
    # Destroying again must not free the buffer twice.
    destroy(created[0])
    assert fake_rt.freed == [flag]


@pytest.mark.parametrize("confidential_compute", [False, True])
def test_workspace_destroy_frees_control_flag_buffer(
    fake_rt, monkeypatch, confidential_compute
):
    monkeypatch.setattr(ar, "is_confidential_compute", lambda: confidential_compute)
    ws = ar.TRTLLMAllReduceFusionWorkspace(
        2, 0, 16, 64, comm_backend=SimpleNamespace(barrier=lambda: None)
    )
    flag = int(ws.workspace_tensor[-1].item())
    assert fake_rt.allocated == {flag: 5 * 4}
    if not confidential_compute:
        assert ws.metadata["control_flag_ptr"] == flag

    ws.destroy()
    assert fake_rt.freed == [flag]
    ws.destroy()
    assert fake_rt.freed == [flag]


def test_workspace_destroy_then_legacy_destroy_frees_once(fake_rt, monkeypatch):
    monkeypatch.setattr(ar, "is_confidential_compute", lambda: False)
    ws = ar.TRTLLMAllReduceFusionWorkspace(
        2, 0, 16, 64, comm_backend=SimpleNamespace(barrier=lambda: None)
    )
    ipc_handles = ws.ipc_handles
    flag = int(ws.workspace_tensor[-1].item())
    ws.destroy()
    trtllm_ar.trtllm_destroy_ipc_workspace_for_all_reduce_fusion(ipc_handles)
    assert fake_rt.freed == [flag]


def test_destroy_only_frees_its_own_control_flag_buffer(fake_rt):
    first = _create(True)
    second = _create(True)
    flag_first, flag_second = _flag_ptr(first), _flag_ptr(second)
    assert flag_first != flag_second

    trtllm_ar.trtllm_destroy_ipc_workspace_for_all_reduce_fusion(first[0])
    assert fake_rt.freed == [flag_first]
    trtllm_ar.trtllm_destroy_ipc_workspace_for_all_reduce_fusion(second[0])
    assert fake_rt.freed == [flag_first, flag_second]
