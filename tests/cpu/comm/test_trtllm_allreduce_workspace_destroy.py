"""TRTLLMAllReduceFusionWorkspace.destroy() must release the symmetric-memory references.

Host-only: the workspace object is built without ``__init__`` so no GPU, process group or
CUDA runtime is needed.

Run with: pytest tests/cpu/comm/test_trtllm_allreduce_workspace_destroy.py -vv
"""

import gc
import weakref

import pytest

import flashinfer.comm.allreduce as ar
import flashinfer.comm.trtllm_ar as trtllm_ar


class _Handle:
    pass


def _make_workspace(use_symm_dev_mem: bool):
    ws = ar.TRTLLMAllReduceFusionWorkspace.__new__(ar.TRTLLMAllReduceFusionWorkspace)
    ws._destroyed = False
    ipc_handles = [[1, 2], [3, 4], [5, 6]]
    handles = [_Handle() for _ in range(3)]
    ws.ipc_handles = ipc_handles
    ws.workspace_tensor = object()
    ws.metadata = {}
    if use_symm_dev_mem:
        ws.mem_handles = list(handles)
        ws._internal_workspace = (
            ipc_handles,
            ws.workspace_tensor,
            ws.mem_handles,
            ws.metadata,
        )
        refs = list(handles)
    else:
        ws.mem_handles = []
        ws._internal_workspace = (ipc_handles, ws.workspace_tensor, ws.metadata)
        refs = [(object(), h) for h in handles]
    trtllm_ar._symm_workspace_refs[id(ipc_handles)] = refs
    return ws, ipc_handles, [weakref.ref(h) for h in handles]


@pytest.mark.parametrize("use_symm_dev_mem", [False, True])
def test_destroy_releases_symmetric_memory_references(use_symm_dev_mem):
    ws, ipc_handles, refs = _make_workspace(use_symm_dev_mem)
    key = id(ipc_handles)
    assert key in trtllm_ar._symm_workspace_refs

    ws.destroy()
    gc.collect()

    assert ws._destroyed
    assert key not in trtllm_ar._symm_workspace_refs
    assert all(ref() is None for ref in refs)


def test_destroy_is_idempotent():
    ws, _, refs = _make_workspace(True)
    ws.destroy()
    ws.destroy()
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_destroy_does_not_release_other_workspaces():
    ws_a, ipc_a, refs_a = _make_workspace(False)
    ws_b, ipc_b, refs_b = _make_workspace(False)
    ws_a.destroy()
    gc.collect()
    assert all(ref() is None for ref in refs_a)
    assert id(ipc_b) in trtllm_ar._symm_workspace_refs
    assert all(ref() is not None for ref in refs_b)
    ws_b.destroy()
    gc.collect()
    assert all(ref() is None for ref in refs_b)
