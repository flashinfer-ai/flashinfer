# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Lifetime of the workspace created by decode_cp_a2a_lse_reduce_create_workspace."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from flashinfer.comm import dcp_lse_reduce as lse

pytestmark = pytest.mark.cpu_only


class _Handle:
    pass


@pytest.fixture
def fake_workspace(monkeypatch):
    syncs = []
    handles = []

    def rendezvous(tensor, group):
        handle = _Handle()
        handles.append(weakref.ref(handle))
        return handle

    monkeypatch.setattr(
        lse,
        "symm_mem",
        SimpleNamespace(
            set_backend=lambda backend: None,
            empty=lambda n, dtype, device: torch.zeros(n, dtype=dtype),
            rendezvous=rendezvous,
        ),
    )
    monkeypatch.setattr(lse, "get_dcp_lse_reduce_module", lambda: None)
    monkeypatch.setattr(lse, "_workspace_keepalive", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *args, **kwargs: SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda *args, **kwargs: syncs.append(args)
    )
    monkeypatch.setattr(
        torch._C, "_cuda_getCurrentRawStream", lambda *args: 0, raising=False
    )
    return SimpleNamespace(syncs=syncs, handles=handles)


def _create():
    return lse.decode_cp_a2a_lse_reduce_create_workspace(
        4, 2, 2, 8, torch.float16, "group"
    )


def test_workspace_released_when_tensor_dropped(fake_workspace):
    ws = _create()
    ptr = ws.data_ptr()
    assert ptr in lse._workspace_keepalive
    assert fake_workspace.syncs == []
    del ws
    gc.collect()
    assert lse._workspace_keepalive == {}
    assert fake_workspace.handles[0]() is None
    assert len(fake_workspace.syncs) == 1


@pytest.mark.parametrize(
    "make_alias",
    [
        lambda ws: ws.detach(),
        lambda ws: ws.view(torch.int32),
        lambda ws: ws[:],
    ],
    ids=["detach", "dtype-view", "full-slice"],
)
def test_alias_keeps_workspace_state(fake_workspace, make_alias):
    ws = _create()
    ptr = ws.data_ptr()
    alias = make_alias(ws)
    assert alias.data_ptr() == ptr
    del ws
    gc.collect()

    state = lse._get_workspace_state(alias)
    assert state.group_name == "group"
    assert state.handle is fake_workspace.handles[0]()
    assert fake_workspace.syncs == []
    del state
    del alias
    gc.collect()

    assert lse._workspace_keepalive == {}
    assert fake_workspace.handles[0]() is None
    assert len(fake_workspace.syncs) == 1


def test_storage_keeps_workspace_state(fake_workspace):
    ws = _create()
    ptr = ws.data_ptr()
    storage = ws.untyped_storage()
    del ws
    gc.collect()
    assert ptr in lse._workspace_keepalive
    assert fake_workspace.syncs == []
    del storage
    gc.collect()
    assert lse._workspace_keepalive == {}
    assert len(fake_workspace.syncs) == 1
