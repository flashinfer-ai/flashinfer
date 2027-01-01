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
"""Lifetime of the MNNVL workspace returned by the DCP all-to-all allocator.

The fabric allocation is owned by an ``MnnvlMemory`` object whose ``__del__``
unmaps it.  The returned tensor must keep that object alive for as long as the
tensor (or any view of it) exists, and must let it go afterwards.  The CUDA
allocation is replaced by CPU memory exported through DLPack.
"""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from flashinfer.comm import dcp_alltoall as dcp
from flashinfer.comm import dlpack_utils

SEGMENT_BYTES = 64


class _FakeMnnvlMemory:
    released: list = []
    # Keep the CPU backing alive independently so a use-after-free in the test
    # would not crash the interpreter.
    _backing: list = []

    def __init__(self, mapping, size):
        backing = torch.arange(2 * SEGMENT_BYTES, dtype=torch.uint8)
        _FakeMnnvlMemory._backing.append(backing)
        self.backing = backing
        self.ptr = backing.data_ptr()

    @staticmethod
    def initialize():
        pass

    def as_torch_strided_tensor(self, dtype):
        return dlpack_utils.pack_strided_memory(
            self.ptr, SEGMENT_BYTES, SEGMENT_BYTES, 2, torch.uint8, 0, owner=self
        )

    def __del__(self):
        _FakeMnnvlMemory.released.append(self.ptr)


@pytest.fixture
def fake_mnnvl(monkeypatch):
    create = dlpack_utils.create_dlpack_capsule

    def create_cpu(*args, **kwargs):
        wrapper = create(*args, **kwargs)
        wrapper._managed_tensor.dl_tensor.device.device_type = 1  # CPU
        return wrapper

    monkeypatch.setattr(dlpack_utils, "create_dlpack_capsule", create_cpu)
    monkeypatch.setattr(dcp, "MnnvlMemory", _FakeMnnvlMemory)
    monkeypatch.setattr(
        dcp, "decode_cp_a2a_workspace_size", lambda cp_size: SEGMENT_BYTES
    )
    _FakeMnnvlMemory.released = []
    yield _FakeMnnvlMemory
    _FakeMnnvlMemory._backing.clear()


MAPPING = SimpleNamespace(cp_size=2, cp_rank=0)


def test_workspace_released_when_tensor_dropped(fake_mnnvl):
    for _ in range(3):
        ws = dcp.decode_cp_a2a_allocate_mnnvl_workspace(MAPPING)
        del ws
        gc.collect()
    assert len(fake_mnnvl.released) == 3


def test_workspace_kept_alive_by_view(fake_mnnvl):
    ws = dcp.decode_cp_a2a_allocate_mnnvl_workspace(MAPPING)
    expected = ws.clone()
    view = ws[1]
    del ws
    gc.collect()
    assert fake_mnnvl.released == []
    torch.testing.assert_close(view, expected[1])
    del view
    gc.collect()
    assert len(fake_mnnvl.released) == 1


def test_workspace_kept_alive_while_referenced(fake_mnnvl):
    ws = dcp.decode_cp_a2a_allocate_mnnvl_workspace(MAPPING)
    ref = weakref.ref(ws)
    gc.collect()
    assert ref() is not None
    assert fake_mnnvl.released == []
    del ws
    gc.collect()
    assert len(fake_mnnvl.released) == 1
