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
"""DCP temporary communicator ownership without CUDA or an MPI launcher."""

from unittest.mock import Mock

import pytest
import torch

from flashinfer.comm import dcp_alltoall as dcp
from flashinfer.comm.comm_backend import MPIBackend, TorchDistBackend


@pytest.mark.cpu_only
@pytest.mark.parametrize("stage", ["allocate", "view", "success"])
@pytest.mark.parametrize("backend", ["default", "mpi", "torch", "borrowed"])
def test_dcp_comm_lifetime(monkeypatch, backend, stage):
    parent, child = Mock(), Mock()
    config = None
    if backend == "default":
        monkeypatch.setattr(dcp, "MpiComm", lambda: parent)
        parent.Create_group.return_value = child
    elif backend == "mpi":
        adapter = MPIBackend()
        adapter._mpicomm = parent
        parent.Split.return_value = child
        config = dcp.MnnvlConfig(comm_backend=adapter)
    elif backend == "torch":
        import torch.distributed as dist

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        adapter = TorchDistBackend(group=parent)
        monkeypatch.setattr(adapter, "Split", lambda *_: TorchDistBackend(child))
        destroy = Mock()
        monkeypatch.setattr(dist, "destroy_process_group", destroy)
        config = dcp.MnnvlConfig(comm_backend=adapter)
    else:
        parent.Split.return_value = parent
        config = dcp.MnnvlConfig(comm_backend=parent)

    memory = Mock()
    prev_comm, prev_config = memory.comm, memory.config
    view = memory.return_value.as_torch_strided_tensor
    monkeypatch.setattr(dcp, "MnnvlMemory", memory)
    monkeypatch.setattr(dcp, "_workspace_keepalive", {})
    monkeypatch.setattr(dcp, "decode_cp_a2a_workspace_size", lambda _: 64)
    mapping = dcp.Mapping(world_size=2, rank=0, cp_size=2, tp_size=1)
    if stage == "success":
        view.return_value = torch.empty(2, 8, dtype=torch.int64)
        ws = dcp.decode_cp_a2a_allocate_mnnvl_workspace(mapping, mnnvl_config=config)
        assert dcp._workspace_keepalive[ws.data_ptr()] is memory.return_value
    else:
        (memory if stage == "allocate" else view).side_effect = RuntimeError(stage)
        with pytest.raises(RuntimeError, match=stage):
            dcp.decode_cp_a2a_allocate_mnnvl_workspace(mapping, mnnvl_config=config)

    assert memory.comm is prev_comm and memory.config is prev_config
    parent.Free.assert_not_called()
    if backend == "torch":
        destroy.assert_called_once_with(child)
    elif backend != "borrowed":
        child.Free.assert_called_once_with()
