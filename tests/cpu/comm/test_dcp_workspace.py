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
@pytest.mark.parametrize(
    "backend",
    [
        "default",
        "mpi",
        "torch",
        "inherited_mpi",
        "inherited_torch",
        "borrowed",
        "cached",
        "cached_mpi",
        "cached_torch",
        "instance_torch",
    ],
)
def test_dcp_comm_lifetime(monkeypatch, backend, stage):
    parent, child = Mock(), Mock()
    config = None
    expected = child
    if backend == "default":
        monkeypatch.setattr(dcp, "MpiComm", lambda: parent)
        parent.Create_group.return_value = child
    elif backend in ("mpi", "inherited_mpi", "cached_mpi"):

        class InheritedMPI(MPIBackend):
            pass

        class CustomMPI(MPIBackend):
            def Split(self, color, key):
                return expected

        adapter = {
            "mpi": MPIBackend,
            "inherited_mpi": InheritedMPI,
            "cached_mpi": CustomMPI,
        }[backend]()
        adapter._mpicomm = parent
        parent.Split.return_value = child
        if backend == "cached_mpi":
            expected = MPIBackend()
            expected._mpicomm = child
        config = dcp.MnnvlConfig(comm_backend=adapter)
    elif backend in ("torch", "inherited_torch", "cached_torch", "instance_torch"):
        import torch.distributed as dist

        class InheritedTorch(TorchDistBackend):
            pass

        class CustomTorch(TorchDistBackend):
            def Split(self, color, key):
                return expected

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        expected = TorchDistBackend(child)
        if backend == "instance_torch":
            adapter = TorchDistBackend(group=parent)
            monkeypatch.setattr(adapter, "Split", lambda *_: expected)
        elif backend == "cached_torch":
            adapter = CustomTorch(group=parent)
        else:
            cls = TorchDistBackend if backend == "torch" else InheritedTorch
            adapter = cls(group=parent)
            monkeypatch.setattr(adapter, "Get_rank", lambda: 0)
            monkeypatch.setattr(adapter, "allgather", lambda x: (x, (0, 1, 1)))
            monkeypatch.setattr(adapter, "barrier", Mock())
            monkeypatch.setattr(
                dist, "new_subgroups_by_enumeration", lambda _: (child, [child])
            )
        destroy = Mock()
        monkeypatch.setattr(dist, "destroy_process_group", destroy)
        config = dcp.MnnvlConfig(comm_backend=adapter)
    else:
        expected = parent if backend == "borrowed" else child
        parent.Split.return_value = expected
        config = dcp.MnnvlConfig(comm_backend=parent)

    memory = Mock()
    prev_comm, prev_config = memory.comm, memory.config
    view = memory.return_value.as_torch_strided_tensor

    def check_state(phase):
        assert memory.config is config
        if backend in ("mpi", "inherited_mpi"):
            assert memory.comm._mpicomm is child
        elif backend in ("torch", "inherited_torch"):
            assert memory.comm._group is child
        else:
            assert memory.comm is expected
        if phase == stage:
            raise RuntimeError(stage)

    def allocate(*args):
        check_state("allocate")
        return memory.return_value

    def make_view(dtype):
        check_state("view")
        return torch.empty(2, 8, dtype=dtype)

    memory.side_effect = allocate
    view.side_effect = make_view
    monkeypatch.setattr(dcp, "MnnvlMemory", memory)
    monkeypatch.setattr(dcp, "_workspace_keepalive", {})
    monkeypatch.setattr(dcp, "decode_cp_a2a_workspace_size", lambda _: 64)
    mapping = dcp.Mapping(world_size=2, rank=0, cp_size=2, tp_size=1)
    if stage == "success":
        ws = dcp.decode_cp_a2a_allocate_mnnvl_workspace(mapping, mnnvl_config=config)
        assert dcp._workspace_keepalive[ws.data_ptr()] is memory.return_value
    else:
        with pytest.raises(RuntimeError, match=stage):
            dcp.decode_cp_a2a_allocate_mnnvl_workspace(mapping, mnnvl_config=config)

    assert memory.comm is prev_comm and memory.config is prev_config
    parent.Free.assert_not_called()
    if backend in ("torch", "inherited_torch"):
        destroy.assert_called_once_with(child)
    elif backend in ("cached_torch", "instance_torch"):
        destroy.assert_not_called()
    elif backend in ("default", "mpi", "inherited_mpi"):
        child.Free.assert_called_once_with()
    else:
        child.Free.assert_not_called()
