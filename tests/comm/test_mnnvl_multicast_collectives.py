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

"""Host-side unit tests for MNNVLMulticastCollectiveWorkspace."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import flashinfer.comm as comm
import flashinfer.comm.mnnvl_multicast_collectives as mc_mod
from flashinfer.comm import (
    MNNVLMulticastCollectiveWorkspace,
    is_mnnvl_multicast_collectives_supported,
)


def _make_workspace(
    *,
    world_size: int = 4,
    rank: int = 1,
    stage_bytes: int = 4096,
    ag_enabled: bool = True,
    ag_use_mc: bool = True,
    rs_enabled: bool = True,
    rs_ctas: int = 64,
    launch_with_pdl: bool = True,
) -> MNNVLMulticastCollectiveWorkspace:
    ws = object.__new__(MNNVLMulticastCollectiveWorkspace)
    ws.group = object()
    ws.world_size = world_size
    ws.rank = rank
    ws.device = torch.device("cpu")
    ws.launch_with_pdl = launch_with_pdl
    ws._stage_bytes = stage_bytes
    ws._rs_ctas = rs_ctas
    ws._ag_channel = (
        mc_mod._SymmetricStageChannel(
            buffer=SimpleNamespace(
                tensor=torch.full((3 * stage_bytes // 4,), -1, dtype=torch.int32),
                _handle=SimpleNamespace(multicast_ptr=0),
            ),
            stage_bytes=stage_bytes,
            local_base=0x10000,
            mc_base=0x20000 if ag_use_mc else 0,
            loc_barrier=0,
            mc_barrier=0,
            peers=torch.arange(world_size, dtype=torch.int64),
            state=torch.zeros(8, dtype=torch.int32),
        )
        if ag_enabled
        else None
    )
    ws._rs_channel = (
        mc_mod._SymmetricStageChannel(
            buffer=SimpleNamespace(
                tensor=torch.zeros((3 * stage_bytes + 4096) // 4, dtype=torch.int32),
                _handle=SimpleNamespace(multicast_ptr=0x40000),
            ),
            stage_bytes=stage_bytes,
            local_base=0x30000,
            mc_base=0x40000,
            loc_barrier=0x30000 + 3 * stage_bytes,
            mc_barrier=0x40000 + 3 * stage_bytes,
            peers=torch.empty(0, dtype=torch.int64),
            state=torch.zeros(8, dtype=torch.int32),
        )
        if rs_enabled
        else None
    )
    return ws


@pytest.fixture
def fake_cuda_device(monkeypatch):
    state = {"capability": (10, 3), "symm_mem": True, "multicast": True}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: state["capability"]
    )
    monkeypatch.setattr(
        mc_mod.symm_mem,
        "get_backend",
        lambda device: "NVSHMEM" if state["symm_mem"] else None,
    )
    monkeypatch.setattr(
        mc_mod, "_is_multicast_supported", lambda index: state["multicast"]
    )
    return state


def test_exports_are_public():
    assert comm.MNNVLMulticastCollectiveWorkspace is MNNVLMulticastCollectiveWorkspace
    assert (
        comm.is_mnnvl_multicast_collectives_supported
        is is_mnnvl_multicast_collectives_supported
    )


@pytest.mark.parametrize("capability", ((9, 0), (10, 0), (10, 3), (10, 7)))
def test_support_probe_accepts_hopper_and_blackwell(fake_cuda_device, capability):
    fake_cuda_device["capability"] = capability
    assert is_mnnvl_multicast_collectives_supported()
    assert is_mnnvl_multicast_collectives_supported(device=0, require_multicast=True)
    assert is_mnnvl_multicast_collectives_supported(
        device="cuda:0", require_multicast=True
    )


@pytest.mark.parametrize(
    "state_update,kwargs",
    (
        ({"capability": (8, 9)}, {}),
        ({"capability": (12, 0)}, {}),
        ({"symm_mem": False}, {}),
        ({"multicast": False}, {"require_multicast": True}),
        ({}, {"device": "cpu"}),
    ),
    ids=("ada", "consumer-sm120", "no-symm-mem", "no-multicast", "cpu-device"),
)
def test_support_probe_rejects_unsupported_configurations(
    fake_cuda_device, state_update, kwargs
):
    fake_cuda_device.update(state_update)
    assert not is_mnnvl_multicast_collectives_supported(**kwargs)


def test_support_probe_multicast_optional_and_no_cuda(monkeypatch, fake_cuda_device):
    fake_cuda_device["multicast"] = False
    assert is_mnnvl_multicast_collectives_supported(require_multicast=False)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not is_mnnvl_multicast_collectives_supported()


def test_workspace_init_validates_arguments_and_environment(
    monkeypatch, fake_cuda_device
):
    group = object()
    monkeypatch.setattr(mc_mod.dist, "get_world_size", lambda g: 4)
    monkeypatch.setattr(mc_mod.dist, "get_rank", lambda g: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    with pytest.raises(ValueError, match="at least one"):
        MNNVLMulticastCollectiveWorkspace(
            group, 4096, enable_all_gather=False, enable_reduce_scatter=False
        )
    with pytest.raises(ValueError, match="max_stage_bytes must be positive"):
        MNNVLMulticastCollectiveWorkspace(group, 0)
    with pytest.raises(ValueError, match="rs_max_ctas must be positive"):
        MNNVLMulticastCollectiveWorkspace(group, 4096, rs_max_ctas=0)

    monkeypatch.setattr(mc_mod.dist, "get_world_size", lambda g: 1)
    with pytest.raises(ValueError, match="world_size must be >= 2"):
        MNNVLMulticastCollectiveWorkspace(group, 4096)

    monkeypatch.setattr(mc_mod.dist, "get_world_size", lambda g: 4)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        MNNVLMulticastCollectiveWorkspace(group, 4096)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_cuda_device["capability"] = (8, 0)
    with pytest.raises(RuntimeError, match="requires SM90/SM10x"):
        MNNVLMulticastCollectiveWorkspace(group, 4096)


def test_workspace_init_stage_alignment_sentinel_and_barrier_layout(
    monkeypatch, fake_cuda_device
):
    allocations = []

    def fake_allocate(
        shape,
        dtype,
        device,
        group,
        *,
        require_multicast=False,
        materialize_peer_addresses=False,
    ):
        mc_ptr = 0x80000 if require_multicast else 0x60000
        buf = mc_mod.SymmetricBuffer(
            tensor=torch.zeros(shape, dtype=dtype),
            _handle=SimpleNamespace(multicast_ptr=mc_ptr),
            multicast_address=mc_ptr if require_multicast else None,
            peer_addresses=(
                torch.arange(4, dtype=torch.int64)
                if materialize_peer_addresses
                else None
            ),
        )
        allocations.append((require_multicast, materialize_peer_addresses, buf))
        return buf

    barrier_calls, sync_calls = [], []
    monkeypatch.setattr(mc_mod.SymmetricBuffer, "allocate", fake_allocate)
    monkeypatch.setattr(mc_mod.dist, "get_world_size", lambda g: 4)
    monkeypatch.setattr(mc_mod.dist, "get_rank", lambda g: 2)
    monkeypatch.setattr(
        mc_mod.dist, "barrier", lambda group=None: barrier_calls.append(group)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda dev=None: sync_calls.append(dev)
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=96),
    )
    monkeypatch.setattr(mc_mod, "_resolve_cuda_device", lambda dev: torch.device("cpu"))

    group = object()
    ws = MNNVLMulticastCollectiveWorkspace(group, max_stage_bytes=5000, rs_max_ctas=128)

    assert ws.stage_bytes == 8192
    assert ws.all_gather_enabled and ws.all_gather_uses_multicast
    assert ws.reduce_scatter_enabled
    assert ws._rs_ctas == 96
    assert len(allocations) == 2 and len(sync_calls) == 1
    assert barrier_calls == [group]

    ag_req_mc, ag_peers, ag_buf = allocations[0]
    assert not ag_req_mc and ag_peers
    assert ag_buf.tensor.numel() == (3 * 8192) // 4
    assert torch.all(ag_buf.tensor == -1)

    rs_req_mc, rs_peers, rs_buf = allocations[1]
    assert rs_req_mc and not rs_peers
    assert rs_buf.tensor.numel() == (3 * 8192 + 4096) // 4
    assert torch.all(rs_buf.tensor == 0)
    assert ws._rs_channel.loc_barrier == ws._rs_channel.local_base + 3 * 8192
    assert ws._rs_channel.mc_barrier == ws._rs_channel.mc_base + 3 * 8192


def test_all_gather_eligibility_and_validation():
    ws = _make_workspace(world_size=4, stage_bytes=4096)
    inp = torch.zeros((4, 32), dtype=torch.bfloat16)
    out = torch.empty((16, 32), dtype=torch.bfloat16)

    assert ws.supports_all_gather(inp)
    assert ws.supports_all_gather(inp, out)
    assert ws.supports_all_gather(torch.zeros((4, 16), dtype=torch.float32))

    assert not ws.supports_all_gather(
        torch.zeros((4, 64), dtype=torch.bfloat16)[:, ::2]
    )
    assert not ws.supports_all_gather(torch.zeros((4, 3), dtype=torch.bfloat16))
    assert not ws.supports_all_gather(torch.zeros((8, 128), dtype=torch.bfloat16))
    assert not ws.supports_all_gather(inp, torch.empty((8, 32), dtype=torch.bfloat16))
    assert not ws.supports_all_gather(inp, torch.empty((16, 32), dtype=torch.float16))
    big = torch.empty((16, 32), dtype=torch.bfloat16)
    assert not ws.supports_all_gather(big[:4], big)

    ws_no_ag = _make_workspace(ag_enabled=False, rs_enabled=True)
    assert not ws_no_ag.supports_all_gather(inp)
    with pytest.raises(RuntimeError, match="all_gather channel is not enabled"):
        ws_no_ag.all_gather(inp)


def test_reduce_scatter_bf16_eligibility_and_validation():
    ws = _make_workspace(world_size=4, stage_bytes=4096)
    inp = torch.zeros((16, 32), dtype=torch.bfloat16)
    out = torch.empty((4, 32), dtype=torch.bfloat16)

    assert ws.supports_reduce_scatter_bf16(inp)
    assert ws.supports_reduce_scatter_bf16(inp, out)

    assert not ws.supports_reduce_scatter_bf16(
        torch.zeros((16, 32), dtype=torch.float16)
    )
    assert not ws.supports_reduce_scatter_bf16(
        torch.zeros((16, 32), dtype=torch.float32)
    )
    assert not ws.supports_reduce_scatter_bf16(
        torch.zeros((14, 32), dtype=torch.bfloat16)
    )
    assert not ws.supports_reduce_scatter_bf16(
        torch.zeros((16, 3), dtype=torch.bfloat16)
    )
    assert not ws.supports_reduce_scatter_bf16(
        torch.zeros((32, 128), dtype=torch.bfloat16)
    )
    assert not ws.supports_reduce_scatter_bf16(
        inp, torch.empty((8, 32), dtype=torch.bfloat16)
    )
    assert not ws.supports_reduce_scatter_bf16(inp, inp[:4])

    ws_no_rs = _make_workspace(ag_enabled=True, rs_enabled=False)
    assert not ws_no_rs.supports_reduce_scatter_bf16(inp)
    with pytest.raises(
        RuntimeError, match="reduce_scatter_bf16 channel is not enabled"
    ):
        ws_no_rs.reduce_scatter_bf16(inp)


def test_collectives_dispatch_arguments_to_module(monkeypatch):
    calls = []
    fake_mod = SimpleNamespace(
        all_gather=lambda *args: calls.append(("ag", args)),
        reduce_scatter_bf16=lambda *args: calls.append(("rs", args)),
    )
    monkeypatch.setattr(
        mc_mod, "_get_mnnvl_multicast_collectives_module", lambda: fake_mod
    )

    ws = _make_workspace(
        world_size=4,
        rank=2,
        stage_bytes=4096,
        ag_use_mc=True,
        rs_ctas=80,
        launch_with_pdl=False,
    )

    ag_in = torch.zeros((4, 32), dtype=torch.bfloat16)
    ag_out = ws.all_gather(ag_in)
    assert ag_out.shape == (16, 32) and ag_out.dtype == torch.bfloat16
    assert calls[-1][0] == "ag"
    ag_args = calls[-1][1]
    assert ag_args[0] is ag_in and ag_args[1] is ag_out
    assert ag_args[2:4] == (0x20000, 0x10000)
    assert ag_args[5:9] == (4096, 2, 4, 256)
    assert ag_args[10:12] == (True, False)

    rs_in = torch.zeros((16, 32), dtype=torch.bfloat16)
    rs_out = torch.empty((4, 32), dtype=torch.bfloat16)
    assert ws.reduce_scatter_bf16(rs_in, out=rs_out) is rs_out
    assert calls[-1][0] == "rs"
    rs_args = calls[-1][1]
    assert rs_args[0] is rs_in and rs_args[1] is rs_out
    assert rs_args[2:6] == (0x40000, 0x30000, 0x40000 + 3 * 4096, 0x30000 + 3 * 4096)
    assert rs_args[7:13] == (4096, 2, 4, 256, 80, False)
