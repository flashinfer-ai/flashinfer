"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Regression test for https://github.com/flashinfer-ai/flashinfer/issues/10120:
``MixedCommHandler.init_nvshmem()`` must broadcast the NVSHMEM unique ID as a
CUDA tensor (pure-NCCL process groups reject CPU tensors) and still hand a
host buffer with the broadcast bytes to ``nvshmem_init``.

The existing multi-process tests use ``backend="cpu:gloo,cuda:nccl"``, which
silently routes CPU tensors over Gloo and therefore cannot catch this. This
test needs one GPU, but no NVSHMEM and no initialized process group.
"""

from types import SimpleNamespace

import pytest
import torch

from flashinfer.comm.mixed_comm import MixedCommHandler

UID_SIZE = 128
ROOT_BYTE = 0xAB


class _StopAfterInit(Exception):
    """Raised by the fake module to stop init_nvshmem at the uid hand-off."""


class _FakeMixedCommModule:
    def __init__(self):
        self.init_uid = None
        self.init_args = None

    def nvshmem_unique_id_size(self):
        return UID_SIZE

    def nvshmem_get_unique_id(self, uid):
        assert uid.device.type == "cpu"
        uid.fill_(ROOT_BYTE)

    def nvshmem_init(self, uid, rank, size):
        self.init_uid = uid.clone()
        self.init_args = (rank, size)
        raise _StopAfterInit


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world_rank", [0, 1])
def test_init_nvshmem_broadcasts_uid_on_device(monkeypatch, world_rank):
    device = torch.device("cuda", 0)
    seen = {}

    def fake_broadcast(tensor, src=0, group=None, async_op=False):
        seen["device"] = tensor.device
        seen["src"] = src
        seen["group"] = group
        # Simulate a non-root rank receiving rank 0's bytes.
        if world_rank != 0:
            tensor.fill_(ROOT_BYTE)

    monkeypatch.setattr(torch.distributed, "broadcast", fake_broadcast)

    module = _FakeMixedCommModule()
    handler = SimpleNamespace(
        should_init_nvshmem=True,
        device=device,
        para_info=SimpleNamespace(world_rank=world_rank, world_size=2),
        mixed_comm_module=module,
    )

    with pytest.raises(_StopAfterInit):
        MixedCommHandler.init_nvshmem(handler)

    assert seen["device"] == device, "uid must be broadcast as a CUDA tensor"
    assert seen["src"] == 0
    assert seen["group"] is None
    assert module.init_args == (world_rank, 2)
    assert module.init_uid.device.type == "cpu"
    assert module.init_uid.dtype == torch.uint8
    assert module.init_uid.numel() == UID_SIZE
    assert torch.all(module.init_uid == ROOT_BYTE)
