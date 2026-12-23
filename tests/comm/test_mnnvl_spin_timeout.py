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

FLASHINFER_MNNVL_TIMEOUT_S: a peer that never publishes must fail the call
instead of leaving the other ranks spinning forever.
"""

import os
import time
from typing import Any

import pytest

import torch
import torch.distributed as dist

from flashinfer.comm.trtllm_mnnvl_ar import _spin_timeout_ns
from flashinfer.jit.comm import gen_trtllm_mnnvl_comm_module
from flashinfer.jit.core import current_compilation_context
from tests.comm.test_helpers.distributed import file_rendezvous, run_processes

from .conftest import init_nvml, mnnvl_available

init_nvml()

_TIMEOUT_S = 3
_HIDDEN = 4096


def test_timeout_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLASHINFER_MNNVL_TIMEOUT_S", raising=False)
    assert _spin_timeout_ns() == 0
    monkeypatch.setenv("FLASHINFER_MNNVL_TIMEOUT_S", "0")
    assert _spin_timeout_ns() == 0
    monkeypatch.setenv("FLASHINFER_MNNVL_TIMEOUT_S", "2.5")
    assert _spin_timeout_ns() == 2_500_000_000
    # A tiny positive value rounds up instead of turning the guard off.
    monkeypatch.setenv("FLASHINFER_MNNVL_TIMEOUT_S", "1e-10")
    assert _spin_timeout_ns() == 1
    for bad in ("soon", "nan", "inf", "-inf", "-1", "1e12"):
        monkeypatch.setenv("FLASHINFER_MNNVL_TIMEOUT_S", bad)
        with pytest.raises(ValueError, match="FLASHINFER_MNNVL_TIMEOUT_S"):
            _spin_timeout_ns()


@pytest.fixture
def supported_target(monkeypatch: pytest.MonkeyPatch) -> None:
    # The generator accepts only SM9x/SM10x targets. Pin one, so the spec tests
    # do not depend on the host GPU or FLASHINFER_CUDA_ARCH_LIST.
    monkeypatch.setattr(current_compilation_context, "TARGET_CUDA_ARCHS", {(9, "0a")})


def test_default_module_is_unchanged(supported_target: None) -> None:
    # The default (and AOT) build must keep its name and flags: the guard is
    # compiled out unless a timeout is requested.
    spec = gen_trtllm_mnnvl_comm_module()
    assert spec.name == "trtllm_mnnvl_comm"
    flags = getattr(spec, "extra_cuda_cflags", None) or []
    assert not any("SPIN_TIMEOUT" in f for f in flags)


def test_timeout_module_is_separate(supported_target: None) -> None:
    spec = gen_trtllm_mnnvl_comm_module(5_000_000_000)
    assert spec.name != "trtllm_mnnvl_comm"
    flags = getattr(spec, "extra_cuda_cflags", None) or []
    assert "-DFLASHINFER_MNNVL_SPIN_TIMEOUT_NS=5000000000ULL" in flags


class _GroupComm:
    def Get_rank(self) -> int:
        return dist.get_rank()

    def Get_size(self) -> int:
        return dist.get_world_size()

    def allgather(self, data: Any) -> tuple[Any, ...]:
        gathered: list[Any] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, data)
        return tuple(gathered)

    def bcast(self, data: Any, root: int) -> Any:
        obj_list = [data]
        dist.broadcast_object_list(obj_list, src=root)
        return obj_list[0]

    def barrier(self) -> None:
        dist.barrier()

    def Split(self, color: int, key: int) -> "_GroupComm":
        return self


def _missing_peer_worker(
    world_size: int, rank: int, init_method: str, num_tokens: int, oneshot: bool
) -> None:
    # Read once, at module build: must be set before the first call.
    os.environ["FLASHINFER_MNNVL_TIMEOUT_S"] = str(_TIMEOUT_S)
    from flashinfer.comm.mapping import Mapping
    from flashinfer.comm.trtllm_mnnvl_ar import (
        MNNVLAllreduceFusionStrategy,
        MNNVLAllReduceFusionWorkspace,
        trtllm_mnnvl_allreduce,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="gloo", init_method=init_method, rank=rank, world_size=world_size
    )
    strategy = (
        MNNVLAllreduceFusionStrategy.ONESHOT
        if oneshot
        else MNNVLAllreduceFusionStrategy.TWOSHOT
    )
    mapping = Mapping(world_size, rank, world_size, tp_size=world_size)
    ws = MNNVLAllReduceFusionWorkspace(
        mapping,
        max_num_tokens=num_tokens,
        hidden_dim=_HIDDEN,
        dtype=torch.bfloat16,
        comm_backend=_GroupComm(),
    )
    inp = torch.ones(num_tokens, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(inp)
    # The guard must not fire while every peer takes part.
    for _ in range(3):
        trtllm_mnnvl_allreduce(inp, ws, False, out, strategy)
        torch.cuda.synchronize()
        if not torch.all(out == world_size):
            os._exit(3)
    dist.barrier()

    if rank != 0:
        # Never enter the next call: rank 0 now waits for a peer that is gone.
        time.sleep(10 * _TIMEOUT_S)
        os._exit(0)

    start = time.monotonic()
    try:
        trtllm_mnnvl_allreduce(inp, ws, False, out, strategy)
        torch.cuda.synchronize()
    except RuntimeError:
        # The trap poisons the CUDA context, so no teardown: exit directly.
        os._exit(0 if time.monotonic() - start < 5 * _TIMEOUT_S else 2)
    os._exit(1)  # returned although its peer never arrived


@pytest.mark.gpu_resources(count=2)
@pytest.mark.node_exclusive
@pytest.mark.skipif(
    not mnnvl_available(),
    reason="Mnnvl memory is not supported on this platform",
)
@pytest.mark.parametrize(
    "num_tokens,oneshot", [(16, True), (1024, False)], ids=["oneshot", "twoshot"]
)
def test_missing_peer_traps_instead_of_hanging(num_tokens: int, oneshot: bool) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    # Build the timeout variant here, so a cold JIT build does not eat into the
    # workers' deadline.
    gen_trtllm_mnnvl_comm_module(_TIMEOUT_S * 1_000_000_000).build_and_load()
    with file_rendezvous() as init_method:
        run_processes(
            _missing_peer_worker,
            [(2, rank, init_method, num_tokens, oneshot) for rank in range(2)],
            timeout=20 * _TIMEOUT_S,
        )
