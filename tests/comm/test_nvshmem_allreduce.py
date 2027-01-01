import logging
import sys
from pathlib import Path
from typing import Any

# Direct script execution puts tests/comm on sys.path instead of the checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
import torch.distributed as dist

from flashinfer.comm.nvshmem_allreduce import NVSHMEMAllReduce
from tests.comm.test_helpers.distributed import (
    file_rendezvous,
    gpu_cases,
    run_processes,
)

logger = logging.getLogger(__name__)


def _run_correctness_worker(world_size, rank, init_method, tp_size):
    assert rank >= 0
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        rank=rank,
        world_size=world_size,
        device_id=device,
        init_method=init_method,
    )
    group = dist.group.WORLD
    if tp_size < world_size:
        # The [2, 3] subgroup must bootstrap from global rank 2, not rank 0.
        group, _ = dist.new_subgroups(group_size=tp_size)
    num_ranks = torch.distributed.get_world_size(group)
    rank_id = torch.distributed.get_rank()

    batch_sizes = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    if tp_size < world_size:
        batch_sizes = [2]
    max_batch_size = max(batch_sizes)
    hidden_dim = 8192
    test_loop = 10
    tensor_dtype = torch.bfloat16
    nvshmem_allreduce = NVSHMEMAllReduce(
        rank_id,
        num_ranks,
        max_batch_size * hidden_dim,
        tensor_dtype,
        device,
        group,
    )

    try:
        for batch_size in batch_sizes:
            for _ in range(test_loop):
                tensor_size = batch_size * hidden_dim
                inp1 = torch.full(
                    [tensor_size], rank_id, dtype=tensor_dtype, device=device
                )
                inp1_ref = inp1.clone()
                out1 = torch.empty_like(inp1)
                nvshmem_allreduce.all_reduce(inp1, out1)
                torch.distributed.all_reduce(inp1_ref, group=group)
                torch.cuda.synchronize()
                torch.testing.assert_close(out1, inp1_ref)
                torch.distributed.barrier(group)
    except Exception as e:
        print(f"Rank {rank_id}: Exception during test: {e}")
        raise
    finally:
        torch.distributed.barrier(group)
        nvshmem_allreduce.shutdown()
        torch.distributed.destroy_process_group()


def multi_process_parallel(
    world_size: int, test_target: Any, target_args: tuple = ()
) -> None:
    with file_rendezvous() as init_method:
        run_processes(
            test_target,
            [(world_size, i, init_method) + target_args for i in range(world_size)],
            timeout=7200,
        )


@pytest.mark.parametrize("world_size,tp_size", gpu_cases([(8, 8), (4, 2)], index=0))
def test_nvshmem_allreduce(world_size, tp_size):
    available_gpus = torch.cuda.device_count()
    if world_size > available_gpus:
        pytest.skip(
            f"world_size {world_size} is greater than available_gpus {available_gpus}"
        )
    print(f"Running test for world_size={world_size}")
    multi_process_parallel(
        world_size,
        _run_correctness_worker,
        target_args=(tp_size,),
    )
    print(f"NVSHMEM allreduce tp = {tp_size}: OK")


if __name__ == "__main__":
    test_nvshmem_allreduce(4, 4)
