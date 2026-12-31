# adapted from vllm

import ctypes

import pytest
import torch
import torch.distributed as dist
from tests.comm.test_helpers.distributed import (
    file_rendezvous,
    gpu_cases,
    run_processes,
)

import flashinfer.comm as comm
from flashinfer.comm import CudaRTLibrary


def _worker(rank: int, world_size: int, init_method: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    try:
        _check_ipc_buffer(rank, world_size)
    finally:
        dist.destroy_process_group()


def _check_ipc_buffer(rank: int, world_size: int) -> None:
    cudart = CudaRTLibrary()
    buffer_size_in_bytes = 1024
    byte_value = rank

    pointers = comm.create_shared_buffer(buffer_size_in_bytes)
    print(f"Rank {rank} init ipc buffer {pointers}", flush=True)

    dist.barrier()
    torch.cuda.synchronize()

    for p in pointers:
        pointer = ctypes.c_void_p(p + rank * (buffer_size_in_bytes // world_size))
        cudart.cudaMemset(pointer, byte_value, buffer_size_in_bytes // world_size)

    dist.barrier()
    torch.cuda.synchronize()

    host_data = (ctypes.c_char * buffer_size_in_bytes)()
    for p in pointers:
        for cur_rank in range(world_size):
            offset_pointer = ctypes.c_void_p(
                p + cur_rank * (buffer_size_in_bytes // world_size)
            )
            cudart.cudaMemcpy(
                host_data, offset_pointer, buffer_size_in_bytes // world_size
            )
            for i in range(buffer_size_in_bytes // world_size):
                assert ord(host_data[i]) == cur_rank, (
                    f"Rank {rank} failed to verify buffer {p}. "
                    f"Expected {cur_rank}, got {ord(host_data[i])}"
                )

    print(f"Rank {rank} verified all buffers.\n", flush=True)

    dist.barrier()
    torch.cuda.synchronize()
    comm.free_shared_buffer(pointers)


@pytest.mark.parametrize("world_size", gpu_cases([2, 4]))
def test_ipc_distributed(world_size):
    available_gpus = torch.cuda.device_count()
    if world_size > available_gpus:
        pytest.skip(
            f"world_size {world_size} is greater than available_gpus {available_gpus}"
        )
    with file_rendezvous() as init_method:
        run_processes(
            _worker,
            [(rank, world_size, init_method) for rank in range(world_size)],
        )
