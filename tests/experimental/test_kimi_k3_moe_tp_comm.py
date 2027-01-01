# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Real TP channel transport, replay and allocation-failure regression."""

from datetime import timedelta


import pytest
import torch
import torch.distributed as dist
from tests.comm.test_helpers.distributed import run_processes


def _worker(rank, world, address, ring, large, fail_allocation):
    torch.cuda.set_device(rank)
    from cuda.bindings import driver as cuda
    from flashinfer.experimental.kimi_k3_moe_tp_tail.tp_comm import (
        DirectChannel,
        RingChannel,
    )

    dist.init_process_group(
        "gloo",
        init_method=address,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=180),
    )
    channels, graph = [], None
    try:
        rows, width = (1024, 512) if large else (5, 128)
        total_rows = rows * world
        if fail_allocation:
            original = cuda.cuMemAlloc
            if rank == 0:

                def fail(_):
                    raise RuntimeError("injected IPC allocation failure")

                cuda.cuMemAlloc = fail
            try:
                with pytest.raises(ValueError, match="injected IPC allocation"):
                    DirectChannel(
                        dist.group.WORLD,
                        total_rows * width,
                        device=torch.device("cuda", rank),
                    )
            finally:
                cuda.cuMemAlloc = original
        kind = RingChannel if ring else DirectChannel
        for _ in range(3):
            channels.append(
                kind(
                    dist.group.WORLD,
                    total_rows * width,
                    device=torch.device("cuda", rank),
                )
            )
        routed, shared, gather = channels
        routed_view, shared_view = routed.peer(rows, width), shared.peer(rows, width)
        ready_pieces = 3
        piece_rows = (rows + ready_pieces - 1) // ready_pieces
        if not ring:
            shared.configure_pieces((rows + piece_rows - 1) // piece_rows)
        source = torch.empty((total_rows, width), dtype=torch.bfloat16, device="cuda")
        routed_copy, shared_copy = (
            torch.empty_like(routed_view),
            torch.empty_like(shared_view),
        )
        local_output = torch.empty((rows, width), dtype=torch.bfloat16, device="cuda")
        output = torch.empty_like(source)
        owner = (rank + 1) % world if ring else rank

        def transaction():
            if ring:
                routed.push_partial(source)
                routed_copy.copy_(routed_view)
                routed.retire(source)
                shared.push_partial(source)
                shared_copy.copy_(shared_view)
                shared.retire(source)
                gather.all_gather(output)
            else:
                routed.push_routed(source)
                routed.wait_routed_ready(source)
                routed_copy.copy_(routed_view)
                routed.consumed(source)
                routed.retire(source)
                shared.push_shared(source, piece_rows)
                for piece in range(shared._ready_chunks):
                    shared.wait_shared_ready(source, piece)
                shared_copy.copy_(shared_view)
                shared.retire_shared(source)
                gather.all_gather(local_output, output)

        for iteration in range(5):
            for destination in range(world):
                source.narrow(0, destination * rows, rows).fill_(
                    rank + iteration - 2 + destination
                )
            local_output.fill_(rank + iteration + 7)
            output.fill_(float("nan"))
            if ring:
                output.narrow(0, owner * rows, rows).copy_(local_output)
            torch.cuda.synchronize()
            dist.barrier()
            if iteration == 0:
                transaction()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    transaction()
            else:
                graph.replay()
                torch.cuda.synchronize()
            other_ranks = [peer for peer in range(world) if peer != rank]
            if ring:
                peer_value = sum(peer + iteration - 2 + owner for peer in other_ranks)
                expected = torch.full_like(routed_copy, peer_value)
            else:
                expected = torch.cat(
                    [
                        torch.full(
                            (rows, width),
                            peer + iteration - 2 + rank,
                            dtype=torch.bfloat16,
                            device="cuda",
                        )
                        for peer in other_ranks
                    ]
                )
            assert torch.equal(routed_copy, expected)
            assert torch.equal(shared_copy, expected)
            expected_output = torch.cat(
                [
                    torch.full(
                        (rows, width),
                        ((shard - 1) % world if ring else shard) + iteration + 7,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    for shard in range(world)
                ]
            )
            assert torch.equal(output, expected_output)
            dist.barrier()
        graph = None
    finally:
        graph = None
        for channel in reversed(channels):
            channel.destroy()
        dist.destroy_process_group()


@pytest.mark.parametrize("world,ring", [(2, False), (4, False), (4, True), (8, True)])
@pytest.mark.parametrize("large", [False, True])
def test_tp_channels(tmp_path, world, ring, large):
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} GPUs")
    if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(world)):
        pytest.skip("requires SM120")
    address = "file://" + str(tmp_path / "rendezvous")
    run_processes(
        _worker,
        [(rank, world, address, ring, large, False) for rank in range(world)],
        timeout=180,
    )


def test_ipc_allocation_failure(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires2 GPUs")
    if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(2)):
        pytest.skip("requires SM120")
    address = "file://" + str(tmp_path / "rendezvous")
    run_processes(
        _worker,
        [(rank, 2, address, False, False, True) for rank in range(2)],
        timeout=180,
    )
