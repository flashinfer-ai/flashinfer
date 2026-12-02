# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Compare the public EP path to two NCCL all-to-alls."""

from datetime import timedelta
from itertools import product

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.node_exclusive


def _rank_worker(rank, init_method, num_devices, subgroups):
    from flashinfer.fused_moe import (
        MultiHeadLatentMoEEP,
        multi_head_latent_moe,
        prepare_multi_head_latent_moe_weights,
    )

    local_heads, dim, inter, experts = 2, 256, 256, 8
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=num_devices,
        device_id=device,
        timeout=timedelta(minutes=3),
    )
    try:
        group = dist.group.WORLD
        if subgroups:
            # Group ranks differ from CUDA device indices on both interleaved groups.
            for start in (0, 1):
                members = list(range(start, num_devices, 2))
                subgroup = dist.new_group(ranks=members)
                if rank in members:
                    group = subgroup
        world = dist.get_world_size(group)
        counts = [19] * world
        if world == 6:
            counts = [20, 20, 20, 20, 19, 19]
        elif world == 3:
            # An empty owner and a short owner that skips the final dispatch chunk.
            counts = [19, 0, 12]
        tokens = counts[dist.get_rank(group)]
        gen = torch.Generator(device=device).manual_seed(928 + rank)

        def rand(*shape):
            return torch.randn(shape, device=device, generator=gen)

        shape = (local_heads * experts, dim, inter)
        weights = prepare_multi_head_latent_moe_weights(
            (rand(*shape) * 0.06).bfloat16(),
            (rand(*shape) * 0.06).bfloat16(),
            (rand(local_heads * experts, inter, dim) * 0.06).bfloat16(),
            rand(local_heads, experts, dim) * 0.06,
        )
        bias = rand(local_heads, experts) * 0.01
        heads = world * local_heads
        x = rand(tokens, heads, dim).bfloat16()

        def reference():
            send = x.view(tokens, world, local_heads, dim).transpose(0, 1).contiguous()
            send = send.view(world * tokens, local_heads, dim)
            dispatched = x.new_empty((sum(counts), local_heads, dim))
            dist.all_to_all_single(dispatched, send, counts, [tokens] * world, group)
            values = multi_head_latent_moe(
                dispatched,
                weights,
                bias,
                top_k=3,
                route_scale=4.9,
            )
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, values, [tokens] * world, counts, group)
            return (
                recv.view(world, tokens, local_heads, dim).transpose(0, 1).reshape_as(x)
            )

        def check(actual, expected):
            ok = torch.tensor(int(torch.equal(actual, expected)), device=device)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
            assert ok.item() == 1, "EP output differs from NCCL exchange"

        for chunks, mode in product((1, 4), ("direct", "copy_engine")):
            with MultiHeadLatentMoEEP(
                group,
                tokens_per_rank=tokens,
                heads=heads,
                head_dim=dim,
                chunks=chunks,
                return_mode=mode,
            ) as ep:

                def run():
                    return ep.run(x, weights, bias, top_k=3, route_scale=4.9)

                for _ in range(2):
                    x.copy_(rand(*x.shape))
                    expected = reference()
                    ep.output.fill_(float("nan"))
                    check(run(), expected)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = run()
                for _ in range(2):
                    x.copy_(rand(*x.shape))
                    expected = reference()
                    ep.output.fill_(float("nan"))
                    graph.replay()
                    check(captured, expected)
                del graph, captured
            with pytest.raises(RuntimeError, match="closed"):
                run()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("num_devices", "subgroups"),
    [(2, False), (3, False), (4, False), (4, True), (6, False)],
    ids=["ep2", "ep3", "ep4", "ep2-subgroups", "ep6-uneven"],
)
def test_multi_head_latent_moe_ep(tmp_path, num_devices, subgroups):
    if not dist.is_nccl_available() or torch.cuda.device_count() < num_devices:
        pytest.skip(f"needs {num_devices} GPUs and NCCL")
    if torch.cuda.get_device_capability()[0] not in (9, 10, 12):
        pytest.skip("needs an SM90, SM100 or SM120 GPU")
    if not all(
        torch.cuda.can_device_access_peer(i, j)
        for i in range(num_devices)
        for j in range(num_devices)
        if i != j
    ):
        pytest.skip("needs direct peer access between the participating GPUs")
    mp.spawn(
        _rank_worker,
        args=(f"file://{tmp_path}/group", num_devices, subgroups),
        nprocs=num_devices,
        join=True,
    )
