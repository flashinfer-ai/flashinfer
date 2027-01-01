# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM120 TP2/TP4 tail numerics, token chunks and ordered Graph replay."""

from datetime import timedelta
import json
import os
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tests.comm.test_helpers.distributed import run_processes

pytestmark = [pytest.mark.node_exclusive]


def _require_sm120(world_size):
    if torch.cuda.device_count() < world_size or any(
        torch.cuda.get_device_capability(i) != (12, 0) for i in range(world_size)
    ):
        pytest.skip(f"requires {world_size} SM120 GPUs")
    from flashinfer.cute_dsl import is_cute_dsl_available

    if (
        not is_cute_dsl_available()
        or torch.version.cuda is None
        or int(torch.version.cuda.split(".")[0]) < 13
    ):
        pytest.skip("requires CuTe DSL and CUDA 13 or later")


def _tuning_worker(rank, address, world, cache):
    torch.cuda.set_device(rank)
    from flashinfer import autotune
    from flashinfer.kimi_k3_moe_tp_tail import (
        create_kimi_k3_moe_tp_tail_workspace as Workspace,
        prepare_kimi_k3_moe_tp_tail as prepare,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "gloo",
        init_method=address,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=600),
    )
    try:
        tokens, latent, hidden = 1032, 128, 128
        generator = torch.Generator(device="cuda").manual_seed(773 + rank)
        routed = (
            torch.randn(
                (tokens, latent),
                dtype=torch.bfloat16,
                device="cuda",
                generator=generator,
            )
            * 0.125
        )
        shared = (
            torch.randn(
                (tokens, hidden),
                dtype=torch.bfloat16,
                device="cuda",
                generator=generator,
            )
            * 0.125
        )
        generator.manual_seed(37)
        gamma = torch.ones(latent, dtype=torch.bfloat16, device="cuda")
        weight = (
            torch.randn(
                (hidden, latent),
                dtype=torch.bfloat16,
                device="cuda",
                generator=generator,
            )
            / 16
        )
        selected = None
        for tuning in (True, False):
            workspace = Workspace(
                dist.group.WORLD, tokens, latent, hidden, enable_chunking=True
            )
            graph = None
            try:
                output = torch.empty_like(shared)
                with autotune(tuning, cache=cache, cuda_graph_profile_replays=1):
                    runner = prepare(
                        routed, shared, gamma, weight, output, workspace=workspace
                    )
                if rank == 0:
                    records = json.loads(Path(cache).read_text())["_records"][
                        "kimi_k3_moe_tp_tail.chunk_size"
                    ]
                    assert len(records) == 1
                    saved = next(iter(records.values()))
                    assert saved["chunk_tokens"] == workspace.chunk_tokens
                    assert saved["p90_ms"] > 0
                if selected is None:
                    selected = workspace.chunk_tokens
                else:
                    assert workspace.chunk_tokens == selected
                sizes = [None] * world
                dist.all_gather_object(sizes, workspace.chunk_tokens)
                assert len(set(sizes)) == 1
                runner()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    output,
                    _reference(
                        routed,
                        shared,
                        gamma,
                        weight,
                        ring=workspace.communication_mode == "ring",
                        token_parts=workspace.parts,
                    ),
                    rtol=0.02,
                    atol=0.008,
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    runner()
                routed.mul_(0.5)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    output,
                    _reference(
                        routed,
                        shared,
                        gamma,
                        weight,
                        ring=workspace.communication_mode == "ring",
                        token_parts=workspace.parts,
                    ),
                    rtol=0.02,
                    atol=0.008,
                )
            finally:
                graph = None
                workspace.destroy()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_chunk_tuning_and_cache(tmp_path, monkeypatch, world):
    _require_sm120(world)
    address = f"file://{tmp_path}/tuning-rendezvous"
    cache = str(tmp_path / "chunk-cache.json")
    run_processes(
        _tuning_worker,
        [(rank, address, world, cache) for rank in range(world)],
        timeout=600,
    )


def _assert_accuracy(actual, expected):
    actual, expected = actual.float(), expected.float()
    atol = max(0.05, 1.5 * max(expected.std().item(), 0.01))
    absolute = (actual - expected).abs()
    assert (
        (absolute < atol) | (absolute / (expected.abs() + 1e-8) < 0.5)
    ).float().mean().item() >= 0.97
    a, b = actual.double(), expected.double()
    denominator = (a * a + b * b).sum().item()
    difference = (
        0.0 if denominator == 0 else 1.0 - 2.0 * (a * b).sum().item() / denominator
    )
    assert difference <= 5e-3


def _ring_sum_reference(parts, token_parts=None):
    if token_parts is not None:
        assert sum(token_parts) == parts[0].shape[0]
        shards, begin = [], 0
        for tokens in token_parts:
            shards.append(
                _ring_sum_reference([part.narrow(0, begin, tokens) for part in parts])
            )
            begin += tokens
        return torch.cat(shards)
    world_size = len(parts)
    rows = parts[0].shape[0] // world_size
    shards = []
    for owner in range(world_size):
        partial = parts[owner].narrow(0, owner * rows, rows)
        for step in range(1, world_size):
            partial = (
                partial.float()
                + parts[(owner + step) % world_size]
                .narrow(0, owner * rows, rows)
                .float()
            ).bfloat16()
        shards.append(partial)
    return torch.cat(shards)


def _reference(
    routed, shared, gamma, weight, *, ring=False, full_precision=False, token_parts=None
):
    world_size = dist.get_world_size()
    rs, ss = (
        [torch.empty_like(routed) for _ in range(world_size)],
        [torch.empty_like(shared) for _ in range(world_size)],
    )
    dist.all_gather(rs, routed)
    dist.all_gather(ss, shared)
    if ring and not full_precision:
        r, s = (
            _ring_sum_reference(rs, token_parts).float(),
            _ring_sum_reference(ss, token_parts).float(),
        )
    else:
        r, s = torch.stack(rs).float().sum(0), torch.stack(ss).float().sum(0)
        if not full_precision:
            r, s = r.bfloat16().float(), s.bfloat16().float()
    norm = r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-5) * gamma.float()
    if not full_precision:
        norm = norm.bfloat16()
    output = norm.float() @ weight.float().t() + s
    return output if full_precision else output.bfloat16()


def _double_ar_reference(routed, shared, gamma, weight):
    from flashinfer.norm import rmsnorm
    from flashinfer.experimental.kimi_k3_moe_tp_tail.tp_comm import AllReduceChannel

    world, rank = dist.get_world_size(), dist.get_rank()
    tokens, latent = routed.shape
    hidden = shared.shape[1]
    decode = tokens < 1024
    workspace = AllReduceChannel(
        dist.group.WORLD,
        list(dict.fromkeys(((tokens, latent), (tokens, hidden)))),
        device=routed.device,
        sm_only=decode,
    )
    try:
        reduced, normalized = torch.empty_like(routed), torch.empty_like(routed)
        workspace.all_reduce(routed, reduced)
        rmsnorm(reduced, gamma, out=normalized, eps=1e-5, enable_pdl=False)
        output = torch.empty_like(shared)
        if decode:
            shared_full = torch.empty_like(shared)
            projected = (normalized.float() @ weight.float().t()).bfloat16()
            workspace.all_reduce(shared, shared_full)
            torch.add(projected, shared_full, out=output)
        else:
            columns = hidden // world
            partial = shared.clone()
            partial[:, rank * columns : (rank + 1) * columns].addmm_(
                normalized, weight[rank * columns : (rank + 1) * columns].t()
            )
            workspace.all_reduce(partial, output)
        torch.cuda.synchronize()
        return output
    finally:
        workspace.destroy()


def _assert_fallback(actual, inputs):
    torch.testing.assert_close(
        actual, _double_ar_reference(*inputs), rtol=0.02, atol=0.008
    )
    _assert_accuracy(actual, _reference(*inputs, full_precision=True))


def _worker(rank, address, world_size):
    torch.cuda.set_device(rank)
    from flashinfer.kimi_k3_moe_tp_tail import (
        create_kimi_k3_moe_tp_tail_workspace as KimiK3MoETPTailWorkspace,
        kimi_k3_moe_tp_tail as kimi_k3_moe_tp_tail,
    )
    from flashinfer.experimental.kimi_k3_moe_tp_tail import (
        KimiK3MoETPTailRunner as KimiK3MoETPTailRunner,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=address,
        timeout=timedelta(seconds=600 if world_size == 8 else 120),
    )
    try:
        unit = (1024 + 11 * world_size - 1) // (11 * world_size)
        tokens, latent_size, hidden_size = 11 * world_size * unit, 128, 128
        gen = torch.Generator(device="cuda").manual_seed(19 + rank)
        routed = (
            torch.randn(
                (tokens, latent_size),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.125
        )
        shared = (
            torch.randn(
                (tokens, hidden_size),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.125
        )
        common = torch.Generator().manual_seed(7)
        gamma = torch.rand(latent_size, generator=common).bfloat16().cuda() + 0.5
        weight = (
            (torch.randn(hidden_size, latent_size, generator=common) / latent_size**0.5)
            .bfloat16()
            .cuda()
        )
        inputs = routed, shared, gamma, weight
        for chunk_tokens in (0, -2, True):
            with pytest.raises(ValueError):
                KimiK3MoETPTailWorkspace(
                    dist.group.WORLD,
                    tokens,
                    latent_size,
                    hidden_size,
                    enable_chunking=True,
                    chunk_tokens=chunk_tokens,
                )
        original_routed, original_shared = routed.clone(), shared.clone()
        span = world_size * unit
        cases = (
            (False, 5 * span, (tokens,)),
            (True, 16 * span, (tokens,)),
            (True, 6 * span, (6 * span, 5 * span)),
            (True, 5 * span, (5 * span, 5 * span, span)),
            (True, 3 * span, (3 * span, 3 * span, 3 * span, 2 * span)),
        )
        for enable_chunking, chunk_tokens, expected_parts in cases:
            routed.copy_(original_routed)
            shared.copy_(original_shared)
            ring = world_size == 8 or world_size == 4 and len(expected_parts) == 1
            ws = KimiK3MoETPTailWorkspace(
                dist.group.WORLD,
                tokens,
                latent_size,
                hidden_size,
                enable_chunking=enable_chunking,
                chunk_tokens=chunk_tokens,
            )
            graph = None
            try:
                assert ws.parts == expected_parts
                out = torch.empty_like(shared)
                source_stream = torch.cuda.Stream()
                source_inputs_ready, source_ready = (
                    torch.cuda.Event(),
                    torch.cuda.Event(),
                )

                def record_source_ready():
                    source_inputs_ready.record()
                    with torch.cuda.stream(source_stream):
                        source_stream.wait_event(source_inputs_ready)
                        source_ready.record()

                record_source_ready()
                actual = kimi_k3_moe_tp_tail(
                    routed,
                    shared,
                    gamma,
                    weight,
                    out,
                    workspace=ws,
                    routed_input_ready=source_ready,
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    actual,
                    _reference(*inputs, ring=ring, token_parts=expected_parts),
                    rtol=0.02,
                    atol=0.008,
                )
                if ring:
                    _assert_accuracy(actual, _reference(*inputs))
                runner = KimiK3MoETPTailRunner(
                    routed,
                    shared,
                    gamma,
                    weight,
                    out,
                    workspace=ws,
                    routed_input_ready=source_ready,
                )
                with pytest.raises(RuntimeError, match="build"):
                    runner.forward()
                runner.build()
                runner.build()
                source_inputs_ready.record()
                with torch.cuda.stream(source_stream):
                    source_stream.wait_event(source_inputs_ready)
                    routed.mul_(0.75)
                    source_ready.record()
                runner.forward()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    out,
                    _reference(*inputs, ring=ring, token_parts=expected_parts),
                    rtol=0.02,
                    atol=0.008,
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    record_source_ready()
                    runner()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.isfinite(out).all().item()
                for scale in (0.5, -0.75):
                    routed.mul_(scale)
                    shared.mul_(scale)
                    saved = tuple(t.clone() for t in inputs)
                    expected = _reference(
                        *inputs, ring=ring, token_parts=expected_parts
                    )
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.008)
                    assert all(
                        torch.equal(x, y) for x, y in zip(inputs, saved, strict=True)
                    )
                    outputs = [torch.empty_like(out) for _ in range(world_size)]
                    dist.all_gather(outputs, out)
                    assert all(torch.equal(outputs[0], item) for item in outputs[1:])
                graph = None
                if not enable_chunking or ring:
                    other_out = torch.empty_like(out)
                    record_source_ready()
                    runner()
                    with torch.cuda.stream(torch.cuda.Stream()):
                        other_runner = KimiK3MoETPTailRunner(
                            *inputs, other_out, workspace=ws
                        )
                        other_runner.build()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        out,
                        _reference(*inputs, ring=ring, token_parts=expected_parts),
                        rtol=0.02,
                        atol=0.008,
                    )
                    expected = _reference(
                        *inputs, ring=ring, token_parts=expected_parts
                    )
                    for active, untouched in (
                        (runner, other_out),
                        (other_runner, out),
                        (runner, other_out),
                    ):
                        active.out.fill_(float("nan"))
                        untouched.fill_(17)
                        record_source_ready()
                        active()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            active.out, expected, rtol=0.02, atol=0.008
                        )
                        assert torch.all(untouched == 17).item()
                    graphs = []
                    for active in (runner, other_runner):
                        replay = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(replay):
                            record_source_ready()
                            active()
                        graphs.append(replay)
                    for index in (0, 1, 0):
                        active = (runner, other_runner)[index]
                        untouched = (other_out, out)[index]
                        active.out.fill_(float("nan"))
                        untouched.fill_(17)
                        graphs[index].replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            active.out, expected, rtol=0.02, atol=0.008
                        )
                        assert torch.all(untouched == 17).item()
                    graphs.clear()
                    replay = None
                ws.destroy()
                with pytest.raises(RuntimeError, match="closed"):
                    runner()
            finally:
                graph = None
                ws.destroy()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_kimi_k3_moe_tp_tail(tmp_path, monkeypatch, world_size):
    _require_sm120(world_size)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    context = mp.spawn(
        _worker,
        args=("file://" + str(tmp_path / "group"), world_size),
        nprocs=world_size,
        join=False,
    )
    deadline = time.monotonic() + 600
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Kimi-K3 MoE tail TP{world_size} replay exceeded600 seconds"
                )
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join()


@pytest.mark.parametrize("peer_count", [1, 3])
@pytest.mark.parametrize("rows", [1, 3])
def test_latent_compute_ops(peer_count, rows, cuda_matmul_flags):
    _require_sm120(1)
    cuda_matmul_flags(allow_tf32=False)
    from flashinfer.experimental.kimi_k3_moe_tp_tail.latent_up_add import (
        latent_up_add,
        compiled_kernel,
    )
    from flashinfer.experimental.kimi_k3_moe_tp_tail.add_rmsnorm_triton import (
        add_rmsnorm_triton,
    )

    device = torch.device(
        "cuda",
        1
        if torch.cuda.device_count() > 1
        and torch.cuda.get_device_capability(1) == (12, 0)
        else 0,
    )
    with torch.cuda.device(0):
        local = torch.randn((rows, 128), dtype=torch.bfloat16, device=device) * 0.125
        peer = (
            torch.randn(
                (peer_count * local.shape[0], local.shape[1]),
                dtype=local.dtype,
                device=device,
            )
            * 0.125
        )
        gamma = torch.ones(128, dtype=torch.bfloat16, device=device)
        weight = torch.randn((128, 128), dtype=torch.bfloat16, device=device) * 0.125
        shared_local, shared_peer = torch.randn_like(local), torch.randn_like(peer)
        ready = torch.ones((peer_count, 1), dtype=torch.int32, device=device)
        normalized, output = torch.empty_like(local), torch.empty_like(local)
        add_rmsnorm_triton(local, peer, gamma, normalized, eps=1e-5)
        latent_up_add(
            normalized, weight, shared_local, shared_peer, ready, output, grid=1
        )
        assert torch.cuda.current_device() == 0
        reduced = (
            (local.float() + peer.view(peer_count, *local.shape).float().sum(0))
            .bfloat16()
            .float()
        )
        expected_norm = (
            reduced
            * torch.rsqrt(reduced.square().mean(-1, keepdim=True) + 1e-5)
            * gamma.float()
        ).bfloat16()
        expected = (
            (expected_norm.float() @ weight.float().t())
            + (
                shared_local.float()
                + shared_peer.view(peer_count, *local.shape).float().sum(0)
            )
            .bfloat16()
            .float()
        ).bfloat16()
        torch.testing.assert_close(normalized, expected_norm, rtol=0.02, atol=0.008)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.008)
        with pytest.raises(ValueError, match="matching"):
            add_rmsnorm_triton(local, peer[:-1], gamma, normalized, eps=1e-5)
        storage = torch.empty(local.numel() + 1, dtype=local.dtype, device=local.device)
        shifted = storage[1:].view_as(local)
        with pytest.raises(ValueError, match="aligned"):
            compiled_kernel(
                shifted, weight, shared_local, shared_peer, ready, output, grid=1
            )


@pytest.mark.parametrize("peer_count", [1, 3])
@pytest.mark.parametrize("shape", [(3, 128), (1, 1)])
def test_shared_add(peer_count, shape):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an SM120 GPU")
    from flashinfer.experimental.kimi_k3_moe_tp_tail.shared_add_triton import (
        shared_add_triton,
        compiled_kernel,
    )

    rows, columns = shape
    projected = torch.randn(shape, device="cuda", dtype=torch.float32)
    local = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    peer = torch.randn(
        (peer_count * rows, columns), device="cuda", dtype=torch.bfloat16
    )
    output = torch.empty_like(local)
    compiled_kernel(projected, local, peer, output)
    shared_add_triton(projected, local, peer, output)
    expected = local.float()
    for current in peer.view(peer_count, *local.shape):
        expected += current.float()
    expected = (projected + expected.bfloat16().float()).bfloat16()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="alias"):
        shared_add_triton(projected, local, peer, local)
    with pytest.raises(ValueError, match="FP32"):
        compiled_kernel(projected.bfloat16(), local, peer, output)
    if peer_count == 3:
        with pytest.raises(ValueError, match="local"):
            compiled_kernel(projected, peer, peer, output)


def _assert_consumed_shared(shared, source, rank, world_size):
    if shared.shape[0] < 1024:
        assert torch.equal(shared, source)
        return
    columns = shared.shape[1] // world_size
    begin, end = rank * columns, (rank + 1) * columns
    assert torch.equal(shared[:, :begin], source[:, :begin])
    assert torch.equal(shared[:, end:], source[:, end:])
    assert not torch.equal(shared[:, begin:end], source[:, begin:end])


def _fallback_worker(rank, address, world_size, prefill):
    torch.cuda.set_device(rank)
    from flashinfer.kimi_k3_moe_tp_tail import (
        create_kimi_k3_moe_tp_tail_workspace as Workspace,
    )
    from flashinfer.experimental.kimi_k3_moe_tp_tail import (
        KimiK3MoETPTailRunner as Runner,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=address,
        timeout=timedelta(seconds=600),
    )
    try:
        latent, hidden = (3584, 7168) if prefill else (128, 128)
        cases = (
            ((2049, False),)
            if prefill
            else ((1, False), (world_size + 1, True), (64, False), (1023, False))
        )
        for tokens, chunked in cases:
            generator = torch.Generator(device="cuda").manual_seed(
                71 + rank * 1009 if prefill else 171 + rank
            )
            routed = (
                torch.randn(
                    (tokens, latent),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                * 0.125
            )
            shared = (
                torch.randn(
                    (tokens, hidden),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                * 0.125
            )
            common = torch.Generator().manual_seed(1001 if prefill else 190)
            if prefill:
                weight_values = (
                    torch.randn(hidden, latent, generator=common) / latent**0.5
                ).bfloat16()
                gamma = (
                    (0.75 + 0.5 * torch.rand(latent, generator=common))
                    .bfloat16()
                    .cuda()
                )
            else:
                gamma = (torch.rand(latent, generator=common) + 0.5).bfloat16().cuda()
                weight_values = (
                    torch.randn(hidden, latent, generator=common) / latent**0.5
                ).bfloat16()
            raw_weight = torch.empty(
                hidden * latent + 8, device="cuda", dtype=torch.bfloat16
            )
            weight = (
                raw_weight[: hidden * latent].view(hidden, latent)
                if prefill
                else raw_weight[8:].view(hidden, latent)
            )
            weight.copy_(weight_values)
            assert weight.data_ptr() % 256 == (0 if prefill else 16)
            inputs = routed, shared, gamma, weight
            if not prefill:
                shared_storage = torch.empty(
                    shared.numel() + 8, device="cuda", dtype=shared.dtype
                )
                shared_view = shared_storage[8:].view_as(shared)
                shared_view.copy_(shared)
                shared = shared_view
                inputs = routed, shared, gamma, weight
                assert shared.data_ptr() % 256 == 16
            shared_source = shared.clone()
            reference_inputs = routed, shared_source, gamma, weight
            if tokens == 1:
                failed_ws = Workspace(
                    dist.group.WORLD, tokens, latent, hidden, enable_chunking=False
                )
                try:
                    failed_runner = Runner(
                        *inputs, torch.empty_like(shared), workspace=failed_ws
                    )
                    if rank == 0:

                        def fail_prepare():
                            failed_ws._state._failed = True
                            raise RuntimeError("injected preparation failure")

                        failed_ws._state._prepare_up = fail_prepare
                    with pytest.raises(ValueError, match="injected"):
                        failed_runner.build()
                    with pytest.raises(RuntimeError, match="failed"):
                        failed_runner.build()
                finally:
                    failed_ws.destroy()
            ws = Workspace(
                dist.group.WORLD,
                tokens,
                latent,
                hidden,
                enable_chunking=chunked,
                chunk_tokens=world_size,
            )
            graph = None
            try:
                assert ws.communication_mode == "allreduce"
                out = torch.empty_like(shared)
                source_stream = torch.cuda.Stream()
                inputs_ready, source_ready = torch.cuda.Event(), torch.cuda.Event()
                source_ready.record()
                runner = Runner(
                    *inputs, out, workspace=ws, routed_input_ready=source_ready
                )
                runner.build()
                assert torch.equal(shared, shared_source)
                cold_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cold_graph):
                    shared.copy_(shared_source)
                    inputs_ready.record()
                    with torch.cuda.stream(source_stream):
                        source_stream.wait_event(inputs_ready)
                        source_ready.record()
                    runner()
                cold_graph.replay()
                torch.cuda.synchronize()
                _assert_fallback(out, reference_inputs)
                _assert_consumed_shared(shared, shared_source, rank, world_size)
                cold_graph = None
                shared.copy_(shared_source)
                inputs_ready.record()
                with torch.cuda.stream(source_stream):
                    source_stream.wait_event(inputs_ready)
                    if not prefill:
                        routed.mul_(0.75)
                    source_ready.record()
                runner()
                torch.cuda.synchronize()
                _assert_fallback(out, reference_inputs)
                _assert_consumed_shared(shared, shared_source, rank, world_size)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    shared.copy_(shared_source)
                    inputs_ready.record()
                    with torch.cuda.stream(source_stream):
                        source_stream.wait_event(inputs_ready)
                        source_ready.record()
                    runner()
                for scale in (0.75, -0.5):
                    routed.mul_(scale)
                    shared_source.mul_(scale)
                    saved = tuple(t.clone() for t in reference_inputs)
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize()
                    _assert_fallback(out, reference_inputs)
                    _assert_consumed_shared(shared, shared_source, rank, world_size)
                    assert all(
                        torch.equal(a, b)
                        for a, b in zip(reference_inputs, saved, strict=True)
                    )
                graph = None
                source_ready.record()
                other_source = shared_source * 0.5
                other_shared = other_source.clone()
                other_out = torch.empty_like(out)
                other = Runner(
                    routed, other_shared, gamma, weight, other_out, workspace=ws
                )
                other.build()
                assert torch.equal(other_shared, other_source)
                for active, writable, source, target in (
                    (runner, shared, shared_source, out),
                    (other, other_shared, other_source, other_out),
                    (runner, shared, shared_source, out),
                ):
                    writable.copy_(source)
                    active()
                    torch.cuda.synchronize()
                    _assert_fallback(target, (routed, source, gamma, weight))
                    _assert_consumed_shared(writable, source, rank, world_size)
            finally:
                graph = None
                ws.destroy()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size,prefill",
    [(2, False), (2, True), (4, False), (4, True), (8, False), (8, True)],
)
def test_token_fallback(tmp_path, monkeypatch, world_size, prefill):
    if torch.cuda.device_count() < world_size or any(
        torch.cuda.get_device_capability(i) != (12, 0) for i in range(world_size)
    ):
        pytest.skip(f"requires {world_size} SM120 GPUs")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    context = mp.spawn(
        _fallback_worker,
        args=("file://" + str(tmp_path / "group"), world_size, prefill),
        nprocs=world_size,
        join=False,
    )
    deadline = time.monotonic() + int(os.environ.get("KERNEL_CASE_TIMEOUT_S", "600"))
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Kimi-K3 fallback TP{world_size} replay timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join()


def _decode_worker(rank, address):
    torch.cuda.set_device(rank)
    from flashinfer.kimi_k3_moe_tp_tail import (
        create_kimi_k3_moe_tp_tail_workspace as KimiK3MoETPTailWorkspace,
    )
    from flashinfer.experimental.kimi_k3_moe_tp_tail import (
        KimiK3MoETPTailRunner as KimiK3MoETPTailRunner,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=address,
        timeout=timedelta(seconds=120),
    )
    try:
        for tokens, latent, hidden in (
            (2, 64, 128),
            (8, 128, 256),
            (16, 64, 128),
            (32, 128, 256),
            (64, 128, 256),
            (64, 3584, 7168),
        ):
            generator = torch.Generator(device="cuda").manual_seed(83 + rank)
            routed = (
                torch.randn(
                    (tokens, latent),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                * 0.125
            )
            shared = (
                torch.randn(
                    (tokens, hidden),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                * 0.125
            )
            generator.manual_seed(29)
            gamma = (
                torch.rand(latent, device="cuda", generator=generator).bfloat16() + 0.5
            )
            weight = (
                torch.randn((hidden, latent), device="cuda", generator=generator)
                / latent**0.5
            ).bfloat16()
            inputs = routed, shared, gamma, weight
            ws = KimiK3MoETPTailWorkspace(
                dist.group.WORLD, tokens, latent, hidden, enable_chunking=False
            )
            graphs = []
            try:
                assert ws.communication_mode == "allreduce"
                outputs = [torch.empty_like(shared), torch.empty_like(shared)]
                source_stream = torch.cuda.Stream()
                source_inputs_ready, source_ready = (
                    torch.cuda.Event(),
                    torch.cuda.Event(),
                )

                def record_source():
                    source_inputs_ready.record()
                    with torch.cuda.stream(source_stream):
                        source_stream.wait_event(source_inputs_ready)
                        source_ready.record()

                runners = [
                    KimiK3MoETPTailRunner(
                        *inputs, out, workspace=ws, routed_input_ready=source_ready
                    )
                    for out in outputs
                ]
                for runner in runners:
                    runner.build()
                    record_source()
                    runner()
                torch.cuda.synchronize()
                for runner in runners:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        record_source()
                        runner()
                    graphs.append(graph)
                for scale in (0.75, -0.5, 0.0):
                    routed.mul_(scale)
                    shared.mul_(scale)
                    saved = [tensor.clone() for tensor in inputs]
                    expected = _double_ar_reference(*inputs)
                    oracle = _reference(*inputs, full_precision=True)
                    for index in (0, 1, 0, 1):
                        active, untouched = outputs[index], outputs[1 - index]
                        active.fill_(float("nan"))
                        untouched.fill_(17)
                        if rank == 1 and index == 1:
                            time.sleep(0.005)
                        graphs[index].replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            active, expected, rtol=0.02, atol=0.008
                        )
                        _assert_accuracy(active, oracle)
                        assert torch.all(untouched == 17).item()
                        assert all(
                            torch.equal(a, b)
                            for a, b in zip(inputs, saved, strict=True)
                        )
                        replicas = [torch.empty_like(active), torch.empty_like(active)]
                        dist.all_gather(replicas, active)
                        assert torch.equal(
                            replicas[0].view(torch.int16), replicas[1].view(torch.int16)
                        )
                graphs.clear()
                graph = None
                ws.destroy()
                with pytest.raises(RuntimeError, match="closed"):
                    runners[0]()
            finally:
                graphs.clear()
                graph = None
                ws.destroy()
    finally:
        dist.destroy_process_group()


def test_tp2_decode_tail(tmp_path, monkeypatch):
    if torch.cuda.device_count() < 2 or any(
        torch.cuda.get_device_capability(i) != (12, 0) for i in range(2)
    ):
        pytest.skip("requires two SM120 GPUs")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    context = mp.spawn(
        _decode_worker,
        args=("file://" + str(tmp_path / "group"),),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + int(os.environ.get("KERNEL_CASE_TIMEOUT_S", "600"))
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError("TP2 decode tail replay timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join()


def _preparation_worker(rank, address, world, case):
    import importlib

    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    module = importlib.import_module(
        "flashinfer.experimental.kimi_k3_moe_tp_tail.kimi_k3_moe_tp_tail"
    )
    from cuda.bindings import driver as cuda

    dist.init_process_group(
        "gloo",
        init_method=address,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=180),
    )
    workspace, graph = None, None
    original_destroy = cuda.cuStreamDestroy
    original_call = module._TuningCandidate.__call__

    def inputs_for(tokens):
        generator = torch.Generator(device="cuda").manual_seed(47 + rank)
        routed = (
            torch.randn(
                (tokens, 128),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.125
        )
        shared = (
            torch.randn(
                (tokens, 128),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.125
        )
        generator.manual_seed(79)
        gamma = torch.ones(128, device="cuda", dtype=torch.bfloat16)
        weight = (
            torch.randn(
                (128, 128), device="cuda", dtype=torch.bfloat16, generator=generator
            )
            / 16
        )
        return routed, shared, gamma, weight

    def prepare(inputs, **options):
        ws = module.KimiK3MoETPTailWorkspace(
            dist.group.WORLD, inputs[0].shape[0], 128, 128, **options
        )
        try:
            runner = module.KimiK3MoETPTailRunner(
                *inputs, torch.empty_like(inputs[1]), workspace=ws
            )
            runner.build()
            return ws, runner
        except Exception:
            ws.destroy()
            raise

    try:
        if case in ("overlap", "eps"):
            inputs = inputs_for(8)
            workspace, runner = prepare(inputs)
            if case == "overlap":
                backing = torch.empty(8 * 128 + 8, device="cuda", dtype=torch.bfloat16)
                gamma = backing[:128]
                gamma.fill_(1)
                output = torch.from_dlpack(backing[8:]).view(8, 128)
                with pytest.raises(ValueError, match="overlap"):
                    invalid = module.KimiK3MoETPTailRunner(
                        inputs[0],
                        inputs[1],
                        gamma,
                        inputs[3],
                        output,
                        workspace=workspace,
                    )
                    invalid.build()
                disjoint = torch.empty(
                    128 + 8 * 128, device="cuda", dtype=torch.bfloat16
                )
                gamma = disjoint[:128]
                gamma.fill_(1)
                accepted = module.KimiK3MoETPTailRunner(
                    inputs[0],
                    inputs[1],
                    gamma,
                    inputs[3],
                    disjoint[128:].view(8, 128),
                    workspace=workspace,
                )
                accepted.build()
                accepted()
                _assert_accuracy(
                    accepted.out, _reference(inputs[0], inputs[1], gamma, inputs[3])
                )
                assert torch.equal(gamma, torch.ones_like(gamma))
            else:
                norm = importlib.import_module(
                    module.__package__ + ".add_rmsnorm_triton"
                )
                for eps in (1e-300, 1e-45, 1e-40, 1e300):
                    with pytest.raises(ValueError, match="FP32"):
                        invalid = module.KimiK3MoETPTailRunner(
                            *inputs,
                            torch.empty_like(inputs[1]),
                            workspace=workspace,
                            eps=eps,
                        )
                        invalid.build()
                    with pytest.raises(ValueError, match="FP32"):
                        norm.add_rmsnorm_triton(
                            inputs[0],
                            inputs[0],
                            inputs[2],
                            torch.empty_like(inputs[0]),
                            eps=eps,
                        )
                zero = torch.zeros_like(inputs[0])
                for eps in (1e-5, torch.finfo(torch.float32).tiny):
                    value = torch.empty_like(zero)
                    norm.add_rmsnorm_triton(zero, zero, inputs[2], value, eps=eps)
                    assert torch.equal(value, zero)
            runner()
            torch.cuda.synchronize()
            _assert_accuracy(runner.out, _reference(*inputs))
        elif case.startswith("decode_projection"):
            decode = importlib.import_module(module.__package__ + ".decode")
            inputs = inputs_for(8)
            workspace, runner = prepare(inputs)
            original_up = decode.run_up_projection

            def fail_projection(*args, **kwargs):
                if rank == 0:
                    raise RuntimeError("injected projection submit")
                return original_up(*args, **kwargs)

            error = None
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(decode, "run_up_projection", fail_projection)
                try:
                    if case.endswith("_graph"):
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            runner()
                    else:
                        runner()
                except RuntimeError as exc:
                    error = str(exc)
                torch.cuda.current_stream().synchronize()
                assert not torch.cuda.is_current_stream_capturing()
                if not case.endswith("_graph"):
                    assert workspace._state._shared_done.query()
                graph = None
            failures = [None] * world
            dist.all_gather_object(failures, error)
            assert failures[0] == "injected projection submit"
            assert all(value is None for value in failures[1:])
            if case.endswith("_graph"):
                workspace.destroy()
                workspace = None
                workspace, runner = prepare(inputs)
                runner()
                torch.cuda.synchronize()
                _assert_accuracy(runner.out, _reference(*inputs))
        elif case.startswith("prefill_props"):
            import inspect

            prefill = importlib.import_module(module.__package__ + ".prefill")
            inputs = inputs_for(1024)
            original_props = torch.cuda.get_device_properties
            calls = []

            def device_properties(*args, **kwargs):
                if inspect.currentframe().f_back.f_code.co_filename == prefill.__file__:
                    calls.append(rank)
                    if rank == 0:
                        raise RuntimeError("injected prefill device properties")
                return original_props(*args, **kwargs)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(torch.cuda, "get_device_properties", device_properties)
                if case == "prefill_props":
                    with pytest.raises(
                        ValueError, match="injected prefill device properties"
                    ):
                        module.KimiK3MoETPTailWorkspace(
                            dist.group.WORLD, 1024, 128, 128
                        )
                else:
                    workspace, runner = prepare(inputs)
                    assert not calls
            if workspace is None:
                workspace, runner = prepare(inputs)
            runner()
            torch.cuda.synchronize()
            _assert_accuracy(
                runner.out, _reference(*inputs, token_parts=workspace.parts)
            )
        elif case.startswith("timing_"):
            import inspect

            inputs = inputs_for(1024)
            workspace, runner = prepare(inputs)
            candidate = module._TuningCandidate(workspace._state, runner._binding)
            protocol = module._ChunkSizeTuningProtocol(
                workspace, runner._binding.inputs
            )
            mode = "cuda_graph" if case == "timing_graph" else "eager"
            hits = []
            original_record = torch.cuda.Event.record
            original_elapsed = torch.cuda.Event.elapsed_time
            original_tensor = torch.tensor
            original_tolist = torch.Tensor.tolist
            original_clock = time.perf_counter_ns

            def active_frame():
                frame = inspect.currentframe().f_back.f_back
                return (
                    frame.f_code.co_name == "_measure"
                    and frame.f_code.co_filename == module.__file__
                )

            def elapsed(event, end):
                value = original_elapsed(event, end)
                if rank == 0 and not hits:
                    hits.append(1)
                    raise RuntimeError("injected timing_graph")
                return value

            def clock():
                value = original_clock()
                if rank == 0 and active_frame():
                    hits.append(1)
                    if len(hits) == 2:
                        raise RuntimeError("injected timing_eager")
                return value

            def record(event, *args, **kwargs):
                value = original_record(event, *args, **kwargs)
                if rank == 0 and active_frame():
                    hits.append(1)
                    if len(hits) == 2:
                        raise RuntimeError("injected timing_ready")
                return value

            def tensor(*args, **kwargs):
                if (
                    rank == 0
                    and kwargs.get("dtype") == torch.float64
                    and active_frame()
                ):
                    hits.append(1)
                    raise torch.OutOfMemoryError("injected timing_alloc")
                return original_tensor(*args, **kwargs)

            def tolist(value):
                result = original_tolist(value)
                if rank == 0 and value.dtype == torch.float64 and active_frame():
                    hits.append(1)
                    raise RuntimeError("injected timing_results")
                return result

            def destroy(handle):
                if (
                    workspace._timing_handle is not None
                    and int(handle) == int(workspace._timing_handle)
                    and rank == 0
                    and not hits
                ):
                    hits.append(1)
                    raise RuntimeError("injected timing_destroy")
                return original_destroy(handle)

            with pytest.MonkeyPatch.context() as patch:
                if case == "timing_graph":
                    patch.setattr(torch.cuda.Event, "elapsed_time", elapsed)
                elif case == "timing_eager":
                    patch.setattr(time, "perf_counter_ns", clock)
                elif case == "timing_ready":
                    patch.setattr(torch.cuda.Event, "record", record)
                elif case == "timing_alloc":
                    patch.setattr(torch, "tensor", tensor)
                elif case == "timing_results":
                    patch.setattr(torch.Tensor, "tolist", tolist)
                elif case == "timing_destroy":
                    patch.setattr(cuda, "cuStreamDestroy", destroy)
                if case == "timing_success":
                    for selected_mode in ("eager", "cuda_graph"):
                        scores = protocol._measure(
                            {workspace.chunk_tokens: candidate}, selected_mode, 2
                        )
                        assert scores[workspace.chunk_tokens] > 0
                else:
                    with pytest.raises(ValueError, match="injected " + case):
                        protocol._measure({workspace.chunk_tokens: candidate}, mode, 2)
                    assert hits if rank == 0 else not hits
                if case == "timing_destroy":
                    assert workspace._timing_pending
                    assert (workspace._timing_handle is not None) == (rank == 0)
                    workspace.destroy()
                    assert not workspace._timing_pending and workspace.closed
                    workspace = None
            if workspace is not None:
                assert (
                    not workspace._timing_pending and workspace._timing_handle is None
                )
                runner()
                torch.cuda.synchronize()
                _assert_accuracy(
                    runner.out, _reference(*inputs, token_parts=workspace.parts)
                )
        elif case == "capacity":
            from flashinfer import autotune

            inputs = inputs_for(10240)
            for options in (
                dict(enable_chunking=False),
                dict(enable_chunking=True, chunk_tokens=10240),
            ):
                with pytest.raises(ValueError, match="maximum chunk_tokens is 9216"):
                    module.KimiK3MoETPTailWorkspace(
                        dist.group.WORLD, 10240, 128, 128, **options
                    )
            for mode in ("untuned", "skipped", "tuned"):
                kwargs = dict(cuda_graph_profile_replays=1)
                if mode == "skipped":
                    kwargs["skip_ops"] = {"kimi_k3_moe_tp_tail.chunk_size"}
                with autotune(mode == "tuned", **kwargs):
                    workspace, runner = prepare(inputs, enable_chunking=True)
                assert max(workspace.parts) <= 9216 and len(workspace.parts) > 1
                runner()
                torch.cuda.synchronize()
                _assert_accuracy(
                    runner.out, _reference(*inputs, token_parts=workspace.parts)
                )
                workspace.destroy()
                workspace = None
            for tokens, chunk in ((9216, None), (10240, 5120), (40000, None)):
                inputs = inputs_for(tokens)
                workspace, runner = prepare(
                    inputs, enable_chunking=tokens != 9216, chunk_tokens=chunk
                )
                assert max(workspace.parts) <= 9216
                runner()
                torch.cuda.synchronize()
                _assert_accuracy(
                    runner.out, _reference(*inputs, token_parts=workspace.parts)
                )
                workspace.destroy()
                workspace = None
        elif case == "binding":
            inputs = inputs_for(1024)
            workspace, runner = prepare(inputs)
            bad = module.KimiK3MoETPTailRunner(
                *inputs,
                torch.empty_like(inputs[1]),
                workspace=workspace,
                eps=0 if rank == 0 else 1e-5,
            )
            with pytest.raises(ValueError, match="eps"):
                bad.build()
            assert not workspace._failed
            runner()
            torch.cuda.synchronize()
            _assert_accuracy(
                runner.out, _reference(*inputs, token_parts=workspace.parts)
            )
            good = module.KimiK3MoETPTailRunner(
                *inputs, torch.empty_like(inputs[1]), workspace=workspace
            )
            good.build()
            good()
            torch.cuda.synchronize()
            _assert_accuracy(good.out, _reference(*inputs, token_parts=workspace.parts))
        elif case.startswith("cold_"):
            tokens = (
                8
                if case == "cold_decode"
                else 1025
                if case == "cold_fallback"
                else 1024
            )
            inputs = inputs_for(tokens)
            saved = tuple(t.clone() for t in inputs)
            workspace, runner = prepare(
                inputs,
                enable_chunking=case == "cold_ring_chunks",
                chunk_tokens=512 if case == "cold_ring_chunks" else None,
            )
            state = workspace._state
            events = [
                value
                for value in vars(state).values()
                if isinstance(value, torch.cuda.Event)
            ]
            events += [
                event
                for event_group in getattr(state, "_chunk_events", {}).values()
                for event in event_group
            ]
            assert events and all(event.cuda_event != 0 for event in events)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                runner()
            graph.replay()
            torch.cuda.synchronize()
            if case == "cold_fallback":
                _assert_fallback(runner.out, saved)
            else:
                _assert_accuracy(
                    runner.out,
                    _reference(
                        *saved,
                        ring=getattr(state, "_ring", False),
                        token_parts=workspace.parts,
                    ),
                )
            graph = None
        elif case.startswith("destroy_"):
            inputs = inputs_for(8 if case == "destroy_decode" else 1024)
            workspace, runner = prepare(inputs)
            if case == "destroy_direct":
                workspace._new_state(512)
            state = workspace._states[next(reversed(workspace._states))]
            handle = int(
                state._shared_handle
                if case == "destroy_decode"
                else state._owned_streams[-1]
            )
            failed, released = [False], {}

            def fail_once(value):
                key = int(value)
                if rank == 0 and key == handle and not failed[0]:
                    failed[0] = True
                    raise RuntimeError("injected owned stream destroy")
                result = original_destroy(value)
                if result[0] == cuda.CUresult.CUDA_SUCCESS:
                    released[key] = released.get(key, 0) + 1
                return result

            cuda.cuStreamDestroy = fail_once
            before = tuple(workspace._states)
            with pytest.raises(ValueError, match="injected owned stream destroy"):
                workspace.destroy()
            states = [None] * world
            dist.all_gather_object(states, (tuple(workspace._states), state.closed))
            assert all(keys == before and not closed for keys, closed in states)
            workspace.destroy()
            assert workspace.closed and released and max(released.values()) == 1
            workspace = None
        else:
            inputs = inputs_for(1024)
            workspace, runner = prepare(inputs)
            calls = [0]
            failing = 1 if case == "warmup_initial" else 2

            def fail_after_completion(candidate):
                value = original_call(candidate)
                torch.cuda.synchronize()
                calls[0] += 1
                if rank == 0 and calls[0] == failing:
                    raise RuntimeError("injected completed warmup")
                return value

            module._TuningCandidate.__call__ = fail_after_completion
            candidate = module._TuningCandidate(workspace._state, runner._binding)
            protocol = module._ChunkSizeTuningProtocol(
                workspace, runner._binding.inputs
            )
            with pytest.raises(ValueError, match="injected completed warmup"):
                protocol._measure({workspace.chunk_tokens: candidate}, "eager", 2)
    finally:
        graph = None
        cuda.cuStreamDestroy = original_destroy
        module._TuningCandidate.__call__ = original_call
        if workspace is not None:
            workspace.destroy()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "case,world",
    [
        ("overlap", 2),
        ("eps", 2),
        ("decode_projection", 2),
        ("decode_projection_graph", 2),
        ("prefill_props", 2),
        ("prefill_props_separate", 4),
        ("timing_eager", 2),
        ("timing_graph", 2),
        ("timing_ready", 2),
        ("timing_alloc", 2),
        ("timing_results", 2),
        ("timing_destroy", 2),
        ("timing_success", 2),
        ("capacity", 2),
        ("binding", 2),
        ("cold_decode", 2),
        ("cold_direct", 2),
        ("cold_ring", 4),
        ("cold_ring_chunks", 8),
        ("cold_fallback", 2),
        ("destroy_decode", 2),
        ("destroy_direct", 2),
        ("destroy_ring", 4),
        ("warmup_initial", 2),
        ("warmup_later", 2),
    ],
)
def test_tail_preparation(tmp_path, monkeypatch, case, world):
    _require_sm120(world)
    monkeypatch.setenv("FLASHINFER_DISABLE_VERSION_CHECK", "1")
    address = "file://" + str(tmp_path / "rendezvous")
    run_processes(
        _preparation_worker,
        [(rank, address, world, case) for rank in range(world)],
        timeout=180,
    )
