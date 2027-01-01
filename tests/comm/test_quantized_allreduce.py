# Copyright (c) 2025 Amazon.com, Inc. or its affiliates. All rights reserved.
# Copyright (c) 2025 by FlashInfer team.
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

"""
Test script for FP8 quantized two-shot AllReduce.

Run with pytest:
    pytest tests/comm/test_quantized_allreduce.py -vv -s

Run standalone:
    python tests/comm/test_quantized_allreduce.py --correctness
    python tests/comm/test_quantized_allreduce.py --benchmark
    python tests/comm/test_quantized_allreduce.py --scale-sweep
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

# Suppress NCCL watchdog timeout during Triton JIT compilation
os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")

# Direct script execution puts tests/comm, rather than the checkout, on sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch.multiprocessing as mp

from flashinfer.comm import quantized_all_reduce
from flashinfer.utils import get_compute_capability
from tests.comm.test_helpers.distributed import gpu_cases


def _supported_world_size() -> int:
    """Largest power-of-2 world size supported by block_size=4096."""
    n = torch.cuda.device_count()
    ws = 1
    while ws * 2 <= n and ws * 2 <= 8:
        ws *= 2
    return ws


def ref_all_reduce_bf16(inp: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Reference BF16 AllReduce using NCCL — the baseline without quantization."""
    out = inp.clone()
    dist.all_reduce(out, group=group)
    return out


def setup(rank: int, world_size: int, init_method: str):
    """Initialize distributed process group."""
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    group = dist.group.WORLD
    symm_mem.enable_symm_mem_for_group(group.group_name)
    torch.manual_seed(42 + rank)
    return device, group


def run_correctness(rank: int, world_size: int, init_method: str):
    device, group = setup(rank, world_size, init_method)

    # Test across sizes: 32KB to 64MB
    sizes_numel = [
        16384,  # 32KB
        65536,  # 128KB
        262144,  # 512KB
        1048576,  # 2MB
        4194304,  # 8MB
        16777216,  # 32MB
        33554432,  # 64MB
    ]

    for numel in sizes_numel:
        inp = torch.randn(numel, dtype=torch.bfloat16, device=device)
        dist.barrier(group)

        out_quant = quantized_all_reduce(inp, group)
        out_ref = ref_all_reduce_bf16(inp, group)  # BF16 baseline (not FP32)

        # FP8 quantization introduces bounded error proportional to world_size
        torch.testing.assert_close(
            out_quant,
            out_ref,
            atol=1.0,
            rtol=0.1,
            msg=f"Failed at numel={numel}, rank={rank}",
        )
        if rank == 0:
            max_err = (out_quant - out_ref).abs().max().item()
            print(f"  numel={numel:>10d}: max_abs_err={max_err:.6f} PASS")

    if rank == 0:
        print("All correctness checks passed!")
    dist.destroy_process_group()


def run_scale_group_sweep(rank: int, world_size: int, init_method: str):
    device, group = setup(rank, world_size, init_method)

    numel = 4194304  # 8MB
    inp = torch.randn(numel, dtype=torch.bfloat16, device=device)
    out_ref = ref_all_reduce_bf16(inp, group)  # BF16 baseline (not FP32)

    for sg in [128, 256, 512, 1024]:
        dist.barrier(group)
        out = quantized_all_reduce(inp, group, scale_group=sg)
        max_err = (out - out_ref).abs().max().item()
        if rank == 0:
            print(f"  scale_group={sg:>4d}: max_abs_err={max_err:.6f}")
        torch.testing.assert_close(out, out_ref, atol=1.0, rtol=0.1)

    if rank == 0:
        print("Scale group sweep passed!")
    dist.destroy_process_group()


def run_edge_cases(rank: int, world_size: int, init_method: str):
    device, group = setup(rank, world_size, init_method)

    edge_sizes = [
        8,  # absolute minimum (numel % 8 == 0)
        24,  # non-power-of-2 below scale_group
        1536,  # non-power-of-2 between scale_group and block_size
        3000,  # non-multiple of scale_group below block_size
        3072,  # common hidden dim (non-power-of-2) below block_size
        3584,  # common hidden dim (non-power-of-2) below block_size
        256 * world_size,  # minimum: SCALE_GROUP * ws (one group per stripe)
        4096,  # exactly one BLOCK_SIZE
        4096 * world_size,  # exactly one stride_per_program
        4096 * world_size + 8,  # one stride + small remainder
    ]

    for numel in edge_sizes:
        inp = torch.randn(numel, dtype=torch.bfloat16, device=device)
        dist.barrier(group)

        out_quant = quantized_all_reduce(inp, group)
        out_ref = ref_all_reduce_bf16(inp, group)  # BF16 baseline (not FP32)

        max_err = (out_quant - out_ref).abs().max().item()
        passed = max_err < 1.0 and not torch.isnan(out_quant).any()
        assert passed, f"Edge case failed at numel={numel}, max_err={max_err}"
        if rank == 0:
            print(f"  edge numel={numel:>10d}: max_abs_err={max_err:.6f} PASS")

    if rank == 0:
        print("Edge case tests passed!")
    dist.destroy_process_group()


def run_back_to_back_p2p_phase3(rank: int, world_size: int, init_method: str):
    """Regression test for the missing post-Phase-3 barrier in p2p_phase3 mode."""
    device, group = setup(rank, world_size, init_method)

    numel = 16 * 1024 * 1024  # 32MB -> exercises p2p_phase3=True by default
    n_calls = 16
    vals = [1.0 if i % 2 == 0 else -100.0 for i in range(n_calls)]
    inps = [torch.full((numel,), v, dtype=torch.bfloat16, device=device) for v in vals]
    outs = [torch.empty_like(inps[0]) for _ in range(n_calls)]

    # Warmup symmetric buffer allocation and kernel compilation
    quantized_all_reduce(inps[0], group, output=outs[0])
    torch.cuda.synchronize()
    dist.barrier(group)

    for round_idx in range(5):
        for i in range(n_calls):
            quantized_all_reduce(inps[i], group, output=outs[i])
        torch.cuda.synchronize()
        for i in range(n_calls):
            expected = vals[i] * world_size
            max_err = (outs[i] - expected).abs().max().item()
            tol = abs(expected) * 0.1 + 1.0
            assert max_err <= tol, (
                f"Back-to-back p2p_phase3 corruption at rank={rank}, "
                f"round={round_idx}, call={i}: expected={expected}, max_err={max_err}"
            )
        dist.barrier(group)

    dist.destroy_process_group()


def run_input_validation(rank: int, world_size: int, init_method: str):
    """Validate error paths for invalid devices, shapes, and launch params."""
    device, group = setup(rank, world_size, init_method)

    inp = torch.randn(4096, dtype=torch.bfloat16, device=device)
    cpu_inp = torch.randn(4096, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="CUDA tensor"):
        quantized_all_reduce(cpu_inp, group)

    with pytest.raises(ValueError, match="output device"):
        quantized_all_reduce(inp, group, output=cpu_inp)

    with pytest.raises(ValueError, match="output device"):
        quantized_all_reduce(
            torch.empty(0, dtype=torch.bfloat16, device=device),
            group,
            output=torch.empty(0, dtype=torch.bfloat16),
        )

    with pytest.raises(ValueError, match="scale_group"):
        quantized_all_reduce(inp, group, scale_group=300)

    with pytest.raises(ValueError, match="block_size"):
        quantized_all_reduce(inp, group, block_size=3000)

    with pytest.raises(ValueError, match="num_warps"):
        quantized_all_reduce(inp, group, num_warps=3)

    with pytest.raises(ValueError, match="max_num_blocks"):
        quantized_all_reduce(inp, group, max_num_blocks=0)

    with pytest.raises(ValueError, match="signal pad capacity"):
        quantized_all_reduce(inp, group, max_num_blocks=100000)

    dist.destroy_process_group()


def run_benchmark(rank: int, world_size: int, init_method: str):
    device, group = setup(rank, world_size, init_method)

    sizes_numel = [65536, 262144, 1048576, 4194304, 16777216, 67108864]

    if rank == 0:
        print(f"{'numel':>12} | {'quant_ms':>10} | {'nccl_ms':>10} | {'speedup':>8}")
        print("-" * 52)

    for numel in sizes_numel:
        inp = torch.randn(numel, dtype=torch.bfloat16, device=device)
        dist.barrier(group)

        for _ in range(10):
            quantized_all_reduce(inp, group)
            ref_all_reduce_bf16(inp, group)

        dist.barrier(group)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(50):
            quantized_all_reduce(inp, group)
        e.record()
        e.synchronize()
        quant_ms = s.elapsed_time(e) / 50

        dist.barrier(group)
        s.record()
        for _ in range(50):
            ref_all_reduce_bf16(inp, group)
        e.record()
        e.synchronize()
        nccl_ms = s.elapsed_time(e) / 50

        if rank == 0:
            speedup = nccl_ms / quant_ms if quant_ms > 0 else float("inf")
            print(
                f"{numel:>12d} | {quant_ms:>10.3f} | {nccl_ms:>10.3f}"
                f" | {speedup:>7.2f}x"
            )

    dist.destroy_process_group()


def _spawn_distributed_test(fn, world_size=None):
    world_size = world_size or _supported_world_size()
    # This file is single-node spawn-managed; use a file store to avoid
    # unrelated TCP port collisions. Multi-node launches need a different
    # rendezvous method.
    with tempfile.TemporaryDirectory() as tmpdir:
        init_method = f"file://{os.path.join(tmpdir, 'rdzv')}"
        mp.spawn(fn, args=(world_size, init_method), nprocs=world_size, join=True)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Tests require at least 2 CUDA devices",
)
@pytest.mark.skipif(
    get_compute_capability(torch.device("cuda:0"))[0] < 9,
    reason="Requires SM90+ (Hopper or later)",
)
@pytest.mark.parametrize("world_size", gpu_cases([2, 4, 8]))
def test_quantized_allreduce_correctness(world_size):
    _spawn_distributed_test(run_correctness, world_size)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Tests require at least 2 CUDA devices",
)
@pytest.mark.skipif(
    get_compute_capability(torch.device("cuda:0"))[0] < 9,
    reason="Requires SM90+ (Hopper or later)",
)
@pytest.mark.parametrize("world_size", gpu_cases([2, 4, 8]))
def test_quantized_allreduce_scale_groups(world_size):
    _spawn_distributed_test(run_scale_group_sweep, world_size)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Tests require at least 2 CUDA devices",
)
@pytest.mark.skipif(
    get_compute_capability(torch.device("cuda:0"))[0] < 9,
    reason="Requires SM90+ (Hopper or later)",
)
@pytest.mark.parametrize("world_size", gpu_cases([2, 4, 8]))
def test_quantized_allreduce_edge_cases(world_size):
    """Test edge cases: small tensors, exact block boundaries."""
    _spawn_distributed_test(run_edge_cases, world_size)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Tests require at least 2 CUDA devices",
)
@pytest.mark.skipif(
    get_compute_capability(torch.device("cuda:0"))[0] < 9,
    reason="Requires SM90+ (Hopper or later)",
)
@pytest.mark.parametrize("world_size", gpu_cases([2, 4, 8]))
def test_quantized_allreduce_back_to_back_p2p_phase3(world_size):
    """Back-to-back calls with p2p_phase3=True must not race on symmetric buffers."""
    _spawn_distributed_test(run_back_to_back_p2p_phase3, world_size)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Tests require at least 2 CUDA devices",
)
@pytest.mark.skipif(
    get_compute_capability(torch.device("cuda:0"))[0] < 9,
    reason="Requires SM90+ (Hopper or later)",
)
def test_quantized_allreduce_input_validation():
    """Invalid device/output/parameter inputs raise ValueError cleanly."""
    _spawn_distributed_test(run_input_validation, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--scale-sweep", action="store_true")
    args = parser.parse_args()

    if args.benchmark:
        _spawn_distributed_test(run_benchmark)
    elif args.scale_sweep:
        _spawn_distributed_test(run_scale_group_sweep)
    else:
        _spawn_distributed_test(run_correctness)
