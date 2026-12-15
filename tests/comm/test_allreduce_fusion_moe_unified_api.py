"""Tests for MOE patterns in the unified allreduce_fusion API.

Verifies that allreduce_fusion() with kMoEFinalizeARResidualRMSNorm and
kMoEReductionARResidualRMSNorm patterns correctly dispatches to the
underlying trtllm_moe_finalize_allreduce_fusion /
trtllm_moe_allreduce_fusion kernels.

Usage:
    mpirun -np 2 pytest tests/comm/test_allreduce_fusion_moe_unified_api.py -v
    mpirun -np 4 pytest tests/comm/test_allreduce_fusion_moe_unified_api.py -v
"""

from typing import Any

import numpy as np
import pytest

# Direct script execution puts tests/comm, rather than the checkout, on sys.path.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.comm.test_helpers.distributed import (
    file_rendezvous,
    gpu_cases,
    run_processes,
)
import torch
import torch.distributed as dist

from flashinfer.comm import (
    AllReduceFusionPattern,
    MNNVLAllReduceFusionWorkspace,
    TRTLLMAllReduceFusionWorkspace,
    allreduce_fusion,
)
from flashinfer.comm.workspace_base import AllReduceFusionWorkspace
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

MAX_TOKEN_NUM = 2048
HIDDEN_SIZE = 7168


def _rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    weight_bias: float = 0.0,
):
    # weight_bias=0 -> standard RMSNorm; weight_bias=1 -> Gemma / Qwen3.5.
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * (weight_bias + weight)
    return y


def multi_process_parallel(
    world_size: int, dtype: torch.dtype, test_target: Any, target_args: tuple = ()
) -> None:
    with file_rendezvous() as init_method:
        run_processes(
            test_target,
            [
                (world_size, rank, dtype, init_method) + target_args
                for rank in range(world_size)
            ],
        )


# ============================================================================
# MOE Finalize via unified API
# ============================================================================


def test_cake_finalize_rejects_non_trtllm_workspace() -> None:
    workspace = object.__new__(MNNVLAllReduceFusionWorkspace)
    AllReduceFusionWorkspace.__init__(workspace, world_size=2, rank=0)
    workspace._destroyed = True

    with pytest.raises(
        ValueError,
        match=("moe_finalize_backend='cake' requires a TRTLLMAllReduceFusionWorkspace"),
    ):
        allreduce_fusion(
            input=torch.empty((1, HIDDEN_SIZE), dtype=torch.float16),
            workspace=workspace,
            pattern=AllReduceFusionPattern.kMoEFinalizeARResidualRMSNorm,
            moe_finalize_backend="cake",
        )


def _run_moe_finalize_unified_worker(
    world_size,
    rank,
    dtype,
    init_method,
    shared_expert_output,
    fc2_output,
    scale,
    expanded_idx_to_permuted_idx,
    residual,
    weight_bias=0.0,
    moe_finalize_backend="trtllm",
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    group = dist.group.WORLD

    try:
        seq_len = residual.shape[0]
        top_k = expanded_idx_to_permuted_idx.shape[1]
        eps = 1e-5
        test_loop = 3
        has_shared_expert = shared_expert_output is not None

        workspace = TRTLLMAllReduceFusionWorkspace(
            tp_size=world_size,
            tp_rank=rank,
            max_token_num=MAX_TOKEN_NUM,
            hidden_dim=HIDDEN_SIZE,
            dtype=dtype,
        )

        # Move tensors to device
        shared_d = shared_expert_output.to(device) if has_shared_expert else None
        fc2_d = fc2_output.to(device)
        scale_d = scale.to(device)
        idx_d = expanded_idx_to_permuted_idx.to(device)
        residual_d = residual.to(device)
        norm_weight = torch.randn((HIDDEN_SIZE,), dtype=dtype, device=device)
        norm_out = torch.empty_like(residual_d)
        residual_out = torch.empty_like(residual_d)

        dist.barrier(group=group)

        for launch_with_pdl in [False, True]:
            for _ in range(test_loop):
                # Call via unified API
                result = allreduce_fusion(
                    input=fc2_d,
                    workspace=workspace,
                    pattern=AllReduceFusionPattern.kMoEFinalizeARResidualRMSNorm,
                    launch_with_pdl=launch_with_pdl,
                    residual_in=residual_d,
                    residual_out=residual_out,
                    norm_out=norm_out,
                    rms_gamma=norm_weight,
                    rms_eps=eps,
                    expanded_idx_to_permuted_idx=idx_d,
                    expert_scale_factor=scale_d,
                    shared_expert_output=shared_d,
                    weight_bias=weight_bias,
                    moe_finalize_backend=moe_finalize_backend,
                )
                torch.cuda.synchronize()

                # Reference
                fc2_f32 = fc2_output.to(torch.float32)
                expert_reduction = torch.sum(
                    fc2_f32[expanded_idx_to_permuted_idx] * scale.unsqueeze(-1).float(),
                    dim=1,
                )
                torch_before_residual = expert_reduction
                if has_shared_expert:
                    torch_before_residual = (
                        torch_before_residual + shared_expert_output.float()
                    )
                torch_before_residual = torch_before_residual * world_size
                torch_residual = torch_before_residual + residual.float()
                torch_norm = _rms_norm(
                    torch_residual,
                    norm_weight.cpu().float(),
                    eps,
                    weight_bias=weight_bias,
                ).to(dtype)

                # Validate
                torch.testing.assert_close(
                    residual_out.cpu().float(),
                    torch_residual.float(),
                    rtol=0.2,
                    atol=0.2,
                )
                torch.testing.assert_close(
                    norm_out.cpu().float(),
                    torch_norm.cpu().float(),
                    rtol=0.2,
                    atol=0.2,
                )
                assert result.data_ptr() == norm_out.data_ptr()

            # CUDA Graph capture/replay
            dist.barrier(group=group)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(test_loop):
                    allreduce_fusion(
                        input=fc2_d,
                        workspace=workspace,
                        pattern=AllReduceFusionPattern.kMoEFinalizeARResidualRMSNorm,
                        launch_with_pdl=launch_with_pdl,
                        residual_in=residual_d,
                        residual_out=residual_out,
                        norm_out=norm_out,
                        rms_gamma=norm_weight,
                        rms_eps=eps,
                        expanded_idx_to_permuted_idx=idx_d,
                        expert_scale_factor=scale_d,
                        shared_expert_output=shared_d,
                        weight_bias=weight_bias,
                        moe_finalize_backend=moe_finalize_backend,
                    )
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(test_loop):
                    allreduce_fusion(
                        input=fc2_d,
                        workspace=workspace,
                        pattern=AllReduceFusionPattern.kMoEFinalizeARResidualRMSNorm,
                        launch_with_pdl=launch_with_pdl,
                        residual_in=residual_d,
                        residual_out=residual_out,
                        norm_out=norm_out,
                        rms_gamma=norm_weight,
                        rms_eps=eps,
                        expanded_idx_to_permuted_idx=idx_d,
                        expert_scale_factor=scale_d,
                        shared_expert_output=shared_d,
                        weight_bias=weight_bias,
                        moe_finalize_backend=moe_finalize_backend,
                    )
            g.replay()
            torch.cuda.synchronize()

            # Validate after graph replay
            torch.testing.assert_close(
                residual_out.cpu().float(),
                torch_residual.float(),
                rtol=0.2,
                atol=0.2,
            )
            torch.testing.assert_close(
                norm_out.cpu().float(),
                torch_norm.cpu().float(),
                rtol=0.2,
                atol=0.2,
            )

        dist.barrier(group=group)
        if rank == 0:
            shared_str = "with_shared" if has_shared_expert else "no_shared"
            print(
                f"MOE Finalize unified API: tp{world_size}-{dtype}-"
                f"seq{seq_len}-topk{top_k}-{shared_str}-"
                f"{moe_finalize_backend} PASSED"
            )

    finally:
        dist.barrier(group=group)
        workspace.destroy()
        dist.destroy_process_group(group=group)


# The kernel is templated on dtype and world size only; seq_len, top_k, the
# shared expert and weight_bias are runtime arguments. Pairwise keeps every
# (dtype, config) pair per world size.
@pytest.mark.parametrize("world_size", gpu_cases([2, 4]))
@parametrize_product(
    {
        "dtype": [torch.float16, torch.bfloat16],
        "seq_len,top_k,use_shared_expert": [
            (1, 8, True),  # decode: single token
            (16, 8, True),  # small batch with shared expert (DeepSeek)
            (16, 8, False),  # small batch without shared expert
            (128, 4, True),  # larger batch, different top_k
        ],
        "weight_bias": [0.0, 1.0],
    },
    regular=pairwise_product_cases,
    ids=lambda case: (
        f"{str(case[0]).removeprefix('torch.')}-s{case[1][0]}-k{case[1][1]}"
        f"-{'shared' if case[1][2] else 'noshared'}-wb{case[2]}"
    ),
)
def test_moe_finalize_allreduce_unified_api(
    world_size, dtype, seq_len, top_k, use_shared_expert, weight_bias
):
    # weight_bias=0 -> standard RMSNorm; weight_bias=1 -> Gemma / Qwen3.5 RMSNorm.
    """Test kMoEFinalizeARResidualRMSNorm pattern via allreduce_fusion()."""
    available_gpus = torch.cuda.device_count()
    if world_size > available_gpus:
        pytest.skip(f"world_size {world_size} > available_gpus {available_gpus}")

    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    shared_expert_output = (
        torch.randn((seq_len, HIDDEN_SIZE), dtype=dtype) if use_shared_expert else None
    )
    # Indices may contain duplicates — this is realistic since multiple tokens
    # can route to the same expert.
    fc2_output = torch.randn((seq_len * top_k, HIDDEN_SIZE), dtype=dtype)
    scale = torch.randn((seq_len, top_k), dtype=dtype)
    expanded_idx_to_permuted_idx = torch.randint(
        0, seq_len * top_k, (seq_len, top_k), dtype=torch.int32
    )
    residual = torch.randn((seq_len, HIDDEN_SIZE), dtype=dtype)

    multi_process_parallel(
        world_size,
        dtype,
        _run_moe_finalize_unified_worker,
        target_args=(
            shared_expert_output,
            fc2_output,
            scale,
            expanded_idx_to_permuted_idx,
            residual,
            weight_bias,
        ),
    )


@pytest.mark.gpu_resources(count=2)
def test_moe_finalize_allreduce_unified_api_cake() -> None:
    """Exercise the Cake selector through the real unified GPU API."""
    world_size = 2
    dtype = torch.float16
    if world_size > torch.cuda.device_count():
        pytest.skip(f"world_size {world_size} > available GPUs")
    if any(
        torch.cuda.get_device_capability(rank) not in ((10, 0), (10, 3))
        for rank in range(world_size)
    ):
        pytest.skip("Cake MoE finalize requires SM100 or SM103 on every rank")

    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    seq_len = 16
    top_k = 8
    shared_expert_output = torch.randn((seq_len, HIDDEN_SIZE), dtype=dtype)
    fc2_output = torch.randn((seq_len * top_k, HIDDEN_SIZE), dtype=dtype)
    scale = torch.randn((seq_len, top_k), dtype=dtype)
    expanded_idx_to_permuted_idx = torch.randint(
        0, seq_len * top_k, (seq_len, top_k), dtype=torch.int32
    )
    residual = torch.randn((seq_len, HIDDEN_SIZE), dtype=dtype)

    multi_process_parallel(
        world_size,
        dtype,
        _run_moe_finalize_unified_worker,
        target_args=(
            shared_expert_output,
            fc2_output,
            scale,
            expanded_idx_to_permuted_idx,
            residual,
            0.0,
            "cake",
        ),
    )


# ============================================================================
# MOE Reduction via unified API
# ============================================================================


def _run_moe_reduction_unified_worker(
    world_size,
    rank,
    dtype,
    init_method,
    moe_active_experts_input,
    moe_token_input,
    moe_scale_input,
    residual,
    num_experts,
    weight_bias=0.0,
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    group = dist.group.WORLD

    try:
        seq_len = residual.shape[0]
        hidden_dim = residual.shape[1]
        eps = 1e-5
        test_loop = 3

        workspace = TRTLLMAllReduceFusionWorkspace(
            tp_size=world_size,
            tp_rank=rank,
            max_token_num=MAX_TOKEN_NUM,
            hidden_dim=HIDDEN_SIZE,
            dtype=dtype,
        )

        active_d = moe_active_experts_input.to(device)
        token_d = moe_token_input.to(device)
        scale_d = moe_scale_input.to(device)
        residual_d = residual.to(device)
        norm_weight = torch.randn((hidden_dim,), dtype=dtype, device=device)

        norm_out = torch.empty_like(residual_d)
        residual_out = torch.empty_like(residual_d)

        dist.barrier(group=group)

        for launch_with_pdl in [False, True]:
            for _ in range(test_loop):
                result = allreduce_fusion(
                    input=token_d,  # input tensor (used as moe_reduction_token_input internally)
                    workspace=workspace,
                    pattern=AllReduceFusionPattern.kMoEReductionARResidualRMSNorm,
                    launch_with_pdl=launch_with_pdl,
                    residual_in=residual_d,
                    residual_out=residual_out,
                    norm_out=norm_out,
                    rms_gamma=norm_weight,
                    rms_eps=eps,
                    moe_reduction_device_num_experts=num_experts,
                    moe_reduction_scale_input=scale_d,
                    moe_reduction_active_experts_token_input=active_d,
                    moe_reduction_token_input=token_d,
                    weight_bias=weight_bias,
                )
                torch.cuda.synchronize()

            # Reference computation:
            # expert_reduction = sum over experts of (active_expert_output * scale)
            # Then: allreduce(expert_reduction + token_input) + residual -> rms_norm
            # Note: exact reference depends on kernel semantics. We just verify
            # the API dispatches without error and produces finite outputs.
            assert result is not None
            assert torch.isfinite(norm_out).all(), "norm_out contains NaN/Inf"
            assert torch.isfinite(residual_out).all(), "residual_out contains NaN/Inf"

        dist.barrier(group=group)
        if rank == 0:
            print(
                f"MOE Reduction unified API: tp{world_size}-{dtype}-"
                f"seq{seq_len}-experts{num_experts} PASSED"
            )

    finally:
        dist.barrier(group=group)
        workspace.destroy()
        dist.destroy_process_group(group=group)


@pytest.mark.parametrize("world_size", gpu_cases([2]))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weight_bias", [0.0, 1.0])
def test_moe_reduction_allreduce_unified_api(world_size, dtype, weight_bias):
    """Test kMoEReductionARResidualRMSNorm pattern via allreduce_fusion().

    weight_bias parametrize covers the Gemma / Qwen3.5 RMSNorm path
    ((1 + gamma) * x * rsqrt(...)). Reduction shares its rms_norm() with
    Finalize (proved numerically in test_moe_finalize_allreduce_unified_api),
    so here we only check dispatch + finite outputs to keep this test cheap.
    """
    available_gpus = torch.cuda.device_count()
    if world_size > available_gpus:
        pytest.skip(f"world_size {world_size} > available_gpus {available_gpus}")

    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    seq_len = 16
    num_experts = 8

    # Per-token-per-expert outputs: [seq_len * num_experts, hidden_dim]
    moe_active_experts_input = torch.randn(
        (seq_len * num_experts, HIDDEN_SIZE), dtype=dtype
    )
    # Per-token input (e.g. FC2 output): [seq_len, hidden_dim]
    moe_token_input = torch.randn((seq_len, HIDDEN_SIZE), dtype=dtype)
    # Per-token-per-expert scale: [seq_len, num_experts]
    moe_scale_input = torch.randn((seq_len, num_experts), dtype=torch.float32)
    residual = torch.randn((seq_len, HIDDEN_SIZE), dtype=dtype)

    multi_process_parallel(
        world_size,
        dtype,
        _run_moe_reduction_unified_worker,
        target_args=(
            moe_active_experts_input,
            moe_token_input,
            moe_scale_input,
            residual,
            num_experts,
            weight_bias,
        ),
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
