# Test for unified AllReduce API with multiple backends
# Run with: mpirun -np <num_gpus> pytest tests/comm/test_allreduce_unified_api.py -vv -s
import traceback
from typing import Optional, Tuple

import pytest

import torch
from mpi4py import MPI

import flashinfer.comm.trtllm_mnnvl_ar as trtllm_mnnvl_ar
from flashinfer.comm.mnnvl import TorchDistBackend

# Unified API imports
from flashinfer.comm import (
    create_allreduce_fusion_workspace,
    allreduce_fusion,
    AllReduceFusionPattern,
    AllReduceFusionWorkspace,
)

# Use flashinfer.norm.rmsnorm as reference implementation.
from flashinfer.norm import rmsnorm
from flashinfer.utils import is_confidential_compute

# Test helpers
from tests.comm.test_helpers.comm import (
    init_torch_distributed_from_mpi,
    cleanup_torch_distributed,
)
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

pytestmark = pytest.mark.gpu_resources(count=4, launcher="mpi", ranks=4)


@torch.inference_mode()
def run_allreduce_fusion_test(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    rank: int,
    fusion: bool,
    reference_output: tuple[torch.Tensor, ...],
    workspace: AllReduceFusionWorkspace,
    use_oneshot: Optional[bool] = None,
):
    """Test function using the unified API (create_allreduce_fusion_workspace + allreduce_fusion).

    ``use_oneshot`` forces the one-shot (True) or two-shot (False) kernel; None
    lets the token-count heuristic decide.
    """
    MPI.COMM_WORLD.barrier()

    def func(
        input,
        residual,
        norm_weight,
        eps,
        enable_fusion,
        workspace,
    ):
        # For both fused and unfused cases:
        shape = input.shape
        input = input.view(-1, shape[-1])
        use_pdl = True

        if enable_fusion:
            trtllm_mnnvl_ar.mpi_barrier()

            # Use unified API
            norm_out = torch.empty_like(input)
            residual_out = torch.empty_like(input)

            allreduce_fusion(
                input=input,
                workspace=workspace,
                pattern=AllReduceFusionPattern.kARResidualRMSNorm,
                launch_with_pdl=use_pdl,
                residual_out=residual_out,
                norm_out=norm_out,
                residual_in=residual.view(-1, shape[-1]),
                rms_gamma=norm_weight,
                rms_eps=eps,
                use_oneshot=use_oneshot,
            )

            return norm_out.view(shape), residual_out.view(shape)

        else:
            # Use unified API for AllReduce only
            output = torch.empty_like(input)

            allreduce_fusion(
                input=input,
                workspace=workspace,
                pattern=AllReduceFusionPattern.kAllReduce,
                launch_with_pdl=use_pdl,
                output=output,
                use_oneshot=use_oneshot,
            )
            return (output.view(shape),)

    output = func(x.clone(), residual.clone(), norm_weight, eps, fusion, workspace)

    assert output[0].shape == reference_output[0].shape

    if rank == 0:
        print("output[0] (first 10 values):", output[0].flatten()[:10])
        print(
            "reference_output[0] (first 10 values):",
            reference_output[0].flatten()[:10],
        )

        if fusion:
            print("output[1] (first 10 values):", output[1].flatten()[:10])
            print(
                "reference_output[1] (first 10 values):",
                reference_output[1].flatten()[:10],
            )

    torch.testing.assert_close(
        output[0],
        reference_output[0],
        rtol=0.05,
        atol=0.15,
    )

    if fusion:
        torch.testing.assert_close(
            output[1],
            reference_output[1],
            rtol=0.05,
            atol=0.15,
        )


def prepare_test_data(seq_len: int, hidden_size: int, dtype: torch.dtype, fusion: bool):
    """Prepare test data distributed across MPI ranks."""
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()
    if rank == 0:
        x_full = torch.randn((world_size, seq_len, hidden_size), dtype=dtype)
        residual = torch.randn((seq_len, hidden_size), dtype=dtype)
        norm_weight = torch.randn((hidden_size,), dtype=dtype)
    else:
        x_full = None
        residual = None
        norm_weight = None

    # Use lowercase bcast() for Python object broadcasting
    x_full = comm.bcast(x_full, root=0)
    residual = comm.bcast(residual, root=0)
    norm_weight = comm.bcast(norm_weight, root=0)

    x_full = x_full.cuda()
    residual = residual.cuda()
    norm_weight = norm_weight.cuda()

    x_local = x_full[rank, :, :]
    reference_output: Tuple[torch.Tensor, ...] = None
    if fusion:
        # Fused case: AllReduce + Residual Add + RMS Norm
        allreduce_result = torch.sum(x_full, dim=0)  # AllReduce result
        residual_out = allreduce_result + residual  # Add residual
        norm_out = rmsnorm(
            residual_out, norm_weight, torch.finfo(dtype).eps, enable_pdl=False
        )

        reference_output = (norm_out, residual_out)
    else:
        # Non-fused case: Only AllReduce
        allreduce_result = torch.sum(x_full, dim=0)  # AllReduce result
        reference_output = (allreduce_result,)
    return (x_local, residual, norm_weight), reference_output


def run_allreduce_test(
    monkeypatch,
    seq_lens: list[int],
    fusion: bool,
    dtype: torch.dtype,
    hidden_size: int,
    backend: str,
    use_oneshot: Optional[bool] = None,
):
    """Core test logic for AllReduce operations using the unified API.

    Args:
        monkeypatch: pytest monkeypatch fixture
        seq_lens: List of sequence lengths to test
        fusion: Whether to test fused allreduce+rmsnorm or just allreduce
        dtype: Data type for tensors
        hidden_size: Hidden dimension size
        backend: Backend to use ("auto", "trtllm", "mnnvl")
    """

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()
    gpus_per_node = torch.cuda.device_count()

    if gpus_per_node == 0:
        pytest.skip("AllReduce test requires at least one CUDA device per node")
    if world_size < 2:
        pytest.skip(f"This test requires at least 2 MPI ranks, got {world_size}")

    # Set CUDA device based on rank
    local_rank = rank % gpus_per_node
    torch.cuda.set_device(local_rank)

    if local_rank == 0:
        print(f"Running AllReduce test with {world_size} ranks, backend={backend}")
        print(f"Rank {rank} using GPU {torch.cuda.current_device()}")

    eps = 1e-5
    torch.manual_seed(0)

    workspace = None

    try:
        init_torch_distributed_from_mpi()
        # Create workspace using unified API
        workspace = create_allreduce_fusion_workspace(
            backend=backend,
            world_size=world_size,
            rank=rank,
            max_token_num=max(seq_lens),
            hidden_dim=hidden_size,
            dtype=dtype,
            gpus_per_node=gpus_per_node,
            comm_backend=TorchDistBackend(),
        )

        print(f"Rank {rank}: Created workspace with backend={workspace.backend}")

        # Prepare test data for all sequence lengths
        test_data = []
        for seq_len in seq_lens:
            (x_local, residual, norm_weight), reference_output = prepare_test_data(
                seq_len, hidden_size, dtype, fusion
            )
            test_data.append(
                (seq_len, x_local, residual, norm_weight, reference_output)
            )

        # Test each sequence length with the same workspace
        for seq_len, x, residual, norm_weight, reference_output in test_data:
            if rank == 0:
                print(
                    f"Testing seq_len={seq_len}, hidden_size={hidden_size}, fusion={fusion}, dtype={dtype}"
                )

            run_allreduce_fusion_test(
                x,
                residual,
                norm_weight,
                eps,
                rank,
                fusion,
                reference_output,
                workspace,
                use_oneshot=use_oneshot,
            )

            # Synchronize before next test
            trtllm_mnnvl_ar.mpi_barrier()

            print(
                f"PASSED[rank={rank}]: seq_len={seq_len}, fusion={fusion}, dtype={dtype}, backend={backend}"
            )

    except Exception as e:
        failure_message = f"FAILED[rank={rank}]: seq_lens={seq_lens}, fusion={fusion}, dtype={dtype}, backend={backend} failed: {e}"
        print(failure_message)
        print(traceback.format_exc())

        # Gather failure status from all ranks for logging
        all_failures = MPI.COMM_WORLD.allgather(True)
        failed_ranks = [i for i, failed in enumerate(all_failures) if failed]
        if rank == 0:
            print(f"Test failed on ranks: {failed_ranks}")

        raise

    finally:
        if workspace is not None:
            workspace.destroy()
        # Cleanup torch.distributed if we initialized it
        if backend in ("trtllm", "auto"):
            cleanup_torch_distributed()

    # Final synchronization
    trtllm_mnnvl_ar.mpi_barrier()


# (fusion, dtype) is one axis so that pairwise runs every backend x pattern x
# dtype kernel; seq_lens x backend pairs keep each one-shot/two-shot switch.
@parametrize_product(
    {
        "seq_lens": [[1], [4], [15], [27, 11, 24, 256], [127], [998, 2048]],
        "fusion,dtype": [
            (fusion, dtype)
            for fusion in (False, True)
            for dtype in (torch.float16, torch.bfloat16)
        ],
        "hidden_size": [2880, 7168],
        "backend": ["auto", "trtllm", "mnnvl"],
    },
    regular=pairwise_product_cases,
    ids=lambda case: (
        f"s{'_'.join(map(str, case[0]))}-{'fused' if case[1][0] else 'ar'}"
        f"-{str(case[1][1]).removeprefix('torch.')}-h{case[2]}-{case[3]}"
    ),
)
def test_allreduce_unified(
    monkeypatch,
    seq_lens: list[int],
    fusion: bool,
    dtype: torch.dtype,
    hidden_size: int,
    backend: str,
):
    """Test AllReduce with unified API across different backends.

    Run with: mpirun -np <num_gpus> pytest tests/comm/test_allreduce_unified_api.py -vv -s
    """
    run_allreduce_test(monkeypatch, seq_lens, fusion, dtype, hidden_size, backend)


@parametrize_product(
    {
        "seq_len": [64, 256],
        "use_oneshot": [True, False],
        "fusion": [False, True],
        "dtype": [torch.float16, torch.bfloat16],
    },
    regular=pairwise_product_cases,
    ids=lambda case: (
        f"s{case[0]}-{'oneshot' if case[1] else 'twoshot'}"
        f"-{'fused' if case[2] else 'ar'}-{str(case[3]).removeprefix('torch.')}"
    ),
)
def test_allreduce_trtllm_multicast_free(
    monkeypatch,
    seq_len: int,
    use_oneshot: bool,
    fusion: bool,
    dtype: torch.dtype,
):
    """Multicast-free TRT-LLM AR fusion (the Confidential Computing path).

    Under CC the trtllm workspace is allocated multicast-free (IPC) instead of
    symmetric device memory; the fusion kernels are themselves multicast-free,
    so both strategies must run on it. We force CC via
    FLASHINFER_CONFIDENTIAL_COMPUTE=1 so the workspace auto-selects IPC on
    ordinary hardware, and ``use_oneshot`` forces each kernel:
      - use_oneshot=True  -> allreduce_fusion_kernel_oneshot_lamport
      - use_oneshot=False -> allreduce_fusion_kernel_twoshot_sync

    Run with:
        mpirun -np 2 pytest tests/comm/test_allreduce_unified_api.py \\
            -k multicast_free -vv -s
    """
    monkeypatch.setenv("FLASHINFER_CONFIDENTIAL_COMPUTE", "1")
    is_confidential_compute.cache_clear()
    try:
        run_allreduce_test(
            monkeypatch,
            [seq_len],
            fusion,
            dtype,
            hidden_size=4096,
            backend="trtllm",
            use_oneshot=use_oneshot,
        )
    finally:
        is_confidential_compute.cache_clear()


def test_allreduce_trtllm_multicast_free_recreated_world(monkeypatch):
    """Changing workspace sizes after WORLD teardown must use fresh handles."""
    monkeypatch.setenv("FLASHINFER_CONFIDENTIAL_COMPUTE", "1")
    is_confidential_compute.cache_clear()
    try:
        for seq_len in (64, 256, 64):
            run_allreduce_test(
                monkeypatch,
                [seq_len],
                fusion=False,
                dtype=torch.float16,
                hidden_size=4096,
                backend="trtllm",
                use_oneshot=True,
            )
    finally:
        is_confidential_compute.cache_clear()


def test_mnnvl_raises_under_cc(monkeypatch):
    """Under CC, requesting the mnnvl backend must raise: it needs NVLink
    multicast, which is unavailable under Confidential Computing."""
    if MPI.COMM_WORLD.Get_size() < 2:
        pytest.skip("This test requires at least 2 MPI ranks")
    rank = MPI.COMM_WORLD.Get_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    monkeypatch.setenv("FLASHINFER_CONFIDENTIAL_COMPUTE", "1")
    is_confidential_compute.cache_clear()
    try:
        with pytest.raises(ValueError, match="multicast"):
            create_allreduce_fusion_workspace(
                backend="mnnvl",
                world_size=MPI.COMM_WORLD.Get_size(),
                rank=rank,
                max_token_num=8,
                hidden_dim=4096,
                dtype=torch.bfloat16,
            )
    finally:
        is_confidential_compute.cache_clear()
