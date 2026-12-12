import os
import socket

import pytest
import torch
import torch.distributed as dist
from mpi4py import MPI

import flashinfer.comm as comm
from flashinfer.comm.mnnvl import TorchDistBackend
from tests.comm.test_helpers.fp8 import assert_fp8_dequant_close
from tests.comm.test_helpers.comm import (
    _get_rank_info_from_env,
    init_torch_distributed_from_mpi,
)


FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


def _prefer_mpi_launcher_env() -> None:
    """Prefer MPI rank variables over Slurm rank variables for this test."""
    mpi_comm = MPI.COMM_WORLD
    if mpi_comm.Get_size() <= 1:
        return

    local_comm = mpi_comm.Split_type(MPI.COMM_TYPE_SHARED)
    os.environ["RANK"] = str(mpi_comm.Get_rank())
    os.environ["WORLD_SIZE"] = str(mpi_comm.Get_size())
    os.environ["LOCAL_RANK"] = str(local_comm.Get_rank())
    if "MASTER_ADDR" not in os.environ:
        master_addr = mpi_comm.bcast(
            socket.gethostname() if mpi_comm.Get_rank() == 0 else None, root=0
        )
        os.environ["MASTER_ADDR"] = master_addr
    local_comm.Free()

    for key in ("SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID", "SLURM_NODEID"):
        os.environ.pop(key, None)


def _init_distributed_and_device() -> tuple[int, int, torch.device]:
    """Keep NCCL, workspace allocation, and tensors on the launcher's local GPU."""
    device_count = torch.cuda.device_count()
    if device_count == 0:
        pytest.skip("requires CUDA")

    _prefer_mpi_launcher_env()
    rank, world_size, local_rank = _get_rank_info_from_env()
    if world_size < 2:
        pytest.skip(f"requires at least 2 ranks, got {world_size}")

    # Global rank modulo visible GPUs is wrong when ranks do not fill each node.
    # Select the local device before NCCL binds the process group to a GPU.
    torch.cuda.set_device(local_rank % device_count)
    device = torch.device("cuda", torch.cuda.current_device())
    init_torch_distributed_from_mpi(device_id=device)
    return rank, world_size, device


def _scale_storage_size(token_num: int, groups_per_row: int) -> int:
    """Return the int32 storage size for packed, TMA-aligned UE8M0 scales."""
    k_num_packed = (groups_per_row + 3) // 4
    tma_aligned_mn = ((token_num + 3) // 4) * 4
    return token_num + (k_num_packed - 1) * tma_aligned_mn


def _allocate_scale_out(
    token_num: int, hidden_dim: int, group_size: int, device: torch.device
) -> torch.Tensor:
    """Allocate the packed UE8M0 scale tensor expected by the fused API."""
    groups_per_row = hidden_dim // group_size
    k_num_packed = (groups_per_row + 3) // 4
    tma_aligned_mn = ((token_num + 3) // 4) * 4
    return torch.empty_strided(
        (token_num, k_num_packed),
        (1, tma_aligned_mn),
        dtype=torch.int32,
        device=device,
    )


def _unpack_scale_exponents(
    packed_scales: torch.Tensor, groups_per_row: int
) -> torch.Tensor:
    """Unpack four UE8M0 exponent bytes from each logical int32."""
    shifts = torch.arange(4, dtype=torch.int64, device=packed_scales.device) * 8
    return (
        ((packed_scales.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF)
        .flatten(1)[:, :groups_per_row]
        .to(torch.uint8)
    )


def _assert_scale_padding_zero(
    packed_scales: torch.Tensor, token_num: int, groups_per_row: int
) -> None:
    """Verify packed-K and TMA-aligned token padding are initialized."""
    valid_bytes_in_last_pack = groups_per_row % 4
    if valid_bytes_in_last_pack:
        valid_mask = (1 << (valid_bytes_in_last_pack * 8)) - 1
        last_pack = packed_scales[:, -1].to(torch.int64) & 0xFFFFFFFF
        assert torch.count_nonzero(last_pack & (0xFFFFFFFF ^ valid_mask)) == 0

    k_num_packed = (groups_per_row + 3) // 4
    tma_aligned_mn = ((token_num + 3) // 4) * 4
    if token_num < tma_aligned_mn and k_num_packed > 1:
        storage_size = _scale_storage_size(token_num, groups_per_row)
        storage = torch.as_strided(packed_scales, (storage_size,), (1,))
        pack_offsets = (
            torch.arange(k_num_packed - 1, device=packed_scales.device) * tma_aligned_mn
        )
        token_padding = torch.arange(
            token_num, tma_aligned_mn, device=packed_scales.device
        )
        assert (
            torch.count_nonzero(
                storage[(pack_offsets[:, None] + token_padding).flatten()]
            )
            == 0
        )


def _reference_norm(
    allreduce_in: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute distributed residual and RMSNorm references."""
    # Match the kernel's FP32 accumulation and single rounding before the residual.
    reduced = allreduce_in.to(torch.float32, copy=True)
    dist.all_reduce(reduced)
    reduced = reduced.to(allreduce_in.dtype)
    residual_out = reduced + residual
    norm_out = torch.nn.functional.rms_norm(
        residual_out, (residual_out.shape[-1],), weight=weight, eps=eps
    )
    return residual_out, norm_out


def _reference_group_quant(
    norm_out: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-token-group FP8 values and UE8M0 scales."""
    token_num, hidden_dim = norm_out.shape
    groups_per_row = hidden_dim // group_size
    grouped = norm_out.float().reshape(token_num, groups_per_row, group_size)
    absmax = grouped.abs().amax(dim=-1)
    scale_input = (absmax / FP8_E4M3_MAX).clamp(min=1e-10).contiguous()
    scale_bits = scale_input.view(torch.int32)
    scales = torch.where(
        (scale_bits & 0x7FFFFF) != 0,
        (scale_bits + 0x800000) & 0x7F800000,
        scale_bits,
    ).view(torch.float32)
    quant = (
        (grouped / scales.unsqueeze(-1))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .reshape(token_num, hidden_dim)
        .to(torch.float8_e4m3fn)
    )
    exponents = ((scales.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    return quant, exponents, scales


def _assert_dequant_close(
    quant_out: torch.Tensor,
    packed_scales: torch.Tensor,
    reference: torch.Tensor,
    group_size: int,
) -> None:
    """Compare dequantized packed-group FP8 output to an RMSNorm reference."""
    token_num, hidden_dim = reference.shape
    groups_per_row = hidden_dim // group_size
    exponents = _unpack_scale_exponents(packed_scales, groups_per_row).to(torch.int32)
    scales_t = torch.where(
        exponents > 0,
        torch.exp2(exponents.float() - 127.0),
        torch.zeros_like(exponents, dtype=torch.float32),
    )
    assert_fp8_dequant_close(
        quant_out.reshape(token_num, groups_per_row, group_size),
        scales_t.unsqueeze(-1),
        reference.float().reshape(token_num, groups_per_row, group_size),
        scales_t.unsqueeze(-1),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("with_norm_out", [False, True])
@pytest.mark.parametrize(
    "use_oneshot,token_num,hidden_dim,group_size,expected_error",
    [
        (True, 15, 4096, 128, None),
        (True, 3, 4224, 128, None),
        (False, 127, 4096, 64, None),
        (False, 129, 4224, 128, None),
        (True, 3, 768, 12, None),
        (False, 127, 4096, 512, None),
        (True, 3, 24, 3, None),
        (False, 3, 24, 3, None),
        (True, 3, 8192, 1, None),
        (False, 3, 8192, 1, None),
        (True, 3, 16384, 128, None),
        (False, 3, 16384, 128, None),
        (True, 1, 32808, 24, "no exact CTA partition"),
    ],
)
@pytest.mark.gpu_resources(count=4, launcher="mpi", ranks=4, nodes=(1, 4))
def test_mnnvl_allreduce_group_fp8_quant(
    use_oneshot: bool,
    token_num: int,
    hidden_dim: int,
    group_size: int,
    expected_error: str | None,
    with_norm_out: bool,
    dtype: torch.dtype,
) -> None:
    """Validate MNNVL packed per-token-group FP8 fusion."""
    # FP32 needs twice as many vector threads as FP16/BF16. The 33 groups
    # cannot split evenly across a cluster, and one CTA would need 1056 threads.
    if dtype == torch.float32 and hidden_dim == 4224:
        expected_error = "no exact CTA partition"

    rank, world_size, device = _init_distributed_and_device()
    eps = 1e-6

    workspace = None
    try:
        workspace = comm.create_allreduce_fusion_workspace(
            backend="mnnvl",
            world_size=world_size,
            rank=rank,
            max_token_num=token_num,
            hidden_dim=hidden_dim,
            dtype=dtype,
            gpus_per_node=torch.cuda.device_count(),
            comm_backend=TorchDistBackend(),
            force_oneshot_support=use_oneshot,
        )
        torch.manual_seed(1234 + rank)
        allreduce_in = torch.randn(token_num, hidden_dim, device=device, dtype=dtype)
        residual = torch.empty(token_num, hidden_dim, device=device, dtype=dtype)
        weight = torch.empty(hidden_dim, device=device, dtype=dtype)
        if rank == 0:
            residual.copy_(torch.randn_like(residual))
            weight.copy_(torch.randn_like(weight))
        dist.broadcast(residual, src=0)
        dist.broadcast(weight, src=0)

        residual_out = torch.empty_like(allreduce_in)
        norm_out = torch.empty_like(allreduce_in) if with_norm_out else None
        quant_out = torch.empty_like(allreduce_in, dtype=torch.float8_e4m3fn)
        scale_out = _allocate_scale_out(token_num, hidden_dim, group_size, device)
        num_scale_elems = _scale_storage_size(token_num, hidden_dim // group_size)
        torch.as_strided(scale_out, (num_scale_elems,), (1,)).fill_(0x7F7F7F7F)
        pattern = (
            comm.AllReduceFusionPattern.kARResidualRMSNormOutPerTokenGroupFP8PackedQuant
            if with_norm_out
            else comm.AllReduceFusionPattern.kARResidualRMSNormPerTokenGroupFP8PackedQuant
        )

        def run_op() -> None:
            comm.allreduce_fusion(
                input=allreduce_in,
                workspace=workspace,
                pattern=pattern,
                residual_in=residual,
                residual_out=residual_out,
                norm_out=norm_out,
                quant_out=quant_out,
                scale_out=scale_out,
                rms_gamma=weight,
                rms_eps=eps,
                block_quant_group_size=group_size,
                fp32_acc=True,
                use_oneshot=use_oneshot,
            )

        if expected_error is not None:
            with pytest.raises(ValueError, match=expected_error):
                run_op()
            return

        run_op()
        torch.cuda.synchronize()
        _assert_scale_padding_zero(scale_out, token_num, hidden_dim // group_size)

        ref_residual, ref_norm = _reference_norm(allreduce_in, residual, weight, eps)
        torch.testing.assert_close(
            residual_out.float(), ref_residual.float(), atol=0.15, rtol=0.05
        )

        if norm_out is not None:
            torch.testing.assert_close(
                norm_out.float(), ref_norm.float(), atol=0.15, rtol=0.05
            )
            ref_quant, ref_exponents, _ = _reference_group_quant(norm_out, group_size)
            fused_exponents = _unpack_scale_exponents(
                scale_out, hidden_dim // group_size
            )
            assert torch.equal(fused_exponents, ref_exponents)
            assert torch.equal(quant_out.view(torch.uint8), ref_quant.view(torch.uint8))
        else:
            _assert_dequant_close(quant_out, scale_out, ref_norm, group_size)
    finally:
        if workspace is not None:
            workspace.destroy()
        dist.barrier()


@pytest.mark.parametrize("use_oneshot", [True, False])
@pytest.mark.parametrize("launch_with_pdl", [False, True])
@pytest.mark.gpu_resources(count=4, launcher="mpi", ranks=4, nodes=(1, 4))
def test_mnnvl_allreduce_group_fp8_cuda_graph_replay(
    use_oneshot: bool, launch_with_pdl: bool
) -> None:
    """Validate MNNVL packed group FP8 CUDA Graph replay."""
    rank, world_size, device = _init_distributed_and_device()
    token_num = 16 if use_oneshot else 128
    hidden_dim = 4096
    group_size = 128
    dtype = torch.bfloat16
    eps = 1e-6

    workspace = None
    try:
        workspace = comm.create_allreduce_fusion_workspace(
            backend="mnnvl",
            world_size=world_size,
            rank=rank,
            max_token_num=token_num,
            hidden_dim=hidden_dim,
            dtype=dtype,
            gpus_per_node=torch.cuda.device_count(),
            comm_backend=TorchDistBackend(),
            force_oneshot_support=use_oneshot,
        )
        static_input = torch.empty(token_num, hidden_dim, device=device, dtype=dtype)
        residual = torch.empty_like(static_input)
        weight = torch.empty(hidden_dim, device=device, dtype=dtype)
        if rank == 0:
            residual.copy_(torch.randn_like(residual))
            weight.copy_(torch.randn_like(weight))
        dist.broadcast(residual, src=0)
        dist.broadcast(weight, src=0)

        residual_out = torch.empty_like(static_input)
        quant_out = torch.empty_like(static_input, dtype=torch.float8_e4m3fn)
        scale_out = _allocate_scale_out(token_num, hidden_dim, group_size, device)

        def run_op() -> None:
            comm.allreduce_fusion(
                input=static_input,
                launch_with_pdl=launch_with_pdl,
                workspace=workspace,
                pattern=comm.AllReduceFusionPattern.kARResidualRMSNormPerTokenGroupFP8PackedQuant,
                residual_in=residual,
                residual_out=residual_out,
                quant_out=quant_out,
                scale_out=scale_out,
                rms_gamma=weight,
                rms_eps=eps,
                block_quant_group_size=group_size,
                use_oneshot=use_oneshot,
            )

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                static_input.copy_(torch.randn_like(static_input))
                run_op()
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        static_input.copy_(torch.randn_like(static_input))
        with torch.cuda.graph(graph):
            run_op()
        torch.cuda.synchronize()

        for step in range(2):
            torch.manual_seed(8000 + step * world_size + rank)
            replay_input = torch.randn_like(static_input)
            static_input.copy_(replay_input)
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()

            ref_residual, ref_norm = _reference_norm(
                replay_input, residual, weight, eps
            )
            torch.testing.assert_close(
                residual_out.float(), ref_residual.float(), atol=0.15, rtol=0.05
            )
            _assert_dequant_close(quant_out, scale_out, ref_norm, group_size)
    finally:
        if workspace is not None:
            workspace.destroy()
        dist.barrier()


@pytest.mark.cpu_only
@pytest.mark.parametrize("launcher", ["slurm", "torchrun"])
@pytest.mark.parametrize(
    "rank,world_size,local_rank,device_count,expected_device",
    [
        (1, 2, 0, 4, 0),  # One rank per node, several visible GPUs.
        (3, 4, 1, 4, 1),  # Two ranks per node, several visible GPUs.
        (5, 8, 1, 4, 1),  # Full nodes retain the existing device assignment.
        (3, 4, 1, 1, 0),  # A launcher can expose only this rank's GPU.
    ],
)
def test_group_fp8_uses_launcher_device_before_nccl(
    monkeypatch, launcher, rank, world_size, local_rank, device_count, expected_device
):
    """Sparse multi-node ranks must not rebind tensors to global-rank GPU IDs."""
    for key in (
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_LOCALID",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
    ):
        monkeypatch.delenv(key, raising=False)
    keys = (
        ("SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID")
        if launcher == "slurm"
        else ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    )
    for key, value in zip(keys, (rank, world_size, local_rank), strict=True):
        monkeypatch.setenv(key, str(value))
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setattr(f"{__name__}._prefer_mpi_launcher_env", lambda: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: device_count)
    selected = []
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: selected[-1])
    initialized = []

    def init_nccl(*, backend, init_method, rank, world_size, device_id):
        assert selected == [expected_device]
        assert backend == "nccl"
        assert init_method == "tcp://127.0.0.1:29500"
        assert device_id == torch.device("cuda", expected_device)
        initialized.append((rank, world_size))

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", init_nccl)
    assert _init_distributed_and_device() == (
        rank,
        world_size,
        torch.device("cuda", expected_device),
    )
    assert initialized == [(rank, world_size)]
    assert selected == [expected_device]


@pytest.mark.parametrize(
    "name", ["input", "residual_in", "gamma", "residual_out", "output"]
)
@pytest.mark.parametrize("invalid_kind", ["dtype", "strides", "alignment"])
def test_mnnvl_group_fp8_rejects_invalid_vector_buffers(name, invalid_kind):
    """Reject buffers that packed loads/stores would misinterpret before launch."""
    from flashinfer.comm.trtllm_mnnvl_ar import (
        MNNVLQuantType,
        trtllm_mnnvl_fused_allreduce_add_rmsnorm_quant,
    )

    # CPU tensors suffice: validation must fail before consulting the workspace
    # or loading the CUDA module.
    args = {
        "input": torch.empty((3, 128), dtype=torch.bfloat16),
        "residual_in": torch.empty((3, 128), dtype=torch.bfloat16),
        "gamma": torch.empty(128, dtype=torch.bfloat16),
        "residual_out": torch.empty((3, 128), dtype=torch.bfloat16),
        "output": torch.empty((3, 128), dtype=torch.bfloat16),
    }
    tensor = args[name]
    if invalid_kind == "dtype":
        # Changing input to float32 leaves the residual incompatible.
        args[name] = tensor.float()
        error = "dtype must match input dtype"
    elif invalid_kind == "strides":
        args[name] = torch.empty((*tensor.shape, 2), dtype=tensor.dtype)[..., 0]
        error = "must be contiguous"
    else:
        args[name] = torch.empty(tensor.numel() + 1, dtype=tensor.dtype)[1:].view(
            tensor.shape
        )
        error = "must be 16-byte aligned"
    with pytest.raises(ValueError, match=error):
        trtllm_mnnvl_fused_allreduce_add_rmsnorm_quant(
            **args,
            workspace=None,
            quant_type=MNNVLQuantType.PER_TOKEN_GROUP_FP8_PACKED,
            block_quant_group_size=128,
        )


@pytest.mark.parametrize("group_size", [None, 0, -1, 12, 128.0, True])
def test_mnnvl_group_fp8_rejects_invalid_group_size(group_size):
    """Reject invalid group sizes before allocating a workspace or launching CUDA."""
    from flashinfer.comm.trtllm_mnnvl_ar import (
        MNNVLQuantType,
        trtllm_mnnvl_fused_allreduce_add_rmsnorm_quant,
    )

    tensor = torch.empty((3, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="block_quant_group_size"):
        trtllm_mnnvl_fused_allreduce_add_rmsnorm_quant(
            input=tensor,
            residual_in=tensor,
            gamma=tensor[0],
            workspace=None,
            quant_type=MNNVLQuantType.PER_TOKEN_GROUP_FP8_PACKED,
            block_quant_group_size=group_size,
        )


@pytest.mark.parametrize("shape", [(0, 128), (3, 0)])
def test_mnnvl_group_fp8_rejects_empty_input(shape):
    """Reject empty token or hidden dimensions before kernel grid construction."""
    from flashinfer.comm.trtllm_mnnvl_ar import (
        MNNVLQuantType,
        trtllm_mnnvl_fused_allreduce_add_rmsnorm_quant,
    )

    tensor = torch.empty(shape, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-empty 2D"):
        trtllm_mnnvl_fused_allreduce_add_rmsnorm_quant(
            input=tensor,
            residual_in=tensor,
            gamma=torch.empty(shape[1]),
            workspace=None,
            quant_type=MNNVLQuantType.PER_TOKEN_GROUP_FP8_PACKED,
            block_quant_group_size=128,
        )
