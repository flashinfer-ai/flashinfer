"""Distributed correctness coverage for SM100/SM103 MoE all-reduce."""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import socket
import time
from collections.abc import Callable

import pytest
import torch
import torch.distributed as dist

import flashinfer.comm as comm
from flashinfer.jit import cake_trtllm_moe_allreduce_union as union
from tests.comm.test_helpers.distributed import gpu_cases


HIDDEN_SIZE = 7168
MAX_TOKEN_NUM = 2048
ACTIVE_EXPERTS = 8
_NO_OUTPUT_ROWS = {(1, ACTIVE_EXPERTS), (64, ACTIVE_EXPERTS), (2048, ACTIVE_EXPERTS)}
_DTYPE_NAME = {torch.float16: "float16", torch.bfloat16: "bfloat16"}


def _reduction_rows(
    arch: str | None, world_size: int, dtype: torch.dtype
) -> list[tuple[int, int]]:
    """(token_num, num_experts) rows: the original rows plus both ends of every union token-range rule.

    T=512 with 8 experts lies outside every rule, so it reaches the class
    program (``generic`` or ``wide_mlp``) of every (world size, dtype, PDL)
    class; the range ends reach every specialization a rule names.
    """
    rows = {
        (1, ACTIVE_EXPERTS),
        (64, ACTIVE_EXPERTS),
        (512, ACTIVE_EXPERTS),
        (2048, ACTIVE_EXPERTS),
    }
    if arch is not None:
        for key, ranges in union._SPECIALIZATION_RULES.items():
            if key[:3] == (arch, world_size, _DTYPE_NAME[dtype]):
                for token_lo, token_hi, _specialization in ranges:
                    rows.add((token_lo, key[4]))
                    rows.add((token_hi, key[4]))
    return sorted(rows)


ATOL = 1e-2
RTOL = 1e-2
WORKER_TIMEOUT_SECONDS = 20 * 60
# The public pointer table stores its local control pointer after three
# world-sized pointer regions; the Lamport phase is raw int32 control[2].
PUBLIC_WORKSPACE_CONTROL_INDEX_FACTOR = 3
PUBLIC_WORKSPACE_PHASE_I32_OFFSET = 2
PUBLIC_POINTER_PHASE_TRACE = (0, 1, 2, 0)


def _get_open_port() -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])
    except OSError:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
            return int(sock.getsockname()[1])


def _bounded_rand(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator,
    scale: float = 0.25,
) -> torch.Tensor:
    values = torch.rand(shape, dtype=torch.float32, device=device, generator=generator)
    return ((values - 0.5) * (2.0 * scale)).to(dtype).contiguous()


def _assert_distributed_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
    group: dist.ProcessGroup,
) -> None:
    actual_f32 = actual.float()
    expected_f32 = expected.float()
    close = torch.isclose(
        actual_f32,
        expected_f32,
        atol=ATOL,
        rtol=RTOL,
        equal_nan=False,
    ).all()
    failure = (~close).to(torch.int32)
    max_abs = torch.nan_to_num(
        (actual_f32 - expected_f32).abs(), nan=float("inf")
    ).max()
    dist.all_reduce(failure, op=dist.ReduceOp.MAX, group=group)
    dist.all_reduce(max_abs, op=dist.ReduceOp.MAX, group=group)
    if failure.item():
        raise AssertionError(
            f"{label} failed distributed close check: "
            f"max_abs={max_abs.item():.6g}, atol={ATOL}, rtol={RTOL}"
        )


def _read_public_pointer_phase(
    workspace_ptrs: torch.Tensor,
    world_size: int,
    cuda_runtime: comm.CudaRTLibrary,
) -> int:
    control_ptr = int(
        workspace_ptrs[PUBLIC_WORKSPACE_CONTROL_INDEX_FACTOR * world_size].item()
    )
    phase = ctypes.c_int32()
    cuda_runtime.cudaMemcpy(
        ctypes.cast(ctypes.pointer(phase), ctypes.c_void_p),
        ctypes.c_void_p(
            control_ptr
            + PUBLIC_WORKSPACE_PHASE_I32_OFFSET * ctypes.sizeof(ctypes.c_int32)
        ),
        ctypes.sizeof(phase),
    )
    return int(phase.value)


def _run_eager_public_pointer_phase_probe(
    call: Callable[[], None],
    *,
    label: str,
    workspace_ptrs: torch.Tensor,
    world_size: int,
    rank: int,
    group: dist.ProcessGroup,
    output_checks: tuple[tuple[str, torch.Tensor, torch.Tensor], ...],
) -> tuple[int, ...]:
    assert world_size == 8, "the public pointer phase probe is a TP8 gate"
    device = workspace_ptrs.device
    cuda_runtime = comm.CudaRTLibrary()
    local_phases: list[int] = []

    for replay_index, expected_phase in enumerate(PUBLIC_POINTER_PHASE_TRACE):
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        torch.cuda.synchronize(device)
        observed_phase = _read_public_pointer_phase(
            workspace_ptrs,
            world_size,
            cuda_runtime,
        )
        local_phases.append(observed_phase)

        phase_tensor = torch.tensor([observed_phase], dtype=torch.int32, device=device)
        phases_by_rank = [torch.empty_like(phase_tensor) for _ in range(world_size)]
        dist.all_gather(phases_by_rank, phase_tensor, group=group)
        torch.cuda.synchronize(device)
        observed_by_rank = tuple(int(phase.item()) for phase in phases_by_rank)
        expected_by_rank = (expected_phase,) * world_size
        if observed_by_rank != expected_by_rank:
            raise AssertionError(
                f"{label}/replay{replay_index} public pointer phase mismatch: "
                f"expected={expected_by_rank}, observed={observed_by_rank}"
            )

        for _, actual, _ in output_checks:
            actual.fill_(float("nan"))
        call()
        torch.cuda.synchronize(device)
        for output_label, actual, expected in output_checks:
            _assert_distributed_close(
                actual,
                expected,
                label=f"{label}/replay{replay_index}/{output_label}",
                group=group,
            )

    observed_trace = tuple(local_phases)
    if observed_trace != PUBLIC_POINTER_PHASE_TRACE:
        raise AssertionError(
            f"{label} public pointer phase trace mismatch: "
            f"expected={PUBLIC_POINTER_PHASE_TRACE}, observed={observed_trace}"
        )
    print(
        f"CAKE_PUBLIC_POINTER_PHASE label={label} world_size={world_size} "
        f"rank={rank} phases={list(observed_trace)} all_ranks_consistent=True",
        flush=True,
    )
    return observed_trace


def _run_reduction_eager_public_pointer_phase_probe(
    call: Callable[[], None],
    *,
    workspace_ptrs: torch.Tensor,
    world_size: int,
    rank: int,
    group: dist.ProcessGroup,
    moe_allreduce_out: torch.Tensor,
    allreduce_ref: torch.Tensor,
    residual_out: torch.Tensor,
    residual_ref: torch.Tensor,
    norm_out: torch.Tensor,
    norm_ref: torch.Tensor,
) -> tuple[int, ...]:
    return _run_eager_public_pointer_phase_probe(
        call,
        label="reduction/tp8/public_pointer_phase",
        workspace_ptrs=workspace_ptrs,
        world_size=world_size,
        rank=rank,
        group=group,
        output_checks=(
            ("moe_allreduce_out", moe_allreduce_out, allreduce_ref),
            ("residual_out", residual_out, residual_ref),
            ("norm_out", norm_out, norm_ref),
        ),
    )


def _run_mode(
    call: Callable[[], None],
    mode: str,
    group: dist.ProcessGroup,
    *,
    replay_count: int = 1,
    start_delay_seconds: float = 0.0,
) -> None:
    dist.barrier(group=group)
    if start_delay_seconds:
        time.sleep(start_delay_seconds)
    call()
    torch.cuda.synchronize()
    if mode == "eager":
        for _ in range(replay_count):
            call()
    elif mode == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        for _ in range(replay_count):
            graph.replay()
    else:  # pragma: no cover - the test matrix is fixed below.
        raise AssertionError(f"unknown execution mode {mode!r}")
    torch.cuda.synchronize()


def _rank_order_state_allreduce(
    local: torch.Tensor,
    dtype: torch.dtype,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    locals_by_rank = [
        torch.empty_like(local) for _ in range(dist.get_world_size(group))
    ]
    dist.all_gather(locals_by_rank, local, group=group)
    reduced = locals_by_rank[0]
    for peer_local in locals_by_rank[1:]:
        reduced = (reduced.float() + peer_local.float()).to(dtype)
    return reduced


def _reduction_worker(
    world_size: int,
    rank: int,
    dtype: torch.dtype,
    distributed_init_port: int,
) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{distributed_init_port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    group = dist.group.WORLD
    ipc_handles = None
    phase_probe_complete = world_size != 8
    try:
        dist.barrier(group=group)
        ipc_handles, workspace_tensor = (
            comm.trtllm_create_ipc_workspace_for_all_reduce_fusion(
                rank,
                world_size,
                MAX_TOKEN_NUM,
                HIDDEN_SIZE,
                group=group,
            )
        )

        arch = union.arch_for_capability(torch.cuda.get_device_capability(device))
        routes_hit: set[tuple] = set()
        for token_num, active_experts in _reduction_rows(arch, world_size, dtype):
            generator = torch.Generator(device=device).manual_seed(
                0xCA4E0000
                + world_size * 10000
                + rank * 100
                + token_num
                + (active_experts - ACTIVE_EXPERTS) * 1_000_000
            )
            expert_input = _bounded_rand(
                (active_experts, token_num, HIDDEN_SIZE),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            expert_scale = _bounded_rand(
                (active_experts, token_num),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            token_input = _bounded_rand(
                (token_num, HIDDEN_SIZE),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            residual_in = _bounded_rand(
                (token_num, HIDDEN_SIZE),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            rms_gamma = (
                _bounded_rand(
                    (HIDDEN_SIZE,),
                    dtype=dtype,
                    device=device,
                    generator=generator,
                    scale=0.125,
                )
                + 1
            ).contiguous()
            rms_eps = 1e-5

            local = torch.zeros_like(token_input)
            for expert in range(active_experts):
                contribution = (
                    expert_input[expert].float()
                    * expert_scale[expert].float().unsqueeze(-1)
                ).to(dtype)
                local = (local.float() + contribution.float()).to(dtype)
            local = (local.float() + token_input.float()).to(dtype)
            allreduce_ref = _rank_order_state_allreduce(local, dtype, group)
            allreduce_ref_f32 = allreduce_ref.float()
            residual_ref = (allreduce_ref_f32 + residual_in.float()).to(dtype)
            residual_ref_f32 = residual_ref.float()
            norm_ref = (
                residual_ref_f32
                * torch.rsqrt(
                    residual_ref_f32.square().mean(dim=-1, keepdim=True) + rms_eps
                )
                * rms_gamma.float()
            ).to(dtype)

            # Calls without the all-reduce output run the same kernels against
            # the loader-owned scratch tensor; the rows below cover its first
            # allocation (one token), reuse and growth up to the largest row,
            # in eager mode and under CUDA-graph capture.
            emit_allreduce_options = (
                (True, False)
                if (token_num, active_experts) in _NO_OUTPUT_ROWS
                else (True,)
            )
            for emit_allreduce in emit_allreduce_options:
                for launch_with_pdl in (False, True):
                    for mode in ("eager", "graph"):
                        moe_allreduce_out = (
                            torch.empty_like(residual_in) if emit_allreduce else None
                        )
                        residual_out = torch.empty_like(residual_in)
                        norm_out = torch.empty_like(residual_in)

                        def call() -> None:
                            comm.trtllm_moe_allreduce_fusion(
                                world_size=world_size,
                                world_rank=rank,
                                token_num=token_num,
                                hidden_dim=HIDDEN_SIZE,
                                workspace_ptrs=workspace_tensor,
                                launch_with_pdl=launch_with_pdl,
                                residual_in=residual_in,
                                rms_gamma=rms_gamma,
                                rms_eps=rms_eps,
                                scale_factor=1.0,
                                moe_reduction_device_num_experts=active_experts,
                                moe_reduction_scale_input=expert_scale,
                                moe_reduction_active_experts_token_input=expert_input,
                                moe_reduction_token_input=token_input,
                                layout_code=None,
                                moe_allreduce_out=moe_allreduce_out,
                                residual_out=residual_out,
                                norm_out=norm_out,
                                quant_out=None,
                                scale_out=None,
                                backend="cake",
                            )

                        if emit_allreduce and arch is not None:
                            routes_hit.add(
                                union.route_for(
                                    arch=arch,
                                    world_size=world_size,
                                    dtype_name=_DTYPE_NAME[dtype],
                                    launch_with_pdl=launch_with_pdl,
                                    token_num=token_num,
                                    active_experts=active_experts,
                                )[0]
                            )
                        case = (
                            f"reduction/tp{world_size}/{dtype}/tokens{token_num}/"
                            f"experts{active_experts}/"
                            f"pdl{int(launch_with_pdl)}/{mode}/"
                            f"allreduce_out{int(emit_allreduce)}"
                        )
                        if (
                            not phase_probe_complete
                            and (token_num, active_experts) == (1, ACTIVE_EXPERTS)
                            and emit_allreduce
                            and not launch_with_pdl
                            and mode == "eager"
                        ):
                            assert moe_allreduce_out is not None
                            _run_reduction_eager_public_pointer_phase_probe(
                                call,
                                workspace_ptrs=workspace_tensor,
                                world_size=world_size,
                                rank=rank,
                                group=group,
                                moe_allreduce_out=moe_allreduce_out,
                                allreduce_ref=allreduce_ref_f32,
                                residual_out=residual_out,
                                residual_ref=residual_ref,
                                norm_out=norm_out,
                                norm_ref=norm_ref,
                            )
                            phase_probe_complete = True
                        _run_mode(call, mode, group)
                        if moe_allreduce_out is not None:
                            _assert_distributed_close(
                                moe_allreduce_out,
                                allreduce_ref_f32,
                                label=f"{case}/moe_allreduce_out",
                                group=group,
                            )
                        _assert_distributed_close(
                            residual_out,
                            residual_ref,
                            label=f"{case}/residual_out",
                            group=group,
                        )
                        _assert_distributed_close(
                            norm_out,
                            norm_ref,
                            label=f"{case}/norm_out",
                            group=group,
                        )
        assert phase_probe_complete
        if arch is not None:
            # Every union route of this (architecture, world size, dtype) was launched.
            expected_routes = {
                key
                for key in union.ROUTES
                if key[:3] == (arch, world_size, _DTYPE_NAME[dtype])
            }
            assert routes_hit == expected_routes, (
                f"union routes not reached: {sorted(expected_routes - routes_hit)}; "
                f"unexpected: {sorted(routes_hit - expected_routes)}"
            )
        dist.barrier(group=group)
    finally:
        if ipc_handles is not None:
            comm.trtllm_destroy_ipc_workspace_for_all_reduce_fusion(
                ipc_handles, group=group
            )
        if dist.is_initialized():
            dist.destroy_process_group(group=group)


def _run_distributed(
    world_size: int,
    dtype: torch.dtype,
    worker: Callable[[int, int, torch.dtype, int], None],
) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"test requires {world_size} CUDA devices")
    unsupported = [
        index
        for index in range(world_size)
        if torch.cuda.get_device_capability(index) not in ((10, 0), (10, 3))
    ]
    if unsupported:
        pytest.skip(f"Cake MoE all-reduce requires SM100/SM103 devices: {unsupported=}")

    context = mp.get_context("spawn")
    distributed_init_port = _get_open_port()
    processes = [
        context.Process(
            target=worker,
            args=(world_size, rank, dtype, distributed_init_port),
            name=f"cake-moe-allreduce-rank-{rank}",
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + WORKER_TIMEOUT_SECONDS
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    timed_out = [process for process in processes if process.is_alive()]
    for process in timed_out:
        process.terminate()
    for process in timed_out:
        process.join(timeout=10)
    still_alive = [process for process in timed_out if process.is_alive()]
    for process in still_alive:
        process.kill()
    for process in still_alive:
        process.join(timeout=10)
    timed_out_names = {process.name for process in timed_out}
    failures = [
        (
            process.name,
            "timeout" if process.name in timed_out_names else process.exitcode,
        )
        for process in processes
        if process.exitcode != 0
    ]
    assert not failures, f"distributed Cake MoE all-reduce workers failed: {failures}"


_DISTRIBUTED_CASES = (
    (2, torch.float16),
    (2, torch.bfloat16),
    (4, torch.float16),
    (4, torch.bfloat16),
    (8, torch.float16),
    (8, torch.bfloat16),
)


@pytest.mark.parametrize(
    "world_size,dtype",
    gpu_cases(_DISTRIBUTED_CASES, index=0),
    ids=("tp2-fp16", "tp2-bf16", "tp4-fp16", "tp4-bf16", "tp8-fp16", "tp8-bf16"),
)
def test_cake_moe_reduction_correctness(world_size: int, dtype: torch.dtype) -> None:
    _run_distributed(world_size, dtype, _reduction_worker)
