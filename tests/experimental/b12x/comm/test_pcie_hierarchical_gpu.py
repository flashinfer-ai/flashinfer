from __future__ import annotations

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x.comm.pcie.pcie_hierarchical import PCIeHierarchicalAllReduce
from b12x.comm.pcie import _owner_preparation as preparation
from b12x.preparation import PreparationSession
from tests.comm.test_helpers.distributed import file_rendezvous


pytestmark = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_HIERARCHICAL_TEST") != "1",
    reason=("set B12X_RUN_PCIE_HIERARCHICAL_TEST=1 to run hierarchical GPU tests"),
)

WORLD_SIZE = int(os.getenv("B12X_PCIE_HIERARCHICAL_TEST_WORLD_SIZE", "12"))


def _expected(elements: int, world_size: int, device: torch.device) -> torch.Tensor:
    base = torch.arange(elements, device=device, dtype=torch.float32) / 1024.0
    values = [
        (base + float(source_rank)).to(torch.bfloat16).float()
        for source_rank in range(world_size)
    ]
    return torch.stack(values).sum(dim=0).to(torch.bfloat16)


def _worker(rank: int, world_size: int, init_method: str, mode: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    os.environ["B12X_PCIE_HIERARCHICAL_DOUBLE_BUFFER"] = str(int(mode == "double"))
    os.environ["B12X_PCIE_HIERARCHICAL_DEFERRED_CONSUMPTION"] = str(
        int(mode == "deferred")
    )
    os.environ["B12X_PCIE_HIERARCHICAL_BF16X2"] = "1"
    os.environ["B12X_PCIE_HIERARCHICAL_BF16X2_MAX_ELEMENTS"] = "7168"
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    # NCCL peer mappings must coexist with the bounded-degree communicator.
    bootstrap = torch.zeros(7168, device=device, dtype=torch.bfloat16)
    dist.all_reduce(bootstrap)
    torch.cuda.synchronize(device)
    runtime = PCIeHierarchicalAllReduce(
        exchange_group=dist.group.WORLD,
        device=device,
        max_elements=43008,
    )
    session = PreparationSession(device=device, autotune=False, compile_workers=1)

    def prepare(inp, out):
        query = preparation.query_from_runtime(runtime, call={"inp": inp, "out": out})
        plan = preparation.plan(query, runtime=runtime)
        session.prepare(
            (
                plan.request(
                    name=f"hierarchical_{inp.numel()}",
                    prepare_call=lambda state: preparation.prepared_call(
                        state, inp=inp, out=out
                    ),
                ),
            )
        )
        return plan

    try:
        # Odd/even BF16x2 tails and the scalar path above the vector threshold.
        for elements in (1, 3583, 7168, 7169, 43008, 3583):
            base = torch.arange(elements, device=device, dtype=torch.float32) / 1024.0
            inp = (base + float(rank)).to(torch.bfloat16)
            out = torch.empty_like(inp)
            output_address = out.data_ptr()
            plan = prepare(inp, out)
            with session.capture():
                actual = runtime.all_reduce(inp, out=out, plan=plan)
            torch.cuda.synchronize(device)
            assert actual is out
            assert out.data_ptr() == output_address
            assert bool(torch.isfinite(out).all())
            assert bool(torch.count_nonzero(out))
            torch.testing.assert_close(
                out,
                _expected(elements, world_size, device),
                rtol=0,
                atol=0,
            )

        graph_input = torch.full(
            (3584,), float(rank) + 0.25, device=device, dtype=torch.bfloat16
        )
        graph_output = torch.empty_like(graph_input)
        graph_input_address = graph_input.data_ptr()
        graph_output_address = graph_output.data_ptr()
        plan = prepare(graph_input, graph_output)
        graph = torch.cuda.CUDAGraph()
        dist.barrier()
        with session.capture(), torch.cuda.graph(graph):
            runtime.all_reduce(graph_input, out=graph_output, plan=plan)
        for step in range(16):
            graph_input.fill_(float(rank) + 0.25 + float(step))
            graph_output.fill_(float("nan"))
            dist.barrier()
            with session.capture():
                for _ in range(32):
                    graph.replay()
            torch.cuda.synchronize(device)
            expected_value = sum(
                float(source_rank) + 0.25 + float(step)
                for source_rank in range(world_size)
            )
            expected = torch.full_like(graph_output, expected_value)
            torch.testing.assert_close(graph_output, expected, rtol=0, atol=0)
            assert graph_input.data_ptr() == graph_input_address
            assert graph_output.data_ptr() == graph_output_address
        graph.reset()
    finally:
        session.close()
        runtime.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ("baseline", "double", "deferred"))
def test_pcie_hierarchical_eager_and_graph_correctness(mode: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip(
            f"need {WORLD_SIZE} CUDA devices, found {torch.cuda.device_count()}"
        )
    with file_rendezvous() as init_method:
        mp.spawn(
            _worker,
            args=(WORLD_SIZE, init_method, mode),
            nprocs=WORLD_SIZE,
            join=True,
        )
