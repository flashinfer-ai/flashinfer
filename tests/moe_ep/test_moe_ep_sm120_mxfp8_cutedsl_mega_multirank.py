"""SM120 MXFP8 x MXFP8 FlashInfer Split-MegaMoE integration tests.

Launched via torchrun (multi-rank) or directly with ``MEGA_NO_DIST=1`` (single-rank):
    MEGA_NO_DIST=1 pytest tests/moe_ep/test_moe_ep_sm120_mxfp8_cutedsl_mega_multirank.py -v
    torchrun --nproc_per_node=4 -m pytest tests/moe_ep/test_moe_ep_sm120_mxfp8_cutedsl_mega_multirank.py -v -m "gpu_resources and arch_sm120"
    torchrun --nproc_per_node=8 -m pytest tests/moe_ep/test_moe_ep_sm120_mxfp8_cutedsl_mega_multirank.py -v -m "gpu_resources and arch_sm120"

Uses the SM120 split CuTeDSL W8A8 backend (``flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl``)
with NCCL 2.30.7 symmetric memory (``p2p_direct`` same-NUMA, ``p2p_split`` cross-NUMA);
NVSHMEM is not required.
"""

from __future__ import annotations

import os

import pytest
import torch


def _require_sm120_w8a8_green_context() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from flashinfer.jit.cpp_ext import get_cuda_version

    if get_cuda_version().major < 13:
        pytest.skip("SM120 W8A8 Green Context tests require CUDA toolkit 13+")

    from cuda.bindings import driver

    required_fields = ("minSmPartitionSize", "smCoscheduledAlignment")
    if not all(hasattr(driver.CUdevSmResource, field) for field in required_fields):
        pytest.skip(
            "SM120 W8A8 Green Context tests require CUDA 13+ cuda-bindings "
            "with CUdevSmResource.minSmPartitionSize and smCoscheduledAlignment"
        )


def _make_problem(
    rank: int,
    world_size: int,
    *,
    tokens: int = 64,
    capacity: int = 256,
    hidden: int = 2048,
    intermediate: int = 1024,
    experts: int = 16,
    topk: int = 4,
    prequantized: bool = False,
    gate_up_clamp: float | None = None,
    seed_offset: int = 0,
):
    from flashinfer.moe_ep import MoEEpTensors, MoEWeightPack

    assert experts % world_size == 0
    local_experts = experts // world_size
    g_w = torch.Generator(device="cuda").manual_seed(13 + rank + seed_offset)
    g_x = torch.Generator(device="cuda").manual_seed(7 + rank + seed_offset)

    hidden_states = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g_x)
        * 0.125
    )
    scores = torch.randn(
        tokens, experts, dtype=torch.float32, device="cuda", generator=g_x
    )
    topk_weights, topk_ids = torch.topk(
        scores, topk, dim=-1, largest=True, sorted=False
    )
    topk_weights = torch.softmax(topk_weights, dim=-1).to(torch.float32)

    if prequantized:
        w13 = (
            torch.randn(
                local_experts,
                2 * intermediate,
                hidden,
                dtype=torch.float32,
                device="cuda",
                generator=g_w,
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        w2 = (
            torch.randn(
                local_experts,
                hidden,
                intermediate,
                dtype=torch.float32,
                device="cuda",
                generator=g_w,
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        w13_scale = torch.full(
            (local_experts, 2 * intermediate, hidden // 32),
            127,
            dtype=torch.uint8,
            device="cuda",
        ).view(torch.float8_e8m0fnu)
        w2_scale = torch.full(
            (local_experts, hidden, intermediate // 32),
            127,
            dtype=torch.uint8,
            device="cuda",
        ).view(torch.float8_e8m0fnu)
        weights = MoEWeightPack(w13, w2, w13_scale, w2_scale)
    else:
        w13 = (
            torch.randn(
                local_experts,
                2 * intermediate,
                hidden,
                dtype=torch.bfloat16,
                device="cuda",
                generator=g_w,
            )
            * 0.25
        )
        w2 = (
            torch.randn(
                local_experts,
                hidden,
                intermediate,
                dtype=torch.bfloat16,
                device="cuda",
                generator=g_w,
            )
            * 0.25
        )
        weights = MoEWeightPack(w13=w13, w2=w2)

    return dict(
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        topk=topk,
        tokens=tokens,
        capacity=capacity,
        gate_up_clamp=gate_up_clamp,
        weights=weights,
        inputs=MoEEpTensors(
            hidden_states=hidden_states,
            topk_ids=topk_ids.to(torch.int32),
            topk_weights=topk_weights,
        ),
    )


def _torch_reference(
    problem: dict, *, all_w13: torch.Tensor, all_w2: torch.Tensor
) -> torch.Tensor:
    """Reference BF16-precision SwiGLU MoE over canonical (E, 2*I, H) / (E, H, I) weights."""
    x = problem["inputs"].hidden_states.float()
    ids = problem["inputs"].topk_ids.long()
    w = problem["inputs"].topk_weights.float()
    inter = problem["intermediate"]
    clamp = problem["gate_up_clamp"]

    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        xt = x[t]
        for s in range(ids.shape[1]):
            e = int(ids[t, s].item())
            if e < 0:
                continue
            gate = torch.mv(all_w13[e, :inter].float(), xt)
            up = torch.mv(all_w13[e, inter:].float(), xt)
            if clamp is not None:
                gate = gate.clamp(max=clamp)
                up = up.clamp(min=-clamp, max=clamp)
            act = torch.nn.functional.silu(gate) * up * w[t, s]
            out[t] += torch.mv(all_w2[e].float(), act)
    return out


def _make_layer(
    rank: int, world_size: int, problem: dict, *, knobs: dict | None = None
):
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    return MoEEpLayer(
        bootstrap=BootstrapConfig(world_size=world_size, rank=rank),
        fleet_params=FleetParams(
            num_experts=problem["experts"],
            max_tokens_per_rank=problem["capacity"],
            token_hidden_size=problem["hidden"],
        ),
        weights=problem["weights"],
        backend=MegaConfig(
            megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=problem["intermediate"],
                top_k=problem["topk"],
                gate_up_clamp=problem["gate_up_clamp"],
                knobs=knobs,
            )
        ),
    )


def test_sm120_mxfp8_cutedsl_mega_kernel_is_registered() -> None:
    from flashinfer.moe_ep import Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    kernel = create_mega_kernel(
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(intermediate_size=128, top_k=2)
    )
    assert kernel.kernel_name() == "sm120_mxfp8_mxfp8_bf16_cutedsl"


@pytest.mark.arch_sm120
@pytest.mark.parametrize("prequantized", (False, True))
@pytest.mark.parametrize("gate_up_clamp", (None, 7.0))
def test_sm120_w8a8_single_rank_accuracy_and_graph_replay(
    prequantized: bool, gate_up_clamp: float | None
) -> None:
    _require_sm120_w8a8_green_context()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    problem = _make_problem(
        0,
        1,
        tokens=64,
        capacity=128,
        hidden=1024,
        intermediate=512,
        experts=8,
        topk=4,
        prequantized=prequantized,
        gate_up_clamp=gate_up_clamp,
    )
    layer = _make_layer(0, 1, problem)
    try:
        eager = layer(problem["inputs"]).clone()
        torch.cuda.synchronize()
        assert torch.isfinite(eager).all()

        ref = _torch_reference(
            problem,
            all_w13=problem["weights"].w13,
            all_w2=problem["weights"].w2,
        )
        rel_l2 = (eager.float() - ref).norm() / ref.norm().clamp_min(1e-6)
        assert rel_l2.item() < 0.08, f"rel_l2={rel_l2.item():.5f}"

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(problem["inputs"])
        for _ in range(4):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(eager, captured, atol=0.0, rtol=0.0)
    finally:
        layer.destroy()


@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4)
@pytest.mark.arch_sm120
def test_sm120_w8a8_four_rank_torch_oracle_and_graph_replay() -> None:
    _require_sm120_w8a8_green_context()
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 4:
        pytest.skip("requires exactly four ranks")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    problem = _make_problem(
        rank,
        world_size,
        tokens=64,
        capacity=128,
        hidden=2048,
        intermediate=1024,
        experts=16,
        topk=4,
        prequantized=False,
    )
    layer = _make_layer(rank, world_size, problem)
    try:
        eager0 = layer(problem["inputs"]).clone()
        eager1 = layer(problem["inputs"]).clone()
        torch.cuda.synchronize()
        dist.barrier()
        torch.testing.assert_close(eager0, eager1, atol=0.0, rtol=0.0)

        all_w13 = [torch.empty_like(problem["weights"].w13) for _ in range(world_size)]
        all_w2 = [torch.empty_like(problem["weights"].w2) for _ in range(world_size)]
        dist.all_gather(all_w13, problem["weights"].w13)
        dist.all_gather(all_w2, problem["weights"].w2)
        ref = _torch_reference(
            problem,
            all_w13=torch.cat(all_w13, dim=0),
            all_w2=torch.cat(all_w2, dim=0),
        )
        rel_l2 = (eager0.float() - ref).norm() / ref.norm().clamp_min(1e-6)
        assert rel_l2.item() < 0.08, f"rank {rank} rel_l2={rel_l2.item():.5f}"

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(problem["inputs"])
        dist.barrier()
        for _ in range(4):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(eager0, captured, atol=0.0, rtol=0.0)
    finally:
        layer.destroy()


@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
@pytest.mark.arch_sm120
@pytest.mark.parametrize(
    "hidden,intermediate,experts,topk,tokens,knobs",
    (
        (2048, 1024, 32, 4, 64, None),
        (
            2944,
            2048,
            32,
            4,
            512,
            {
                "k1_tile": (128, 128, 128),
                "k2_tile": (128, 64, 128),
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_tail_reclaim": True,
                "rank_local_combine": True,
            },
        ),
    ),
    ids=("ep8-decode-default", "ep8-h2944-prefill-m128-rlc"),
)
def test_sm120_w8a8_eight_rank_p2p_split_and_graph_replay(
    hidden: int,
    intermediate: int,
    experts: int,
    topk: int,
    tokens: int,
    knobs: dict | None,
) -> None:
    _require_sm120_w8a8_green_context()
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 8:
        pytest.skip("requires exactly eight ranks")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    problem = _make_problem(
        rank,
        world_size,
        tokens=tokens,
        capacity=tokens,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        topk=topk,
        prequantized=True,
    )
    layer = _make_layer(rank, world_size, problem, knobs=knobs)
    try:
        eager0 = layer(problem["inputs"]).clone()
        eager1 = layer(problem["inputs"]).clone()
        torch.cuda.synchronize()
        dist.barrier()
        torch.testing.assert_close(eager0, eager1, atol=0.0, rtol=0.0)

        all_w13 = [torch.empty_like(problem["weights"].w13) for _ in range(world_size)]
        all_w2 = [torch.empty_like(problem["weights"].w2) for _ in range(world_size)]
        dist.all_gather(all_w13, problem["weights"].w13)
        dist.all_gather(all_w2, problem["weights"].w2)
        ref = _torch_reference(
            problem,
            all_w13=torch.cat(all_w13, dim=0),
            all_w2=torch.cat(all_w2, dim=0),
        )
        rel_l2 = (eager0.float() - ref).norm() / ref.norm().clamp_min(1e-6)
        assert rel_l2.item() < 0.08, f"rank {rank} rel_l2={rel_l2.item():.5f}"

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(problem["inputs"])
        dist.barrier()
        for _ in range(4):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(eager0, captured, atol=0.0, rtol=0.0)
    finally:
        layer.destroy()
