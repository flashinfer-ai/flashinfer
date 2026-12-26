"""moe.ep_moe: two-rank expert-parallel partials must sum to the full fused
MoE output (the strongest single consistency check across both moe ops), and
a captured binding must observe changed routes on replay.

Curated from b12x tests/test_ep_moe_api.py; scratch-sizing and contract
validation unit tests stay in the b12x repo.
"""

from __future__ import annotations
from types import SimpleNamespace

import torch

from b12x.moe import ep_moe
from b12x.preparation import PreparedCall, PreparationSession

from b12x.testing.reference.helpers import run_tp_moe_fp4
from ..conftest import require_b12x
from .test_fused_moe import make_modelopt_weights, prepare_experts


def _run_ep_rank(
    *,
    a: torch.Tensor,
    experts,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
):
    prepared_map = ep_moe.prepare_expert_map(
        expert_map,
        local_num_experts=experts.num_experts,
        global_num_experts=int(expert_map.numel()),
        device=a.device,
    )
    output = torch.empty_like(a)
    caps = ep_moe.Caps(
        max_tokens=int(a.shape[0]),
        num_topk=int(topk_ids.shape[1]),
        global_num_experts=int(expert_map.numel()),
        device=a.device,
        weight_plan=experts.plan,
    )
    declaration = ep_moe.plan(
        caps,
        expert_map=prepared_map,
        invocation=ep_moe.invocation_from_tensors(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            expert_map=prepared_map,
        ),
    )
    scratch = {}

    def prepare_call(state):
        spec = state.layout.scratch_specs()[0]
        scratch["value"] = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        bound = state.bind(
            scratch=scratch["value"],
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
        )
        return PreparedCall(run=lambda: state.run(bound))

    session = PreparationSession(device=a.device, autotune=False, compile_workers=2)
    session.prepare(
        (
            declaration.request(
                name=f"ep-{prepared_map.tensor.data_ptr()}",
                prepare_call=prepare_call,
            ),
        )
    )
    plan = declaration
    binding = ep_moe.bind(
        plan,
        scratch=scratch["value"],
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
    )
    return ep_moe.run(binding=binding), binding


def test_ep_rank_partials_sum_to_full_fused_moe() -> None:
    require_b12x()
    torch.manual_seed(20260630)

    global_e, hidden_size, intermediate_size = 7, 128, 128
    m, topk = 24, 3
    a = (torch.randn(m, hidden_size, device="cuda") * 0.25).to(torch.bfloat16)
    weights = make_modelopt_weights(
        experts=global_e, hidden_size=hidden_size, intermediate_size=intermediate_size
    )
    topk_ids = torch.randint(0, global_e, (m, topk), dtype=torch.int32, device="cuda")
    topk_weights = torch.softmax(torch.randn(m, topk, device="cuda"), dim=-1)

    global_experts = prepare_experts(a, weights, torch.arange(global_e))
    expected = run_tp_moe_fp4(
        a=a,
        experts=global_experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=torch.empty_like(a),
        quant_mode="w4a16",
    )

    partials = []
    for rank in range(2):
        global_ids = torch.arange(rank, global_e, 2)
        local_experts = prepare_experts(a, weights, global_ids)
        expert_map = torch.full((global_e,), -1, dtype=torch.int32, device="cuda")
        expert_map[global_ids.to(device="cuda")] = torch.arange(
            global_ids.numel(), dtype=torch.int32, device="cuda"
        )
        partial, _ = _run_ep_rank(
            a=a,
            experts=local_experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )
        partials.append(partial.clone())

    actual = partials[0] + partials[1]
    torch.cuda.synchronize()
    assert int(torch.count_nonzero(expected).item()) > 0
    assert int(torch.count_nonzero(actual).item()) > 0
    cosine = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    )
    assert float(cosine.item()) > 0.999
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)


def test_binding_replays_with_changed_routes_under_cuda_graph() -> None:
    require_b12x()
    torch.manual_seed(20260631)

    global_e, hidden_size, intermediate_size = 4, 128, 128
    m, topk = 8, 2
    a = (torch.randn(m, hidden_size, device="cuda") * 0.25).to(torch.bfloat16)
    weights = make_modelopt_weights(
        experts=global_e, hidden_size=hidden_size, intermediate_size=intermediate_size
    )
    global_ids = torch.tensor([0, 2])
    experts = prepare_experts(a, weights, global_ids)
    expert_map = torch.tensor([0, -1, 1, -1], dtype=torch.int32, device="cuda")
    topk_ids = (
        torch.tensor([[1, 3]], dtype=torch.int64, device="cuda")
        .expand(m, -1)
        .contiguous()
    )
    topk_weights = torch.full((m, topk), 0.5, dtype=torch.float32, device="cuda")

    nonlocal_output, binding = _run_ep_rank(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        expert_map=expert_map,
    )
    torch.cuda.synchronize()
    # No local expert routed -> partial must be exactly zero.
    assert int(torch.count_nonzero(nonlocal_output).item()) == 0

    topk_ids.copy_(
        torch.tensor([[0, 1]], dtype=torch.int64, device="cuda").expand(m, -1)
    )
    binding.run()  # resolve all route-pack/GEMM variants before capture
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        binding.run()

    # Replay must observe route changes staged after capture.
    topk_ids.copy_(
        torch.tensor([[2, 3]], dtype=torch.int64, device="cuda").expand(m, -1)
    )
    graph.replay()
    torch.cuda.synchronize()
    replayed = binding.output.clone()
    binding.run()
    torch.cuda.synchronize()

    torch.testing.assert_close(replayed, binding.output, rtol=0, atol=0)


def test_bound_ep_run_narrows_int64_route_ids_with_a_range_check(monkeypatch) -> None:
    """Prepared EP decode (int64 ids, <= 8 tokens) narrows the ids into its int32
    workspace. An id outside [0, global experts), such as 1 << 32, is clamped to
    -1 or the global expert count (both rejected) instead of wrapping to global
    expert 0 (owned by this rank)."""
    require_b12x()
    import b12x.moe.ep_moe._impl as ep_impl
    import b12x.moe._shared.kernels.w4a16.kernel as w4a16_kernel

    seen = {}

    def fake_run_w4a16_moe(a, prepared, topk_weights, topk_ids, **kwargs):
        seen["ids"] = topk_ids
        return kwargs["output"]

    # Only the route-id handling of the bound runner is under test.
    monkeypatch.setattr(ep_impl, "_prepared_payload_for_runtime", lambda *a, **k: 1)
    monkeypatch.setattr(w4a16_kernel, "run_w4a16_moe", fake_run_w4a16_moe)
    expert_map = ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1], dtype=torch.int32, device="cuda"),
        local_num_experts=2,
        global_num_experts=4,
    )
    m, topk, hidden = 4, 2, 128
    topk_ids = torch.tensor(
        [[2, 1 << 32], [0, -3], [(1 << 40) + 1, 4], [3, 1]],
        dtype=torch.int64,
        device="cuda",
    )
    empty = torch.empty(0, device="cuda")
    binding = ep_impl.EPMoEFP4Binding(
        a=torch.zeros(m, hidden, dtype=torch.bfloat16, device="cuda"),
        experts=SimpleNamespace(
            source_format="modelopt_nvfp4", activation="silu", w13_layout="w13"
        ),
        topk_weights=torch.full((m, topk), 0.5, device="cuda"),
        topk_ids=topk_ids,
        expert_map=expert_map,
        output=torch.zeros(m, hidden, dtype=torch.bfloat16, device="cuda"),
        max_tokens=m,
        num_topk=topk,
        apply_router_weight_on_input=False,
        fast_math=True,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        intermediate_cache13=empty,
        intermediate_cache2=empty,
        fc1_c_tmp=empty,
        fc2_c_tmp=empty,
        packed_route_indices=empty,
        block_expert_ids=empty,
        packed_route_count=empty,
        expert_offsets=empty,
        expert_counts=empty,
        route_ids_i32=torch.full((16,), 7, dtype=torch.int32, device="cuda"),
        route_ids_i64=torch.full((16,), 7, dtype=torch.int64, device="cuda"),
        fused_launch=object(),
        plan=object(),
    )
    ep_impl._run_bound_ep_moe(binding)
    torch.cuda.synchronize()
    # The narrowing uses only the prepared scratch views: no allocation per run.
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    ep_impl._run_bound_ep_moe(binding)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations

    assert seen["ids"].dtype == torch.int32
    assert seen["ids"].data_ptr() == binding.route_ids_i32.data_ptr()
    assert seen["ids"].tolist() == [[2, 4], [0, -1], [4, 4], [3, 1]]
