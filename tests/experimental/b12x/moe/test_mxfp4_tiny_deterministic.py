"""Fixed-order split-K reduction for the MXFP4 tiny decode plan."""

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.reference import moe_reference_w4a16_fp4_e8m0_k32
from b12x.preparation import PreparationSession, PreparedCall, require_prepared
from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts, require_b12x


@pytest.mark.parametrize(
    "m,k,n", [(1, 512, 128), (2, 2048, 512), (3, 2048, 352), (4, 2048, 384)]
)
def test_mxfp4_tiny_deterministic(monkeypatch, m, k, n):
    device = require_b12x()
    monkeypatch.delenv("B12X_W4A8_TINY_DECODE", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", raising=False)
    e = topk = 8
    rng = torch.Generator(device=device).manual_seed(415)

    def packed(shape):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device=device, generator=rng
        )

    w1, w2 = packed((e, 2 * n, k // 2)), packed((e, k, n // 2))
    s1 = torch.full((e, 2 * n, k // 32), 122, dtype=torch.uint8, device=device)
    s2 = torch.full((e, k, n // 32), 122, dtype=torch.uint8, device=device)
    unit = torch.ones(e, device=device)
    x = torch.randn(m, k, device=device, generator=rng).bfloat16()
    dtype = torch.int64 if m == 4 else torch.int32
    ids = torch.arange(topk, dtype=dtype, device=device).repeat(m, 1)
    probs = torch.rand(m, topk, device=device, generator=rng).softmax(-1)
    changed = ids.roll(2, 1)
    changed[0, 0] = -1
    if m > 1:
        changed[-1] = 1 << 32 if m == 4 else e

    # Preparation repacks the weights in place.
    def reference(routes):
        valid = (routes >= 0) & (routes < e)
        return moe_reference_w4a16_fp4_e8m0_k32(
            x.float(),
            w1,
            s1,
            unit,
            w2,
            s2,
            unit,
            routes.masked_fill(~valid, 0),
            probs.masked_fill(~valid, 0),
            e,
            k,
            n,
            w13_layout="w13",
        )

    initial = reference(ids)
    masked = reference(changed)
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=unit,
        w1_fp4=w1,
        w1_blockscale=s1,
        w1_alphas=unit,
        a2_gscale=unit,
        w2_fp4=w2,
        w2_blockscale=s2,
        w2_alphas=unit,
        quant_mode="w4a8_mx",
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
    )
    output = torch.empty_like(x)
    sizes = []
    # Alternate modes without clearing program caches.
    for deterministic in (None, True, False):
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            declaration = moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=m, top_k=topk),
                routing=moe.RoutingSpec(deterministic_output=deterministic),
                override=moe.MoeDecodeConfig(
                    backend="micro", route_planner="internal", max_active_clusters=None
                ),
            )

            def primer(state):
                scratch = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=device)
                    for spec in state.scratch.scratch_specs()
                )
                binding = state.bind(
                    a=x,
                    topk_ids=ids,
                    topk_weights=probs,
                    output=output,
                    scratch=scratch,
                )
                return PreparedCall(
                    run=binding.run, output=output, owners=(scratch, binding)
                )

            request = declaration.request(name="tiny", prepare_call=primer)
            session.prepare((request,))
            state = require_prepared(request.plan, "moe.decode")
            plan = state.scratch.launch_plan
            assert plan.implementation == "micro"
            assert plan.deterministic_output == bool(deterministic)
            sizes.append(sum(spec.nbytes for spec in state.scratch.scratch_specs()))
            call = primer(state)
            call.run()
            rel = (output.float() - initial).norm() / initial.norm()
            assert rel < (0.003 if deterministic else 0.02), rel
            if not deterministic:
                continue
            eager = output.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call.run()
            graph.replay()
            assert torch.equal(eager, output)
            ids.copy_(changed)
            graph.replay()
            gold = output.clone()
            assert (gold.float() - masked).norm() / masked.norm() < 0.003
            if m > 1:
                assert gold[-1].count_nonzero() == 0
            for _ in range(8):
                output.fill_(37)
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
                assert torch.equal(output, gold)
            ids.fill_(-1)
            graph.replay()
            assert output.count_nonzero() == 0
            ids.copy_(torch.arange(topk, device=device).expand_as(ids))
    assert sizes[1] > sizes[0]
    assert sizes[2] == sizes[0]
