"""SM121 dispatch and graph coverage for materialized W4A8 MX prefill."""

import pytest
import torch

from benchmarks.experimental.b12x.benchmark_ds4_moe import make_synthetic_mxfp4_moe


@pytest.mark.parametrize(
    "trellis_bits,expected_m", [(0, 128), (2, 64), (3, 64), (4, 64)]
)
def test_sm121_w4a8_m128_dispatch(monkeypatch, trellis_bits, expected_m) -> None:
    """Only standard packed MXFP4 can use M128 compute on a 128-row routing tile."""
    from b12x.moe.fused_moe import _impl

    # Inspect the actual phase kernels before compilation or any device access.
    monkeypatch.setattr(_impl, "_current_compute_capability", lambda: (12, 1))
    monkeypatch.setattr(_impl, "_DYNAMIC_KERNEL_CACHE", {})
    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(_impl, "b12x_compile", lambda launch, *a, **kw: launch._kernel)
    kernel, _ = _impl._get_dynamic_kernel(
        E=256,
        m=4096,
        k=2048,
        n=512,
        num_topk=8,
        max_rows=4096,
        topk_ids_dtype=torch.int32,
        fast_math=True,
        mac_override=1,
        quant_mode="w4a8_mx",
        w4a8_repacked=True,
        share_input_across_experts=True,
        trellis_bits=trellis_bits,
        planned_tile_m=128,
    )
    for phase in (kernel.materialized_phase1_kernel, kernel.materialized_phase2_kernel):
        assert phase.source_tile_m == 128
        assert phase.trellis_bits == trellis_bits
        assert phase.tile_m == expected_m


def test_sm121_w4a8_m128_graph_changes_routes(monkeypatch) -> None:
    """Compare both tail sizes and complete 128-row tasks to the torch oracle."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121 required")
    from b12x.moe import fused_moe
    from b12x.moe._shared.kernels.dynamic import MoEDynamicKernelBackend
    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx
    from b12x.moe.fused_moe._impl import clear_tp_moe_caches
    from b12x.testing.reference.helpers import (
        make_tp_moe_fp4_binding,
        prepare_tp_moe_fp4_experts,
    )

    monkeypatch.setenv("B12X_DYNAMIC_TILE_MN", "128x128")
    clear_tp_moe_caches()

    # A 128-row routing tile can still run two M64 compute chunks.
    # Check the constructed kernels as well as the plan and oracle.
    tiles = set()
    original_init = MoEDynamicKernelBackend.__init__

    def observe_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        tiles.add(
            (
                self.materialized_phase1_kernel.tile_m,
                self.materialized_phase2_kernel.tile_m,
            )
        )

    monkeypatch.setattr(MoEDynamicKernelBackend, "__init__", observe_init)
    generator = torch.Generator(device="cuda").manual_seed(41)
    experts, hidden, intermediate, top_k = 256, 2048, 512, 8
    tokens = 4096
    device = torch.device("cuda")
    weights = make_synthetic_mxfp4_moe(
        experts, hidden, intermediate, seed=41, device=device
    )
    cases = []
    for skew in (False, True):
        x = torch.randn(
            tokens, hidden, device=device, dtype=torch.bfloat16, generator=generator
        )
        scores = torch.randn(tokens, experts, device=device, generator=generator)
        if skew:
            # Mix empty experts, full tiles, and tails on either side of 32 and 64.
            scores[:, 180:] = -torch.inf
            scores[:, :4] += 4
        logits, ids = scores.topk(top_k)
        probs = logits.softmax(-1)
        ids = ids.int()
        ref = moe_reference_w4a8_mx(
            x.float(),
            weights["w13_fp4"],
            weights["w13_mx"],
            None,
            weights["alphas"],
            weights["w2_fp4"],
            weights["w2_mx"],
            None,
            weights["alphas"],
            ids,
            probs,
            experts,
            hidden,
            intermediate,
            activation="silu",
        )
        cases.append((x, ids, probs, ref))
    prepared = prepare_tp_moe_fp4_experts(
        a=x,
        w1_fp4=weights["w13_fp4"],
        w1_blockscale=weights["w13_mx"],
        w2_fp4=weights["w2_fp4"],
        w2_blockscale=weights["w2_mx"],
        a1_gscale=weights["input_scale"],
        a2_gscale=weights["input_scale"],
        w1_alphas=weights["alphas"],
        w2_alphas=weights["alphas"],
        quant_mode="w4a8_mx",
    )
    x, ids, probs = (t.clone() for t in cases[0][:3])
    output = torch.empty_like(x)
    with make_tp_moe_fp4_binding(
        a=x,
        experts=prepared,
        topk_ids=ids,
        topk_weights=probs,
        output=output,
        input_scales_static=True,
        quant_mode="w4a8_mx",
    ) as binding:
        assert binding.plan.prepared.state.config.dynamic_tile_m == 128
        fused_moe.run(binding=binding)
        assert tiles == {(128, 128)}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_moe.run(binding=binding)
        for new_x, new_ids, new_probs, ref in [*cases, cases[0]]:
            x.copy_(new_x)
            ids.copy_(new_ids)
            probs.copy_(new_probs)
            output.fill_(float("nan"))
            graph.replay()
            actual = output.float()
            assert actual.isfinite().all()
            assert (
                torch.nn.functional.cosine_similarity(
                    actual.flatten(), ref.float().flatten(), dim=0
                )
                > 0.998
            )
            assert (actual - ref.float()).norm() / ref.float().norm() < 0.05
        del graph
