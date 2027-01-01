"""Compare the cuDNN-backed BF16 rollout with an independent dense reference."""

import pytest

from flashinfer.batch_invariant.fp_interface import exact

from ._megamoe_bi_helpers import (
    assert_bits as _assert_bits,
    require_cuda as _require_cuda,
)

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("weight_before_fc2", (False, True))
@pytest.mark.parametrize("clamp", (1.25, -1.25, -0.0))
@pytest.mark.parametrize("hidden,intermediate", [(224, 256), (96, 128)])
def test_whole_kernel_matches_independent_dense_reference(
    weight_before_fc2, clamp, hidden, intermediate, monkeypatch
):
    _require_cuda()
    import torch

    from flashinfer import moe_ep
    from flashinfer.moe_ep.backends.mega.kernel.sm100.bf16_bf16_bf16_cutedsl.weights import (
        preprocess_mega_weights,
    )
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        compute_megamoe_reference_bf16,
    )

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    experts, topk, tokens = 4, 3, 17
    generator = torch.Generator(device="cuda").manual_seed(184)
    x = torch.randn(
        tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    w13 = (
        torch.randn(
            experts,
            2 * intermediate,
            hidden,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.05
    )
    w2 = (
        torch.randn(
            experts,
            hidden,
            intermediate,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.05
    )
    weights = torch.rand(tokens, topk, device="cuda", generator=generator)
    ids = (
        torch.tensor([0, 1, 2], device="cuda", dtype=torch.int64)
        .expand(tokens, topk)
        .contiguous()
    )
    source = moe_ep.MoEWeightPack(w13=w13, w2=w2)
    transformed = preprocess_mega_weights(
        source,
        intermediate_size=intermediate,
        hidden_size=hidden,
    )
    # The dense reference has independent gather/scatter, a 1-CTA GEMM and
    # scalar SwiGLU. Clamp bounds its exponent away from subnormal outputs,
    # where that older reference's non-FTZ exponential would be a different atom.
    partials = (
        compute_megamoe_reference_bf16(
            input_activation=x.unsqueeze(0),
            input_topk_idx=ids.unsqueeze(0),
            input_topk_weights=weights.unsqueeze(0),
            fc1_weight=transformed[0][0].unsqueeze(0),
            fc2_weight=transformed[1][0].unsqueeze(0),
            ref_compute_graph="deepgemm" if weight_before_fc2 else "transformers",
            gate_up_clamp=abs(clamp),
            apply_routing_weights_before_fc2=weight_before_fc2,
        )[0]
        .cpu()
        .float()
        .tolist()
    )
    weight_values = weights.cpu().tolist()
    expected = []
    for token in range(tokens):
        for column in range(hidden):
            value = 0.0
            for slot in range(topk):
                term = partials[token][slot][column]
                value = (
                    exact.add(value, term)
                    if weight_before_fc2
                    else exact.fma(term, weight_values[token][slot], value)
                )
            expected.append(exact.to_format(value, exact.BF16))
    expected = torch.tensor(expected, dtype=torch.bfloat16, device="cuda").view(
        tokens, hidden
    )
    config = moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=intermediate,
        top_k=topk,
        batch_invariant=True,
        gate_up_clamp=clamp,
        apply_routing_weights_before_fc2=weight_before_fc2,
    )
    layer = moe_ep.MoEEpMegaLayer(
        bootstrap=moe_ep.BootstrapConfig(rank=0, world_size=1, auto_bootstrap=False),
        fleet_params=moe_ep.FleetParams(
            num_experts=experts, max_tokens_per_rank=129, token_hidden_size=hidden
        ),
        weights=source,
        backend=moe_ep.MegaConfig(config),
    )
    try:
        output = layer.forward(moe_ep.MoEEpTensors(x, ids, weights))
        _assert_bits(output, expected, "independent dense-reference whole kernel")
    finally:
        layer.destroy()
