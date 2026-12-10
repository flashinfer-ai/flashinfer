"""Generic (not packed) M1 micro MoE against an FP64 NVFP4 reference.

The input holds exact E2M1 midpoints: each 16-value block has the E4M3 scale
15/256 (mantissa 1.875) and values 1.25, 2.5 and 5 times that scale. NVFP4
rounds them to even (1, 2, 4). A rounded reciprocal of that scale moves them
up (1.5, 3, 6); the micro input and intermediate quantizers must divide.
"""

import pytest
import torch

_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_SCALE = 15 / 256
# (experts, hidden, intermediate, top-k): not a tuned packed-micro M1 geometry.
_GEOMETRY = (8, 512, 256, 4)


def _nvfp4(values):
    """Per-16 E4M3 scale amax / 6 (global scale 1), E2M1 codes with ties to even."""
    blocks = values.double().reshape(-1, 16)
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).float().clamp(max=448)
    scale = scale.to(torch.float8_e4m3fn).double()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    mag = (blocks / safe).abs()
    t = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    idx = (
        (mag > t[0]).long()
        + (mag >= t[1]).long()
        + (mag > t[2]).long()
        + (mag >= t[3]).long()
        + (mag > t[4]).long()
        + (mag >= t[5]).long()
        + (mag > t[6]).long()
    )
    codes = torch.tensor(_GRID, device=values.device, dtype=torch.float64)[idx]
    return (codes * torch.sign(blocks) * scale).reshape(values.shape)


def _midpoint_input(h, device):
    generator = torch.Generator(device="cpu").manual_seed(5)
    blocks = (torch.rand(h // 16, 16, generator=generator) * 2 - 1) * 4.5 * _SCALE
    blocks[:, 0] = 6 * _SCALE  # block amax: the E4M3 scale is exactly 15/256
    for column, multiple in ((3, 1.25), (7, 2.5), (11, 5.0), (13, -5.0)):
        blocks[:, column] = multiple * _SCALE
    signs = torch.where(torch.rand(h // 16, 1, generator=generator) < 0.5, -1.0, 1.0)
    return (blocks * signs).reshape(1, h).bfloat16().to(device)


@pytest.mark.parametrize("activation", ["relu2", "silu"])
@pytest.mark.parametrize("source", ["nvfp4", "nrv2"])
def test_m1_micro_rounds_midpoints_to_even(source, activation):
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall, require_prepared
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.test_nrv2 import decode
    from tests.experimental.b12x.moe.test_nrv2_gated import _expand, _raw_projection
    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    device = require_b12x()
    e, h, i, topk = _GEOMETRY
    gated = activation != "relu2"
    generator = torch.Generator(device=device).manual_seed(151)
    s13, c13 = _raw_projection(e, 2 * i if gated else i, h, device, generator)
    s2, c2 = _raw_projection(e, h, i, device, generator)
    one = torch.ones(1, dtype=torch.float32, device=device)
    if source == "nvfp4":
        (w13, w13_sf), (w2, w2_sf) = _expand(s13, c13), _expand(s2, c2)
        weights = moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=w13_sf,
            w2_block_scales=w2_sf,
            w13_global_scales=one.expand(e).contiguous(),
            w2_global_scales=one.expand(e).contiguous(),
            input_scale=one,
            intermediate_scale=one,
            immutable_input_scales=True,
        )
        packed = moe.PackedSource(format="modelopt_nvfp4")
    else:
        weights = moe.NRV2Weights(s13.view(torch.uint8), c13, s2.view(torch.uint8), c2)
        packed = moe.PackedSource(format="nrv2", nrv2_group_size=128)
    experts = moe.prepare_weights(
        plan=moe.plan_weights(
            source=packed,
            activation=moe.ActivationSpec(
                mode="a4",
                nonlinearity=activation,
                io_dtype=torch.bfloat16,
                a16_max_tokens=0,
            ),
            geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
        ),
        weights=weights,
    )
    x = _midpoint_input(h, device)
    ids = torch.tensor([[1, 6, 3, 4]], dtype=torch.int32, device=device)
    probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32, device=device)

    xq = _nvfp4(x.float())[0]
    reference = torch.zeros(h, dtype=torch.float64, device=device)
    for r in range(topk):
        expert = int(ids[0, r])
        hidden = (xq @ decode(s13[expert], c13[expert], 128).double().T).float()
        if gated:
            act = hidden[i:] * torch.sigmoid(hidden[i:]) * hidden[:i]
        else:
            act = hidden.relu().square()
        act = _nvfp4(act.bfloat16().float()[None])[0]
        reference += (act @ decode(s2[expert], c2[expert], 128).double().T) * float(
            probs[0, r]
        )
    reference = reference.float()[None]

    output = torch.empty_like(x)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        declaration = moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=1, top_k=topk),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=False),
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
                a=x, topk_ids=ids, topk_weights=probs, output=output, scratch=scratch
            )
            return PreparedCall(
                run=binding.run, output=output, owners=(scratch, binding)
            )

        request = declaration.request(
            name=f"micro-m1-{source}-{activation}", prepare_call=primer
        )
        session.prepare((request,))
        state = require_prepared(request.plan, "moe.decode")
        assert state.config.to_dict()["backend"] == "micro"
        call = primer(state)
        call.run()
        torch.cuda.synchronize()

    actual = output.float()
    assert torch.isfinite(actual).all() and actual.abs().max() > 0
    rel = float((actual - reference).norm() / reference.norm())
    max_abs = float((actual - reference).abs().max())
    # Staged NVFP4 meets this reference at relL2 ~0.0023 and max_abs <= 0.5 x bound.
    assert rel < 0.01 and max_abs <= _bf16_output_bound(reference), (rel, max_abs)
