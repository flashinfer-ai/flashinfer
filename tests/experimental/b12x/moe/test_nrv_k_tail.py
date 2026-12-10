"""NRV2 MoE K tail in the fused W4A16 loop: G128 FC2 rows with I % 128 == 64 (a
partial last G128 group, scales [E,H,ceil(I/128)]).

The A4 planes are linear in K, so the tail needs no storage change. The fused
loop reads the half last K128 tile as one K64 slice (A4) or with zero activations
past K (A16 on the A4 planes). The micro, dynamic and staged kernels read whole
G128 groups; the planner keeps this shape in the fused loop. H stays % 128 (it
is also the FC2 N of the 128-wide A4 tiles).
"""

from __future__ import annotations

import pytest
import torch

from tests.experimental.b12x.moe.test_nrv2_a4_fused import _nvfp4

_VALUES = (0.0, -0.0, 2**-9, -(2**-9), 0.03125, -0.03125, 0.0625, -0.0625)


def _raw_weights(e, n, k, group, seed):
    generator = torch.Generator().manual_seed(seed)
    seeds = torch.randint(65536, (e, n, k // 8), generator=generator).to(torch.uint16)
    groups = (k + group - 1) // group
    indices = torch.randint(len(_VALUES), (e, n, groups), generator=generator)
    return seeds, torch.tensor(_VALUES)[indices].to(torch.float8_e4m3fn)


def _decode(seeds, scales, group):
    from tests.experimental.b12x.moe.test_nrv2 import decode

    if seeds.dtype == torch.uint8:  # seed bytes -> uint16 seeds
        seeds = seeds.contiguous().view(torch.uint16)
    k = seeds.shape[-1] * 8
    unit = torch.ones(*seeds.shape[:-1], k // 64, device=seeds.device)
    codes = decode(seeds, unit.to(torch.float8_e4m3fn), 64)
    return codes * scales.float().repeat_interleave(group, dim=-1)[..., :k]


def _run(activation, tokens, *, h, i, w2_group, a4, block=8):
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
    from b12x.moe._shared.kernels.w4a16.kernel import run_w4a16_moe
    from b12x.moe._shared.kernels.w4a16.nrv2 import prepare_nrv2_moe_weights

    device = require_b12x()
    e, topk = 4, 2
    gated = activation != "relu2"
    rows13 = 2 * i if gated else i
    up_seed, up_scale = [x.to(device) for x in _raw_weights(e, rows13, h, 128, 151)]
    down_seed, down_scale = [x.to(device) for x in _raw_weights(e, h, i, w2_group, 152)]
    prepared = prepare_nrv2_moe_weights(
        up_seed.view(torch.uint8),
        up_scale,
        down_seed.view(torch.uint8),
        down_scale,
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        activation=activation,
        group_size=128,
        activation_mode="a4",
        w2_group_size=w2_group,
    )
    buffers = make_w4a16_packed_buffers(
        prepared,
        m=tokens,
        topk=topk,
        dtype=torch.bfloat16,
        device=device,
        block_size_m=block,
    )
    generator = torch.Generator(device=device).manual_seed(5)
    x = (torch.randn(tokens, h, device=device, generator=generator) * 0.125).bfloat16()
    ids = torch.randint(
        e, (tokens, topk), device=device, dtype=torch.int32, generator=generator
    )
    weights = torch.softmax(
        torch.randn(tokens, topk, device=device, generator=generator), -1
    )
    actual = run_w4a16_moe(
        x,
        prepared,
        weights,
        ids,
        activation=activation,
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        prefill_sum_accum=buffers.prefill_sum_accum,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        fast_math=False,
        route_mode="packed",
        nrv2_a4=a4,
        route_block_size_m=block,
    ).float()

    up = _decode(up_seed, up_scale, 128)
    down = _decode(down_seed, down_scale, w2_group)
    source = _nvfp4(x) if a4 else x.float()
    expected = torch.zeros(tokens, h, device=device)
    for token in range(tokens):
        for route in range(topk):
            expert = int(ids[token, route])
            hidden = (source[token].double() @ up[expert].double().T).float()
            if gated:  # NRV2 FC1 rows are up-first: [up, gate]
                gate = hidden[i:]
                if activation == "gelu_tanh":
                    act = (
                        torch.nn.functional.gelu(gate, approximate="tanh") * hidden[:i]
                    )
                else:
                    act = gate * torch.sigmoid(gate) * hidden[:i]
            else:
                act = hidden.relu().square()
            act = act.bfloat16().float()
            if a4:  # the A4 phases quantize the BF16 activation
                act = _nvfp4(act)
            expected[token] += (
                act.double() @ down[expert].double().T
            ).float() * weights[token, route]
    delta = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
    assert torch.isfinite(actual).all()
    assert delta < 0.01, f"relative L2={delta.item()}"
    torch.testing.assert_close(
        actual, expected, rtol=0.03, atol=float(expected.abs().max()) * 0.02
    )


@pytest.mark.parametrize("a4", [True, False], ids=["a4", "a16"])
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("tokens", [2, 17, 64])
def test_fc2_g128_intermediate_tail(a4, activation, tokens):
    """G128 FC2 rows at I % 128 == 64 (I 192 as Gemma 4 I 704)."""
    _run(activation, tokens, h=256, i=192, w2_group=128, a4=a4)


@pytest.mark.parametrize("tokens", [17, 40])
def test_m16_route_blocks(tokens):
    _run("gelu_tanh", tokens, h=256, i=192, w2_group=128, a4=True, block=16)


@pytest.mark.parametrize("activation", ["gelu_tanh", "silu"])
def test_gemma4_g128_fc2_at_i_704_public_api(activation):
    """Gemma 4 routed shape (E128, H2816, I704) with G128 FC2 rows through the public
    API: the A16 route of a hybrid plan (N <= 128; covers N 1, which the direct
    run_w4a16_moe harness above does not drive) and the A4 plan (fused loop)."""
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe import fused_moe as moe
    from tests.experimental.b12x.moe.test_nrv2_hybrid import _assert_bf16_bound, _plan
    from tests.experimental.b12x.moe.test_nrv2_hybrid import _run as _run_api

    device = require_b12x()
    e, h, i, topk = 128, 2816, 704, 8
    up_seed, up_scale = _raw_weights(e, 2 * i, h, 128, 704)
    down_seed, down_scale = _raw_weights(e, h, i, 128, 705)
    weights = moe.NRV2Weights(
        w13_seeds=up_seed.to(device).view(torch.uint8),
        w13_scales=up_scale.to(device),
        w2_seeds=down_seed.to(device).view(torch.uint8),
        w2_scales=down_scale.to(device),
    )
    hybrid = moe.prepare_weights(
        plan=_plan(128, geometry=(e, h, i), nonlinearity=activation), weights=weights
    )
    a4 = moe.prepare_weights(
        plan=_plan(0, geometry=(e, h, i), nonlinearity=activation), weights=weights
    )
    gen = torch.Generator().manual_seed(706)

    def reference(x, ids, route_weights, quantized):
        out = torch.zeros(x.shape, dtype=torch.float32, device=device)
        source = _nvfp4(x.float()) if quantized else x.float()
        for expert in ids.unique().tolist():
            # One expert at a time (the full decoded weights would take ~6 GB).
            up = _decode(weights.w13_seeds[expert], weights.w13_scales[expert], 128)
            down = _decode(weights.w2_seeds[expert], weights.w2_scales[expert], 128)
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            hidden = (source[rows].double() @ up.double().T).float()
            if not quantized:
                hidden = hidden.bfloat16().float()
            gate = hidden[:, i:]
            g = (
                torch.nn.functional.gelu(gate, approximate="tanh")
                if activation == "gelu_tanh"
                else torch.nn.functional.silu(gate)
            )
            act = (
                (g.bfloat16().float() * hidden[:, :i])
                if not quantized
                else _nvfp4((g * hidden[:, :i]).bfloat16().float())
            )
            y = (act.double() @ down.double().T).float()
            out.index_add_(0, rows, y * route_weights[rows, slots, None].float())
        return out

    for tokens in (1, 8, 32, 128):
        x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        )
        ids = ids.to(device=device, dtype=torch.int32)
        route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
            device
        )
        plan, actual = _run_api(hybrid, x, ids, route_weights)
        assert plan.query.quant_mode == "w4a16"
        _assert_bf16_bound(actual, reference(x, ids, route_weights, False))
        plan4, actual4 = _run_api(a4, x, ids, route_weights)
        assert plan4.query.quant_mode == "nvfp4"
        expected4 = reference(x, ids, route_weights, True)
        delta = (actual4.float() - expected4).norm() / expected4.norm()
        assert torch.isfinite(actual4).all()
        assert delta < 0.01, f"A4 relative L2={delta.item()} at N={tokens}"


def test_planner_keeps_tails_in_the_fused_loop():
    from types import SimpleNamespace

    from b12x.moe.fused_moe._tuning import _nrv_fused_only

    base = dict(
        source_format="nrv2", quant_mode="nvfp4", w4a16_scale_format="nrv2_r128"
    )
    assert _nrv_fused_only(
        SimpleNamespace(**base, hidden_size=2816, intermediate_size=704)
    )
    assert not _nrv_fused_only(
        SimpleNamespace(**base, hidden_size=2816, intermediate_size=768)
    )
    assert not _nrv_fused_only(
        SimpleNamespace(
            **{**base, "w4a16_scale_format": "nrv2_r128_w2g64"},
            hidden_size=2816,
            intermediate_size=704,
        )
    )


def _plan_weights(h, i, w2_group):
    from b12x.moe import fused_moe as moe

    return moe.plan_weights(
        source=moe.PackedSource(
            format="nrv2",
            nrv2_group_size=128,
            w13_layout="w13",
            nrv2_w2_group_size=w2_group,
        ),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity="gelu_tanh",
            io_dtype=torch.bfloat16,
            a16_max_tokens=8,
        ),
        geometry=moe.MoEGeometry(num_experts=4, hidden_size=h, intermediate_size=i),
    )


def test_hidden_tail_fails_at_plan_time():
    """H % 128 == 64 needs an FC2 N tail (H is the FC2 N of the 128-wide A4 tiles)."""
    with pytest.raises(ValueError, match="H divisible by 128"):
        _plan_weights(192, 256, None)


def test_g128_intermediate_tail_capacity_fails_at_plan_time():
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe import fused_moe as moe

    device = require_b12x()
    h, i, e = 256, 192, 4
    up_seed, up_scale = _raw_weights(e, 2 * i, h, 128, 151)
    down_seed, down_scale = _raw_weights(e, h, i, 128, 152)
    weights = moe.NRV2Weights(
        w13_seeds=up_seed.to(device).view(torch.uint8),
        w13_scales=up_scale.to(device),
        w2_seeds=down_seed.to(device).view(torch.uint8),
        w2_scales=down_scale.to(device),
    )
    experts = moe.prepare_weights(plan=_plan_weights(h, i, None), weights=weights)
    routing = moe.RoutingSpec(deterministic_output=True)
    moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=1024, top_k=2),
        routing=routing,
    )
    with pytest.raises(ValueError, match="at most 1024 tokens"):
        moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=2048, top_k=2),
            routing=routing,
        )


def test_g128_fc2_admits_i_64_but_g64_keeps_i_128():
    """I = 64 with G128 FC2 (one partial group, fused loop) is admitted; FC2 G64 keeps
    I >= 128 (its G64 and G128 scales would have the same single group)."""
    _plan_weights(256, 64, None)
    with pytest.raises(ValueError, match="I >= 128"):
        _plan_weights(256, 64, 64)
