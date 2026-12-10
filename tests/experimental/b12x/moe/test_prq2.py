"""PRQ2 compact storage and fused MoE checks against an independent oracle."""

from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.prq2 import pack_prq2_matrix

from tests.experimental.b12x.moe.prq2_validation import ieee_fp32_matmul  # noqa: F401


def raw_weights(e, n, k, group):
    generator = torch.Generator().manual_seed(151)
    seeds = torch.randint(65536, (e, n, k // 8), generator=generator).to(torch.uint16)
    # Include signed zero, subnormal scales, and both signs of normal scales.
    values = torch.tensor(
        [0.0, -0.0, 2**-9, -(2**-9), 0.03125, -0.03125, 0.0625, -0.0625]
    )
    indices = torch.randint(len(values), (e, n, k // group), generator=generator)
    scales = values[indices].to(torch.float8_e4m3fn)
    return seeds, scales


def decode(seeds, scales, group):
    words = (seeds.long() * 1664525 + 1013904223) & 0xFFFFFFFF
    shifts = torch.arange(8, device=seeds.device) * 4
    indices = ((words[..., None] >> shifts) & 15).flatten(-2)
    values = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=seeds.device,
    )
    return values[indices] * scales.float().repeat_interleave(group, dim=-1)


@pytest.mark.parametrize("group", [16, 32, 64, 128])
def test_compact_storage_preserves_seeds_and_signed_scales(group):
    e, n, k = 3, 128, 256
    seeds, scales = raw_weights(e, n, k, group)
    packed, metadata = pack_prq2_matrix(seeds, scales, group_size=group)
    restored = (
        packed.reshape(e, k // 16, n // 16, 8, 2)
        .transpose(-2, -1)
        .reshape(e, k // 16, n)
        .permute(0, 2, 1)
        .contiguous()
        .view(torch.uint16)
    )
    restored_scales = (
        metadata.reshape(e, k // group, n // 16, 8, 2)
        .transpose(-2, -1)
        .reshape(e, k // group, n)
        .permute(0, 2, 1)
    )
    assert torch.equal(restored, seeds)
    assert torch.equal(restored_scales, scales.view(torch.uint8))
    assert packed.numel() * 4 + metadata.numel() == seeds.numel() * 2 + scales.numel()
    assert (
        packed.untyped_storage().nbytes() + metadata.untyped_storage().nbytes()
        == seeds.numel() * 2 + scales.numel()
    )
    # A zero seed is a valid, nonzero codeword, never padding.
    assert (
        decode(
            torch.zeros((1, 1, 16), dtype=torch.uint16),
            torch.ones((1, 1, 1), dtype=torch.float8_e4m3fn),
            128,
        )
        .abs()
        .sum()
        > 0
    )


def test_compact_storage_accepts_an_odd_storage_offset():
    """A contiguous uint16 seed view at an odd element offset packs like its copy."""
    e, n, k = 2, 128, 256
    seeds, scales = raw_weights(e, n, k, 128)
    backing = torch.empty(seeds.numel() + 1, dtype=torch.uint16)
    view = backing[1:].view(seeds.shape)
    view.copy_(seeds)
    assert view.is_contiguous() and view.storage_offset() == 1
    packed, metadata = pack_prq2_matrix(view, scales, group_size=128)
    expected = pack_prq2_matrix(seeds, scales, group_size=128)
    assert torch.equal(packed, expected[0]) and torch.equal(metadata, expected[1])


def test_invalid_layout_and_scales_fail_before_execution():
    seeds, scales = raw_weights(2, 128, 256, 128)
    with pytest.raises(ValueError, match="scale group"):
        pack_prq2_matrix(seeds, scales, group_size=24)
    with pytest.raises(ValueError, match="divisible"):
        pack_prq2_matrix(seeds[:, :127], scales[:, :127], group_size=128)
    invalid = scales.view(torch.uint8).clone()
    invalid[0, 0, 0] = 127
    with pytest.raises(ValueError, match="finite"):
        pack_prq2_matrix(seeds, invalid.view(torch.float8_e4m3fn), group_size=128)


def test_gated_a16_rejects_wrong_fc1_dtypes_before_reordering():
    """Gated A16 reorders FC1 rows through int16/uint8 views: int32 seeds with
    H/8 columns, or scales of another dtype or shape, must fail before that."""
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe._shared.kernels.w4a16.prq2 import prepare_prq2_moe_weights

    device = require_b12x()
    e, h, i = 2, 256, 128
    up_seed, up_scale = [x.to(device) for x in raw_weights(e, 2 * i, h, 128)]
    down_seed, down_scale = [x.to(device) for x in raw_weights(e, h, i, 128)]
    up_seed, down_seed = up_seed.view(torch.uint8), down_seed.view(torch.uint8)
    wide = torch.zeros((e, 2 * i, h // 8), dtype=torch.int32, device=device)
    kwargs = dict(
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        activation="silu",
        group_size=128,
        activation_mode="a16",
    )
    with pytest.raises(ValueError, match="seeds must be"):
        prepare_prq2_moe_weights(wide, up_scale, down_seed, down_scale, **kwargs)
    for bad in (
        up_scale.view(torch.uint8),
        up_scale.view(torch.int8),
        up_scale.view(torch.float8_e5m2),
        up_scale[:, :, :1].contiguous(),
    ):
        with pytest.raises(ValueError, match="scales must be"):
            prepare_prq2_moe_weights(up_seed, bad, down_seed, down_scale, **kwargs)
    prepare_prq2_moe_weights(up_seed, up_scale, down_seed, down_scale, **kwargs)


@pytest.mark.parametrize("mode,activation", [("a16", "silu"), ("a4", "relu2")])
def test_uint8_seeds_at_any_address_or_stride_prepare_like_aligned_ones(
    mode, activation
):
    """Seed bytes at an odd address or with a transposed stride get one dense,
    aligned copy and give the planes of aligned contiguous seeds."""
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe._shared.kernels.w4a16.prq2 import prepare_prq2_moe_weights

    device = require_b12x()
    e, h, i = 2, 256, 128
    rows = 2 * i if activation == "silu" else i
    up_seed, up_scale = [x.to(device) for x in raw_weights(e, rows, h, 128)]
    down_seed, down_scale = [x.to(device) for x in raw_weights(e, h, i, 128)]
    up_seed, down_seed = up_seed.view(torch.uint8), down_seed.view(torch.uint8)

    def prepare(up, down):
        prepared = prepare_prq2_moe_weights(
            up,
            up_scale,
            down,
            down_scale,
            hidden_size=h,
            intermediate_size=i,
            num_experts=e,
            activation=activation,
            activation_mode=mode,
        )
        return prepared.w13, prepared.w13_scale, prepared.w2, prepared.w2_scale

    def odd(seeds):
        backing = torch.empty(seeds.numel() + 1, dtype=torch.uint8, device=device)
        backing[1:].copy_(seeds.flatten())
        return backing[1:].view(seeds.shape)

    def transposed(seeds):
        return seeds.transpose(1, 2).contiguous().transpose(1, 2)

    expected = prepare(up_seed, down_seed)
    for view in (odd, transposed):
        actual = prepare(view(up_seed), view(down_seed))
        assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.parametrize("group", [16, 32, 64, 128])
@pytest.mark.parametrize("tokens", [1, 4, 17])
@pytest.mark.usefixtures("ieee_fp32_matmul")
def test_fused_prq2_relu2_routes(group, tokens):
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe._shared.kernels.w4a16.prq2 import prepare_prq2_moe_weights
    from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
    from b12x.moe._shared.kernels.w4a16.kernel import run_w4a16_moe

    device = require_b12x()
    e, h, i, topk = 4, 256, 384, 2
    up_seed, up_scale = [x.to(device) for x in raw_weights(e, i, h, group)]
    down_seed, down_scale = [x.to(device) for x in raw_weights(e, h, i, group)]
    prepared = prepare_prq2_moe_weights(
        up_seed.view(torch.uint8),
        up_scale,
        down_seed.view(torch.uint8),
        down_scale,
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        activation="relu2",
        group_size=group,
    )
    buffers = make_w4a16_packed_buffers(
        prepared, m=tokens, topk=topk, dtype=torch.bfloat16, device=device
    )
    up = decode(up_seed, up_scale, group)
    down = decode(down_seed, down_scale, group)
    x = (torch.randn(tokens, h, device=device) * 0.125).bfloat16()
    ids = torch.randint(e, (tokens, topk), device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn(tokens, topk, device=device), -1)

    def run():
        return run_w4a16_moe(
            x,
            prepared,
            weights,
            ids,
            activation="relu2",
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
        )

    def check():
        expected = torch.zeros(tokens, h, device=device)
        for token in range(tokens):
            for route in range(topk):
                expert = int(ids[token, route])
                hidden = (x[token].float() @ up[expert].T).bfloat16().float()
                hidden = hidden.relu().square().bfloat16().float()
                expected[token] += (hidden @ down[expert].T) * weights[token, route]
        actual = run().float()
        delta = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
        assert torch.isfinite(actual).all()
        assert delta < 0.015, f"relative L2={delta.item()}"
        torch.testing.assert_close(
            actual, expected, rtol=0.03, atol=float(expected.abs().max()) * 0.01
        )

    check()
    ids.copy_((ids + 1) % e)
    weights.copy_(weights.flip(-1))
    x.mul_(0.5)
    check()
