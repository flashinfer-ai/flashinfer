"""P3 (NRV3) G128 storage and dense A16/A4 execution through the packed API.

P3 stores one 12-bit seed per K4, packed 8 seeds in 3 int32 per K32
(b12x._lib.nrv_codec.pack_p3_seeds; 96 bytes per row and K256). Each seed gives
the low 16 bits of the NRV2 LCG word (4 E2M1 nibbles, LSB first); two seeds
join with PRMT 0x5410 into one K8 word. A signed E4M3 scale covers each K128.

GPU cases skip on CPU. Byte counts and the seed extraction: test_nrv3_ledger.py.
"""

import pytest
import torch

from b12x._lib.nrv_codec import E2M1_VALUES, P3, decode, expand_words, pack_p3_seeds

from .test_nrv2 import (
    _assert_close,
    _device,
    _fp4_scale_offsets,
    _quantized_activation_reference,
)


def _weights(n, k, *, all_scales=False):
    """All 4096 seeds cycled over [N, K/4]; signed G128 scales."""
    seeds = (torch.arange(n * (k // 4)) % 4096).reshape(n, k // 4)
    index = torch.arange(n * (k // 128)).reshape(n, k // 128)
    if all_scales:
        raw = ((index % 127) | (((index // 127) % 2) << 7)).to(torch.uint8)
        scales = raw.view(torch.float8_e4m3fn)
    else:
        scales = torch.where(index % 2 == 0, 0.03125, -0.0625).to(torch.float8_e4m3fn)
    packed = pack_p3_seeds(seeds)  # int32 [N, 3K/32]
    words = expand_words(P3, packed)
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    reference = (
        torch.tensor(E2M1_VALUES)[codes] * scales.float().repeat_interleave(128, dim=1)
    ).bfloat16()
    return packed, scales, reference


def test_nrv3_oracle_matches_codec_reference():
    packed, scales, reference = _weights(16, 4096)
    assert packed.shape == (16, 384) and packed.dtype == torch.int32
    assert torch.equal(reference, decode(P3, packed, scales, 128).bfloat16())


def _query(recipe, m, n, k, mode="a16"):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    return BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode=mode,
        codegen={},
    )


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 5376, 4096),
        (8, 5376, 4096),
        (1, 4096, 5376),
        (8, 4096, 5376),
        (1, 34816, 5120),
        (8, 34816, 5120),
        (1, 5120, 17408),
        (8, 5120, 17408),
        (1, 264, 256),
        (1, 136, 768),
        (4096, 5376, 4096),
    ],
)
def test_nrv3_a16_dispatch_reuses_nrv2_choice(m, n, k):
    from b12x.gemm.blockscaled._tuning import _a16_default_config, _validate_config
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    config = _a16_default_config(_query("nrv3", m, n, k), device)
    assert config == _a16_default_config(_query("nrv2", m, n, k), device)
    assert config.tile_k in (128, 256)
    _validate_config(_query("nrv3", m, n, k), config, device)


def test_nrv3_a16_rejects_tile_k64(monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        TUNING,
        BlockscaledConfig,
        _validate_config,
    )
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    query = _query("nrv3", 16, 256, 768)
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._tuning._codegen_snapshot", lambda: query.codegen
    )
    # 3 * 64 / 8 = 24 seed bytes per row is not a 16-byte TMA row.
    for tile_m in (16, 8):
        config = BlockscaledConfig(
            mode="a16", tile_m=tile_m, tile_n=64, tile_k=64, split_k=1
        )
        with pytest.raises(ValueError, match="geometry"):
            _validate_config(query, config, device)
    assert all(
        c.tile_k != 64 for _, c in TUNING.choices(query, device) if c.mode == "a16"
    )


@pytest.mark.parametrize(
    "mode,scaled,valid",
    [
        ("quantized", True, True),
        ("quantized", False, False),
        ("a16", False, True),
        # The A16 child of a quantized regime plan keeps the scale and ignores it.
        ("a16", True, True),
        ("auto", True, False),
    ],
)
def test_nrv3_w2a4_precision_contract(mode, scaled, valid, monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        TUNING,
        BlockscaledQuery,
        _default_config,
        _validate_config,
        _validate_query,
    )
    from b12x.preparation import DeviceIdentity

    query = BlockscaledQuery(
        recipe="nrv3",
        num_tokens=1,
        in_features=256,
        padded_in_features=256,
        out_features=128,
        activation_mode=mode,
        activation_scale_available=scaled,
        global_scale_kind="none",
        codegen={},
    )
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._tuning._codegen_snapshot", lambda: query.codegen
    )
    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")

    def validate():
        _validate_query(query, device)
        selected = _default_config(query, device)
        _validate_config(query, selected, device)
        return selected

    if valid:
        assert validate().mode == mode
        assert {config.mode for _, config in TUNING.choices(query, device)} == {mode}
    else:
        with pytest.raises(ValueError):
            validate()


@pytest.mark.parametrize(
    "tile_m,tile_n,tile_k",
    [(16, 128, 256), (16, 64, 128), (8, 64, 128), (8, 64, 256), (1, 4, 256)],
)
def test_nrv3_storage_and_every_seed_matches_oracle(tile_m, tile_n, tile_k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # These dimensions cover all 4096 seeds and every finite signed scale byte.
    n, k = 1024, 1024
    packed, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(
        packed.to(device).view(torch.uint8), scales.to(device), recipe="nrv3"
    )
    assert weight.codec == "nrv3" and weight.values.shape == (n, 3 * k // 8)
    restored = (
        weight.values.cpu()
        .view(n // 128, k // 256, 128, 96)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.int32)
        .reshape_as(packed)
    )
    assert torch.equal(restored, packed)
    restored_scales = weight.metadata.cpu().permute(1, 0, 2).contiguous()
    assert torch.equal(restored_scales.reshape(n, k // 128), scales.view(torch.uint8))
    assert weight.values.numel() + weight.metadata.numel() == (
        P3.seed_bytes(k) * n + scales.numel()
    )
    source = torch.eye(k, dtype=torch.bfloat16, device=device)
    with prepared(
        source,
        weight,
        activation_mode="a16",
        override=blockscaled.BlockscaledConfig(
            mode="a16", tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, split_k=1
        ),
    ) as plan:
        actual = blockscaled.mm(source, weight, plan=plan)
    torch.testing.assert_close(actual, reference.T.to(device), rtol=0, atol=0)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 5376, 4096),
        (8, 5376, 4096),
        (8, 4096, 5376),
        (1, 264, 256),
        (8, 136, 768),
        # Dense decode runs in A16 at every decode size.
        (32, 5376, 4096),
        (128, 5376, 4096),
        (32, 5120, 17408),
        (128, 5120, 17408),
    ],
)
def test_nrv3_a16_default_dispatch_matches_reference(m, n, k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    packed, scales, reference = _weights(n, k)
    weight = blockscaled.pack_weight(
        packed.to(device).view(torch.uint8), scales.to(device), recipe="nrv3"
    )
    generator = torch.Generator(device=device).manual_seed(911 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    with prepared(source, weight, activation_mode="a16") as plan:
        actual = blockscaled.mm(source, weight, plan=plan)
    expected = (source.float() @ reference.to(device).float().T).bfloat16()
    _assert_close(actual, expected)


def _expanded_nrv3_fp4(packed, scales):
    """Build a full NVFP4 comparison operand only inside the numerical test."""
    n = packed.shape[0]
    k = packed.shape[1] * 32 // 3
    raw = scales.view(torch.uint8).to(torch.int64)
    words = expand_words(P3, packed)
    words ^= (raw >> 7).repeat_interleave(16, dim=1) * 0x88888888
    payload = ((words[..., None] >> (8 * torch.arange(4))) & 255).to(torch.uint8)
    payload = payload.reshape(n, k // 2)
    metadata = torch.zeros(
        ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512, dtype=torch.uint8
    )
    metadata[_fp4_scale_offsets(n, k, "cpu")] = (
        (raw & 127).to(torch.uint8).repeat_interleave(8, dim=1)
    )
    return payload, metadata


@pytest.mark.parametrize(
    "m,n,k,gain",
    [
        (1, 128, 256, 1.0),
        (1, 136, 768, 2.0),
        (32, 5376, 4096, 1.0),
        (64, 4096, 5376, 1.0),
        (128, 128, 512, 1.0),
        (4096, 128, 256, 1.0),
    ],
)
def test_nrv3_w2a4_matches_quantized_reference_and_nvfp4(m, n, k, gain):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    packed, scales, reference = _weights(n, k)
    payload, expanded_scales = _expanded_nrv3_fp4(packed, scales)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    activation_scale = torch.full_like(unit, gain)
    compact = blockscaled.pack_weight(
        packed.to(device).view(torch.uint8), scales.to(device), recipe="nrv3"
    )
    expanded = blockscaled.pack_weight(
        payload.to(device),
        expanded_scales.to(device),
        global_scale=unit,
        recipe="nvfp4",
    )
    generator = torch.Generator(device=device).manual_seed(317 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(
        activation_mode="quantized", activation_global_scale=activation_scale
    )
    with prepared(source, expanded, **options) as nvfp4_plan:
        control = blockscaled.mm(
            source, expanded, plan=nvfp4_plan, activation_global_scale=activation_scale
        )
    with prepared(source, compact, **options) as plan:
        assert plan.selection.config.mode == "quantized"
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        assert state.dense.lowering.weight_codec == "nrv3"
        actual = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=activation_scale
        )
        expected = _quantized_activation_reference(
            state, source, activation_scale, reference.to(device)
        )
        _assert_close(actual, expected)
        _assert_close(actual, control)


def test_nrv3_w2a4_every_seed_and_signed_scale_matches_exact_oracle():
    """Every seed and finite signed scale, without activation quantization loss."""
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 1024, 1024
    packed, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(
        packed.to(device).view(torch.uint8), scales.to(device), recipe="nrv3"
    )
    # Six quantizes exactly to E2M1 with an exact unit SF16 scale.
    source = torch.eye(k, dtype=torch.bfloat16, device=device) * 6
    unit = torch.ones(1, dtype=torch.float32, device=device)
    with prepared(
        source,
        weight,
        activation_mode="quantized",
        activation_global_scale=unit,
    ) as plan:
        assert plan.selection.config.mode == "quantized"
        actual = blockscaled.mm(source, weight, plan=plan, activation_global_scale=unit)
    expected = (reference.T.to(device).float() * 6).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
