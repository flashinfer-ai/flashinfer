"""Dense PRQ G32/G16 (P1, P2, P3): codec, scale index models, A16 and A4 execution.

A G32 or G16 weight has one signed E4M3 scale per 32 or 16 weights. The packed
metadata is [K/128, N, 128/G] bytes (codec "<family>_g32" / "<family>_g16").
The A16 decode path (SIMT GEMV at M1, A16 GEMM above) reads one scale byte per
group. The A4 path gives each K16 block its own SFB byte (G32 repeats each
byte twice) and folds the sign of each group into its E2M1 words.

The CPU cases check the codec table and model the three kernel scale index
formulas against the reference layout. GPU cases skip without SM120/SM121.
"""

import importlib.util
import os
from pathlib import Path
import sys

import pytest
import torch

from b12x._lib.prq_codec import P2, P3, decode, expand_words, p1_active, pack_p3_seeds
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

from .test_prq2 import (
    _assert_close,
    _device,
    _fp4_scale_offsets,
    _quantized_activation_reference,
)

FAMILIES = ("prq2", "prq1", "prq3")
GROUPS = (32, 16)
CASES = [(family, group) for family in FAMILIES for group in GROUPS]
CASE_IDS = [f"{family}_g{group}" for family, group in CASES]


def _block_codec_module():
    path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/_lib/quant/block_codec.py"
    )
    spec = importlib.util.spec_from_file_location("prq_small_block_codec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _name(family, group):
    """Dense codec name of a weight packed with the default P1 codebook: P1 names
    always carry it (dual32, or the test override B12X_PRQ1_PRNG)."""
    book = os.environ.get("B12X_PRQ1_PRNG", "dual32")
    name = f"{family}_g{group}"
    return name if family != "prq1" else f"{name}_{book}"


def _codec(family):
    return {"prq2": P2, "prq1": p1_active(), "prq3": P3}[family]


def _scales(n, k, group, *, all_scales=False):
    index = torch.arange(n * (k // group)).reshape(n, k // group)
    if all_scales:
        raw = ((index % 127) | (((index // 127) % 2) << 7)).to(torch.uint8)
        return raw.view(torch.float8_e4m3fn)
    # Neighbouring groups differ in magnitude and sign.
    values = torch.tensor([0.03125, -0.0625, 0.125, -0.015625])
    return values[index % 4].to(torch.float8_e4m3fn)


def _weights(family, n, k, group, *, all_scales=False):
    """Seeds cycled over every seed value, signed G32/G16 scales, BF16 reference."""
    if family == "prq3":
        seeds = pack_p3_seeds((torch.arange(n * (k // 4)) % 4096).reshape(n, k // 4))
    else:
        per_seed = 8 if family == "prq2" else 16
        seeds = (torch.arange(n * (k // per_seed)) % 65536).reshape(n, k // per_seed)
        seeds = seeds.to(torch.uint16)
    scales = _scales(n, k, group, all_scales=all_scales)
    if n * k <= 1 << 22:
        # Small exact cases: the independent full-width scalar decoder.
        reference = decode(_codec(family), seeds, scales, group).bfloat16()
    else:
        # Model shapes: the vectorized expander (checked against the scalar
        # decoder by test_oracle_matches_expanded_words).
        words = expand_words(_codec(family), seeds)
        codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )
        reference = (
            lut[codes] * scales.float().repeat_interleave(group, dim=1)
        ).bfloat16()
    return seeds, scales, reference


def _metadata(scales, group):
    """Reference packed layout [K/128, N, 128/G] (pack_weight must match it)."""
    n, groups = scales.shape
    return (
        scales.view(torch.uint8)
        .reshape(n, groups * group // 128, 128 // group)
        .permute(1, 0, 2)
        .contiguous()
    )


# CPU: codec table and index models.


def test_codec_table_keeps_g128_and_packs_one_byte_per_scale():
    module = _block_codec_module()
    seed_bytes = {"prq2": 64, "prq1": 32, "prq3": 96}
    for family in FAMILIES:
        g128 = module.PRQ_DENSE_CODECS[family]
        assert (g128.block_weights, g128.payload_bytes, g128.base_bytes) == (
            256,
            seed_bytes[family],
            2,
        )
        assert module.prq_scale_unit(family) == (256, 2)
        assert module.prq_metadata_shape(family, 8, 512) == (2, 8, 2)
        for group in (16, 32, 64, 256):
            name = module.prq_codec_name(family, group)
            assert name == f"{family}_g{group}"
            codec = module.PRQ_DENSE_CODECS[name]
            assert (codec.payload_bytes, codec.base_bytes) == (
                seed_bytes[family],
                256 // group,
            )
            assert module.prq_family(name) == family
            assert module.prq_group_size(name) == group
            unit_k = 256 if group == 256 else 128
            assert module.prq_scale_unit(name) == (unit_k, unit_k // group)
            assert module.prq_metadata_shape(name, 8, 512) == (
                512 // unit_k,
                8,
                unit_k // group,
            )
            if group == 256:
                with pytest.raises(ValueError, match="divisible"):
                    module.prq_metadata_shape(name, 8, 320)
            else:
                assert module.prq_metadata_shape(name, 8, 320) == (8 * (320 // group),)
    assert module.dense_block_codec("prq2") == module.PRQ_DENSE_CODECS["prq2"]
    with pytest.raises(ValueError):
        module.prq_codec_name("prq2", 8)
    with pytest.raises(ValueError, match="unsupported"):
        module.block_codec("prq2_g32")


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
def test_oracle_matches_expanded_words(family, group):
    n, k = 8, 512
    seeds, scales, reference = _weights(family, n, k, group)
    words = expand_words(_codec(family), seeds)
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    expected = lut[codes] * scales.float().repeat_interleave(group, dim=1)
    assert torch.equal(reference, expected.bfloat16())


@pytest.mark.parametrize("group", GROUPS)
def test_gemv_scale_index_model(group):
    """_prq_gemv.PRQGemv._prq_scale: one byte per K8 group."""
    n, k = 24, 512
    scales = _scales(n, k, group, all_scales=True)
    flat = _metadata(scales, group).flatten()
    unit_bytes = 128 // group
    for column in range(n):
        for k8 in range(k // 8):
            meta = (k8 // 16 * n + column) * unit_bytes
            byte = flat[meta + k8 % 16 * 8 // group]
            assert byte == scales.view(torch.uint8)[column, k8 * 8 // group]


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("tile_k", [64, 128, 256])
def test_a16_scale_index_model(group, tile_k):
    """A16 staging (whole K128 units, 128 rows) and the fragment read."""
    n, k = 256, 1024
    scales = _scales(n, k, group, all_scales=True)
    metadata = _metadata(scales, group)
    unit_bytes = 128 // group
    units = (tile_k + 127) // 128
    for n_block in range(n // 128):
        for k_tile in range(k // tile_k):
            staged = torch.cat(
                [
                    metadata[
                        min(k_tile * tile_k // 128 + unit, k // 128 - 1),
                        n_block * 128 : n_block * 128 + 128,
                    ].flatten()
                    for unit in range(units)
                ]
            )
            for local_k in range(0, tile_k, 8):
                block_k = (k_tile * tile_k + local_k) % 256
                unit = local_k // 128 if tile_k >= 128 else 0
                for scale_n in range(0, 128, 7):
                    byte = staged[
                        (unit * 128 + scale_n) * unit_bytes + block_k % 128 // group
                    ]
                    column, kk = n_block * 128 + scale_n, k_tile * tile_k + local_k
                    assert byte == scales.view(torch.uint8)[column, kk // group]


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("tile_k", [128, 256])
@pytest.mark.parametrize("tile_n", [64, 128, 256])
def test_a4_scale_index_model(group, tile_k, tile_n):
    """A4 staging (max(128, tile_n) rows) and the K64-atom SFB and sign words."""
    n, k = 512, 1024
    raw = _scales(n, k, group, all_scales=True).view(torch.uint8)
    metadata = _metadata(raw.view(torch.float8_e4m3fn), group)
    rows = max(128, tile_n)
    unit_bytes = 128 // group
    for n_tile in range(n // tile_n):
        base_n = n_tile // (rows // tile_n) * rows
        for k_tile in range(k // tile_k):
            staged = torch.cat(
                [
                    metadata[
                        k_tile * tile_k // 128 + unit, base_n : base_n + rows
                    ].flatten()
                    for unit in range(tile_k // 128)
                ]
            ).to(torch.int64)
            for row in range(0, tile_n, 5):
                scale_row = row + n_tile % (rows // tile_n) * tile_n
                for atom_k in range(0, tile_k, 64):
                    offset = (atom_k // 128 * rows + scale_row) * unit_bytes + (
                        atom_k % 128
                    ) // group
                    if group == 16:
                        assert offset % 4 == 0
                        sfb = [int(staged[offset + j]) for j in range(4)]
                    else:
                        assert offset % 2 == 0
                        b0, b1 = int(staged[offset]), int(staged[offset + 1])
                        sfb = [b0, b0, b1, b1]  # PRMT 0x1100
                    column = n_tile * tile_n + row
                    for j in range(4):
                        kk = k_tile * tile_k + atom_k + 16 * j
                        assert sfb[j] == int(raw[column, kk // group])
                    # Each K8 word takes the sign byte of its K16 block.
                    for local_k in range(atom_k, atom_k + 64, 8):
                        kk = k_tile * tile_k + local_k
                        assert (
                            sfb[local_k % 64 // 16] >> 7
                            == int(raw[column, kk // group]) >> 7
                        )


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("m,n,k", [(1, 5376, 4096), (8, 5376, 4096), (1, 4096, 5376)])
def test_a16_dispatch_matches_g128(family, group, m, n, k):
    """Small groups keep the G128 decode choice of their seed family."""
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledQuery,
        _a16_default_config,
        _validate_config,
    )
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")

    def query(recipe):
        return BlockscaledQuery(
            recipe=recipe,
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            activation_mode="a16",
            codegen={},
        )

    small = query(f"{family}_g{group}")
    config = _a16_default_config(small, device)
    assert config == _a16_default_config(query(family), device)
    _validate_config(small, config, device)


# GPU: storage, exact oracles, quantized A4 and graph replay.


def _restore_seeds(weight, family, n, k):
    row_bytes = {"prq2": 64, "prq1": 32, "prq3": 96}[family]
    dtype = torch.int32 if family == "prq3" else torch.uint16
    return (
        weight.values.cpu()
        .view(n // 128, k // 256, 128, row_bytes)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(dtype)
        .reshape(n, -1)
    )


def _a16_tiles(family):
    tiles = [(16, 128, 256), (8, 64, 128), (16, 64, 128), (1, 4, 256)]
    if family == "prq2":
        tiles.append((16, 128, 64))
    return tiles


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
def test_storage_and_every_seed_matches_oracle_a16(family, group):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # P1 has one seed per K16: K 1024 covers all 65536 seeds.
    n, k = 1024, 1024 if family == "prq1" else 512
    seeds, scales, reference = _weights(family, n, k, group, all_scales=True)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe=family
    )
    assert weight.codec == _name(family, group)
    assert torch.equal(_restore_seeds(weight, family, n, k), seeds)
    assert torch.equal(weight.metadata.cpu(), _metadata(scales, group))
    source = torch.eye(k, dtype=torch.bfloat16, device=device)
    for tile_m, tile_n, tile_k in _a16_tiles(family):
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


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
def test_every_seed_and_signed_scale_matches_oracle_a4(family, group):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # P1 has one seed per K16: K 1024 covers all 65536 seeds.
    n, k = 1024, 1024 if family == "prq1" else 512
    seeds, scales, reference = _weights(family, n, k, group, all_scales=True)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe=family
    )
    # Six quantizes exactly to E2M1 with an exact unit SF16 scale.
    source = torch.eye(k, dtype=torch.bfloat16, device=device) * 6
    unit = torch.ones(1, dtype=torch.float32, device=device)
    with prepared(
        source, weight, activation_mode="quantized", activation_global_scale=unit
    ) as plan:
        assert plan.selection.config.mode == "quantized"
        actual = blockscaled.mm(source, weight, plan=plan, activation_global_scale=unit)
    expected = (reference.T.to(device).float() * 6).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _expanded_fp4(family, seeds, scales, group):
    """Equivalent NVFP4 operand: per-word signs, one SF16 byte per K16 block."""
    words = expand_words(_codec(family), seeds)
    n, k = words.shape[0], words.shape[1] * 8
    raw = scales.view(torch.uint8).to(torch.int64)
    words = words ^ ((raw >> 7).repeat_interleave(group // 8, dim=1) * 0x88888888)
    packed = ((words[..., None] >> (8 * torch.arange(4))) & 255).to(torch.uint8)
    metadata = torch.zeros(
        ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512, dtype=torch.uint8
    )
    metadata[_fp4_scale_offsets(n, k, "cpu")] = (
        (raw & 127).to(torch.uint8).repeat_interleave(group // 16, dim=1)
    )
    return packed.reshape(n, k // 2), metadata


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("m,n,k", [(1, 136, 768), (128, 128, 512), (4096, 256, 512)])
def test_a4_matches_quantized_reference_and_nvfp4(family, group, m, n, k):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(family, n, k, group)
    payload, expanded_scales = _expanded_fp4(family, seeds, scales, group)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe=family
    )
    expanded = blockscaled.pack_weight(
        payload.to(device),
        expanded_scales.to(device),
        global_scale=unit,
        recipe="nvfp4",
    )
    generator = torch.Generator(device=device).manual_seed(911 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    with prepared(source, expanded, **options) as nvfp4_plan:
        control = blockscaled.mm(
            source, expanded, plan=nvfp4_plan, activation_global_scale=unit
        )
    with prepared(source, compact, **options) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        assert state.dense.lowering.weight_codec == _name(family, group)
        actual = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=unit
        )
        expected = _quantized_activation_reference(
            state, source, unit, reference.to(device)
        )
        _assert_close(actual, expected)
        torch.testing.assert_close(actual, control, rtol=0, atol=0)


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("mode", ["a16", "quantized"])
def test_m1_graph_replay(family, group, mode):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 5376, 4096
    seeds, scales, reference = _weights(family, n, k, group)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe=family
    )
    reference = reference.to(device)
    source = torch.randn(1, k, device=device, dtype=torch.bfloat16)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    options = (
        dict(activation_mode="a16")
        if mode == "a16"
        else dict(activation_mode="quantized", activation_global_scale=unit)
    )
    extra = {} if mode == "a16" else dict(activation_global_scale=unit)
    with prepared(source, weight, **options) as plan:
        first = blockscaled.mm(source, weight, plan=plan, **extra)
        saved = first.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = blockscaled.mm(source, weight, plan=plan, **extra)
        try:
            for changed in (-torch.ones_like(source), torch.randn_like(source)):
                source.copy_(changed)
                graph.replay()
                eager = blockscaled.mm(source, weight, plan=plan, **extra)
                torch.testing.assert_close(captured, eager, rtol=0, atol=0)
                if mode == "a16":
                    _assert_close(
                        captured, (source.float() @ reference.float().T).bfloat16()
                    )
            torch.testing.assert_close(first, saved, rtol=0, atol=0)
        finally:
            graph.reset()


# GPU gate at Nemotron-H MoE shapes: hidden 4096, shared expert
# I 5376, Mamba 128 heads x 64 (d_inner 8192), 8 groups x state 128. in_proj has
# N 2 x 8192 + 2 x 8 x 128 + 128 = 18560; z_proj is its first 8192 rows.
MODEL_SHAPES = {  # (N output, K input)
    "shared_up": (5376, 4096),
    "shared_down": (4096, 5376),
    "mamba_in": (18560, 4096),
    "mamba_z": (8192, 4096),
    "mamba_out": (4096, 8192),
}
TOKENS = (1, 8, 16, 32, 128, 512, 4096)


@parametrize_product(
    {
        "family,group": CASES,
        "shape": list(MODEL_SHAPES),
        "m": TOKENS,
        "mode": ["a16", "quantized"],
    },
    regular=pairwise_product_cases,
)
def test_model_shape_gate(family, group, shape, m, mode):
    """A16 against reference dequant + FP32 GEMM; A4 against the quantized reference.

    Regular runs take a pairwise subset; ``--full`` runs every format, shape, M, mode.
    """
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    n, k = MODEL_SHAPES[shape]
    seeds, scales, reference = _weights(family, n, k, group)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe=family
    )
    reference = reference.to(device)
    generator = torch.Generator(device=device).manual_seed(5 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    if mode == "a16":
        with prepared(source, weight, activation_mode="a16") as plan:
            actual = blockscaled.mm(source, weight, plan=plan)
        _assert_close(actual, (source.float() @ reference.float().T).bfloat16())
        return
    unit = torch.ones(1, device=device, dtype=torch.float32)
    with prepared(
        source, weight, activation_mode="quantized", activation_global_scale=unit
    ) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        actual = blockscaled.mm(source, weight, plan=plan, activation_global_scale=unit)
        expected = _quantized_activation_reference(state, source, unit, reference)
    _assert_close(actual, expected)
