"""P1 (PRQ1) G128 storage and dense A16/A4 execution through the packed API.

P1 stores one uint16 seed per K16. The P1 words of a seed (dual32 by
default, lcg64 or knuth64 with B12X_PRQ1_PRNG) hold 16
E2M1 nibbles, LSB first; a signed E4M3 scale covers each K128 group.
"""

import importlib.util
import os
from pathlib import Path
import sys

import pytest
import torch

from .test_prq2 import (
    _assert_close,
    _device,
    _fp4_scale_offsets,
    _quantized_activation_reference,
)

P1_MUL = 16645251664525
P1_ADD = 10139042231013904223
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _p1_words(seeds):
    """Packed E2M1 words [N,K/8]: word 2j (K 16j..16j+7) = low word, 2j+1 = high word.
    With B12X_PRQ1_PRNG=dual32 the kernels use the dual32 expander instead."""
    s = seeds.to(torch.int64)
    if os.environ.get("B12X_PRQ1_PRNG", "dual32") == "dual32":
        lo = (1664525 * s + 1013904223) & 0xFFFFFFFF
        hi = (1103515245 * s + 12345) & 0xFFFFFFFF
        return torch.stack((lo, hi), -1).flatten(-2)
    mul, add = P1_MUL, P1_ADD
    if os.environ.get("B12X_PRQ1_PRNG") == "knuth64":
        mul, add = 6364136223846793005, 1442695040888963407
    # Vectorized 64-bit LCG with int64 tensors: (mul_lo * s) < 2^48 is exact and ADD,
    # as a signed int64, keeps the low 64 bits; the high word adds mul_hi * s.
    m32 = 0xFFFFFFFF
    wide = (mul & m32) * s + (add - (1 << 64) if add >> 63 else add)
    lo = wide & m32
    hi = (((wide >> 32) & m32) + (mul >> 32) * s) & m32
    return torch.stack((lo, hi), -1).flatten(-2)


def _p1_name(base):
    """Dense codec name of a P1 weight packed with the default codebook: the name
    always carries it (prq1_dual32, or prq1_knuth64 under B12X_PRQ1_PRNG)."""
    return f"{base}_{os.environ.get('B12X_PRQ1_PRNG', 'dual32')}"


def _weights(n, k, *, all_scales=False):
    seeds = torch.arange(n * (k // 16), dtype=torch.int64).reshape(n, k // 16)
    seeds = (seeds % 65536).to(torch.uint16)
    index = torch.arange(n * (k // 128)).reshape(n, k // 128)
    if all_scales:
        raw = ((index % 127) | (((index // 127) % 2) << 7)).to(torch.uint8)
        scales = raw.view(torch.float8_e4m3fn)
    else:
        scales = torch.where(index % 2 == 0, 0.03125, -0.0625).to(torch.float8_e4m3fn)
    words = _p1_words(seeds)
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    reference = (
        torch.tensor(E2M1)[codes] * scales.float().repeat_interleave(128, dim=1)
    ).bfloat16()
    return seeds, scales, reference


def _load_prq_codec():
    path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/_lib/prq_codec.py"
    )
    spec = importlib.util.spec_from_file_location("prq1_test_prq_codec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_prq1_oracle_matches_codec_reference():
    codec = _load_prq_codec()
    n, k = 8, 512
    seeds, scales, _ = _weights(n, k)
    seeds[0, :4] = torch.tensor([0, 1, 32767, 65535]).to(torch.uint16)
    words = _p1_words(seeds)
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    expected = torch.tensor(E2M1)[codes] * scales.float().repeat_interleave(128, 1)
    active = codec.p1_active()
    torch.testing.assert_close(
        codec.decode(active, seeds, scales, 128), expected, rtol=0, atol=0
    )
    assert torch.equal(words, codec.expand_words(active, seeds))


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
def test_prq1_a16_dispatch_reuses_prq2_choice(m, n, k):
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

    config = _a16_default_config(query("prq1"), device)
    if m <= 16 and n % 128 == 0 and k % 256 == 0:
        # PRQ decode tiles: N128/K256, M8 up to 8 tokens, else M16 (no SIMT GEMV).
        expected = (8 if m <= 8 else 16, 128, 256, 1)
        assert (config.tile_m, config.tile_n, config.tile_k, config.split_k) == expected
    assert config == _a16_default_config(query("prq2"), device)
    _validate_config(query("prq1"), config, device)


def test_prq1_a16_rejects_tile_k64(monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
        _validate_config,
    )
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    config = BlockscaledConfig(mode="a16", tile_m=16, tile_n=64, tile_k=64, split_k=1)
    for recipe in ("prq2", "prq1"):
        query = BlockscaledQuery(
            recipe=recipe,
            num_tokens=16,
            in_features=768,
            padded_in_features=768,
            out_features=256,
            activation_mode="a16",
            codegen={},
        )
        if recipe == "prq2":
            _validate_config(query, config, device)
        else:
            monkeypatch.setattr(
                "b12x.gemm.blockscaled._tuning._codegen_snapshot",
                lambda: query.codegen,
            )
            # tile_k / 8 = 8 seed bytes per row is below the 16-byte TMA box.
            with pytest.raises(ValueError, match="geometry"):
                _validate_config(query, config, device)
            assert all(
                c.tile_k != 64
                for _, c in TUNING.choices(query, device)
                if c.mode == "a16"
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
def test_prq1_w2a4_precision_contract(mode, scaled, valid, monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        TUNING,
        BlockscaledQuery,
        _default_config,
        _validate_config,
        _validate_query,
    )
    from b12x.preparation import DeviceIdentity

    query = BlockscaledQuery(
        recipe="prq1",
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
def test_prq1_storage_and_every_seed_matches_oracle(tile_m, tile_n, tile_k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # These dimensions cover all 65536 seeds and both scale bytes per block.
    n, k = 1024, 1024
    seeds, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq1"
    )
    assert weight.codec == _p1_name("prq1") and weight.values.shape == (n, k // 8)
    restored = (
        weight.values.cpu()
        .view(n // 128, k // 256, 128, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.uint16)
        .reshape_as(seeds)
    )
    assert torch.equal(restored, seeds)
    restored_scales = weight.metadata.cpu().permute(1, 0, 2).contiguous()
    assert torch.equal(restored_scales.reshape(n, k // 128), scales.view(torch.uint8))
    assert weight.values.numel() + weight.metadata.numel() == (
        seeds.numel() * seeds.element_size() + scales.numel()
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
        (1, 34816, 5120),  # P1 M1 wide-layer M8 tile (Qwen 27B gate_up)
        (1, 5376, 4096),
        (8, 5376, 4096),
        (1, 4096, 5376),
        (8, 4096, 5376),
        (1, 264, 256),
        (1, 136, 768),
        (8, 136, 768),
    ],
)
def test_prq1_a16_default_dispatch_matches_reference(m, n, k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(n, k)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq1"
    )
    generator = torch.Generator(device=device).manual_seed(911 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    with prepared(source, weight, activation_mode="a16") as plan:
        actual = blockscaled.mm(source, weight, plan=plan)
    expected = (source.float() @ reference.to(device).float().T).bfloat16()
    _assert_close(actual, expected)


@pytest.mark.parametrize(
    "n,capacity,config",
    [
        (256, 4096, (16, 128, 256, 1)),
        (136, 65, (16, 128, 128, 4)),
        (256, 8, (8, 64, 128, 1)),
        (136, 8, (2, 4, 256, 1)),
    ],
)
def test_prq1_capacity_reuses_program(n, capacity, config):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    k = 768
    seeds, scales, reference = _weights(n, k)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq1"
    )
    reference = reference.to(device)
    torch.manual_seed(42)
    source = torch.randn(capacity, k, dtype=torch.bfloat16, device=device)
    bm, bn, bk, split = config
    with prepared(
        source,
        weight,
        activation_mode="a16",
        override=blockscaled.BlockscaledConfig(
            mode="a16", tile_m=bm, tile_n=bn, tile_k=bk, split_k=split
        ),
    ) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        program = state.programs["gemm"]
        for m in (1, 8, capacity, 1):
            x = source[:m]
            output = blockscaled.mm(x, weight, plan=plan)
            _assert_close(output, (x.float() @ reference.float().T).bfloat16())
            assert state.programs["gemm"] is program


def test_prq1_rejects_nonfinite_scale_and_unsupported_geometry():
    device = _device()
    from b12x.gemm import blockscaled

    seeds, scales, _ = _weights(128, 256)
    seeds, scales = seeds.to(device), scales.to(device)
    invalid = scales.float()
    invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        blockscaled.pack_weight(
            seeds.view(torch.uint8), invalid.to(scales.dtype), recipe="prq1"
        )
    with pytest.raises(ValueError, match="G128"):
        blockscaled.pack_weight(
            seeds.view(torch.uint8), scales[:, :1].contiguous(), recipe="prq1"
        )
    # K % 64 suffices (K tail, test_prq_k_tail.py); K 96 is rejected.
    with pytest.raises(ValueError, match="K64"):
        blockscaled.pack_weight(
            seeds[:, :6].contiguous().view(torch.uint8), scales, recipe="prq1"
        )
    # A global scale selects W2-s prefill scales (test_prq_w2s.py); it must be
    # one finite positive value.
    with pytest.raises(ValueError, match="W2-s global"):
        blockscaled.pack_weight(
            seeds.view(torch.uint8),
            scales,
            recipe="prq1",
            global_scale=-torch.ones(1, device=device),
        )


def _expanded_prq1_fp4(seeds, scales):
    """Build a full NVFP4 comparison operand only inside the numerical test."""
    n, seed_k = seeds.shape
    k = seed_k * 16
    raw = scales.view(torch.uint8).to(torch.int64)
    words = _p1_words(seeds)
    words ^= (raw >> 7).repeat_interleave(16, dim=1) * 0x88888888
    packed = ((words[..., None] >> (8 * torch.arange(4))) & 255).to(torch.uint8)
    packed = packed.reshape(n, k // 2)
    metadata = torch.zeros(
        ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512, dtype=torch.uint8
    )
    metadata[_fp4_scale_offsets(n, k, "cpu")] = (
        (raw & 127).to(torch.uint8).repeat_interleave(8, dim=1)
    )
    return packed, metadata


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
def test_prq1_w2a4_matches_quantized_reference_and_nvfp4(m, n, k, gain):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(n, k)
    payload, expanded_scales = _expanded_prq1_fp4(seeds, scales)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    activation_scale = torch.full_like(unit, gain)
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq1"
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
        assert state.dense.lowering.weight_codec == _p1_name("prq1")
        actual = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=activation_scale
        )
        expected = _quantized_activation_reference(
            state, source, activation_scale, reference.to(device)
        )
        _assert_close(actual, expected)
        _assert_close(actual, control)


def test_prq1_w2a4_every_seed_and_signed_scale_matches_exact_oracle():
    """Exercise every seed and finite signed scale without activation quantization loss."""
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 1024, 1024
    seeds, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq1"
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


@pytest.mark.parametrize("row_bytes", [64, 32])  # P2 / IQ2_XXS, P1
@pytest.mark.parametrize("tile_n", [64, 128])
def test_a16_block_bulk_copy_reads_one_k256_tile(row_bytes, tile_n):
    """CPU model of the raw A16 block bulk copy (dense_gemm.py, load_path "tma",
    tile_k 256): the byte offset and size must select exactly rows n_start ..
    n_start + tile_n of K256 block k in the [N/128, K/256, 128, row_bytes] storage,
    and the size must equal the stage's expect-tx share tile_n * a16_packed_k.
    P1 (32 B per row and K256) hung on GB10 when the copy kept the 64-byte constants."""
    n, k = 512, 1024
    storage_k = k // 256 * row_bytes  # bytes per row
    storage = torch.arange(n * storage_k, dtype=torch.int64)
    tiled = storage.view(n // 128, k // 256, 128, row_bytes)
    a16_packed_k = 256 // (256 // row_bytes)
    for n_start in range(0, n, tile_n):
        for k_tile in range(k // 256):
            offset = (n_start // 128 * (storage_k // row_bytes) + k_tile) * (
                128 * row_bytes
            ) + n_start % 128 * row_bytes
            size = tile_n * row_bytes
            assert size == tile_n * a16_packed_k
            got = storage[offset : offset + size].view(tile_n, row_bytes)
            r = n_start % 128
            want = tiled[n_start // 128, k_tile, r : r + tile_n]
            assert torch.equal(got, want)


# K 1280 and 2560: the per-expert K range of the AutoQuant (knuth64) checkpoint.
@pytest.mark.parametrize("n,k", [(1024, 1024), (256, 1280), (256, 2560)])
@pytest.mark.parametrize("group", [128, 32, 16])
def test_prq1_codebooks_run_side_by_side_in_one_process(group, n, k):
    """dual32, lcg64 and knuth64 are per-weight compile-time choices: weights of
    all three run in one process (A16 tiles, A16 GEMV, A4), each against its own
    exact codec reference, with every seed and signed scale. Calls interleave."""
    device = _device()
    codec = _load_prq_codec()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    seeds = (torch.arange(n * (k // 16)) % 65536).to(torch.uint16).reshape(n, k // 16)
    index = torch.arange(n * (k // group)).reshape(n, k // group)
    raw = ((index % 127) | (((index // 127) % 2) << 7)).to(torch.uint8)
    scales = raw.view(torch.float8_e4m3fn)
    books = ("dual32", "lcg64", "knuth64")
    weights, references = {}, {}
    for book in books:
        weights[book] = blockscaled.pack_weight(
            seeds.to(device).view(torch.uint8),
            scales.to(device),
            recipe="prq1",
            p1_codebook=book,
        )
        base = "prq1" if group == 128 else f"prq1_g{group}"
        # An explicit codebook is always in the name, dual32 too, so a later
        # B12X_PRQ1_PRNG cannot change how the bytes decode.
        assert weights[book].codec == f"{base}_{book}"
        references[book] = codec.decode(codec.p1_codec(book), seeds, scales, group)
    # The three codebooks decode the same seeds to different weights, also at the
    # single K the GEMV case reads.
    for a, b in (("dual32", "knuth64"), ("lcg64", "knuth64"), ("dual32", "lcg64")):
        assert not torch.equal(references[a][:, 15], references[b][:, 15])
    eye = torch.eye(k, dtype=torch.bfloat16, device=device)
    unit = torch.ones(1, dtype=torch.float32, device=device)
    runs = (
        (
            "a16",
            eye,
            {"activation_mode": "a16"},
            1.0,
            blockscaled.BlockscaledConfig(
                mode="a16", tile_m=16, tile_n=128, tile_k=256, split_k=1
            ),
        ),
        # K 15: nibble 7 of the high word (the lowest nibbles agree across codebooks).
        (
            "gemv",
            eye[15:16],
            {"activation_mode": "a16"},
            1.0,
            blockscaled.BlockscaledConfig(
                mode="a16", tile_m=1, tile_n=4, tile_k=256, split_k=1
            ),
        ),
        # Six quantizes exactly to E2M1 with a unit SF16 scale.
        (
            "a4",
            eye * 6,
            {"activation_mode": "quantized", "activation_global_scale": unit},
            6.0,
            None,
        ),
    )
    for name, source, options, gain, override in runs:
        for book in books:
            weight = weights[book]
            with prepared(source, weight, override=override, **options) as plan:
                extra = {"activation_global_scale": unit} if name == "a4" else {}
                actual = blockscaled.mm(source, weight, plan=plan, **extra)
            first = 15 if name == "gemv" else 0
            rows = slice(first, first + source.shape[0])
            expected = (references[book].T[rows].to(device) * gain).bfloat16()
            torch.testing.assert_close(
                actual, expected, rtol=0, atol=0, msg=f"{name} {book} G{group}"
            )


@pytest.mark.parametrize("book", ["dual32", "knuth64"])
def test_prq1_plan_names_the_prepared_codebook(book, monkeypatch):
    """A plain prq1 declaration names the codebook of its preparation, so its
    kernels and the codec check keep it after a B12X_PRQ1_PRNG change."""
    from types import SimpleNamespace

    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    monkeypatch.setenv("B12X_PRQ1_PRNG", book)
    query = BlockscaledQuery(
        recipe="prq1_g32",
        num_tokens=1,
        in_features=256,
        padded_in_features=256,
        out_features=128,
        codegen={},
    )
    assert query.recipe == f"prq1_g32_{book}"
    pytest.importorskip("cutlass")  # _linear imports the CuTe DSL
    from b12x.gemm.blockscaled._linear import check_plan_codec

    plan = SimpleNamespace(query=query)
    # A legacy unsuffixed weight name follows the current default codebook.
    check_plan_codec(plan, "prq1_g32")
    other = "knuth64" if book == "dual32" else "dual32"
    monkeypatch.setenv("B12X_PRQ1_PRNG", other)
    check_plan_codec(plan, f"prq1_g32_{book}")
    with pytest.raises(ValueError, match="differs from the plan recipe"):
        check_plan_codec(plan, f"prq1_g32_{other}")
    # After the switch the legacy name follows the other codebook: rejected.
    with pytest.raises(ValueError, match="differs from the plan recipe"):
        check_plan_codec(plan, "prq1_g32")
