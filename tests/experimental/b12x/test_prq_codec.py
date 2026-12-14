"""CPU checks of the PRQ seed codecs (P1, P2, P3). No GPU needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import b12x._lib.prq_codec as prq_codec
from b12x._lib.prq_codec import (
    E2M1_VALUES,
    P1,
    P2,
    P3,
    decode,
    decode_codes,
    expand_words,
    pack_p3_seeds,
    unpack_p3_seeds,
)

ALL_U16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16).reshape(65536, 1)
M32 = 0xFFFFFFFF


def _nibbles(words, count):
    shifts = torch.arange(count, dtype=torch.int64) * 4
    return ((words[..., None] >> shifts) & 15).flatten(-2)


def test_p2_matches_existing_prq2_decode():
    # Same formula as tests/experimental/b12x/moe/test_prq2.py::decode.
    old = (ALL_U16.to(torch.int32).long() * 1664525 + 1013904223) & M32
    assert torch.equal(expand_words(P2, ALL_U16), old)
    assert torch.equal(decode_codes(P2, ALL_U16), _nibbles(old, 8))


def test_p1_lcg64_with_32_bit_instructions():
    # lcg64, uint64 = 16 nibbles LSB first.
    s = np.arange(65536, dtype=np.uint64)
    ref = np.uint64(16645251664525) * s + np.uint64(10139042231013904223)
    ref = torch.from_numpy(ref.view(np.int64)).reshape(65536, 1)
    words = expand_words(P1, ALL_U16)
    assert words.shape == (65536, 2)  # [low, high] word per seed along K
    assert torch.equal(words[:, :1], ref & M32)
    assert torch.equal(words[:, 1:], (ref >> 32) & M32)
    codes = decode_codes(P1, ALL_U16)
    assert torch.equal(codes, _nibbles(words, 8))
    assert len(torch.unique(codes, dim=0)) == 65536


def test_p3_packing_matches_reference_layout():
    g = torch.Generator().manual_seed(3)
    seeds = torch.randint(4096, (3, 5, 64), generator=g)
    packed = pack_p3_seeds(seeds)
    assert packed.dtype == torch.int32 and packed.shape == (3, 5, 24)
    assert torch.equal(unpack_p3_seeds(packed), seeds)
    # P3: four 24-bit containers fill w0, w1, w2.
    c = (seeds[..., 0::2] | (seeds[..., 1::2] << 12))[..., :4]
    w = packed[..., :3].long() & M32
    assert torch.equal(w[..., 0], (c[..., 0] | (c[..., 1] & 255) << 24) & M32)
    assert torch.equal(w[..., 1], ((c[..., 1] >> 8) | (c[..., 2] & 0xFFFF) << 16) & M32)
    assert torch.equal(w[..., 2], ((c[..., 2] >> 16) | c[..., 3] << 8) & M32)


def test_p3_words_match_low_half_lcg():
    seeds = torch.arange(4096).reshape(1, 4096)
    words = expand_words(P3, pack_p3_seeds(seeds))
    assert words.shape == (1, 2048)
    assert torch.equal(_nibbles(words, 8), decode_codes(P3, seeds))
    low = (seeds * 1664525 + 1013904223) & 0xFFFF
    assert torch.equal(decode_codes(P3, seeds), _nibbles(low, 4))


@pytest.mark.parametrize("group", [64, 128, 256])
def test_decode_folds_signed_scales_per_group(group):
    g = torch.Generator().manual_seed(7)
    seeds = torch.randint(65536, (2, 2 * group // 8), generator=g).to(torch.uint16)
    scales = torch.tensor([[0.5, -0.25], [-0.0, 2.0]]).to(torch.float8_e4m3fn)
    out = decode(P2, seeds, scales, group)
    values = torch.tensor(E2M1_VALUES)[decode_codes(P2, seeds)]
    assert torch.equal(out, values * scales.float().repeat_interleave(group, -1))
    with pytest.raises(ValueError):
        decode(P2, seeds, scales, 8)


def test_rates_and_seed_shapes():
    assert P2.bits_per_weight(128) == 2.0625
    assert P1.bits_per_weight(128) == 1.0625
    assert P3.bits_per_weight(16) == 3.5
    assert P2.seed_shape(16, 256) == ((16, 32), torch.uint16)
    assert P1.seed_shape(16, 256) == ((16, 16), torch.uint16)
    assert P3.seed_shape(16, 256) == ((16, 24), torch.int32)
    # K64 tails (dense K % 64): whole seeds for P1/P2, whole containers for P3.
    assert P1.seed_shape(16, 64) == ((16, 4), torch.uint16)
    assert P2.seed_shape(16, 64) == ((16, 8), torch.uint16)
    assert P3.seed_shape(16, 64) == ((16, 6), torch.int32)
    with pytest.raises(ValueError):
        P3.seed_shape(16, 48)


def test_kernel_constants_match_codecs():
    """The CuTe expanders hard-code the codec constants; keep them in sync."""
    root = Path(__file__).resolve().parents[3]
    src = (root / "flashinfer/experimental/b12x/_lib/intrinsics.py").read_text()
    body = src[src.index("def prq2_fp4_word") : src.index("def quantize_block_fp4")]
    flat = " ".join(body.split()).replace("( ", "(").replace(" )", ")")
    # P2 once, P3 twice, P1 dual32 twice (prq1_dual32, prq1_fp4_word_sel)
    assert body.count(f"Uint32({P2.lcg_mul})") == 5
    assert body.count(f"Uint32({P2.lcg_add})") == 4
    sel = body[body.index("def prq1_fp4_word_sel") :]
    assert f"Uint32({P2.lcg_mul} ^ {prq_codec.P1_DUAL32.hi_mul})" in sel
    assert f"Uint32({P2.lcg_add} ^ {prq_codec.P1_DUAL32.hi_add})" in sel
    assert flat.count(f"Uint32({P2.lcg_add})") == 5  # incl. one wrapped call
    for name, codec in (("lcg64", P1), ("knuth64", prq_codec.P1_KNUTH64)):
        assert f'"{name}": ({codec.lcg_mul}, {codec.lcg_add}),' in body


def test_packed_source_codec_field(monkeypatch):
    from b12x.moe.fused_moe.source import PackedSource

    monkeypatch.delenv("B12X_PRQ1_PRNG", raising=False)

    assert PackedSource(format="prq2").prq_codec == "p2"
    assert PackedSource(format="prq2", prq_codec="p3").prq_codec == "p3"
    with pytest.raises(ValueError):
        PackedSource(format="prq2", prq_codec="p9")
    with pytest.raises(ValueError):
        PackedSource(format="modelopt_nvfp4", prq_codec="p2")
    # P1 seed codebook: per layer, dual32 by default; only codec p1 takes one.
    assert PackedSource(format="prq2", prq_codec="p1").p1_codebook == "dual32"
    knuth = PackedSource(format="prq2", prq_codec="p1", p1_codebook="knuth64")
    assert knuth.p1_codebook == "knuth64"
    assert PackedSource(format="prq2").p1_codebook is None
    with pytest.raises(ValueError):
        PackedSource(format="prq2", prq_codec="p1", p1_codebook="x")
    with pytest.raises(ValueError):
        PackedSource(format="prq2", prq_codec="p2", p1_codebook="knuth64")


def test_p1_dual32_kernel_words_match_full_width_decode():
    """P1 dual32: low word
    LCG 1664525/1013904223, high word LCG 1103515245/12345; all 65536 seeds."""
    codec = prq_codec.P1_DUAL32
    seeds = torch.arange(65536, dtype=torch.int32).to(torch.uint16).reshape(-1, 1)
    words = prq_codec.expand_words(codec, seeds)
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(65536, 16)
    assert torch.equal(codes, prq_codec.decode_codes(codec, seeds))
    s = seeds.to(torch.int64).flatten()
    assert torch.equal(words[:, 0], (1664525 * s + 1013904223) & 0xFFFFFFFF)
    assert torch.equal(words[:, 1], (1103515245 * s + 12345) & 0xFFFFFFFF)
    assert len(torch.unique(words, dim=0)) == 65536


def test_p1_knuth64_matches_the_full_width_lcg():
    """P1 knuth64: Knuth MMIX LCG.
    Its ADD is below 2^63 (no int64 wrap), unlike the lcg64 ADD."""
    codec = prq_codec.P1_KNUTH64
    words = expand_words(codec, ALL_U16)
    ref = [
        (6364136223846793005 * s + 1442695040888963407) % (1 << 64)
        for s in range(65536)
    ]
    assert words[:, 0].tolist() == [r & M32 for r in ref]
    assert words[:, 1].tolist() == [r >> 32 for r in ref]
    assert torch.equal(decode_codes(codec, ALL_U16), _nibbles(words, 8))


def test_p1_active_follows_env(monkeypatch):
    monkeypatch.delenv("B12X_PRQ1_PRNG", raising=False)
    assert prq_codec.p1_active() is prq_codec.P1_DUAL32  # default
    monkeypatch.setenv("B12X_PRQ1_PRNG", "lcg64")
    assert prq_codec.p1_active() is prq_codec.P1
    monkeypatch.setenv("B12X_PRQ1_PRNG", "knuth64")
    assert prq_codec.p1_active() is prq_codec.P1_KNUTH64


def test_seed_bytes_are_exact():
    assert [c.seed_bytes(256) for c in (P2, P1, P3)] == [64, 32, 96]
    assert P3.seed_bytes(704) == 264 and P3.seed_bytes(128) == 48  # Gemma 4 FC2, K128
    with pytest.raises(ValueError):
        P3.seed_bytes(4)  # 1.5 bytes


def test_p1_codebooks_by_name(monkeypatch):
    assert prq_codec.P1_CODEBOOKS == {
        "dual32": prq_codec.P1_DUAL32,
        "lcg64": P1,
        "knuth64": prq_codec.P1_KNUTH64,
    }
    for name, codec in prq_codec.P1_CODEBOOKS.items():
        assert prq_codec.p1_codec(name) is codec
    with pytest.raises(ValueError, match="dual32, lcg64 or knuth64"):
        prq_codec.p1_codec("x")
    monkeypatch.delenv("B12X_PRQ1_PRNG", raising=False)
    assert prq_codec.p1_default_codebook() == "dual32"
    monkeypatch.setenv("B12X_PRQ1_PRNG", "knuth64")
    assert prq_codec.p1_default_codebook() == "knuth64"
    monkeypatch.setenv("B12X_PRQ1_PRNG", "x")
    with pytest.raises(ValueError):
        prq_codec.p1_default_codebook()


def _block_codec_module():
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[3]
    path = root / "flashinfer/experimental/b12x/_lib/quant/block_codec.py"
    spec = importlib.util.spec_from_file_location("prq_codec_test_block_codec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_dense_codec_names_carry_the_p1_codebook():
    """dual32 keeps the plain names; lcg64 and knuth64 add a
    suffix, so every dense cache key and program tells them apart."""
    module = _block_codec_module()
    assert module.PRQ1_CODEBOOKS == tuple(prq_codec.P1_CODEBOOKS)
    plain = [
        "prq2",
        "prq1",
        "prq3",
        "prq2_g32",
        "prq1_g32",
        "prq3_g32",
        "prq2_g16",
        "prq1_g16",
        "prq3_g16",
    ]
    assert list(module.PRQ_DENSE_CODECS)[:9] == plain
    for group in (16, 32, 64, 128, 256):
        base = "prq1" if group == 128 else f"prq1_g{group}"
        for book in ("dual32", "lcg64", "knuth64"):
            name = module.prq_codec_name("prq1", group, book)
            assert name == (base if book == "dual32" else f"{base}_{book}")
            assert module.prq_family(name) == "prq1"
            assert module.prq_group_size(name) == group
            # A plain name decodes with the default codebook (B12X_PRQ1_PRNG).
            assert module.prq_p1_codebook(name) == (
                prq_codec.p1_default_codebook() if name == base else book
            )
            assert module.PRQ_DENSE_CODECS[name].payload_bytes == 32
        for family in ("prq2", "prq3"):
            name = module.prq_codec_name(family, group)
            assert module.prq_p1_codebook(name) == "dual32"
            with pytest.raises(ValueError):
                module.prq_codec_name(family, group, "knuth64")
    # + prq1[_gG]_dual32: explicit dual32 packed under another default codebook.
    assert len(module.PRQ_DENSE_CODECS) == 30
    with pytest.raises(ValueError):
        module.prq_codec_name("prq1", 128, "x")


def test_unsuffixed_p1_dense_names_follow_the_default_codebook(monkeypatch):
    """prq1, prq1_g32 and prq1_g16 (also packed by older builds, which had one
    process-wide codebook) decode with the default codebook; an explicit dual32
    under another default is named prq1[_gG]_dual32."""
    module = _block_codec_module()
    monkeypatch.setenv("B12X_PRQ1_PRNG", "lcg64")
    for base in ("prq1", "prq1_g32", "prq1_g16"):
        assert module.prq_p1_codebook(base) == "lcg64"
        assert module.prq_p1_codebook(f"{base}_dual32") == "dual32"
        assert module.prq_p1_codebook(f"{base}_knuth64") == "knuth64"
    assert module.prq_p1_codebook("prq2") == "dual32"
    monkeypatch.delenv("B12X_PRQ1_PRNG")
    assert module.prq_p1_codebook("prq1_g32") == "dual32"


def test_moe_p1_rows_scale_formats_name_the_codebook():
    formats = prq_codec.P1_ROWS_SCALE_FORMATS
    assert formats["prq1_r128"] == ("dual32", "prq1_r128")
    assert formats["prq1_r128_w2g64"] == ("dual32", "prq1_r128_w2g64")
    assert formats["prq1_r32"] == ("dual32", "prq1_r32")
    assert formats["prq1_knuth64_r128_w2g64"] == ("knuth64", "prq1_r128_w2g64")
    assert formats["prq1_lcg64_r16"] == ("lcg64", "prq1_r16")
    assert len(formats) == 18
    for book in prq_codec.P1_CODEBOOKS:
        for group, w2g64 in (
            (128, False),
            (128, True),
            (32, False),
            (16, False),
            (64, False),
            (256, False),
        ):
            fmt = prq_codec.p1_rows_scale_format(book, w2g64, group)
            assert prq_codec.split_p1_rows_scale_format(fmt) == formats[fmt]
            assert formats[fmt][0] == book
            assert formats[fmt][1].startswith(f"prq1_r{group}")
        with pytest.raises(ValueError):
            prq_codec.p1_rows_scale_format(book, True, 32)
        with pytest.raises(ValueError):
            prq_codec.p1_rows_scale_format(book, False, 8)
    assert prq_codec.split_p1_rows_scale_format("prq2_r128") == ("dual32", "prq2_r128")
    assert prq_codec.split_p1_rows_scale_format(None) == ("dual32", None)


# W2-s LUT: bit-exact against the numpy ModelOpt reference of W2/w2_reference.py
# (bit-exact with the AutoQuant prefill export), independent of torch's FP8 cast.
def _np_e4m3_values():
    b = np.arange(127)
    exp, man = b >> 3, b & 7
    return np.where(
        exp == 0, man / 8.0 * 2.0**-6, (1 + man / 8.0) * 2.0 ** (exp - 7.0)
    ).astype(np.float32)


_E4M3_NP = _np_e4m3_values()


def _np_e4m3_rne(x):
    hi = np.clip(np.searchsorted(_E4M3_NP, x), 1, 126)
    lo = hi - 1
    dlo, dhi = x - _E4M3_NP[lo], _E4M3_NP[hi] - x
    pick_hi = (dhi < dlo) | ((dhi == dlo) & (lo & 1 == 1))
    return np.where(x <= 0, 0, np.where(pick_hi, hi, lo)).astype(np.uint8)


def _np_w2_block(amax, g):
    """ModelOpt fp4_fake_quant_block scale steps: s8 and bq for block amax and global g."""
    with np.errstate(
        over="ignore", divide="ignore"
    ):  # subnormal g: inf -> 448, as min.f32
        s = np.minimum(amax / (np.float32(6.0) * g), np.float32(448.0)).astype(
            np.float32
        )
    s8 = _np_e4m3_rne(s)
    bq = (_E4M3_NP[s8] * g).astype(np.float32)
    return s8, np.where(bq >= np.float32(1e-5), bq, np.float32(1.0)).astype(np.float32)


def test_w2s_scale_table_is_bit_exact_for_every_bf16_range():
    bits = torch.arange(1, 0x7F80, dtype=torch.int32).to(
        torch.int16
    )  # every positive finite BF16
    a_w = bits.view(torch.bfloat16)
    g = prq_codec.w2s_global(a_w)
    g_np = (a_w.float().numpy() / np.float32(2688.0)).astype(np.float32)
    assert np.array_equal(g.numpy().view(np.uint32), g_np.view(np.uint32))
    table = prq_codec.w2s_scale_table(g).numpy()
    assert table.shape == (a_w.numel(), 128)
    gbytes = np.arange(127)
    amax = (np.float32(6.0) * _E4M3_NP[gbytes])[None, :]
    ref, _ = _np_w2_block(amax, g_np[:, None])
    assert np.array_equal(table[:, :127], ref)
    assert (table[:, 127] == 126).all()  # NaN byte -> min.f32 -> 448


def test_w2s_keeps_w2_where_block_holds_six():
    """Blocks with a +-6: W2 (ModelOpt re-round) keeps the codes and its s8 is T_G[|g|]
    wherever s8 is normal and below 448."""
    gen = torch.Generator().manual_seed(7)
    rows, k = 4096, 256
    codes = torch.randint(16, (rows, k), generator=gen)
    blocks = codes.view(rows, k // 16, 16)
    blocks[..., 0] = torch.where(torch.rand(rows, k // 16, generator=gen) < 0.5, 7, 15)
    gbyte = torch.randint(1, 127, (rows, k // 16), generator=gen)
    gval = torch.from_numpy(_E4M3_NP)[gbyte]
    mag = torch.tensor(E2M1_VALUES)[codes]
    w = (mag.view(rows, k // 16, 16) * gval[..., None]).numpy().astype(np.float32)
    for factor in (
        1.8,
        2.4,
        0.01,
        50.0,
    ):  # her range A_w / max|w| = 1.79-2.39; extremes too
        a_w = torch.tensor(float(np.abs(w).max()) * factor).bfloat16()
        g = prq_codec.w2s_global(a_w)
        table = prq_codec.w2s_scale_table(g).numpy()
        s8_w2, bq = _np_w2_block(np.abs(w).max(-1), g.numpy())
        s8_w2s = table[gbyte.numpy()]
        assert np.array_equal(s8_w2, s8_w2s)
        ratio = (np.abs(w) / bq[..., None]).astype(np.float32)
        new_mag = np.select(
            [
                ratio <= 0.25,
                ratio < 0.75,
                ratio <= 1.25,
                ratio < 1.75,
                ratio <= 2.5,
                ratio < 3.5,
                ratio <= 5.0,
            ],
            [0, 1, 2, 3, 4, 5, 6],
            7,
        )
        normal = (s8_w2 >= 8) & (s8_w2 < 126)
        old_mag = (codes & 7).view(rows, k // 16, 16).numpy()
        assert normal.mean() > 0.05
        assert np.array_equal(new_mag[normal], old_mag[normal])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device placement")
def test_w2s_global_and_table_on_cuda_match_the_cpu():
    """A CUDA A_w keeps IEEE division (no reciprocal multiply); the table builds on
    the CPU also under a CUDA default device."""
    bits = torch.arange(1, 0x7F80, dtype=torch.int32, device="cpu").to(torch.int16)
    a_w = bits.view(torch.bfloat16)
    g_cpu = prq_codec.w2s_global(a_w)
    g_cuda = prq_codec.w2s_global(a_w.cuda())
    assert torch.equal(g_cuda.cpu().view(torch.int32), g_cpu.view(torch.int32))
    with torch.device("cuda"):
        table = prq_codec.w2s_scale_table(g_cpu[:64])
    assert torch.equal(table.cpu(), prq_codec.w2s_scale_table(g_cpu[:64]))


def test_pack_p3_seeds_rejects_non_integer_seeds():
    """Fractional seeds must not round silently into valid 12-bit seeds."""
    for bad in (torch.full((1, 8), 1.9), torch.full((1, 8), -0.5)):
        with pytest.raises(ValueError, match="integer"):
            prq_codec.pack_p3_seeds(bad)
    with pytest.raises(ValueError, match="integer"):
        prq_codec.pack_p3_seeds(torch.ones(1, 8, dtype=torch.bool))
    ok = prq_codec.pack_p3_seeds(torch.arange(8, dtype=torch.int16)[None])
    assert torch.equal(prq_codec.unpack_p3_seeds(ok), torch.arange(8)[None])


@pytest.mark.parametrize("chunk_bytes", [1, 7, 1 << 26])
def test_e4m3_nan_check_reads_bounded_chunks(chunk_bytes):
    """The scale check finds a NaN byte in any chunk without a full-size copy."""
    scales = torch.full((5, 4, 3), 0.5).to(torch.float8_e4m3fn)
    assert not prq_codec.e4m3_has_nan(scales, chunk_bytes)
    for byte in (0x7F, 0xFF):  # +NaN, -NaN
        bad = scales.clone()
        bad.view(torch.uint8)[4, 3, 2] = byte
        assert prq_codec.e4m3_has_nan(bad, chunk_bytes)
    signed = scales.clone()
    signed.view(torch.uint8)[0, 0, 0] = 0xFE  # -448: finite
    assert not prq_codec.e4m3_has_nan(signed, chunk_bytes)
    strided = bad.transpose(0, 2)  # non-contiguous: checked row by row
    assert not strided.is_contiguous()
    assert prq_codec.e4m3_has_nan(strided, chunk_bytes)
    assert not prq_codec.e4m3_has_nan(scales[:0, :, ::2], chunk_bytes)  # no rows
    assert not prq_codec.e4m3_has_nan(scales.transpose(0, 2), chunk_bytes)


def test_blockscaled_registry_lists_the_prq_recipes():
    import b12x

    recipes = set(b12x.find_op("gemm.blockscaled").recipes)
    assert {"prq1", "prq2", "prq3"} <= recipes


def test_a4_plane_borrows_exact_storage_and_copies_a_prefix_view():
    """Zero-copy only for an exactly sized allocation: a prefix view of a larger
    buffer is copied, so the prepared plane does not retain the whole buffer."""
    from b12x.moe.fused_moe.weights import _aligned_prq2_a4_plane

    exact = torch.arange(64, dtype=torch.int32).view(2, 32)
    assert _aligned_prq2_a4_plane(exact) is exact
    backing = torch.arange(256, dtype=torch.int32)
    prefix = backing[:64].view(2, 32)
    assert prefix.is_contiguous() and prefix.storage_offset() == 0
    plane = _aligned_prq2_a4_plane(prefix)
    assert plane.data_ptr() != backing.data_ptr() and torch.equal(plane, prefix)
    assert plane.untyped_storage().nbytes() == prefix.numel() * 4


def test_dense_packer_does_not_retain_a_larger_buffer():
    """A packed plane that is a view of a larger allocation is copied."""
    from b12x.gemm.blockscaled._prq import _own_storage

    exact = torch.arange(32, dtype=torch.uint8)
    assert _own_storage(exact) is exact
    prefix = torch.arange(256, dtype=torch.uint8)[:32]
    owned = _own_storage(prefix)
    assert torch.equal(owned, prefix)
    assert owned.untyped_storage().nbytes() == 32


def test_p2_row_planes_stage_limit_drops_one_stage_at_odd_k64():
    """Gemma 4 FC2 (K = I = 704, 11 K64 units) at K128 tiles: 4 stages, not 5."""
    assert prq_codec.p2_row_planes_max_stages(128, 704) == 4
    assert prq_codec.p2_row_planes_max_stages(128, 768) == 5
    assert prq_codec.p2_row_planes_max_stages(64, 704) == 8


def test_codec_helpers_take_uint8_seed_bytes():
    """uint8 seed bytes (also at an odd address or transposed) decode as the words."""
    words = torch.randint(0, 65536, (4, 16), dtype=torch.int32).to(torch.uint16)
    raw = words.view(torch.uint8)
    buffer = torch.zeros(raw.numel() + 1, dtype=torch.uint8)
    buffer[1:] = raw.flatten()
    odd = buffer[1:].view(raw.shape)  # storage offset 1: an odd address
    transposed = raw.t().contiguous().t()  # the same bytes, not contiguous
    # "Contiguous" with an odd stride on its size-1 dimension.
    odd_stride = torch.zeros(raw.numel() + 1, dtype=torch.uint8).as_strided(
        (1, *raw.shape), (raw.numel() + 1, raw.shape[1], 1)
    )
    odd_stride.copy_(raw[None])
    assert odd_stride.is_contiguous() and odd_stride.stride(0) % 2
    for codec in (P1, P2):
        groups = 16 * codec.values_per_seed // 128
        scales = torch.full((4, groups), 0.5).to(torch.float8_e4m3fn)
        expected = expand_words(codec, words)
        for seeds in (raw, odd, transposed):
            assert torch.equal(expand_words(codec, seeds), expected)
        assert torch.equal(expand_words(codec, odd_stride), expected[None])
        assert torch.equal(
            decode(codec, odd, scales, 128), decode(codec, words, scales, 128)
        )
    p3 = pack_p3_seeds(torch.randint(0, 4096, (4, 32)))
    assert torch.equal(unpack_p3_seeds(p3.view(torch.uint8)), unpack_p3_seeds(p3))
    assert torch.equal(expand_words(P3, p3.view(torch.uint8)), expand_words(P3, p3))
    assert unpack_p3_seeds(
        pack_p3_seeds(torch.zeros(0, 8, dtype=torch.int64))
    ).shape == (0, 8)
    with pytest.raises(ValueError, match="multiple of 3 bytes"):
        unpack_p3_seeds(torch.zeros(1, 4, dtype=torch.uint8))
    with pytest.raises(ValueError, match="int32 or uint8"):
        unpack_p3_seeds(torch.zeros(1, 3, dtype=torch.int16))


def test_prq2_weights_reject_invalid_scale_inputs():
    """Error paths of the optional A4 scale inputs and of the scale planes."""
    from b12x.moe.fused_moe.weights import PRQ2Weights

    seeds = torch.zeros(2, 128, 64, dtype=torch.uint8)
    scales = torch.zeros(2, 128, 2).to(torch.float8_e4m3fn)
    one = torch.ones(1)
    base = (seeds, scales, seeds, scales)
    for words in (seeds.view(torch.uint16), seeds.view(torch.int32)):
        with pytest.raises(TypeError, match=r"uint8 seed bytes.*view\(torch.uint8\)"):
            PRQ2Weights(words, scales, seeds, scales)
    with pytest.raises(ValueError, match="both prefill globals"):
        PRQ2Weights(*base, w13_prefill_global=torch.ones(2))
    with pytest.raises(ValueError, match="both input scales"):
        PRQ2Weights(*base, w13_input_scale=one)
    with pytest.raises(TypeError, match="one float32 value"):
        PRQ2Weights(*base, w13_input_scale=one.double(), w2_input_scale=one)
    with pytest.raises(TypeError, match="one float32 value"):
        PRQ2Weights(*base, w13_input_scale=torch.ones(2), w2_input_scale=one)
    with pytest.raises(TypeError, match="w13_scales"):
        PRQ2Weights(seeds, scales.view(torch.uint8), seeds, scales)
    with pytest.raises(ValueError, match="three dimensions"):
        PRQ2Weights(seeds, scales[0], seeds, scales)
    for bad in (2.0, one.double(), torch.ones(3), torch.ones(2, 1)):
        with pytest.raises(TypeError, match=r"float32 tensor \[1\] or \[2\]"):
            PRQ2Weights(*base, w2_weight_scale_2=bad)
    PRQ2Weights(*base, w13_weight_scale_2=torch.ones(2), w2_weight_scale_2=one[0])


def test_prq_expert_scale_2_rejects_invalid_values():
    for module in ("cuda.bindings", "cutlass"):  # the W4A16 kernel package imports both
        pytest.importorskip(module)
    from b12x.moe._shared.kernels.w4a16.prq2 import _expert_scale_2

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            _expert_scale_2(torch.tensor([1.0, bad]), 2, "cpu")
    with pytest.raises(TypeError, match=r"float32 tensor \[1\] or \[2\]"):
        _expert_scale_2(torch.ones(3), 2, "cpu")
    parameter = torch.nn.Parameter(torch.ones(1))
    with torch.inference_mode():  # a normal tensor without autograd history
        value = _expert_scale_2(parameter, 2, "cpu")
    assert not value.is_inference() and not value.requires_grad
    assert torch.equal(value, torch.ones(2))
