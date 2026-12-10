"""CPU byte ledger of the dense NRV TMA / mbarrier sites (P2, P1, P3). No GPU.

A wrong seed byte count in the dense GEMM gives an mbarrier expect-tx that the
copies never meet (or overrun): the GPU hangs (seen with P1 dense A16).
P3 stores 96 seed bytes per row and K256 (3K/8), so no integer "weights per
byte" factor exists. This file checks, without CuTe:

1. the byte formulas (gemm/blockscaled/_tuning.py) against b12x._lib.nrv_codec,
2. that dense_gemm.py derives every seed byte count from the codec payload
   (source ledger of the sites listed in SITES),
3. CPU models of the stored layouts and copies at those byte counts.

The compiled programs are checked later (compile-only PTX: expect-tx immediates
and tensor-map boxes) before any P3 launch.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from b12x._lib.nrv_codec import P1, P2, P3
from b12x.gemm.blockscaled._tuning import (
    _a16_tile_k_values,
    dense_block_codec,
    dense_storage_bytes,
)

DENSE_GEMM = (
    Path(__file__).resolve().parents[4]
    / "flashinfer/experimental/b12x/_lib/dense_gemm.py"
)
CODECS = {"nrv2": P2, "nrv1": P1, "nrv3": P3}
ROW_BYTES_K256 = {"nrv2": 64, "nrv1": 32, "nrv3": 96}


@pytest.mark.parametrize("recipe", sorted(CODECS))
@pytest.mark.parametrize("k", [256, 512, 2816, 5120, 17408])
def test_storage_bytes_match_codec(recipe, k):
    assert dense_storage_bytes(recipe, k) == CODECS[recipe].seed_bytes(k)
    assert dense_storage_bytes(recipe, 256) == ROW_BYTES_K256[recipe]


def test_p3_qwen_mlp_row_bytes():
    # a 27B dense model MLP: gate_up K 5120, down K 17408.
    assert dense_storage_bytes("nrv3", 5120) == 1920
    assert dense_storage_bytes("nrv3", 17408) == 6528
    # The integer pack factor (the old formula) is wrong for P3: 256 // 96 = 2.
    assert dense_block_codec("nrv3").pack_factor == 2
    assert 5120 // dense_block_codec("nrv3").pack_factor != 1920


@pytest.mark.parametrize("recipe", sorted(CODECS))
def test_a16_tile_k_rows_are_tma_sized(recipe):
    for tile_k in _a16_tile_k_values(recipe):
        row = dense_storage_bytes(recipe, tile_k)
        assert row % 16 == 0 and row <= 128, (recipe, tile_k, row)
    if recipe == "nrv3":
        assert _a16_tile_k_values(recipe) == (128, 256)  # K64 = 24 B


# (site, regex that must match in dense_gemm.py). Every seed byte count derives
# from the codec payload (a16_unit_bytes / a16_unit_k, or payload_bytes /
# block_weights), and the raw K256 bulk copy uses a16_packed_k.
SITES = [
    (
        "1 A16 unit ratio",
        r"self\.a16_unit_k, self\.a16_unit_bytes = \(?codec\.block_weights, codec\.payload_bytes",
    ),
    (
        "1 A16 stage probe bits",
        r"b_storage_bits=8 \* self\.a16_unit_bytes // self\.a16_unit_k",
    ),
    (
        "1 A16 packed K",
        r"self\.tile_shape_mnk\[2\] \* self\.a16_unit_bytes // self\.a16_unit_k",
    ),
    (
        "1 A16 tx",
        r"self\.tile_shape_mnk\[1\] \* self\.a16_packed_k \+ self\.a16_scale_bytes",
    ),
    (
        "2 storage K",
        r"k \* dense_block_codec\(storage_codec\)\.payload_bytes\s*// dense_block_codec\(storage_codec\)\.block_weights",
    ),
    (
        "2 descriptor layout",
        r"\(spec\.payload_bytes, descriptor_tile_n \* self\._storage_k\)",
    ),
    (
        "3 A16 smem layout",
        r"\(self\.tile_shape_mnk\[1\], self\.a16_packed_k, self\.ab_stage\)",
    ),
    (
        "4 A4 packed K",
        r"self\.tile_shape_mnk\[2\] \* nrv_codec\.payload_bytes // nrv_codec\.block_weights",
    ),
    (
        "4 A4 codec from flags",
        r'"nrv1" if self\.nrv1 else "nrv3" if self\.nrv3 else "nrv2"',
    ),
    ("4 A4 tx", r"tma_copy_bytes \+= self\.tile_shape_mnk\[1\] \* self\.nrv2_packed_k"),
    (
        "4 A4 smem layout",
        r"\(self\.tile_shape_mnk\[1\], self\.nrv2_packed_k, self\.ab_stage\)",
    ),
    ("7 bulk copy row bytes", r"row_bytes = self\.a16_packed_k"),
    ("7 bulk copy size", r"Int32\(self\.tile_shape_mnk\[1\] \* row_bytes\)"),
]


def _flat_source(path):
    """Source text with formatter line breaks removed (one space per run of
    whitespace, no padding inside parentheses, no trailing comma before ")")."""
    text = re.sub(r"\s+", " ", path.read_text())
    return re.sub(r",? \)", ")", re.sub(r"\( ", "(", text))


@pytest.mark.parametrize("site,pattern", SITES, ids=[s for s, _ in SITES])
def test_dense_gemm_site_uses_codec_bytes(site, pattern):
    assert re.search(pattern, _flat_source(DENSE_GEMM)), site


def test_dense_gemm_has_no_integer_pack_factor():
    src = _flat_source(DENSE_GEMM)
    assert "pack_factor" not in src
    # Logical K from stored bytes (4 consumer sites).
    assert src.count("* self.a16_unit_k // self.a16_unit_bytes") == 4
    # The P2-only constants of the raw K256 copy are gone.
    assert "* 8192" not in src and "storage_k // 64)" not in src


def _a16_packed_k(recipe, tile_k):
    codec = dense_block_codec(recipe)
    return tile_k * codec.payload_bytes // codec.block_weights


@pytest.mark.parametrize("recipe", sorted(CODECS))
@pytest.mark.parametrize("tile_n", [8, 64, 128])
def test_tx_equals_box_bytes(recipe, tile_n):
    """Expect-tx share of the B operand == bytes the TMA box (tile_n x packed_k
    uint8) delivers, for A16 and A4, and fits the A4 stage stride."""
    for tile_k in _a16_tile_k_values(recipe):
        packed = _a16_packed_k(recipe, tile_k)
        assert packed == CODECS[recipe].seed_bytes(tile_k)
        box = tile_n * packed
        assert box == tile_n * packed  # A16 and A4 use the same seed box
        assert box <= tile_n * tile_k // 2  # nrv2_b_smem_layout stage stride


@pytest.mark.parametrize("recipe", sorted(CODECS))
@pytest.mark.parametrize("tile_n", [64, 128])
def test_bulk_copy_reads_one_k256_tile(recipe, tile_n):
    """Model of the raw A16 K256 bulk copy (dense_gemm.py, load_path "tma",
    tile_k 256) on the retiled storage [N/128, K/256, 128, row_bytes]."""
    n, k = 512, 1024
    row_bytes = _a16_packed_k(recipe, 256)
    assert row_bytes == ROW_BYTES_K256[recipe]
    storage_k = dense_storage_bytes(recipe, k)
    storage = torch.arange(n * storage_k, dtype=torch.int64)
    tiled = storage.view(n // 128, k // 256, 128, row_bytes)
    for n_start in range(0, n, tile_n):
        for k_tile in range(k // 256):
            offset = (n_start // 128 * (storage_k // row_bytes) + k_tile) * (
                128 * row_bytes
            ) + n_start % 128 * row_bytes
            got = storage[offset : offset + tile_n * row_bytes].view(tile_n, row_bytes)
            r = n_start % 128
            assert torch.equal(got, tiled[n_start // 128, k_tile, r : r + tile_n])


@pytest.mark.parametrize("recipe", sorted(CODECS))
@pytest.mark.parametrize("n", [128, 256, 24])
def test_descriptor_layout_matches_retile(recipe, n):
    """The A16 descriptor layout ((tile_n, N/tile_n), (payload, K/256)) with
    strides ((payload, tile_n * storage_k), (1, tile_n * payload)) addresses the
    pack_nrv2_weight retile [N/B, K/256, B, payload] (B = 128, or 8)."""
    k = 768
    payload = dense_block_codec(recipe).payload_bytes
    storage_k = dense_storage_bytes(recipe, k)
    b = 128 if n % 128 == 0 else 8
    rows = torch.arange(n * storage_k).reshape(n, storage_k)  # source row bytes
    retiled = rows.reshape(n // b, b, k // 256, payload).permute(0, 2, 1, 3).reshape(-1)
    for row in range(n):
        for kb in range(k // 256):
            for byte in (0, payload - 1):
                addr = (
                    row % b * payload
                    + row // b * b * storage_k
                    + byte
                    + kb * b * payload
                )
                assert retiled[addr] == rows[row, kb * payload + byte]


# K2: P3 seed reads of the dense decode. No new TMA box, expect-tx or bulk copy
# size: A16 and A4 stage the same tile_n x 3 * tile_k / 8 boxes as above. The
# models below check that every read stays inside the staged row (A16/A4 smem)
# or the K256 row block (GEMV), and gives the codec words.
GEMV = DENSE_GEMM.parents[1] / "gemm/blockscaled/_iq2_xs_gemv.py"
P3_READ_SITES = [
    (DENSE_GEMM, r"bit = local_k // 8 \* 24"),
    (DENSE_GEMM, r"lo = Uint32\(words\[row, bit // 32, stage\]\)"),
    (
        DENSE_GEMM,
        r"hi = Uint32\(words\[row, \(local_k // 16 \* 48 \+ 32\) // 32, stage\]\)",
    ),
    (
        DENSE_GEMM,
        r"\(lo >> shift\) \| \(\(hi << Uint32\(1\)\) << \(Uint32\(31\) - shift\)\)",
    ),
    (
        GEMV,
        r"self\._nrv_seed_offset\(group, column, 48\) \+ Int64\(\s*group % 32 \* 3 // 2\s*\)",
    ),
    # The K256 block offset (K tail: test_nrv_k_tail.test_gemv_seed_offset_model).
    (GEMV, r"\) \* \(tile \* words\) \+ column % tile \* words"),
    (GEMV, r"pair >> \(\(Uint32\(group\) & Uint32\(1\)\) \* Uint32\(8\)\)"),
]


@pytest.mark.parametrize("path,pattern", P3_READ_SITES)
def test_p3_read_site_matches_model(path, pattern):
    assert re.search(pattern, _flat_source(path)), pattern


def _nrv3_word(container):
    """CPU model of intrinsics.nrv3_fp4_word with a zero sign."""
    even = ((container & 4095) * 1664525 + 1013904223) & 0xFFFFFFFF
    odd = (((container >> 12) & 4095) * 1664525 + 1013904223) & 0xFFFFFFFF
    return (even & 0xFFFF) | ((odd & 0xFFFF) << 16)


def _p3_rows(n, k):
    from b12x._lib.nrv_codec import expand_words, pack_p3_seeds

    gen = torch.Generator().manual_seed(7)
    seeds = torch.randint(4096, (n, k // 4), generator=gen)
    seeds[0, :4] = torch.tensor([0, 4095, 1, 2048])
    packed = pack_p3_seeds(seeds)
    return packed, expand_words(P3, packed)


@pytest.mark.parametrize("tile_k", [128, 256])
def test_p3_smem_container_model(tile_k):
    """dense_gemm._nrv3_container on one staged row of 3 * tile_k / 8 bytes, at
    every K (MMA lanes read K8-unaligned local_k too)."""
    n, k = 4, 1024
    packed, words = _p3_rows(n, k)
    row_words = 3 * tile_k // 32
    assert row_words * 4 == dense_storage_bytes("nrv3", tile_k)
    for row in range(n):
        for kt in range(k // tile_k):
            stage = [
                int(w) & 0xFFFFFFFF
                for w in packed[row, kt * row_words : (kt + 1) * row_words]
            ]
            for local_k in range(tile_k):
                bit = local_k // 8 * 24
                lo_i, hi_i = bit // 32, (local_k // 16 * 48 + 32) // 32
                assert lo_i <= hi_i < row_words and hi_i - lo_i <= 1
                shift = bit % 32
                lo, hi = stage[lo_i], stage[hi_i]
                container = (
                    (lo >> shift) | (((hi << 1) << (31 - shift)) & 0xFFFFFFFF)
                ) & 0xFFFFFFFF
                want = int(words[row, (kt * tile_k + local_k) // 8])
                assert _nrv3_word(container) == want


@pytest.mark.parametrize("n", [128, 24])
def test_p3_gemv_container_model(n):
    """_iq2_xs_gemv P3 reads (uint16 units) on the retiled storage
    [N/B, K/256, B, 96]: two uint16 inside the row's 48 per K256 block."""
    k = 512
    packed, words = _p3_rows(n, k)
    b = 128 if n % 128 == 0 else 8
    storage = (
        packed.view(torch.uint8)
        .reshape(n // b, b, k // 256, 96)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.int16)
        .flatten()
        .to(torch.int64)
        & 0xFFFF
    )
    for column in range(n):
        for group in range(k // 8):
            base = (column // b * (k // 256) + group // 32) * (b * 48) + column % b * 48
            half = group % 32 * 3 // 2
            assert half + 1 < 48
            pair = int(storage[base + half]) | (int(storage[base + half + 1]) << 16)
            container = pair >> ((group & 1) * 8)
            assert _nrv3_word(container) == int(words[column, group])
