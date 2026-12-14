"""Dense PRQ K tail: K % 64 == 0 with K % 256 != 0 (P1, P2, P3 at G128, G32, G16).

pack_weight keeps every whole K256 block in the layout of K % 256 == 0 and
stores the tail of each B-row block (B = 128 if N % 128 == 0, else 8) as K64
units [B, row_bytes / 4]. The scales are [N, ceil(K / G)]; the metadata is the
whole units followed by one partial unit [N, ceil((K % unit) / G)]. Nothing is
padded. Kernels load the whole blocks as before and the tail in K64 units.

The CPU cases model the stored layout and the GEMV and kernel offsets. The GPU
cases compare A16, the SIMT GEMV and A4 with exact oracles and references.
"""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from b12x._lib.prq_codec import P2, P3, decode, p1_active, pack_p3_seeds
from tests.infra.test_helpers.parametrize import parametrize_product

from .test_prq2 import (
    _assert_close,
    _device,
    _fp4_scale_offsets,
    _quantized_activation_reference,
)

FAMILIES = ("prq2", "prq1", "prq3")
GROUPS = (128, 32, 16)
CASES = [(family, group) for family in FAMILIES for group in GROUPS]
CASE_IDS = [f"{family}_g{group}" for family, group in CASES]
TAIL_K = (64, 192, 320, 384, 2112)
# GPU oracle cells: every codec and group, each at two (K, N) pairs that together
# cover every tail (64, 128, 192 mod 256) and both B-row blocks (B 128, B 8).
TAIL_KN = [(64, 256), (192, 136), (320, 256), (2112, 136), (384, 136)]
# Regular runs: two cells per codec and group; --full: every codec x (K, N) cell.
ORACLE_REGULAR = [
    (case, TAIL_KN[(i + j) % 5]) for i, case in enumerate(CASES) for j in (0, 2)
]
NATIVE_CASES = [
    (("prq1", 64), (320, 256)),
    (("prq2", 64), (2112, 136)),
    (("prq3", 256), (2112, 136)),
]
oracle_grid = parametrize_product(
    {"family,group": CASES + [case for case, _ in NATIVE_CASES], "k,n": TAIL_KN},
    regular=ORACLE_REGULAR + NATIVE_CASES,
    ids=lambda case: f"{case[0][0]}_g{case[0][1]}-k{case[1][0]}-n{case[1][1]}",
)
ROW_BYTES = {"prq2": 64, "prq1": 32, "prq3": 96}  # seed bytes per row and K256


def _block_codec_module():
    path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/_lib/quant/block_codec.py"
    )
    spec = importlib.util.spec_from_file_location("prq_tail_block_codec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _codec(family):
    return {"prq2": P2, "prq1": p1_active(), "prq3": P3}[family]


def _seeds(family, n, k):
    if family == "prq3":
        return pack_p3_seeds((torch.arange(n * (k // 4)) % 4096).reshape(n, k // 4))
    per_seed = 8 if family == "prq2" else 16
    seeds = (torch.arange(n * (k // per_seed)) % 65536).reshape(n, k // per_seed)
    return seeds.to(torch.uint16)


def _weights(family, n, k, group, *, all_scales=False):
    """Seeds over every seed value, [N, ceil(K/G)] signed scales, BF16 reference."""
    seeds = _seeds(family, n, k)
    groups = (k + group - 1) // group
    index = torch.arange(n * groups).reshape(n, groups)
    if all_scales:
        raw = ((index % 127) | (((index // 127) % 2) << 7)).to(torch.uint8)
        scales = raw.view(torch.float8_e4m3fn)
    else:
        values = torch.tensor([0.03125, -0.0625, 0.125, -0.015625])
        scales = values[index % 4].to(torch.float8_e4m3fn)
    unit = torch.ones(n, k // 16).to(torch.float8_e4m3fn)
    codes = decode(_codec(family), seeds, unit, 16)
    reference = codes * scales.float().repeat_interleave(group, dim=1)[:, :k]
    return seeds, scales, reference.bfloat16()


def _layout(seed_bytes, n, k, row_bytes):
    """Reference stored bytes [N, K * row_bytes / 256] (pack_weight must match)."""
    block = 128 if n % 128 == 0 else 8
    whole = k // 256 * row_bytes
    parts = [
        seed_bytes[:, :whole]
        .reshape(n // block, block, k // 256, row_bytes)
        .permute(0, 2, 1, 3)
        .reshape(n // block, block * whole)
    ]
    if k % 256:
        tail = row_bytes // 4 * (k % 256 // 64)
        parts.append(
            seed_bytes[:, whole:]
            .reshape(n // block, block, k % 256 // 64, row_bytes // 4)
            .permute(0, 2, 1, 3)
            .reshape(n // block, block * tail)
        )
    return torch.cat(parts, dim=1).reshape(n, -1)


def _metadata(scales, group, k):
    """Reference metadata: whole units [unit, N, unit_bytes], then the partial unit."""
    raw = scales.view(torch.uint8)
    n = raw.shape[0]
    unit_k = 256 if group == 128 else 128
    unit_bytes = unit_k // group
    whole = k // unit_k * unit_bytes
    units = raw[:, :whole].reshape(n, -1, unit_bytes).permute(1, 0, 2)
    if whole == raw.shape[1]:
        return units.contiguous()
    return torch.cat((units.reshape(-1), raw[:, whole:].reshape(-1)))


# CPU: metadata contract and offset models.


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("group", GROUPS)
def test_decode_trims_partial_group(family, group):
    """prq_codec.decode at K 192 with ceil(K/G) scales equals per-group scaling."""
    k = 192
    seeds = _seeds(family, 4, k)
    scales = (torch.arange(4 * ((k + group - 1) // group)) % 7 - 3).float()
    scales = (scales.reshape(4, -1) * 0.125).to(torch.float8_e4m3fn)
    unit = torch.ones(4, k // 16).to(torch.float8_e4m3fn)
    codes = decode(_codec(family), seeds, unit, 16)
    per_k = scales.float()[:, torch.arange(k) // group]
    assert torch.equal(decode(_codec(family), seeds, scales, group), codes * per_k)
    extra = torch.cat((scales, scales[:, :1]), dim=1)
    with pytest.raises(ValueError, match="ceil"):
        decode(_codec(family), seeds, extra, group)


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("k", TAIL_K + (512,))
def test_metadata_shape(group, k):
    module = _block_codec_module()
    name = module.prq_codec_name("prq2", group)
    scales = torch.zeros(24, (k + group - 1) // group, dtype=torch.uint8)
    assert module.prq_metadata_shape(name, 24, k) == tuple(
        _metadata(scales, group, k).shape
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", TAIL_K)
@pytest.mark.parametrize("n", [16, 256])
def test_gemv_seed_offset_model(family, k, n):
    """_prq_gemv.PRQGemv._prq_seed_offset plus the in-block term of each codec."""
    words = ROW_BYTES[family] // 2
    inner = {
        "prq2": lambda g: g,
        "prq1": lambda g: g // 2,
        "prq3": lambda g: g * 3 // 2,
    }
    row_words = k * words // 256
    # Each uint16 holds its (row, word) id modulo 2^15.
    ids = (
        torch.arange(n)[:, None] * row_words + torch.arange(row_words)[None, :]
    ) % 32768
    seed_bytes = ids.to(torch.int16).view(torch.uint8).reshape(n, -1)
    flat = _layout(seed_bytes, n, k, words * 2).reshape(-1).view(torch.int16)
    tile = 128 if n % 128 == 0 else 8
    for column in range(n):
        for group in range(k // 8):
            if group // 32 < k // 256:
                offset = (
                    column // tile * (tile * k * words // 256)
                    + group // 32 * (tile * words)
                    + column % tile * words
                )
            else:
                offset = (
                    column // tile * (tile * k * words // 256)
                    + k // 256 * tile * words
                    + group % 32 // 8 * ((tile - 1) * (words // 4))
                    + column % tile * (words // 4)
                )
            got = int(flat[offset + inner[family](group % 32)])
            assert got == int(ids[column, inner[family](group)])


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("k", TAIL_K)
def test_tail_scale_model(group, k):
    """DenseGemmKernel._prq_tail_scale and PRQGemv._prq_scale: one byte per group."""
    n = 24
    raw = torch.arange(n * ((k + group - 1) // group)) % 251
    raw = raw.reshape(n, -1).to(torch.uint8)
    flat = _metadata(raw.view(torch.float8_e4m3fn), group, k).reshape(-1)
    unit_k = 256 if group == 128 else 128
    unit_bytes = unit_k // group
    full = k // unit_k
    partial = (k % unit_k + group - 1) // group
    for column in range(n):
        for kk in range(0, k, 8):
            if kk // unit_k < full:
                meta = (kk // unit_k * n + column) * unit_bytes + kk % unit_k // group
            else:
                meta = full * unit_bytes * n + column * partial + kk % unit_k // group
            assert flat[meta] == raw[column, kk // group]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", TAIL_K)
@pytest.mark.parametrize("n,tile_n", [(256, 128), (256, 64), (136, 128), (136, 64)])
@pytest.mark.parametrize("tile_k", [64, 128, 256])
def test_tail_copy_model(family, k, n, tile_n, tile_k):
    """DenseGemmKernel._copy_prq_tail_b sources and the tail view of each stage."""
    row_bytes = ROW_BYTES[family]
    unit_bytes = row_bytes // 4
    row_storage = k * row_bytes // 256
    ids = torch.arange(n * row_storage).reshape(n, row_storage)
    stored = _layout((ids % 251).to(torch.uint8), n, k, row_bytes).reshape(-1)
    logical = (ids % 251).to(torch.uint8)
    block = 128 if n % 128 == 0 else 8
    bulk = k - k % 256
    tail_start = bulk // 256 * row_bytes
    for n_tile in range((n + tile_n - 1) // tile_n):
        n_start = n_tile * tile_n
        for k_tile in range(bulk // tile_k, (k + tile_k - 1) // tile_k):
            first = (k_tile * tile_k - bulk) // 64
            units = min(tile_k // 64, (k - k_tile * tile_k) // 64)
            stage = torch.full(
                (tile_n * tile_k // 64 * unit_bytes,), 255, dtype=torch.uint8
            )
            for j in range(units):
                unit = first + j
                if block >= tile_n:
                    src = (
                        n_start // block * (block * row_storage)
                        + block * tail_start
                        + unit * (block * unit_bytes)
                        + n_start % block * unit_bytes
                    )
                    size = tile_n * unit_bytes
                    stage[j * size : (j + 1) * size] = stored[src : src + size]
                else:
                    for chunk in range(tile_n // block):
                        row = n_start + chunk * block
                        if row < n:
                            src = (
                                row * row_storage
                                + block * tail_start
                                + unit * (block * unit_bytes)
                            )
                            size = block * unit_bytes
                            dst = (j * tile_n + chunk * block) * unit_bytes
                            stage[dst : dst + size] = stored[src : src + size]
            # Tail view: (row, (byte, unit)) with strides (unit_bytes, (1, tile_n * unit_bytes)).
            for row in range(min(tile_n, n - n_start)):
                for j in range(units):
                    for byte in range(unit_bytes):
                        got = stage[row * unit_bytes + j * tile_n * unit_bytes + byte]
                        column = (first + j) * unit_bytes + byte
                        assert got == logical[n_start + row, tail_start + column]


# GPU: storage, exact oracles, A4 against NVFP4 and the quantized reference.


def _pack(family, seeds, scales, device):
    from b12x.gemm import blockscaled

    return blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe=family
    )


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("k", TAIL_K)
@pytest.mark.parametrize("n", [256, 136])
def test_storage_has_no_padding(family, group, k, n):
    device = _device()
    seeds, scales, _ = _weights(family, n, k, group, all_scales=True)
    weight = _pack(family, seeds, scales, device)
    assert weight.in_features == k
    assert weight.padded_in_features == k
    assert weight.values.shape == (n, k * ROW_BYTES[family] // 256)
    seed_bytes = seeds.contiguous().view(torch.uint8).reshape(n, -1)
    assert torch.equal(
        weight.values.cpu(), _layout(seed_bytes, n, k, ROW_BYTES[family])
    )
    assert torch.equal(weight.metadata.cpu(), _metadata(scales, group, k))
    assert weight.metadata.numel() == n * ((k + group - 1) // group)


def _a16_tiles(family):
    tiles = [(16, 128, 256), (8, 64, 128), (16, 64, 128), (1, 4, 256)]
    if family == "prq2":
        tiles.append((16, 128, 64))
    return tiles


@oracle_grid
def test_a16_and_gemv_match_oracle(family, group, k, n):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(family, n, k, group, all_scales=True)
    weight = _pack(family, seeds, scales, device)
    assert weight.metadata.numel() == scales.numel()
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


@oracle_grid
def test_a4_matches_oracle(family, group, k, n):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(family, n, k, group, all_scales=True)
    weight = _pack(family, seeds, scales, device)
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


def _expanded_fp4(family, seeds, scales, group, k):
    """Equivalent NVFP4 operand: per-word signs, one SF16 byte per K16 block."""
    from b12x._lib.prq_codec import expand_words

    words = expand_words(_codec(family), seeds)
    n = words.shape[0]
    raw = scales.view(torch.uint8).to(torch.int64)
    sign = (raw >> 7).repeat_interleave(group // 8, dim=1)[:, : k // 8]
    words = words ^ (sign * 0x88888888)
    packed = ((words[..., None] >> (8 * torch.arange(4))) & 255).to(torch.uint8)
    metadata = torch.zeros(
        ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512, dtype=torch.uint8
    )
    metadata[_fp4_scale_offsets(n, k, "cpu")] = (
        (raw & 127).to(torch.uint8).repeat_interleave(group // 16, dim=1)[:, : k // 16]
    )
    return packed.reshape(n, k // 2), metadata


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("m,n,k", [(1, 136, 192), (128, 256, 320), (512, 2816, 2112)])
def test_a4_matches_quantized_reference_and_nvfp4(family, group, m, n, k):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(family, n, k, group)
    payload, expanded_scales = _expanded_fp4(family, seeds, scales, group, k)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    compact = _pack(family, seeds, scales, device)
    expanded = blockscaled.pack_weight(
        payload.to(device),
        expanded_scales.to(device),
        global_scale=unit,
        recipe="nvfp4",
    )
    generator = torch.Generator(device=device).manual_seed(77 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    with prepared(source, expanded, **options) as nvfp4_plan:
        control = blockscaled.mm(
            source, expanded, plan=nvfp4_plan, activation_global_scale=unit
        )
    with prepared(source, compact, **options) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        actual = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=unit
        )
        expected = _quantized_activation_reference(
            state, source, unit, reference.to(device)
        )
    _assert_close(actual, expected)
    torch.testing.assert_close(actual, control, rtol=0, atol=0)


# Gemma 4 26B-A4B dense MLP down projection: N 2816 (hidden), K 2112 (I).
# Decode runs A16 (N 1 SIMT GEMV, N 16 A16 GEMM), prefill A4 (N 128, 4096). The
# lane gate also ran N 1/8/32/128/512/4096 in both modes (KTAIL/WORKLOG.md).
GEMMA_DOWN = (2816, 2112)
GEMMA_CELLS = [("a16", 1), ("a16", 16), ("quantized", 128), ("quantized", 4096)]


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("mode,m", GEMMA_CELLS)
def test_gemma_down_gate(family, group, m, mode):
    """A16 against reference dequant + FP32 GEMM; A4 against the quantized reference."""
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    n, k = GEMMA_DOWN
    seeds, scales, reference = _weights(family, n, k, group)
    weight = _pack(family, seeds, scales, device)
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


@pytest.mark.parametrize("family,group", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("m", [1, 8])
@pytest.mark.parametrize("mode", ["a16", "quantized"])
def test_graph_replay(family, group, m, mode):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = GEMMA_DOWN
    seeds, scales, _ = _weights(family, n, k, group)
    weight = _pack(family, seeds, scales, device)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    options = (
        dict(activation_mode="a16")
        if mode == "a16"
        else dict(activation_mode="quantized", activation_global_scale=unit)
    )
    extra = {} if mode == "a16" else dict(activation_global_scale=unit)
    with prepared(source, weight, **options) as plan:
        blockscaled.mm(source, weight, plan=plan, **extra)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = blockscaled.mm(source, weight, plan=plan, **extra)
        try:
            for changed in (-torch.ones_like(source), torch.randn_like(source)):
                source.copy_(changed)
                graph.replay()
                eager = blockscaled.mm(source, weight, plan=plan, **extra)
                torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        finally:
            graph.reset()


@pytest.mark.parametrize("k", [192, 320, 2112])
@pytest.mark.parametrize("m", [1, 8, 512])
@pytest.mark.parametrize("mode", ["a16", "quantized"])
def test_stock_nvfp4_k_tail(k, m, mode):
    """Stock B12X NVFP4 dense with K % 128 != 0 (unpadded [N, K/2] storage)."""
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    n = 2816
    seeds, scales, reference = _weights("prq2", n, k, 16)
    payload, expanded_scales = _expanded_fp4("prq2", seeds, scales, 16, k)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    weight = blockscaled.pack_weight(
        payload.to(device),
        expanded_scales.to(device),
        global_scale=unit,
        recipe="nvfp4",
    )
    reference = reference.to(device)
    generator = torch.Generator(device=device).manual_seed(31 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    if mode == "a16":
        with prepared(source, weight, activation_mode="a16") as plan:
            actual = blockscaled.mm(source, weight, plan=plan)
        _assert_close(actual, (source.float() @ reference.float().T).bfloat16())
        return
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    with prepared(source, weight, **options) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        actual = blockscaled.mm(source, weight, plan=plan, activation_global_scale=unit)
        expected = _quantized_activation_reference(state, source, unit, reference)
    _assert_close(actual, expected)


@pytest.mark.parametrize(
    "m,n,k", [(128, 256, 192), (1, 2816, 2112), (512, 256, 320), (1, 512, 4160)]
)
def test_native_nvfp4_k_tail(m, n, k):
    """Prequantized NVFP4 GEMM (the dense lowering and its config checks) at K % 128 == 64."""
    _device()
    from b12x.testing.reference.gemm import nvfp4_gemm_reference

    from .test_blockscaled import _make_quantized_operand, _mm_nvfp4, _prepared_nvfp4

    torch.manual_seed(7)
    lhs, lhs_scale = _make_quantized_operand((1, m, k), dtype=torch.bfloat16)
    rhs, rhs_scale = _make_quantized_operand((1, n, k), dtype=torch.bfloat16)
    with _prepared_nvfp4(lhs, rhs, lhs_scale, rhs_scale) as plan:
        actual = _mm_nvfp4(lhs, rhs, lhs_scale, rhs_scale, plan=plan)
    oracle = nvfp4_gemm_reference(
        lhs, rhs, lhs_scale, rhs_scale, k=k, dtype=torch.bfloat16
    )[0]
    torch.testing.assert_close(actual[:, :, 0], oracle, rtol=0, atol=0)
    from b12x._lib.utils import convert_sf_from_mma_layout
    from b12x.gemm import blockscaled

    alpha = (1.0 / (lhs_scale[0] * rhs_scale[0])).view(1)
    # Native operands without a plan (the direct dense_gemm launch; that entry
    # takes no out_dtype).
    unplanned = blockscaled.mm(
        lhs,
        rhs,
        alpha=alpha,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
    )
    torch.testing.assert_close(unplanned[:, :, 0], oracle, rtol=0, atol=0)
    # Serialized 2-D operands (blockscaled.mm_nvfp4, fixed serialized query).
    serialized = blockscaled.mm_nvfp4(
        lhs[0][:, :, 0],
        convert_sf_from_mma_layout(lhs[1], m=m, k=k, num_groups=1),
        rhs[0][:, :, 0],
        convert_sf_from_mma_layout(rhs[1], m=n, k=k, num_groups=1),
        alpha,
    )
    torch.testing.assert_close(serialized, oracle, rtol=0, atol=0)


@pytest.mark.parametrize("family,group", [("prq2", 128), ("prq1", 32), ("prq3", 16)])
@pytest.mark.parametrize("m", [1, 128])
def test_mm_nvfp4_input_k_tail(family, group, m):
    """A producer-quantized activation at the Gemma 4 down K (2112) gives the bits of mm."""
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    n, k = GEMMA_DOWN
    seeds, scales, _ = _weights(family, n, k, group)
    compact = _pack(family, seeds, scales, device)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    generator = torch.Generator(device=device).manual_seed(17 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    with prepared(source, compact, **options) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        state = getattr(state, "resolve_rows", lambda rows: state)(m)
        expected = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=unit
        )
        sf_start = state.offsets[0]
        scale_size = (m + 127) // 128 * ((k // 16 + 3) // 4) * 512
        values = state.workspace[: m * k // 2].view(m, k // 2).clone()
        block_scales = state.workspace[sf_start : sf_start + scale_size].clone()
        actual = blockscaled.mm_nvfp4_input(values, block_scales, compact, plan=plan)
    assert torch.equal(actual, expected)
