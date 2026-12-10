# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 MoE classes' device-free surfaces (:mod:`flashinfer.fused_moe.batch_invariant.spec_w4a16`): the reference
weight decode against a float64 model for every e2m1 code and UE8M0 scale byte, the scale layout the kernel reads, and the
receipt ``fingerprint("fused_moe_w4a16", ...)`` (the bf16 classes' dimensions, no architecture dimension)."""

import pytest
import torch

import flashinfer.batch_invariant as bi
from flashinfer.fused_moe import SiTU, SwiGLU

pytestmark = pytest.mark.cpu_only


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def test_reference_decode_is_exact_for_every_code_and_scale():
    """``deq(c, s) = bf16(e2m1(c)) * 2^(s - 127)`` is the float64 value rounded once to bf16, for all 16 codes x the 255
    non-NaN scale bytes: exact for ``s <= 252`` (``s = 0`` the bf16 subnormal ``2^-127``; the code 0x8 is -0), and at 253 /
    254 the codes whose product reaches ``2^128`` give +-inf, as one ``mul.rn`` does."""
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
    codes = torch.arange(256, dtype=torch.uint8)  # every byte: both nibbles
    w4 = codes.repeat(255, 1).view(255, 2, 128).contiguous()  # [255, 2, 128] -> K = 256
    s = torch.arange(0, 255, dtype=torch.uint8)  # 0x00 .. 0xFE
    sf = s.view(255, 1, 1).expand(255, 2, 8).contiguous()
    got = decode_mxfp4(w4, sf)
    nib = torch.stack([w4 & 0xF, w4 >> 4], dim=-1).reshape(255, 2, 256).long()
    sign = torch.where(nib & 8 != 0, -1.0, 1.0).to(torch.float64)
    v = sign * e2m1[nib & 7] * torch.exp2(s.double().view(255, 1, 1) - 127)
    ref = v.to(torch.bfloat16)
    exact = s <= 252
    assert torch.equal(ref[exact].double(), v[exact])  # representable: no rounding
    assert torch.equal(_bits(got), _bits(ref))
    big = ~exact
    assert ref[big].isinf().sum() > 0 and not ref.isnan().any()
    # the signed zeros survive the decode (code 0x8 at every scale)
    assert (_bits(got[nib == 8]) == -32768).all()


def test_scale_layout_is_a_copy():
    """The kernel's k-tile-major scale words and the row-major bytes are one copy of each other (no arithmetic)."""
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import (
        scales_ktile_major,
        scales_row_major,
    )

    g = torch.Generator().manual_seed(0)
    sf = torch.randint(0, 256, (3, 40, 512 // 32), generator=g, dtype=torch.uint8)
    st = scales_ktile_major(sf)
    assert st.dtype == torch.int32 and tuple(st.shape) == (3, 512 // 128, 40)
    assert torch.equal(scales_row_major(st), sf)
    # word (e, t, n) holds row n's bytes of blocks 4t .. 4t + 3, little-endian
    b = st.contiguous().view(torch.uint8).view(3, 4, 40, 4)
    assert torch.equal(b[1, 2, 7], sf[1, 7, 8:12])


def test_scale_layout_copies_an_odd_offset_view():
    """At one k-tile (K = 128) the k-tile-major permutation keeps the layout, so a contiguous view at an odd storage
    offset would reach the int32 view unchanged (and raise); the scales are copied instead, into a fresh aligned tensor."""
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import (
        scales_ktile_major,
        scales_row_major,
    )

    sf = (torch.arange(513) % 256).to(torch.uint8)[1:].view(1, 128, 4)
    assert sf.is_contiguous() and sf.storage_offset() == 1
    st = scales_ktile_major(sf)
    assert st.storage_offset() == 0 and st.data_ptr() % 16 == 0
    assert st.untyped_storage().data_ptr() != sf.untyped_storage().data_ptr()
    back = scales_row_major(st)
    assert torch.equal(back, sf)
    # and back: a copy too, not a view of the k-tile-major words
    assert back.untyped_storage().data_ptr() != st.untyped_storage().data_ptr()


def test_from_quantized_refuses_a_weight_at_an_unaligned_base():
    """The codes ``from_quantized`` holds as given (``w2``, and ``w1`` unless a gated ``w1`` is interleaved there) are TMA
    operands of the kernel and must start 16-byte aligned: a contiguous view one byte into its storage passes the shape
    and stride checks and is refused. An interleaved ``w1`` and the scales are fresh copies, so their offsets do not
    matter."""
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16

    def odd(t):  # the same bytes, one byte into a fresh storage
        v = torch.empty(t.numel() + 1, dtype=t.dtype)[1:].view(t.shape)
        return v.copy_(t)

    E, H, I = 1, 128, 128
    g = torch.Generator().manual_seed(0)
    w1 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8)
    s1 = torch.randint(118, 130, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s2 = torch.randint(118, 130, (E, H, I // 32), generator=g, dtype=torch.uint8)
    with pytest.raises(ValueError, match="w2 must start at a 16-byte-aligned"):
        MoEWeightsW4A16.from_quantized(w1, s1, odd(w2), s2)
    with pytest.raises(ValueError, match="w1 must start at a 16-byte-aligned"):
        MoEWeightsW4A16.from_quantized(odd(w1), s1, w2, s2, interleaved=True)
    w = MoEWeightsW4A16.from_quantized(odd(w1), odd(s1), w2, odd(s2))
    ref = MoEWeightsW4A16.from_quantized(w1, s1, w2, s2)
    for name in ("w1i", "s1t", "w2", "s2t"):
        assert getattr(w, name).data_ptr() % 16 == 0, name
        assert torch.equal(getattr(w, name), getattr(ref, name)), name


def test_receipt_names_the_bf16_class_and_the_decode():
    """``fingerprint("fused_moe_w4a16", ...)``: the bf16 classes' dimensions under their bounds plus the 128-element decode
    stage of H and I; distinct from the bf16 class's receipt (another input: the stored MXFP4 weights), no architecture
    dimension."""
    from flashinfer.fused_moe.batch_invariant import spec as S
    from flashinfer.fused_moe.batch_invariant.spec_w4a16 import spec_fingerprint_w4a16

    assert bi.class_name("fused_moe_w4a16") == "moe.w4a16"
    kimi = dict(H=3584, I=3072, top_k=16, num_experts=112)
    situ = bi.fingerprint(
        "fused_moe_w4a16", **kimi, act=SiTU(gate_scale=4.0, linear_scale=25.0)
    )
    assert situ == spec_fingerprint_w4a16(
        3584, 3072, 16, 112, S.SOFTMAX_RENORM, "situ", (4.0, 25.0, None), True
    )
    dflt = bi.fingerprint("fused_moe_w4a16", **kimi)
    assert dflt == bi.fingerprint("fused_moe_w4a16", **kimi, act=SwiGLU())
    assert len({situ, dflt, bi.fingerprint("fused_moe", **kimi)}) == 3
    assert bi.fingerprint("fused_moe_w4a16", **kimi, act="relu2") not in (situ, dflt)
    for bad in (dict(kimi, H=3600), dict(kimi, I=3000)):
        with pytest.raises(ValueError, match="multiple of 128"):
            bi.fingerprint("fused_moe_w4a16", **bad)
    with pytest.raises(ValueError):
        bi.fingerprint("fused_moe_w4a16", **dict(kimi, top_k=17))
    with pytest.raises(TypeError):
        bi.fingerprint("fused_moe_w4a16", **kimi, arch="sm_100")


def test_record_space_is_the_shipped_token_tiles():
    """The W4A16 records are the 128-row weight tile at 8 / 16 / 32 / 64 / 128 tokens and the dispatcher ranks only those:
    the op's default record and the runner's tactics at every token count up to 2^17 (Kimi-K3: top-16 of 112 or 56 local
    experts), so no other token tile (192 among them) is reachable; constructing one raises."""
    from types import SimpleNamespace

    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        _swapped_default,
        w4a16_record,
    )
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import (
        W4A16_DEFAULT_TILES,
        W4A16_TOKEN_TILES,
        is_w4a16_record,
        w4a16_knobs,
    )
    from flashinfer.fused_moe.batch_invariant.runner_w4a16 import (
        BatchInvariantW4A16Runner,
    )
    from flashinfer.gemm.batch_invariant.generator import Knobs

    assert W4A16_TOKEN_TILES == W4A16_DEFAULT_TILES == (8, 16, 32, 64, 128)
    for E in (112, 56):
        fake = SimpleNamespace(
            config=SimpleNamespace(routing=SimpleNamespace(top_k=16, num_experts=E))
        )
        seen = set()
        for T in list(range(1, 4097)) + [2**p for p in range(12, 18)]:
            r1, r2 = BatchInvariantW4A16Runner._ranked(fake, T)
            seen |= {c.tile_n for c in r1 + r2}
            assert all(is_w4a16_record(c) for c in r1 + r2), T
            assert _swapped_default(T, 16, E).tile_n in W4A16_DEFAULT_TILES, T
        assert seen == set(W4A16_DEFAULT_TILES), seen
    for tn in (192, 256, 48):
        k = Knobs((128, tn), (1, 1), False, True, "m", 1, swap_ab=True)
        assert not is_w4a16_record(k)
        with pytest.raises(ValueError, match="token tiles"):
            w4a16_knobs(tn)
        with pytest.raises(ValueError, match="token tiles"):
            w4a16_record(k)
    # a raster outside the record space ("m", "n") is no W4A16 record either
    with pytest.raises(ValueError, match="rasters"):
        w4a16_knobs(16, raster="x")
    k = Knobs((128, 16), (1, 1), False, True, "x", 1, swap_ab=True)
    assert not is_w4a16_record(k)
    with pytest.raises(ValueError, match="rasters"):
        w4a16_record(k)


def test_a_k_block_is_not_part_of_a_w4a16_record():
    """The W4A16 stage is the body's (the ``k256`` flag the kernel name carries), so a W4A16-shaped record with a
    ``k_block`` is not a W4A16 record: the op runs it as the record without one (a placement), and the compiled-kernel
    lookup refuses it before the cache (whose kernel name omits ``k_block``)."""
    import dataclasses

    from flashinfer.fused_moe.batch_invariant.api_w4a16 import w4a16_record
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import (
        W4A16_TOKEN_TILES,
        get_compiled_swapped_w4a16,
        is_w4a16_record,
        w4a16_knobs,
    )

    for tn in W4A16_TOKEN_TILES:
        for raster in ("m", "n"):
            rec = w4a16_knobs(tn, raster=raster)
            kb = dataclasses.replace(rec, k_block=256)
            assert is_w4a16_record(rec) and not is_w4a16_record(kb)
            assert w4a16_record(kb) == rec
            with pytest.raises(ValueError, match="not a W4A16 record"):
                get_compiled_swapped_w4a16(kb, "plain")
