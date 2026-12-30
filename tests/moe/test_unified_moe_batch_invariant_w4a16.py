# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 MoE classes (MXFP4 expert weights x bf16 activations, :mod:`flashinfer.fused_moe.batch_invariant.api_w4a16`):
the class is the bf16 class on the exactly decoded weights, so every test here compares bits with the bf16 op on
``MoEWeightsW4A16.dequantize()`` (never a tolerance), plus the decode itself against a float64 model."""

import itertools

import pytest
import torch

from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] != 10,
    reason="the batch-invariant MoE classes run on SM100 / SM103 / SM107",
)

# Kimi-K3 routed experts: hidden 3584, intermediate 3072, top-16 of 896 (112 per rank at EP8), SiTU (4, 25)
KIMI = dict(H=3584, I=3072, k=16, E=112)
SITU_KIMI = ("situ", (4.0, 25.0, None))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _mx(E, N, K, g, lo=118, hi=130):
    w4 = torch.randint(0, 256, (E, N, K // 2), generator=g, dtype=torch.uint8)
    sf = torch.randint(lo, hi, (E, N, K // 32), generator=g, dtype=torch.uint8)
    return w4.cuda(), sf.cuda()


def _weights(H, I, E, g, act="silu", params=(), gated=True):
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16

    N1 = 2 * I if gated else I
    w1, s1 = _mx(E, N1, H, g)
    w2, s2 = _mx(E, H, I, g)
    return MoEWeightsW4A16.from_quantized(
        w1, s1, w2, s2, gated=gated, act=act, params=params
    )


def _routing(T, k, E, g, hot=None):
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(
        torch.int32
    )
    if hot is not None:
        ids[:, : len(hot)] = torch.tensor(hot, dtype=torch.int32)
    w = torch.rand(T, k, generator=g)
    w = (w / w.sum(-1, keepdim=True)).float()
    return ids.cuda(), w.cuda()


def test_decode_is_exact_for_every_code_and_scale():
    """``deq(c, s) = e2m1(c) * 2^(s - 127)`` in bf16 is the float64 value rounded once, for all 16 codes x the 255 non-NaN
    scales: exact for ``s <= 252`` (signed zeros included: the code 0x8 is -0), the largest codes at ``s`` 253 / 254 round to
    +-inf. (The kernel's decode: ``test_in_kernel_decode_takes_the_whole_scale_range``.)"""
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
    codes = torch.arange(256, dtype=torch.uint8)  # every byte: both nibbles
    w4 = codes.repeat(255, 1).view(255, 2, 128).contiguous()  # [255, 2, 128] -> K = 256
    s = torch.arange(0, 255, dtype=torch.uint8)  # 0x00 .. 0xFE
    sf = s.view(255, 1, 1).expand(255, 2, 8).contiguous()
    got = decode_mxfp4(w4.cuda(), sf.cuda()).cpu()
    nib = torch.stack([w4 & 0xF, w4 >> 4], dim=-1).reshape(255, 2, 256).long()
    sign = torch.where(nib & 8 != 0, -1.0, 1.0).to(torch.float64)
    v = (
        sign
        * e2m1[nib & 7]
        * torch.pow(
            torch.tensor(2.0, dtype=torch.float64), s.double().view(255, 1, 1) - 127
        )
    )
    ref = v.to(torch.bfloat16)
    exact = s <= 252
    assert torch.equal(
        ref[exact].double(), v[exact]
    )  # representable: the decode is exact
    # 253 / 254: the codes whose product reaches 2^128 round to +-inf, as one mul.rn does
    assert ref[~exact].isinf().any()
    assert torch.equal(bits(got), bits(ref))


def test_from_quantized_takes_the_checkpoint_bytes_as_given():
    """``from_quantized`` (the ``prepare_quantized_weights`` path) keeps the checkpoint's bytes: its decoded weights are the
    bf16 class's ``MoEWeights.prepare`` of the decoded checkpoint (the gate / up interleave moves rows of the codes and their
    scales together); refused shapes raise."""
    from flashinfer.fused_moe.batch_invariant.api import MoEWeights
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4

    g = torch.Generator().manual_seed(1)
    E, H, I = 3, 256, 384
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    w = MoEWeightsW4A16.from_quantized(w1, s1, w2, s2)
    ref = MoEWeights.prepare(decode_mxfp4(w1, s1), decode_mxfp4(w2, s2))
    d = w.dequantize()
    assert torch.equal(bits(d.w1i), bits(ref.w1i)) and torch.equal(
        bits(d.w2), bits(ref.w2)
    )
    with pytest.raises(ValueError):
        MoEWeightsW4A16.from_quantized(
            w1[:, :, :96], s1[:, :, :6], w2, s2
        )  # H = 192: not a multiple of 128
    with pytest.raises(ValueError):
        MoEWeightsW4A16.from_quantized(w1, s1[:, :, :4], w2, s2)
    with pytest.raises(TypeError):
        MoEWeightsW4A16.from_quantized(w1.view(torch.int8), s1, w2, s2)
    w2_odd = torch.empty(w2.numel() + 1, dtype=torch.uint8, device="cuda")[1:]
    with pytest.raises(ValueError, match="w2 must start at a 16-byte-aligned"):
        MoEWeightsW4A16.from_quantized(w1, s1, w2_odd.view(w2.shape).copy_(w2), s2)


def test_scales_at_an_odd_offset_give_the_bf16_bits():
    """I = 128 is one k-tile of GEMM2, where the k-tile-major permutation keeps the layout: FC2 scales at an odd storage
    offset are copied into the kernel's layout (never reinterpreted in place), and the op is the bf16 op bit for bit."""
    from flashinfer.fused_moe.batch_invariant.api import fused_moe
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        MoEWeightsW4A16,
        fused_moe_w4a16,
    )

    g = torch.Generator().manual_seed(3)
    E, H, I, k, T = 4, 256, 128, 2, 24
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    s2_odd = torch.empty(s2.numel() + 1, dtype=torch.uint8, device="cuda")[1:]
    s2_odd = s2_odd.view(s2.shape).copy_(s2)
    assert s2_odd.is_contiguous() and s2_odd.storage_offset() == 1
    w = MoEWeightsW4A16.from_quantized(w1, s1, w2, s2_odd)
    assert w.s2t.data_ptr() % 16 == 0 and torch.equal(w.s2, s2)
    ids, sc = _routing(T, k, E, g)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    got = fused_moe_w4a16(x, ids, sc, w)
    assert torch.equal(bits(got), bits(fused_moe(x, ids, sc, w.dequantize())))


def test_prepare_is_the_mxfp4_quant_class_then_from_quantized():
    """``prepare`` from bf16 experts quantizes with the batch-invariant ``mxfp4.quant`` class (linear scales) and is
    ``from_quantized`` of those bytes."""
    from flashinfer.batch_invariant.quantization.mx_api import mx_quantize
    from flashinfer.batch_invariant.quantization.mx_spec import MXFP4
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16

    g = torch.Generator().manual_seed(2)
    E, H, I = 2, 256, 256
    fc1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(torch.bfloat16).cuda()
    fc2 = (torch.randn(E, H, I, generator=g) * 0.05).to(torch.bfloat16).cuda()
    w = MoEWeightsW4A16.prepare(fc1, fc2)
    c1, q1 = mx_quantize(fc1.reshape(-1, H), MXFP4, "linear")
    c2, q2 = mx_quantize(fc2.reshape(-1, I), MXFP4, "linear")
    v = MoEWeightsW4A16.from_quantized(
        c1.view(E, 2 * I, H // 2),
        q1.view(E, 2 * I, H // 32),
        c2.view(E, H, I // 2),
        q2.view(E, H, I // 32),
    )
    for a, b in ((w.w1i, v.w1i), (w.s1, v.s1), (w.w2, v.w2), (w.s2, v.s2)):
        assert torch.equal(a, b)
    # one scale layout held (the kernel's), the row-major bytes rebuilt from it exactly
    assert set(w.view()) >= {"w1i", "s1t", "w2", "s2t"} and "s1" not in w.view()
    # CPU-resident experts are quantized on the current CUDA device, one at a time: the same bytes; a CPU device is refused
    wc = MoEWeightsW4A16.prepare(fc1.cpu(), fc2.cpu())
    assert wc.w1i.is_cuda
    for a, b in ((w.w1i, wc.w1i), (w.s1t, wc.s1t), (w.w2, wc.w2), (w.s2t, wc.s2t)):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="CUDA device"):
        MoEWeightsW4A16.prepare(fc1.cpu(), fc2.cpu(), device="cpu")


def test_grouped_gemm_decodes_to_the_bf16_bits_at_every_record():
    """The decoding swapped body at every token tile (8 .. 128), and at the W4A16 records the bf16 grouped records map to,
    gives the bf16 grouped GEMM's bits on the decoded weights: fp32 / bf16 outputs, the gated and the ungated chain, groups
    of 0 .. 300 rows (one to several token tiles), empty experts, K in {128, 384, 512}, the dense buffer with 32 pad rows
    (a wide tile's last box reads the TMA's zero fill past it)."""
    from flashinfer.fused_moe.batch_invariant.api import grouped_gemm
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import grouped_gemm_w4a16
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import (
        W4A16_TOKEN_TILES,
        w4a16_knobs,
    )
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(3)
    dense = Knobs((64, 64), (1, 1), False, True, "m", 1)
    dense2 = Knobs((128, 128), (1, 1), False, True, "m", 1)
    for counts, N, K in [
        ([5, 0, 70, 1, 33, 64, 0, 3], 256, 512),
        ([300, 0, 129, 256, 2], 384, 256),
        ([1] * 16, 384, 384),
        ([3, 7, 11, 13] * 8, 1024, 128),
        ([0] * 60 + [40] + [0] * 3, 128, 256),
    ]:
        E, Tk = len(counts), sum(counts)
        cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
        w4, sf = _mx(E, N, K, g)
        wb = decode_mxfp4(w4, sf)
        a = (
            ((torch.rand(Tk + 32, K, generator=g) * 2 - 1) * 2)
            .to(torch.bfloat16)
            .cuda()
        )
        for ch, dt in (
            ("plain", torch.float32),
            ("plain", torch.bfloat16),
            ("swiglu", torch.bfloat16),
            ("relu2", torch.bfloat16),
        ):
            ref = grouped_gemm(a, wb, cnt, dense, ch, dt, Tk=Tk)
            for cfg in [w4a16_knobs(tn) for tn in W4A16_TOKEN_TILES] + [
                dense,
                dense2,
            ]:
                got = grouped_gemm_w4a16(a, w4, sf, cnt, cfg, ch, dt, Tk=Tk)
                assert torch.equal(bits(got), bits(ref)), (
                    cfg.describe(),
                    ch,
                    dt,
                    counts[:4],
                    N,
                    K,
                )


def test_in_kernel_decode_takes_the_whole_scale_range():
    """The decoding swapped body at the scale bytes' edges -- 0 (``2^-127``, a bf16 subnormal), 1, 2, 126 .. 128, 250 ..
    252, and 253 / 254 (the largest codes round to +-inf) -- with every code byte in every row: the bf16 grouped GEMM's
    bits on ``decode_mxfp4``'s weights at every token tile (the NaN outputs of the inf rows: NaN in both). 255 (NaN) is
    outside the class's domain."""
    from flashinfer.fused_moe.batch_invariant.api import grouped_gemm
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import grouped_gemm_w4a16
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import (
        W4A16_TOKEN_TILES,
        w4a16_knobs,
    )
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(11)
    E, N, K = 3, 256, 512
    counts = [9, 0, 40]
    finite = torch.tensor([0, 1, 2, 126, 127, 128, 250, 251, 252], dtype=torch.uint8)
    # every byte once per row (K / 2 = 256 bytes), in a per-row order
    w4 = torch.stack([torch.randperm(256, generator=g) for _ in range(E * N)]).to(
        torch.uint8
    )
    w4 = w4.view(E, N, K // 2)
    sf = finite[torch.randint(len(finite), (E, N, K // 32), generator=g)]
    big = torch.arange(N) % 37 == 5  # a few rows carry the overflowing scales
    sf[:, big, :] = torch.tensor([253, 254], dtype=torch.uint8)[
        torch.randint(2, (E, int(big.sum()), K // 32), generator=g)
    ]
    w4, sf = w4.cuda(), sf.cuda()
    cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
    Tk = sum(counts)
    a = (torch.rand(Tk + 32, K, generator=g) * 2 - 1).to(torch.bfloat16).cuda()
    ref = grouped_gemm(
        a,
        decode_mxfp4(w4, sf),
        cnt,
        Knobs((64, 64), (1, 1), False, True, "m", 1),
        "plain",
        torch.float32,
        Tk=Tk,
    )
    assert ref.isinf().any() and ref.isfinite().any()
    nan = ref.isnan()
    for tn in W4A16_TOKEN_TILES:
        got = grouped_gemm_w4a16(
            a,
            w4,
            sf,
            cnt,
            w4a16_knobs(tn),
            "plain",
            torch.float32,
            Tk=Tk,
        )
        assert torch.equal(got.isnan(), nan), tn
        assert torch.equal(bits(got)[~nan], bits(ref)[~nan]), tn


@pytest.mark.parametrize(
    "act,params,gated",
    [
        ("silu", (), True),
        (SITU_KIMI[0], SITU_KIMI[1], True),
        ("gelu_tanh", (), True),
        ("relu2", (), False),
    ],
    ids=["swiglu", "situ_kimi", "geglu_tanh", "relu2"],
)
def test_op_is_the_bf16_class_on_the_decoded_weights(act, params, gated):
    """``fused_moe_w4a16`` == the bf16 ``fused_moe`` on ``dequantize()`` bit for bit, at decode and prefill token counts
    (the dispatcher's swapped and grouped records), every chain listed, with dropped slots (id -1 / >= E)."""
    from flashinfer.fused_moe.batch_invariant.api import fused_moe
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16

    g = torch.Generator().manual_seed(4)
    H, I, k, E = 512, 384, 8, 32
    w = _weights(H, I, E, g, act, params, gated)
    wb = w.dequantize()
    for T in (1, 3, 17, 64, 300, 1100):
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        ids, sc = _routing(T, k, E, g)
        if T > 2:
            ids[1, 0] = -1
            ids[2, 3] = E + 5
        got = fused_moe_w4a16(x, ids, sc, w)
        ref = fused_moe(x, ids, sc, wb)
        assert torch.equal(bits(got), bits(ref)), (act, T)


def test_records_and_placements_keep_the_bits():
    """Every record pair gives the same bits (the W4A16 swapped records at 8 .. 128 tokens, bf16 swapped and grouped records
    mapped to them), as for the bf16 class."""
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16
    from flashinfer.fused_moe.batch_invariant.blocks.swap import swap_knobs
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import w4a16_knobs
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(5)
    H, I, k, E = 512, 256, 8, 16
    w = _weights(H, I, E, g, *SITU_KIMI)
    T = 40
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    recs = (
        [swap_knobs(tn, weight_tile=128) for tn in (8, 16, 32)]
        + [w4a16_knobs(tn) for tn in (64, 128)]
        + [
            Knobs((128, 128), (1, 1), False, True, "m", 1),
            Knobs((128, 64), (1, 1), False, True, "n", 1),
        ]
    )
    outs = [
        bits(fused_moe_w4a16(x, ids, sc, w, config1=c1, config2=c2))
        for c1, c2 in itertools.product(recs, recs)
    ]
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


@pytest.mark.parametrize("E", [112, 56], ids=["ep8", "ep16"])
def test_batch_permutation_and_subbatch_invariance_kimi_shape(E):
    """At the Kimi-K3 expert shape (H 3584, I 3072, top-16, SiTU 4 / 25; 112 local experts = EP8 of 896, 56 = EP16) a token's
    bits do not depend on the batch: prefixes of 1 .. 4096 tokens, a permutation, sub-batches, a token alone, and a probe
    token with 2048 others on its own experts (one hot group) or on unrelated experts; the batches span the dispatcher's
    token tiles 8 .. 128 (decode to prefill), the hot group (2049 rows) several 128-token tiles."""
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16

    g = torch.Generator().manual_seed(6 + E)
    H, I, k = KIMI["H"], KIMI["I"], KIMI["k"]
    w = _weights(H, I, E, g, *SITU_KIMI)
    T = 4096
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    full = bits(fused_moe_w4a16(x, ids, sc, w))
    for n in (1, 2, 3, 7, 16, 33, 64, 128, 255, 512, 1000, 2048, 4095):
        assert torch.equal(
            bits(fused_moe_w4a16(x[:n], ids[:n], sc[:n], w)), full[:n]
        ), n
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(7)).cuda()
    assert torch.equal(
        bits(fused_moe_w4a16(x[perm], ids[perm], sc[perm], w)), full[perm]
    )
    for n in (1, 5, 100, 777):
        idx = torch.randperm(T, generator=torch.Generator().manual_seed(n))[:n].cuda()
        assert torch.equal(
            bits(fused_moe_w4a16(x[idx], ids[idx], sc[idx], w)), full[idx]
        ), n
    extra = 2048
    x_e = (torch.randn(extra, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    w_e = torch.rand(extra, k, generator=g).cuda()
    for t in (0, T // 2, T - 1):
        hot = ids[t : t + 1].expand(extra, k).contiguous()
        out = fused_moe_w4a16(
            torch.cat([x[t : t + 1], x_e]),
            torch.cat([ids[t : t + 1], hot]),
            torch.cat([sc[t : t + 1], w_e]),
            w,
        )
        assert torch.equal(bits(out)[:1], full[t : t + 1]), ("hot group", t)
        mine = set(ids[t].tolist())
        others = (
            torch.tensor(
                [e for e in range(E) if e not in mine][:k],
                dtype=torch.int32,
                device="cuda",
            )
            .view(1, k)
            .expand(extra, k)
            .contiguous()
        )
        out = fused_moe_w4a16(
            torch.cat([x[t : t + 1], x_e]),
            torch.cat([ids[t : t + 1], others]),
            torch.cat([sc[t : t + 1], w_e]),
            w,
        )
        assert torch.equal(bits(out)[:1], full[t : t + 1]), ("unrelated hot experts", t)


def test_accuracy_against_a_float32_reference_kimi_shape():
    """Against a float32 evaluation of the same quantized model (decoded weights, fp32 GEMMs, fp32 SiTU, no bf16 intermediate, fp32 combine) the
    class's error is the bf16 class's rounding: relative l2 below 1%, and equal to the bf16 class's on the decoded weights
    (the same bits)."""
    from flashinfer.fused_moe.batch_invariant.api import fused_moe
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4

    g = torch.Generator().manual_seed(8)
    H, I, k, E = KIMI["H"], KIMI["I"], KIMI["k"], KIMI["E"]
    w = _weights(H, I, E, g, *SITU_KIMI)
    T = 64
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    got = fused_moe_w4a16(x, ids, sc, w).float()
    # canonical (un-interleaved) fp32 weights: decode, then undo the interleave by recomputing it on a row index
    from flashinfer.fused_moe.batch_invariant.api import interleave_fc1

    idx = (
        interleave_fc1(torch.arange(2 * I, device="cuda").view(1, 2 * I, 1).float())
        .view(-1)
        .long()
    )
    w1 = torch.empty(E, 2 * I, H, device="cuda")
    w1[:, idx] = decode_mxfp4(w.w1i, w.s1).float()
    w2 = decode_mxfp4(w.w2, w.s2).float()
    ref = torch.zeros(T, H, device="cuda")
    xf = x.float()
    for t in range(T):
        for r in range(k):
            e = int(ids[t, r])
            h = w1[e] @ xf[t]
            up, gate = h[:I], h[I:]
            act = (
                4.0
                * torch.tanh(gate / 4.0)
                * torch.sigmoid(gate)
                * (25.0 * torch.tanh(up / 25.0))
            )
            ref[t] += sc[t, r] * (w2[e] @ act)
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, rel
    assert torch.equal(
        bits(fused_moe_w4a16(x, ids, sc, w)),
        bits(fused_moe(x, ids, sc, w.dequantize())),
    )
    print(f"rel l2 vs fp32 reference: {rel:.4%}")


def test_fingerprint_names_the_bf16_class_and_the_decode():
    from flashinfer.fused_moe.batch_invariant.spec import spec_fingerprint
    from flashinfer.fused_moe.batch_invariant.spec_w4a16 import spec_fingerprint_w4a16

    a = spec_fingerprint_w4a16(
        3584, 3072, 16, 112, act="situ", params=(4.0, 25.0, None)
    )
    b = spec_fingerprint_w4a16(3584, 3072, 16, 112)
    assert a != b and a.startswith("moe-")
    assert a != spec_fingerprint(
        3584, 3072, 16, 112, act="situ", params=(4.0, 25.0, None)
    )
    assert a == spec_fingerprint_w4a16(
        3584, 3072, 16, 112, act="situ", params=(4.0, 25.0, None)
    )


def test_layer_backend_is_the_bf16_backend_on_the_decoded_weights():
    """``MoELayer`` with ``BatchInvariantW4A16Config`` (``QuantConfig(weight=MXFP4)``): the weight view from
    ``prepare_quantized_weights`` (an MXFP4 checkpoint's bytes) and from ``prepare_weights`` (bf16 experts) give the bits of
    the bf16 backend on the decoded weights, from logits and pre-routed, SiTU at the Kimi scales; the unfinalized triple
    folds to the finalized output."""
    from flashinfer.fused_moe import (
        BackendOptions,
        BatchInvariantBf16Config,
        BatchInvariantW4A16Config,
        ExecutionConfig,
        ExpertConfig,
        MoEActivationPack,
        MoEConfig,
        MoEFinalizeConfig,
        MoELayer,
        MoEWeightPack,
        QuantConfig,
        RoutingConfig,
        RoutingInputMode,
        SiTU,
    )
    from flashinfer.fused_moe.api import QuantFormat
    from flashinfer.fused_moe.batch_invariant.api import combine_unfinalized
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4
    from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantBf16Runner
    from flashinfer.fused_moe.batch_invariant.runner_w4a16 import (
        BatchInvariantW4A16Runner,
    )
    from flashinfer.tllm_enums import RoutingMethodType

    g = torch.Generator().manual_seed(9)
    H, I, k, E = 512, 384, 8, 32
    act = SiTU(gate_scale=4.0, linear_scale=25.0)
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)

    def layer(cfg, quant, finalize=True):
        return MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=E, top_k=k, method=RoutingMethodType.Renormalize
                ),
                quant=quant,
                experts=ExpertConfig(intermediate_size=I),
                activation=act,
                backend=BackendOptions((cfg,)),
                execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=1024),
                finalize=MoEFinalizeConfig(do_finalize=finalize),
            ),
            device=torch.device("cuda"),
        )

    pw = MoEWeightPack({})
    pw.prepare_for(
        BatchInvariantW4A16Runner.backend_key,
        BatchInvariantW4A16Config.prepare_quantized_weights(
            w1,
            s1,
            w2,
            s2,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            activation=act,
        ),
    )
    pb = MoEWeightPack({})
    pb.prepare_for(
        BatchInvariantBf16Runner.backend_key,
        BatchInvariantBf16Config.prepare_weights(
            decode_mxfp4(w1, s1),
            decode_mxfp4(w2, s2),
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            activation=act,
        ),
    )
    lw = layer(BatchInvariantW4A16Config(), QuantConfig(weight=QuantFormat.MXFP4))
    lb = layer(BatchInvariantBf16Config(), QuantConfig())
    for T in (1, 5, 77, 700):
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        logits = torch.randn(T, E, generator=g).cuda()
        ap = MoEActivationPack(
            x,
            None,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
        )
        assert torch.equal(bits(lw(ap, pw)), bits(lb(ap, pb))), ("logits", T)
        ids, sc = _routing(T, k, E, g)
        ap = MoEActivationPack(
            x,
            None,
            topk_ids=ids,
            topk_weights=sc,
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )
        out = lw(ap, pw)
        assert torch.equal(bits(out), bits(lb(ap, pb))), ("prerouted", T)
        triple = layer(
            BatchInvariantW4A16Config(),
            QuantConfig(weight=QuantFormat.MXFP4),
            finalize=False,
        )(ap, pw)
        assert torch.equal(bits(combine_unfinalized(*triple)), bits(out)), (
            "unfinalized",
            T,
        )
    # prepare_weights from bf16 experts == prepare_quantized_weights of the mxfp4.quant bytes
    fc1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(torch.bfloat16).cuda()
    fc2 = (torch.randn(E, H, I, generator=g) * 0.05).to(torch.bfloat16).cuda()
    v = BatchInvariantW4A16Config.prepare_weights(fc1, fc2, activation=act)
    ref = MoEWeightsW4A16.prepare(fc1, fc2, act="situ", params=(4.0, 25.0, None)).view()
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert torch.equal(v[key], ref[key]), key


def _w4_layer(
    E,
    k,
    I,
    act,
    offset=0,
    e_local=None,
    finalize=True,
    tune_max=1024,
    quant=None,
    hidden_size=None,
):
    from flashinfer.fused_moe import (
        BackendOptions,
        BatchInvariantW4A16Config,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        MoEFinalizeConfig,
        MoELayer,
        QuantConfig,
        RoutingConfig,
    )
    from flashinfer.fused_moe.api import QuantFormat
    from flashinfer.tllm_enums import RoutingMethodType

    cfg = MoEConfig(
        routing=RoutingConfig(
            num_experts=E, top_k=k, method=RoutingMethodType.Renormalize
        ),
        quant=QuantConfig(weight=QuantFormat.MXFP4) if quant is None else quant,
        experts=ExpertConfig(
            intermediate_size=I,
            local_expert_offset=offset,
            local_num_experts=E if e_local is None else e_local,
            hidden_size=hidden_size,
        ),
        activation=act,
        backend=BackendOptions((BatchInvariantW4A16Config(),)),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=tune_max),
        finalize=MoEFinalizeConfig(do_finalize=finalize),
    )
    dev = torch.device("cuda")
    layer = MoELayer(cfg, device=dev)
    cc = torch.cuda.get_device_capability(dev)
    assert BatchInvariantW4A16Config.supported(cc[0] * 10 + cc[1], cfg)
    return layer


def _w4_pack(w1, s1, w2, s2, act):
    from flashinfer.fused_moe import BatchInvariantW4A16Config, MoEWeightPack
    from flashinfer.fused_moe.batch_invariant.runner_w4a16 import (
        BatchInvariantW4A16Runner,
    )

    p = MoEWeightPack({})
    p.prepare_for(
        BatchInvariantW4A16Runner.backend_key,
        BatchInvariantW4A16Config.prepare_quantized_weights(
            w1, s1, w2, s2, activation=act
        ),
    )
    return p


@pytest.mark.parametrize("T", [1, 77, 700, 1100])
def test_layer_forward_replays_in_a_cuda_graph(T):
    """The layer's forward (from logits: the routing, the plan, both W4A16 GEMMs at the token tile T picks, the combine)
    captured in a CUDA graph: a replay over new inputs written into the captured buffers gives the eager bits on those
    inputs, and two replays agree."""
    from flashinfer.fused_moe import MoEActivationPack, RoutingInputMode, SiTU

    g = torch.Generator().manual_seed(23 + T)
    H, I, k, E = 512, 384, 8, 32
    act = SiTU(gate_scale=4.0, linear_scale=25.0)
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    W = _w4_pack(w1, s1, w2, s2, act)
    layer = _w4_layer(E, k, I, act, tune_max=max(T, 1024), hidden_size=H)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = torch.randn(T, E, generator=g).cuda()
    pack = MoEActivationPack(
        x, None, routing_input_mode=RoutingInputMode.FromLogits, routing_logits=logits
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        layer(pack, W)  # the compile happens outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_g = layer(pack, W)
    torch.cuda.synchronize()
    for trial in range(2):
        x.copy_((torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16))
        logits.copy_(torch.randn(T, E, generator=g))
        ref = layer(
            MoEActivationPack(
                x.clone(),
                None,
                routing_input_mode=RoutingInputMode.FromLogits,
                routing_logits=logits.clone(),
            ),
            W,
        ).clone()
        for _ in range(2):
            out_g.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(bits(out_g), bits(ref)), (T, trial)


@pytest.mark.parametrize("T", [3, 300])
def test_expert_parallel_shard_is_the_bf16_shard_on_the_decoded_weights(T):
    """An expert-parallel shard (``local_expert_offset`` / ``local_num_experts``, the shard's MXFP4 experts) gives the bits
    of the bf16 backend's shard on the decoded weights, finalized and unfinalized, and the shards' unfinalized rows folded
    in slot order are the full layer's output."""
    from flashinfer.fused_moe import (
        BackendOptions,
        BatchInvariantBf16Config,
        ExecutionConfig,
        ExpertConfig,
        MoEActivationPack,
        MoEConfig,
        MoEFinalizeConfig,
        MoELayer,
        MoEWeightPack,
        QuantConfig,
        RoutingConfig,
        RoutingInputMode,
        SwiGLU,
    )
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4
    from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantBf16Runner
    from flashinfer.tllm_enums import RoutingMethodType

    g = torch.Generator().manual_seed(41 + T)
    H, I, k, E, R = 512, 256, 6, 48, 4
    e_local = E // R
    act = SwiGLU()
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, wts = _routing(T, k, E, g)
    ap = MoEActivationPack(
        x,
        None,
        topk_ids=ids,
        topk_weights=wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )

    def bf16_layer(offset, finalize):
        return MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=E, top_k=k, method=RoutingMethodType.Renormalize
                ),
                quant=QuantConfig(),
                experts=ExpertConfig(
                    intermediate_size=I,
                    local_expert_offset=offset,
                    local_num_experts=e_local,
                ),
                activation=act,
                backend=BackendOptions((BatchInvariantBf16Config(),)),
                execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=1024),
                finalize=MoEFinalizeConfig(do_finalize=finalize),
            ),
            device=torch.device("cuda"),
        )

    full = _w4_layer(E, k, I, act)(ap, _w4_pack(w1, s1, w2, s2, act))
    rows = torch.zeros(T * k, H, dtype=torch.bfloat16, device="cuda")
    for r in range(R):
        sl = slice(r * e_local, (r + 1) * e_local)
        parts = [t[sl].contiguous() for t in (w1, s1, w2, s2)]
        Wr = _w4_pack(*parts, act)
        Wb = MoEWeightPack({})
        Wb.prepare_for(
            BatchInvariantBf16Runner.backend_key,
            BatchInvariantBf16Config.prepare_weights(
                decode_mxfp4(parts[0], parts[1]),
                decode_mxfp4(parts[2], parts[3]),
                activation=act,
            ),
        )
        off = r * e_local
        out_w = _w4_layer(E, k, I, act, off, e_local)(ap, Wr)
        assert torch.equal(bits(out_w), bits(bf16_layer(off, True)(ap, Wb))), r
        y, w_r, dest = _w4_layer(E, k, I, act, off, e_local, finalize=False)(ap, Wr)
        yb, wb, destb = bf16_layer(off, False)(ap, Wb)
        assert torch.equal(dest, destb) and torch.equal(bits(w_r), bits(wb)), r
        live = dest >= 0
        assert torch.equal(bits(y[dest[live].long()]), bits(yb[destb[live].long()])), r
        rows[live] = y[dest[live].long()]
    # the slot-order fold of the gathered rows (one dense map: slot i's row at position i) is the full layer's output
    from flashinfer.fused_moe.batch_invariant.api import combine_unfinalized

    ident = torch.arange(T * k, dtype=torch.int32, device="cuda")
    assert torch.equal(bits(combine_unfinalized(rows, wts, ident)), bits(full))


def test_in_kernel_decode_reads_every_scale_byte_exactly():
    """Every UE8M0 byte 0 .. 254 in every weight row (a per-row permutation of the 256 blocks of K = 8192: 0 .. 254 and 252
    once more) with every code byte, read element by element: the token rows are the identity, so output ``(t, n)`` is the
    decoded weight element ``(n, t)`` itself (one product by 1, the other products +0). At 253 / 254 only the codes whose
    product stays finite (|e2m1| <= 3 at 253, <= 1.5 at 254: ``test_in_kernel_decode_takes_the_whole_scale_range`` takes the
    overflowing ones), so no row carries an infinity into its zero products. The outputs are the bf16 grouped GEMM's on
    ``decode_mxfp4``'s weights bit for bit at every token tile, and equal the host decode element for element, the fp32
    subnormal products of the smallest scales included."""
    from flashinfer.fused_moe.batch_invariant.api import grouped_gemm
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import grouped_gemm_w4a16
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import (
        W4A16_TOKEN_TILES,
        w4a16_knobs,
    )
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(17)
    E, N, K = 2, 256, 8192
    nblk = K // 32
    order = torch.cat([torch.arange(255), torch.tensor([252])]).to(torch.uint8)
    sf = torch.stack([order[torch.randperm(nblk, generator=g)] for _ in range(E * N)])
    sf = sf.view(E, N, nblk)
    # codes: every byte in every row, then clamp the magnitudes in the 253 / 254 blocks (3 bits of magnitude: 0..7 index
    # 0, .5, 1, 1.5, 2, 3, 4, 6)
    w4 = torch.stack(
        [torch.randperm(256, generator=g).repeat(K // 512) for _ in range(E * N)]
    ).to(torch.uint8)
    w4 = w4.view(E, N, K // 2)
    lo, hi = w4 & 0xF, w4 >> 4
    s_el = sf.repeat_interleave(
        16, dim=-1
    )  # the block of each byte (16 bytes per 32-element block)
    for s_val, max_mag in ((253, 5), (254, 3)):  # magnitude index 5 = 3.0, 3 = 1.5
        m = s_el == s_val
        lo = torch.where(m & ((lo & 7) > max_mag), (lo & 8) | max_mag, lo)
        hi = torch.where(m & ((hi & 7) > max_mag), (hi & 8) | max_mag, hi)
    w4 = (lo | (hi << 4)).to(torch.uint8)
    w4, sf = w4.cuda(), sf.cuda()
    deq = decode_mxfp4(w4, sf)  # [E, N, K] bf16
    assert deq.isfinite().all()
    counts = [K, 0]  # one expert reads every element; the other is empty
    cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
    a = torch.zeros(K + 32, K, dtype=torch.bfloat16, device="cuda")
    a[:K] = torch.eye(K, dtype=torch.bfloat16, device="cuda")
    ref = grouped_gemm(
        a,
        deq,
        cnt,
        Knobs((64, 64), (1, 1), False, True, "m", 1),
        "plain",
        torch.float32,
        Tk=K,
    )
    host = deq[0].float().t()  # (t, n) = element (n, t) of expert 0
    assert (
        (host != 0) & (host.abs() < 2.0**-126)
    ).any()  # subnormal products are among the elements
    assert torch.equal(ref[:K], host)
    for tn in W4A16_TOKEN_TILES:
        got = grouped_gemm_w4a16(
            a, w4, sf, cnt, w4a16_knobs(tn), "plain", torch.float32, Tk=K
        )
        assert torch.equal(bits(got), bits(ref)), tn


@pytest.mark.parametrize(
    "act,params,gated",
    [
        ("gelu", (), True),
        ("swiglu_oai", (1.702, 1.0, 7.0), True),
        ("swiglu_step", (7.0,), True),
        ("powlu", (2.5, None), True),
        ("identity", (), False),
        ("relu", (), False),
        ("silu", (), False),
        ("gelu", (), False),
    ],
    ids=[
        "geglu",
        "swiglu_clamped",
        "swiglu_step",
        "powlu",
        "identity",
        "relu",
        "silu",
        "gelu",
    ],
)
def test_every_other_typed_activation_is_the_bf16_class(act, params, gated):
    """The remaining typed activations of the bf16 classes (``test_op_is_the_bf16_class_on_the_decoded_weights`` takes SwiGLU,
    SiTU, GeGLU-tanh and ReLU2): the split-lane gated epilogue and the ungated one give the bf16 op's bits on
    ``dequantize()`` at a decode and a prefill token count."""
    from flashinfer.fused_moe.batch_invariant.api import fused_moe
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import fused_moe_w4a16

    g = torch.Generator().manual_seed(31)
    H, I, k, E = 512, 384, 8, 32
    w = _weights(H, I, E, g, act, params, gated)
    wb = w.dequantize()
    for T in (3, 300):
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        ids, sc = _routing(T, k, E, g)
        assert torch.equal(
            bits(fused_moe_w4a16(x, ids, sc, w)), bits(fused_moe(x, ids, sc, wb))
        ), (act, gated, T)


def test_both_decode_conversions_give_the_bits(monkeypatch):
    """The kernel converts e2m1 with ``cvt.rn.bf16x2.e2m1x2`` on CUDA >= 13.2 and through e2m1 -> f16 -> f32 -> bf16
    before: both exact, so both give the bf16 grouped GEMM's bits; the fallback is forced here (its own kernel name) so a
    CUDA 13.2+ toolkit tests it too."""
    from flashinfer.fused_moe.batch_invariant.api import (
        clear_kernel_cache,
        grouped_gemm,
    )
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import grouped_gemm_w4a16
    from flashinfer.fused_moe.batch_invariant.blocks import swap_w4a16 as sw
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4
    from flashinfer.gemm.batch_invariant.generator import Knobs

    g = torch.Generator().manual_seed(19)
    E, N, K = 3, 256, 512
    w4, sf = _mx(E, N, K, g, lo=0, hi=253)
    counts = [17, 0, 70]
    cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
    Tk = sum(counts)
    a = (torch.rand(Tk, K, generator=g) * 2 - 1).to(torch.bfloat16).cuda()
    ref = grouped_gemm(
        a,
        decode_mxfp4(w4, sf),
        cnt,
        Knobs((64, 64), (1, 1), False, True, "m", 1),
        "plain",
        torch.float32,
        Tk=Tk,
    )
    try:
        for direct in sorted({sw._HAS_DIRECT_FP4_TO_BF16_CVT, False}):
            monkeypatch.setattr(sw, "_HAS_DIRECT_FP4_TO_BF16_CVT", direct)
            sw.get_compiled_swapped_w4a16.cache_clear()
            clear_kernel_cache()  # the launch handles hold the compiled objects too
            for tn in (16, 128):
                got = grouped_gemm_w4a16(
                    a, w4, sf, cnt, sw.w4a16_knobs(tn), "plain", torch.float32, Tk=Tk
                )
                assert torch.equal(bits(got), bits(ref)), (direct, tn)
    finally:  # no fallback object stays cached under the default path's keys
        monkeypatch.undo()
        sw.get_compiled_swapped_w4a16.cache_clear()
        clear_kernel_cache()


def test_unsupported_shapes_and_flags_are_refused():
    """The class's own rules beyond the bf16 backend's, refused when the layer is built (the layer names the runner's reason):
    I a multiple of 128 (H is refused at prepare and at the call), no activation scale, the row-major weight scales; and the
    op's operand rules (token tiles, N, scales)."""
    from flashinfer.fused_moe import QuantConfig, SwiGLU
    from flashinfer.fused_moe.layer import NoEligibleBackend
    from flashinfer.fused_moe.api import QuantFormat
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        fused_moe_w4a16,
        grouped_gemm_w4a16,
    )
    from flashinfer.fused_moe.batch_invariant.blocks.swap_w4a16 import w4a16_knobs
    from flashinfer.fused_moe.batch_invariant.reference_w4a16 import scales_ktile_major
    from flashinfer.gemm.batch_invariant.generator import Knobs

    errs = NoEligibleBackend
    with pytest.raises(errs, match="multiple of 128"):
        _w4_layer(32, 8, 192, SwiGLU())
    with pytest.raises(errs, match="hidden_size 320"):
        _w4_layer(32, 8, 256, SwiGLU(), hidden_size=320)
    for flags in (dict(per_token_scale=True), dict(swizzled_scale_factors=True)):
        with pytest.raises(errs, match=next(iter(flags))):
            _w4_layer(
                32,
                8,
                256,
                SwiGLU(),
                quant=QuantConfig(weight=QuantFormat.MXFP4, **flags),
            )
    g = torch.Generator().manual_seed(2)
    w4, sf = _mx(2, 256, 256, g)
    a = torch.zeros(8, 256, dtype=torch.bfloat16, device="cuda")
    cnt = torch.tensor([8, 0], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="token tiles"):
        grouped_gemm_w4a16(
            a, w4, sf, cnt, Knobs((128, 192), (1, 1), False, True, "m", 1, swap_ab=True)
        )
    with pytest.raises(ValueError, match="token tiles"):
        w4a16_knobs(256)
    with pytest.raises(
        ValueError, match="N of 128"
    ):  # N not a whole number of 128-row weight tiles
        grouped_gemm_w4a16(
            a, w4[:, :200].contiguous(), sf[:, :200].contiguous(), cnt, w4a16_knobs(8)
        )
    with pytest.raises(ValueError, match="sf must be"):
        grouped_gemm_w4a16(a, w4, sf[:, :, :4].contiguous(), cnt, w4a16_knobs(8))
    with pytest.raises(TypeError):
        grouped_gemm_w4a16(a, w4.view(torch.int8), sf, cnt, w4a16_knobs(8))
    # operands one byte (codes) / one word (scale words) past a 16-byte boundary: refused before the kernel
    w4_odd = torch.empty(w4.numel() + 1, dtype=torch.uint8, device="cuda")[1:]
    with pytest.raises(ValueError, match="w4 must start at a 16-byte-aligned"):
        grouped_gemm_w4a16(a, w4_odd.view(w4.shape).copy_(w4), sf, cnt, w4a16_knobs(8))
    sft = scales_ktile_major(sf)
    sft_odd = torch.empty(sft.numel() + 1, dtype=torch.int32, device="cuda")[1:]
    with pytest.raises(ValueError, match="sft must start at a 16-byte-aligned"):
        grouped_gemm_w4a16(
            a, w4, None, cnt, w4a16_knobs(8), sft=sft_odd.view(sft.shape).copy_(sft)
        )
    # the fused entry's x one element past a 16-byte boundary (row-major, aligned rows): refused before the gather
    w = _weights(256, 256, 2, g)
    ids = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    wts = torch.ones(1, 1, dtype=torch.float32, device="cuda")
    x_odd = torch.empty(257, dtype=torch.bfloat16, device="cuda")[1:].view(1, 256)
    with pytest.raises(ValueError, match="x must start at a 16-byte-aligned"):
        fused_moe_w4a16(x_odd, ids, wts, w)
    # the same x through the layer: the pack refuses it before any kernel
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError
    from flashinfer.fused_moe import MoEActivationPack, RoutingInputMode

    layer, W, *_ = _w4_logits_case(1, 1, 256, 128, 2, seed=3)
    pre = MoEActivationPack(
        x_odd, None, topk_ids=ids, topk_weights=wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )  # fmt: skip
    with pytest.raises(BatchInvariantUnsupportedError, match="16 bytes"):
        layer(pre, W)


def _w4_logits_case(T, k, H, I, E, seed):
    """A SwiGLU W4A16 layer from logits, its weight pack and activation pack, the routing of the logits, and a factory of
    fresh weight packs of the same weights."""
    from flashinfer.fused_moe import MoEActivationPack, RoutingInputMode, SwiGLU
    from flashinfer.fused_moe.batch_invariant import api

    g = torch.Generator().manual_seed(seed)
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    act = SwiGLU()
    layer, W = _w4_layer(E, k, I, act), _w4_pack(w1, s1, w2, s2, act)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = torch.randn(T, E, generator=g).cuda()
    pack = MoEActivationPack(
        x, None, routing_input_mode=RoutingInputMode.FromLogits, routing_logits=logits
    )
    ids, wts = api.route(logits, k, layer.runners[0]._method)
    return layer, W, pack, x, ids, wts, lambda: _w4_pack(w1, s1, w2, s2, act)


def test_a_weight_view_is_read_and_checked_once_until_it_changes(monkeypatch):
    """The view ``prepare_quantized_weights`` hands out keeps the weights object the runner built and checked from it: it
    is read and checked at the first call and not at the next ones; an item replaced or a tensor changed in place is
    noticed (a malformed one is refused, the restored view gives its bits); a copy of the view is read at every call; a
    well-formed weight and scale put in place, by replacement or by an in-place write, give the bits of the view as it is
    now; a pack under inference mode is kept too; and what is kept lives in the view (a dropped pack is released)."""
    import gc
    import weakref

    from flashinfer.fused_moe import MoEWeightPack
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import MoEWeightsW4A16

    T, k, H, I, E = 5, 4, 256, 128, 16
    layer, W, pack, *_, fresh = _w4_logits_case(T, k, H, I, E, seed=83)
    runner = layer.runners[0]
    ref = bits(layer(pack, W))
    view = W.get_view(runner.backend_key)
    reads = []
    from_view = MoEWeightsW4A16.from_view
    monkeypatch.setattr(
        MoEWeightsW4A16,
        "from_view",
        staticmethod(lambda v: (reads.append(1), from_view(v))[1]),
    )
    kept = runner.pack_inputs(pack, W).weights
    assert runner.pack_inputs(pack, W).weights is kept and not reads
    assert torch.equal(bits(layer(pack, W)), ref) and not reads
    good = view["w2"]
    view["w2"] = good.view(torch.int8)  # an item replaced: read and checked again
    with pytest.raises(TypeError, match="weight view"):
        layer(pack, W)
    view["w2"] = good
    assert torch.equal(bits(layer(pack, W)), ref) and len(reads) == 2
    assert torch.equal(bits(layer(pack, W)), ref) and len(reads) == 2
    view["w2"].transpose_(1, 2)  # a tensor changed in place: read and checked again
    with pytest.raises(ValueError, match="weight view"):
        layer(pack, W)
    view["w2"].transpose_(1, 2)
    assert torch.equal(bits(layer(pack, W)), ref) and len(reads) == 4
    Wc = MoEWeightPack({})  # a copy is a plain mapping: read at every call
    Wc.prepare_for(runner.backend_key, dict(view))
    assert torch.equal(bits(layer(pack, Wc)), ref)
    assert torch.equal(bits(layer(pack, Wc)), ref) and len(reads) == 6
    # a well-formed weight and its scale words in their place, by replacement and by an in-place write: the launch reads
    # the view as it is now (the bits of a plain copy of it), nothing derived from what it held before
    names = ("w2", "s2t")
    good = {n: view[n] for n in names}
    other_view = _w4_logits_case(T, k, H, I, E, seed=89)[1].get_view(runner.backend_key)
    other = {n: other_view[n] for n in names}
    assert all(other[n].shape == good[n].shape for n in names)

    def as_a_copy():
        Wd = MoEWeightPack({})
        Wd.prepare_for(runner.backend_key, dict(view))
        return bits(layer(pack, Wd))

    for n in names:
        view[n] = other[n]
    replaced = bits(layer(pack, W))
    assert torch.equal(replaced, as_a_copy()) and not torch.equal(replaced, ref)
    for n in names:
        view[n] = good[n]
    assert torch.equal(bits(layer(pack, W)), ref)
    saved = {n: good[n].clone() for n in names}
    for n in names:
        good[n].copy_(other[n])
    assert torch.equal(bits(layer(pack, W)), replaced)
    for n in names:
        good[n].copy_(saved[n])
    assert torch.equal(bits(layer(pack, W)), ref)
    # a pack prepared and called under inference mode (its tensors track no version) is kept as well
    with torch.inference_mode():
        Wi = fresh()
        assert torch.equal(bits(layer(pack, Wi)), ref)
        assert (
            runner.pack_inputs(pack, Wi).weights is runner.pack_inputs(pack, Wi).weights
        )
        assert torch.equal(bits(layer(pack, Wi)), ref)
    # the kept object lives in the view: a dropped pack is released
    W2 = fresh()
    assert torch.equal(bits(layer(pack, W2)), ref)
    alive = weakref.ref(W2.get_view(runner.backend_key)["w1i"])
    del W2
    gc.collect()
    assert alive() is None


def test_a_malformed_weight_view_is_refused_where_it_enters():
    """The launch runs on operands the pack validated: a view whose scale words have another shape, whose codes have
    another dtype or start past a 16-byte boundary is refused by the layer and by the public op with a host error naming
    the view, and the well-formed view still gives its bits."""
    from flashinfer.fused_moe import MoEWeightPack
    from flashinfer.fused_moe.batch_invariant.api_w4a16 import (
        MoEWeightsW4A16,
        fused_moe_w4a16,
    )

    layer, W, pack, x, ids, wts, _ = _w4_logits_case(5, 4, 256, 128, 16, seed=79)
    key = layer.runners[0].backend_key
    ref = bits(layer(pack, W))
    view = W.get_view(key)
    w1i = view["w1i"]
    odd = torch.empty(w1i.numel() + 1, dtype=torch.uint8, device=w1i.device)[1:]
    for name, bad, err in (
        ("s1t", view["s1t"][:, :1].contiguous(), ValueError),
        ("w2", view["w2"].view(torch.int8), TypeError),
        ("w1i", odd.view(w1i.shape).copy_(w1i), ValueError),
    ):
        malformed = dict(view)
        malformed[name] = bad
        Wb = MoEWeightPack({})
        Wb.prepare_for(key, malformed)
        with pytest.raises(err, match="weight view"):
            layer(pack, Wb)
        with pytest.raises(err, match="weight view"):
            fused_moe_w4a16(x, ids, wts, MoEWeightsW4A16.from_view(malformed))
    assert torch.equal(bits(layer(pack, W)), ref)


def test_the_public_op_checks_a_callers_plan_on_the_host(monkeypatch):
    """A caller's plan is checked on the host by the public op before a launch reads it (another integer type, one entry
    short, a strided view, the plan of no slot over one expert and a plan of another length are refused) and a well-formed
    one gives the op's own plan's bits (a map given flat or by slots is the same entries); the layer's plan is the op's own
    and is not checked again."""
    from flashinfer.fused_moe.batch_invariant import api, api_w4a16

    T, H, E = 6, 256, 8
    layer, W, pack, x, ids, wts, _ = _w4_logits_case(T, 4, H, 128, E, seed=5)
    ref_layer = bits(layer(pack, W))
    w = api_w4a16.MoEWeightsW4A16.from_view(W.get_view(layer.runners[0].backend_key))
    every = slice(None)
    call = lambda plan, rows=every: api_w4a16.fused_moe_w4a16(  # noqa: E731
        x[rows], ids[rows], wts[rows], w, plan=plan
    )
    plan, empty, none = (
        api.permute_plan(*a) for a in ((ids, E), (ids[:0], E), (ids[:0], 1))
    )
    ref = bits(call(None))
    assert torch.equal(bits(call(plan)), ref)
    for at in range(1, len(plan)):
        # a flat map given by slots, a slots' map given flat: the same entries, read in the launch's shape
        t = plan[at]
        shaped = t.reshape(-1) if t.dim() == 2 else t.reshape(2, -1)
        assert torch.equal(bits(call(plan[:at] + (shaped,) + plan[at + 1 :])), ref), at
        if t.dim() == 2:
            # a slots' map with spare entries after the slots' (taken from a larger buffer): they are not read
            spare = torch.cat((t.reshape(-1), t.reshape(-1)[:1]))
            assert torch.equal(
                bits(call(plan[:at] + (spare,) + plan[at + 1 :])), ref
            ), at
    for at, t in enumerate(plan):
        flat = t.reshape(-1)
        strided = torch.stack((flat, flat), 1).reshape(-1)[::2]
        for bad in (t.long(), flat[:-1], strided):
            with pytest.raises(ValueError, match="the plan's"):
                call(plan[:at] + (bad,) + plan[at + 1 :])
    with pytest.raises(ValueError, match="the plan's counts"):
        call(none)
    with pytest.raises(ValueError, match="plan"):
        call(plan[:-1])
    with pytest.raises(ValueError, match="the plan's counts"):
        call(none, rows=slice(0))
    assert call(empty, rows=slice(0)).shape == (0, H)
    monkeypatch.setattr(
        api_w4a16, "check_plan", lambda *a, **kw: pytest.fail("the layer's plan")
    )
    assert torch.equal(bits(layer(pack, W)), ref_layer)
