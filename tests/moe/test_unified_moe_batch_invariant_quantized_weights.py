# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Pre-quantized expert weights for the batch-invariant MoE backends: ``BatchInvariantFp8PerTensorConfig`` and
``BatchInvariantFp4Config`` (NVFP4 x NVFP4, MXFP4 x MXFP4, MXFP4 x MXFP8) ``prepare_quantized_weights``.

A serving engine loads an fp8 or fp4 checkpoint as it is: the codes, the block scales and the dequantization scales. These
tests pin that the pre-quantized entry keeps them byte for byte and builds the view the bf16 entry would have built:

* the view keeps the given bytes and scales (no scale is rounded again; the drawn fp8 scales include values that a
  reciprocal round trip moves, so a preparation that went through multipliers fails here);
* the experts ``prepare_weights`` quantizes, handed back as a checkpoint (the codes de-interleaved, the scales in the
  linear layout), give the same view and the same output bits;
* an arbitrary checkpoint (random codes and scales) gives the class composed from its own pieces, bit for bit (fp8, NVFP4,
  MXFP4), and for fp8 the view the engine would otherwise build from the backend's internal weight class;
* a token's bits do not depend on its batch (alone, prefixes, permutations, sub-batches) with pre-quantized weights;
* wrong dtypes, layouts, shapes and scales are refused by name before any view is built.
"""

from __future__ import annotations

import pytest
import torch

from flashinfer import batch_invariant as bi
from flashinfer.fused_moe import (
    GELU,
    BatchInvariantFp4Config,
    BatchInvariantFp8PerTensorConfig,
    MoEWeightPack,
    ReLU2,
    SwiGLU,
)
from flashinfer.fused_moe.batch_invariant.api import interleave_fc1
from flashinfer.fused_moe.batch_invariant.api_fp4 import (
    MXFP4,
    MXFP4W8A,
    NVFP4,
    MoEWeightsFp4,
)
from flashinfer.fused_moe.batch_invariant.api_fp8 import MoEWeightsE4M3
from flashinfer.fused_moe.batch_invariant.blocks.epilogue import GROUP
from flashinfer.fused_moe.batch_invariant.runner_fp4 import BatchInvariantFp4Runner
from flashinfer.fused_moe.batch_invariant.runner_fp8 import (
    MOE_FP8_ARCHS,
    BatchInvariantFp8PerTensorRunner,
)
from flashinfer.fused_moe.batch_invariant.spec import activation_of
from flashinfer.tllm_enums import RoutingMethodType

from tests.moe import test_unified_moe_batch_invariant_fp4 as T4  # noqa: E402
from tests.moe import test_unified_moe_batch_invariant_fp8 as T8  # noqa: E402

_supported = torch.cuda.is_available() and bi.is_supported_device(
    torch.device("cuda"), MOE_FP8_ARCHS
)
needs_device = pytest.mark.skipif(
    not _supported,
    reason="needs a CUDA device of SM100 / SM103 / SM107 with the CuTe DSL",
)
#: the fp4 pairs of one quantizer class each (the composition oracle of the fp4 suite), and every served pair
each_pair = pytest.mark.parametrize("pair", (NVFP4, MXFP4), ids=("nvfp4", "mxfp4"))
all_pairs = pytest.mark.parametrize(
    "pair", (NVFP4, MXFP4, MXFP4W8A), ids=("nvfp4", "mxfp4", "mxfp4w8a")
)
KEY8 = BatchInvariantFp8PerTensorRunner.backend_key
KEY4 = BatchInvariantFp4Runner.backend_key
E4M3 = torch.float8_e4m3fn
#: the fp8 view's tensors the kernels read (the runner's weight tensors)
FP8_KERNEL_KEYS = ("w1q", "w2q", "s_w1", "s_w2", "s_x", "s_inter", "m_inter")
FP4_KEYS = (
    "gemm1_weights",
    "gemm1_weights_scale",
    "gemm2_weights",
    "gemm2_weights_scale",
    "gemm1_alpha",
    "gemm2_alpha",
    "intermediate_scale",
    "intermediate_inv_scale",
)


def bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    if t.dtype in (torch.uint8, E4M3) or t.element_size() == 1:
        return t.view(torch.uint8)
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, torch.Tensor):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(bits(a.cpu()), bits(b.cpu()))
        )
    return a == b


def deinterleave_fc1(w: torch.Tensor) -> torch.Tensor:
    """The inverse of ``interleave_fc1``: GEMM1's gate / up interleaved rows (``u x8, g x8, ...``) -> the canonical rows
    ``[up, gate]``, on any dtype (a row permutation)."""
    E, N2, X = w.shape
    v = w.view(E, N2 // (2 * GROUP), 2, GROUP, X)
    return torch.cat(
        [v[:, :, 0].reshape(E, N2 // 2, X), v[:, :, 1].reshape(E, N2 // 2, X)], dim=1
    )


def _f32_reciprocal(s: torch.Tensor) -> torch.Tensor:
    return torch.div(torch.ones_like(s), s)


def _fp8_checkpoint(E: int, H: int, I: int, seed: int, gated: bool = True):
    """An fp8 checkpoint as a serving engine loads it: random finite e4m3 codes for ``w1 [E, 2I, H]`` (rows ``[up, gate]``)
    and ``w2 [E, H, I]``, per-expert dequantization scales and the two input dequantization scales, log-uniform; not the
    reciprocals of any multipliers the class would form."""
    g = torch.Generator().manual_seed(seed)

    def codes(*shape):
        b = torch.randint(0, 256, shape, generator=g, dtype=torch.int32).to(torch.uint8)
        b[(b & 0x7F) == 0x7F] = 0x3C  # e4m3fn's NaN codes -> a finite code
        return b.view(E4M3)

    def scales(n):
        return torch.exp(torch.empty(n).uniform_(-7.0, -2.0, generator=g)).float()

    n1 = 2 * I if gated else I
    return codes(E, n1, H), scales(E), codes(E, H, I), scales(E), scales(1), scales(1)


def _fp4_checkpoint(pair, E: int, H: int, I: int, seed: int, gated: bool = True):
    """An fp4 checkpoint: random packed e2m1 codes, linear block scales in a moderate range (NVFP4 e4m3 bytes of 2^-3..2^1,
    MXFP4 UE8M0 2^-4..2^1) and, for NVFP4, per-expert dequantization global scales."""
    g = torch.Generator().manual_seed(seed)
    n1 = 2 * I if gated else I

    def codes(*shape):
        return torch.randint(0, 256, shape, generator=g, dtype=torch.int32).to(
            torch.uint8
        )

    def block_scales(rows, K):
        shape = (E, rows, K // pair.block)
        if pair.scaled:
            exp = torch.randint(4, 9, shape, generator=g, dtype=torch.int32)
            man = torch.randint(0, 8, shape, generator=g, dtype=torch.int32)
            return ((exp << 3) | man).to(torch.uint8).view(E4M3)
        return torch.randint(123, 129, shape, generator=g, dtype=torch.int32).to(
            torch.uint8
        )

    w1, w2 = codes(E, n1, H // 2), codes(E, H, I // 2)
    s1, s2 = block_scales(n1, H), block_scales(H, I)
    if not pair.scaled:
        return w1, s1, w2, s2, None, None
    gs = torch.exp(torch.empty(2, E).uniform_(-4.0, -1.0, generator=g)).float()
    return w1, s1, w2, s2, gs[0].contiguous(), gs[1].contiguous()


def _unswizzle_rows(pair, flat: torch.Tensor, rows: int, K: int) -> torch.Tensor:
    from flashinfer.batch_invariant.quantization.layout import unswizzle_sf

    return unswizzle_sf(flat.reshape(-1).cpu(), rows, K, pair.block, "128x4")


# ----------------------------------------------------------------------------- device-free


def test_fp8_quantized_view_keeps_the_bytes_and_scales():
    """The view holds the checkpoint's e4m3 bytes (w1 interleaved by the row permutation of ``prepare_weights``, w2 as is)
    and its four dequantization scales bit for bit; the intermediate's multiplier is the correctly rounded reciprocal of its
    scale. The drawn scales include values whose reciprocal round trip moves them, so a view built through multipliers
    (``div(1, div(1, s))``) would not match."""
    E, H, I = 4, 64, 32
    w1, s1, w2, s2, sx, si = _fp8_checkpoint(E, H, I, seed=0)
    all_s = torch.cat([s1, s2, sx, si])
    assert not torch.equal(
        bits(_f32_reciprocal(_f32_reciprocal(all_s))), bits(all_s)
    )  # the control: the test can tell a re-rounded scale
    view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1, s1, w2, s2, w1_input_scale=sx, w2_input_scale=si
    )
    W = MoEWeightsE4M3.from_view(view)
    assert torch.equal(bits(W.w1q), bits(interleave_fc1(w1.view(torch.uint8))))
    assert torch.equal(bits(deinterleave_fc1(W.w1q.view(torch.uint8))), bits(w1))
    assert torch.equal(bits(W.w2q), bits(w2))
    for got, given in ((W.s_w1, s1), (W.s_w2, s2), (W.s_x, sx), (W.s_inter, si)):
        assert got.dtype == torch.float32 and torch.equal(bits(got), bits(given))
    assert torch.equal(bits(W.m_inter), bits(_f32_reciprocal(si)))
    assert torch.equal(bits(W.m_x), bits(_f32_reciprocal(sx)))
    assert W.gated and W.act == "silu" and W.m_w1 is None and W.m_w2 is None
    # the scales are copies: a caller writing its tensors afterwards does not change the view
    sx.mul_(2.0)
    s1.mul_(2.0)
    assert not torch.equal(bits(W.s_x), bits(sx)) and not torch.equal(
        bits(W.s_w1), bits(s1)
    )
    # an ungated activation keeps w1 as given; one element broadcasts to the experts
    w1u, s1u, w2u, s2u, sxu, siu = _fp8_checkpoint(E, H, I, seed=1, gated=False)
    Wu = MoEWeightsE4M3.from_view(
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1u,
            s1u[:1],
            w2u,
            s2u,
            w1_input_scale=float(sxu),
            w2_input_scale=siu.reshape(()),
            activation=ReLU2(),
        )
    )
    assert not Wu.gated and Wu.act == "relu2"
    assert torch.equal(bits(Wu.w1q), bits(w1u))
    assert torch.equal(bits(Wu.s_w1), bits(s1u[:1].expand(E)))
    assert torch.equal(bits(Wu.s_x), bits(sxu))


def test_fp8_quantized_preparation_refuses_wrong_dtypes_shapes_and_scales():
    """Refused before any view is built, each naming what it expects: floating experts (they go through
    ``prepare_weights``), e5m2 codes, a wrong rank, a w2 that does not match w1, a geometry that disagrees with the
    weights, sizes off the 16-byte e4m3 row rule, a gate / up pair of scales ``[E, 2]``, a scale of another shape, an integer
    scale, a zero / negative / infinite / NaN / subnormal scale, a non-scalar input scale and an input scale whose
    reciprocal is not a normal fp32 value."""
    E, H, I = 4, 64, 32
    w1, s1, w2, s2, sx, si = _fp8_checkpoint(E, H, I, seed=2)
    prep = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights

    def call(**kw):
        args = dict(
            w1=w1, w1_scale=s1, w2=w2, w2_scale=s2, w1_input_scale=sx, w2_input_scale=si
        )
        args.update(kw)
        return prep(
            args.pop("w1"),
            args.pop("w1_scale"),
            args.pop("w2"),
            args.pop("w2_scale"),
            **args,
        )

    with pytest.raises(TypeError, match="float8_e4m3fn"):
        call(w1=w1.float().to(torch.bfloat16))
    with pytest.raises(TypeError, match="float8_e4m3fn"):
        call(w2=w2.float().to(torch.float8_e5m2))
    with pytest.raises(TypeError, match=r"w1 \[E, N1, H\]"):
        call(w1=w1[0])
    with pytest.raises(ValueError, match="does not match"):
        call(w2=w2[:, :, :16].contiguous())
    with pytest.raises(ValueError, match="num_local_experts"):
        call(num_local_experts=E + 1)
    with pytest.raises(ValueError, match="hidden_size"):
        call(hidden_size=H + 16)
    with pytest.raises(ValueError, match="intermediate_size"):
        call(intermediate_size=2 * I)
    with pytest.raises(ValueError, match="positive multiples of 16"):
        call(w1=w1[:, :, :56].contiguous(), w2=w2[:, :56].contiguous())
    with pytest.raises(ValueError, match="share one scale"):
        call(w1_scale=torch.stack([s1, s1], dim=1))
    with pytest.raises(ValueError, match=r"shape \[4\]"):
        call(w2_scale=s2[:3])
    with pytest.raises(TypeError, match="floating"):
        call(w1_scale=torch.ones(E, dtype=torch.int32))
    for bad in (0.0, -1.0, float("inf"), float("nan"), 1e-39):
        with pytest.raises(ValueError, match="finite positive normal"):
            call(w1_scale=torch.full((E,), bad))
        with pytest.raises(ValueError, match="finite positive normal"):
            call(w2_input_scale=bad)
        with pytest.raises(ValueError, match="finite positive normal"):
            call(w1_input_scale=bad)
    with pytest.raises(ValueError, match="one fp32 value"):
        call(w1_input_scale=torch.ones(2))
    with pytest.raises(ValueError, match=r"1 / w2_input_scale"):
        call(w2_input_scale=1e38)  # its reciprocal 1e-38 is subnormal in fp32


@all_pairs
def test_fp4_quantized_view_keeps_the_codes_and_scales(pair):
    """The view holds the checkpoint's packed codes (w1's rows interleaved by the row permutation of ``prepare_weights``) and
    its block scales moved into the 128x4 layout: unswizzled and de-interleaved they are the given bytes, and every pad byte
    of the swizzled buffer is zero (rows padded to 128, scale columns to 4: ``H = 544``, ``I = 96``). NVFP4's alphas are
    the given dequantization global scales, bit for bit; the MX pair carries none; a ``float8_e4m3fn`` / ``float8_e8m0fnu``
    scale tensor and its ``uint8`` bytes give one view."""
    from flashinfer.batch_invariant.quantization.layout import sf_numel, swizzle_sf

    E, H, I = 3, 544, 96
    w1, s1, w2, s2, g1, g2 = _fp4_checkpoint(pair, E, H, I, seed=3)
    quant = T4._QUANT[pair]
    kw = dict(w1_global_scale=g1, w2_global_scale=g2) if pair.scaled else {}
    view = BatchInvariantFp4Config.prepare_quantized_weights(
        w1, s1, w2, s2, quant=quant, **kw
    )
    W = MoEWeightsFp4.from_view(view)
    assert W.pair is pair and (W.hidden_size, W.intermediate_size) == (H, I)
    assert torch.equal(W.w1, interleave_fc1(w1)) and torch.equal(W.w2, w2)
    assert tuple(W.w1_sf.shape) == (E, sf_numel(2 * I, H, pair.block))
    for e in range(E):
        lin1 = _unswizzle_rows(pair, W.w1_sf[e], 2 * I, H)
        assert torch.equal(
            deinterleave_fc1(lin1.unsqueeze(0))[0], s1[e].view(torch.uint8)
        )
        assert torch.equal(
            _unswizzle_rows(pair, W.w2_sf[e], H, I), s2[e].view(torch.uint8)
        )
        for flat, rows, K in ((W.w1_sf[e], 2 * I, H), (W.w2_sf[e], H, I)):
            mask = swizzle_sf(
                torch.ones(rows, K // pair.block, dtype=torch.uint8),
                rows,
                K,
                pair.block,
                "128x4",
            )
            assert int(flat[mask == 0].abs().sum()) == 0  # the pad bytes
    if pair.scaled:
        assert torch.equal(bits(W.w1_alpha), bits(g1))
        assert torch.equal(bits(W.w2_alpha), bits(g2))
        s1b, s2b = s1.view(torch.uint8), s2.view(torch.uint8)
    else:
        assert W.w1_alpha is None and "gemm1_alpha" not in view
        s1b = s1.view(torch.float8_e8m0fnu)
        s2b = s2.view(torch.float8_e8m0fnu)
    other = BatchInvariantFp4Config.prepare_quantized_weights(
        w1, s1b, w2, s2b, quant=quant, **kw
    )
    assert all(_same(view.get(k), other.get(k)) for k in FP4_KEYS)


def test_fp4_quantized_preparation_refuses_wrong_dtypes_shapes_and_scales():
    """Refused by name before any view is built: floating experts, a wrong rank, a w2 that does not match w1, a geometry
    that disagrees with the weights, sizes off the 32-element rule, block scales in the swizzled (flattened) layout or of
    another dtype or shape, NVFP4 without its global scales, one global scale without the other, a gate / up pair of global
    scales ``[E, 2]``, a non-positive global scale, the MX pair with global scales or the static intermediate."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError as U

    E, H, I = 3, 256, 128
    w1, s1, w2, s2, g1, g2 = _fp4_checkpoint(NVFP4, E, H, I, seed=4)
    prep = BatchInvariantFp4Config.prepare_quantized_weights

    def nv(**kw):
        a = dict(w1=w1, s1=s1, w2=w2, s2=s2, w1_global_scale=g1, w2_global_scale=g2)
        a.update(kw)
        return prep(a.pop("w1"), a.pop("s1"), a.pop("w2"), a.pop("s2"), **a)

    with pytest.raises(TypeError, match="packed uint8"):
        nv(w1=torch.zeros(E, 2 * I, H, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="packed"):
        nv(w1=w1[0])
    with pytest.raises(ValueError, match="does not match"):
        nv(w2=w2[:, :, :32].contiguous())
    with pytest.raises(U, match="num_local_experts"):
        nv(num_local_experts=E + 1)
    with pytest.raises(U, match="hidden_size"):
        nv(hidden_size=H // 2)
    with pytest.raises(U, match="multiples of 32"):
        nv(
            w1=w1[:, :, :120].contiguous(),
            w2=w2[:, :240].contiguous(),
            s1=s1[:, :, :15].contiguous(),
            s2=s2[:, :240].contiguous(),
        )
    swizzled = torch.zeros(E, NVFP4.sf_numel(2 * I, H), dtype=torch.uint8)
    with pytest.raises(U, match="swizzled or flattened"):
        nv(s1=swizzled)
    with pytest.raises(U, match="linear block scales"):
        nv(s2=s2.float())
    with pytest.raises(U, match="linear block scales"):
        nv(s2=s2[:, :, :-1].contiguous())
    with pytest.raises(U, match="global scales"):
        nv(w1_global_scale=None, w2_global_scale=None)
    with pytest.raises(U, match="one global scale without the other"):
        nv(w2_global_scale=None)
    with pytest.raises(U, match="shape"):
        nv(w1_global_scale=torch.stack([g1, g1], dim=1))
    with pytest.raises(U, match="finite, positive and normal"):
        nv(w2_global_scale=torch.zeros(E))
    m1, ms1, m2, ms2, _, _ = _fp4_checkpoint(MXFP4, E, H, I, seed=5)
    mx = T4._QUANT[MXFP4]
    for q in (mx, T4._QUANT[MXFP4W8A]):
        with pytest.raises(U, match="no global scale"):
            prep(m1, ms1, m2, ms2, quant=q, w1_global_scale=g1, w2_global_scale=g2)
    with pytest.raises(U, match="static"):
        prep(m1, ms1, m2, ms2, quant=mx, intermediate="static")
    with pytest.raises(U, match="linear block scales"):
        prep(m1, ms1.view(E4M3), m2, ms2, quant=mx)  # e4m3 is NVFP4's scale format


def test_inplace_preparation_permutes_w1_in_its_own_storage():
    """``inplace=True`` (an engine's expert parameter, no second copy) gives the view of the copying path, with the view's
    GEMM1 weight being ``w1`` itself, reordered in its own storage, for the fp8 backend and every fp4 pair; a ``w1`` that
    is not contiguous is refused before anything is written."""
    E, H, I = 4, 64, 32
    w1, s1, w2, s2, sx, si = _fp8_checkpoint(E, H, I, seed=20)
    prep8 = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights
    ref = prep8(w1, s1, w2, s2, w1_input_scale=sx, w2_input_scale=si)
    mine = w1.clone()
    view = prep8(mine, s1, w2, s2, w1_input_scale=sx, w2_input_scale=si, inplace=True)
    assert view["w1q"].data_ptr() == mine.data_ptr()
    assert all(_same(ref[k], view[k]) for k in FP8_KERNEL_KEYS)
    strided = torch.empty(E, H, 2 * I, dtype=E4M3).transpose(1, 2)
    strided.copy_(w1)
    with pytest.raises(ValueError, match="contiguous"):
        prep8(strided, s1, w2, s2, w1_input_scale=sx, w2_input_scale=si, inplace=True)
    assert torch.equal(bits(strided), bits(w1))  # refused before any write
    for pair in (NVFP4, MXFP4, MXFP4W8A):
        H4, I4 = 256, 128
        c1, b1, c2, b2, g1, g2 = _fp4_checkpoint(pair, E, H4, I4, seed=21)
        kw = dict(w1_global_scale=g1, w2_global_scale=g2) if pair.scaled else {}
        quant = T4._QUANT[pair]
        prep4 = BatchInvariantFp4Config.prepare_quantized_weights
        ref4 = prep4(c1, b1, c2, b2, quant=quant, **kw)
        mine4 = c1.clone()
        view4 = prep4(mine4, b1, c2, b2, quant=quant, inplace=True, **kw)
        assert view4["gemm1_weights"].data_ptr() == mine4.data_ptr(), pair.name
        assert all(_same(ref4.get(k), view4.get(k)) for k in FP4_KEYS), pair.name


def test_fp4_scale_failure_leaves_an_inplace_w1_untouched(monkeypatch):
    """The fp4 block scales are prepared before an ``inplace=True`` ``w1`` is written: a failure there (a simulated
    allocation failure in the 128x4 offsets) leaves ``w1`` in the checkpoint's row order, so a retry builds the view of
    the copying path, for every fp4 pair."""
    import flashinfer.batch_invariant.quantization.layout as layout

    def fail(*args, **kwargs):
        raise RuntimeError("simulated allocation failure")

    E, H, I = 4, 256, 128
    prep4 = BatchInvariantFp4Config.prepare_quantized_weights
    for pair in (NVFP4, MXFP4, MXFP4W8A):
        c1, b1, c2, b2, g1, g2 = _fp4_checkpoint(pair, E, H, I, seed=25)
        kw = dict(w1_global_scale=g1, w2_global_scale=g2) if pair.scaled else {}
        quant = T4._QUANT[pair]
        ref = prep4(c1, b1, c2, b2, quant=quant, **kw)
        mine = c1.clone()
        with monkeypatch.context() as mp:
            mp.setattr(layout, "_offsets", fail)
            with pytest.raises(RuntimeError, match="simulated allocation failure"):
                prep4(mine, b1, c2, b2, quant=quant, inplace=True, **kw)
        assert torch.equal(mine, c1), pair.name
        view = prep4(mine, b1, c2, b2, quant=quant, inplace=True, **kw)
        assert all(_same(ref.get(k), view.get(k)) for k in FP4_KEYS), pair.name


# ----------------------------------------------------------------------------- on the device


def _fp8_pack(view) -> MoEWeightPack:
    pack = MoEWeightPack({})
    pack.prepare_for(KEY8, view)
    return pack


def _fp4_pack(view) -> MoEWeightPack:
    pack = MoEWeightPack({})
    pack.prepare_for(KEY4, view)
    return pack


def _at_offset(t: torch.Tensor, off: int) -> torch.Tensor:
    """``t``'s bytes in a fresh buffer on its device, starting ``off`` bytes past the buffer's base: a contiguous view
    whose address is ``off`` modulo 64 (CPU and CUDA allocations are at least 64-byte aligned)."""
    n = t.numel() * t.element_size()
    buf = torch.zeros(n + 128, dtype=torch.uint8, device=t.device)
    assert buf.data_ptr() % 64 == 0
    v = buf[off : off + n].view(t.dtype).view(t.shape)
    v.copy_(t)
    return v


@needs_device
@pytest.mark.parametrize(
    "act",
    [SwiGLU(), SwiGLU(alpha=1.702, beta=1.0, limit=7.0), ReLU2(), GELU()],
    ids=["swiglu", "swiglu_oai", "relu2", "gelu"],
)
def test_fp8_quantized_load_is_prepare_weights_bit_for_bit(act):
    """The experts ``prepare_weights`` quantizes, handed back as a checkpoint (w1's rows de-interleaved to ``[up, gate]``, the
    per-expert and input dequantization scales of its view), give the same kernel tensors and the same output bits, from
    logits and pre-routed. The input and intermediate multipliers are chosen so their reciprocal round trip is exact, which
    makes the bf16 entry's multipliers recoverable from its scales (the test asserts it)."""
    T, k, H, I, E = 300, 6, 512, 256, 64
    chain = activation_of(act)
    x, logits, w1, w2, _ = T8._problem(
        T, k, H, I, E, seed=1, gated=chain.gated, adversarial=True
    )
    m_x = torch.tensor([3.0 * 2.0**2], device="cuda")
    m_inter = 24.0
    ref = BatchInvariantFp8PerTensorConfig.prepare_weights(
        w1,
        w2,
        hidden_states_scale_global=m_x,
        intermediate_scale_global=m_inter,
        activation=act,
    )
    W0 = MoEWeightsE4M3.from_view(ref)
    assert torch.equal(bits(_f32_reciprocal(W0.s_inter)), bits(W0.m_inter))
    w1c = (
        deinterleave_fc1(W0.w1q.view(torch.uint8)).view(E4M3) if chain.gated else W0.w1q
    )
    view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1c,
        W0.s_w1,
        W0.w2q,
        W0.s_w2,
        w1_input_scale=W0.s_x,
        w2_input_scale=W0.s_inter,
        activation=act,
    )
    for key in FP8_KERNEL_KEYS + ("gated", "act", "params"):
        assert _same(ref[key], view[key]), key
    layer = T8._layer(k, E, I, act)
    xq = T8._xq(x, m_x)
    out0 = layer(T8._logits_pack(xq, logits), _fp8_pack(ref))
    out1 = layer(T8._logits_pack(xq, logits), _fp8_pack(view))
    assert torch.equal(bits(out0), bits(out1))
    ids, weights = T8._reference_route(logits, k, RoutingMethodType.Renormalize)
    ids, weights = ids.cuda(), weights.cuda()
    out2 = layer(T8._routed_pack(xq, ids, weights), _fp8_pack(view))
    assert torch.equal(bits(out2), bits(out0))


@needs_device
@pytest.mark.parametrize("act", [SwiGLU(), ReLU2()], ids=["swiglu", "relu2"])
def test_fp8_checkpoint_scales_are_read_as_given(act):
    """An arbitrary fp8 checkpoint (random codes; scales that are not the reciprocals of any multipliers the class would form)
    gives the class composed from its own pieces on the given scales, bit for bit; and the view equals the one a serving
    engine builds today from the backend's internal ``MoEWeightsE4M3`` with the same bytes and scales (gate / up interleaved,
    ``m_inter = 1 / s_inter``), so both give the same bits."""
    T, k, H, I, E = 300, 6, 512, 256, 64
    chain = activation_of(act)
    w1, s1, w2, s2, sx, si = _fp8_checkpoint(E, H, I, seed=7, gated=chain.gated)
    w1, s1, w2, s2, sx, si = (t.cuda() for t in (w1, s1, w2, s2, sx, si))
    view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1, s1, w2, s2, w1_input_scale=sx, w2_input_scale=si, activation=act
    )
    direct = MoEWeightsE4M3(
        w1q=interleave_fc1(w1.view(torch.uint8)).view(E4M3) if chain.gated else w1,
        w2q=w2,
        s_w1=s1,
        s_w2=s2,
        s_x=sx,
        s_inter=si,
        m_inter=(1.0 / si).reshape(1),
        gated=chain.gated,
        act=chain.act,
        params=chain.params,
    ).view()
    for key in FP8_KERNEL_KEYS:
        assert _same(direct[key], view[key]), key
    g = torch.Generator().manual_seed(8)
    x = (torch.randn(T, H, generator=g) * 2.0).to(torch.bfloat16).cuda()
    logits = (torch.randn(T, E, generator=g) * 2).float().cuda()
    xq = T8._xq(x, view["m_x"])
    layer = T8._layer(k, E, I, act)
    out = layer(T8._logits_pack(xq, logits), _fp8_pack(view))
    assert torch.equal(
        bits(out), bits(layer(T8._logits_pack(xq, logits), _fp8_pack(direct)))
    )
    ids, weights = T8._reference_route(logits, k, RoutingMethodType.Renormalize)
    ref, _ = T8._reference_ffn(xq, ids.cuda(), weights.cuda(), view, chain)
    assert torch.equal(bits(out.cpu()), bits(ref))
    assert torch.isfinite(out.float()).all() and out.float().abs().amax() > 0


def _assert_batch_invariant(layer, pack, xs, logits, make=T4._logits_pack):
    """Prefixes, a permutation and sub-batches of the batch give each token its bits; one token alone too (``make`` builds
    the activation pack of rows and logits)."""
    T = xs.shape[0]
    full = bits(layer(make(xs, logits), pack))
    for n in (1, 2, 7, 64, 200, 333):
        assert torch.equal(bits(layer(make(xs[:n], logits[:n]), pack)), full[:n]), n
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(5)).cuda()
    assert torch.equal(
        bits(layer(make(xs[perm].contiguous(), logits[perm].contiguous()), pack)),
        full[perm],
    )
    for n in (1, 7, 64, 200):
        idx = torch.randperm(T, generator=torch.Generator().manual_seed(n))[:n].cuda()
        assert torch.equal(
            bits(
                layer(
                    make(xs[idx].contiguous(), logits[idx].contiguous()),
                    pack,
                )
            ),
            full[idx],
        ), n
    for t in (0, T // 2, T - 1):
        alone = bits(layer(make(xs[t : t + 1], logits[t : t + 1]), pack))
        assert torch.equal(alone, full[t : t + 1]), t


@needs_device
def test_fp8_quantized_load_is_batch_invariant():
    """With a checkpoint's fp8 experts and scales, a token's bits do not depend on the batch: alone, prefixes, a permutation
    and sub-batches of 500 tokens."""
    T, k, H, I, E = 500, 8, 512, 256, 64
    w1, s1, w2, s2, sx, si = (t.cuda() for t in _fp8_checkpoint(E, H, I, seed=9))
    view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1, s1, w2, s2, w1_input_scale=sx, w2_input_scale=si
    )
    g = torch.Generator().manual_seed(10)
    x = (torch.randn(T, H, generator=g) * 2.0).to(torch.bfloat16).cuda()
    logits = (torch.randn(T, E, generator=g) * 2).float().cuda()
    _assert_batch_invariant(
        T8._layer(k, E, I), _fp8_pack(view), T8._xq(x, view["m_x"]), logits
    )


@needs_device
@all_pairs
@pytest.mark.parametrize("act", [SwiGLU(), ReLU2()], ids=["swiglu", "relu2"])
def test_fp4_quantized_load_is_prepare_weights_bit_for_bit(pair, act):
    """The experts ``prepare_weights`` quantizes, handed back as a checkpoint (the packed codes and the block-scale rows
    de-interleaved to ``[up, gate]``, the scales unswizzled to the linear layout, NVFP4's alphas as the dequantization
    global scales), give the same view, pad bytes included, and the same output bits."""
    T, k, H, I, E = 120, 4, 512, 256, 16
    chain = activation_of(act)
    x, logits, w1, w2 = T4._problem(T, k, H, I, E, seed=1, gated=chain.gated)
    quant = T4._QUANT[pair]
    ref = BatchInvariantFp4Config.prepare_weights(w1, w2, quant=quant, activation=act)
    W0 = MoEWeightsFp4.from_view(ref)
    n1 = W0.n1
    s1 = torch.stack([_unswizzle_rows(pair, W0.w1_sf[e], n1, H) for e in range(E)])
    s2 = torch.stack([_unswizzle_rows(pair, W0.w2_sf[e], H, I) for e in range(E)])
    c1 = W0.w1.cpu()
    if chain.gated:
        c1, s1 = deinterleave_fc1(c1), deinterleave_fc1(s1)
    kw = (
        dict(w1_global_scale=W0.w1_alpha, w2_global_scale=W0.w2_alpha)
        if pair.scaled
        else {}
    )
    view = BatchInvariantFp4Config.prepare_quantized_weights(
        c1.cuda(),
        s1.cuda(),
        W0.w2,
        s2.cuda(),
        quant=quant,
        activation=act,
        **kw,
    )
    for key in FP4_KEYS + (
        "quant",
        "hidden_size",
        "intermediate_size",
        "gated",
        "act",
        "params",
        "intermediate",
    ):
        assert _same(ref.get(key), view.get(key)), key
    layer = T4._layer(k, E, I, act, quant=quant)
    out0 = layer(T4._lp(pair, x, logits), _fp4_pack(ref))
    out1 = layer(T4._lp(pair, x, logits), _fp4_pack(view))
    assert torch.equal(bits(out0), bits(out1))


@needs_device
def test_fp4_quantized_load_keeps_the_static_intermediate_class():
    """NVFP4's static-intermediate class takes ``intermediate`` / ``intermediate_scales`` as ``prepare_weights`` does: the
    same view and the same bits from the handed-back checkpoint."""
    from flashinfer.fused_moe import BatchInvariantFp4Config as C

    T, k, H, I, E = 120, 4, 512, 256, 16
    x, logits, w1, w2 = T4._problem(T, k, H, I, E, seed=2)
    scales = torch.exp2(torch.arange(E, dtype=torch.float32) % 5 - 2).cuda()
    ref = C.prepare_weights(w1, w2, intermediate="static", intermediate_scales=scales)
    W0 = MoEWeightsFp4.from_view(ref)
    s1 = torch.stack([_unswizzle_rows(NVFP4, W0.w1_sf[e], 2 * I, H) for e in range(E)])
    s2 = torch.stack([_unswizzle_rows(NVFP4, W0.w2_sf[e], H, I) for e in range(E)])
    view = C.prepare_quantized_weights(
        deinterleave_fc1(W0.w1.cpu()).cuda(),
        deinterleave_fc1(s1).cuda(),
        W0.w2,
        s2.cuda(),
        w1_global_scale=W0.w1_alpha,
        w2_global_scale=W0.w2_alpha,
        intermediate="static",
        intermediate_scales=scales,
    )
    for key in FP4_KEYS + ("intermediate",):
        assert _same(ref.get(key), view.get(key)), key
    layer = T4._layer(k, E, I, backend=C(intermediate="static"))
    assert torch.equal(
        bits(layer(T4._logits_pack(x, logits), _fp4_pack(ref))),
        bits(layer(T4._logits_pack(x, logits), _fp4_pack(view))),
    )


@needs_device
def test_fp4_scales_on_the_current_device_under_every_device_spelling():
    """``device="cuda"`` and ``torch.device("cuda")`` name the current CUDA device, as ``"cuda:N"`` and ``None`` (the
    weights' device) do: NVFP4 scales on that device are taken under every spelling -- the global and static intermediate
    scales of ``prepare_quantized_weights``, the intermediate scales of ``prepare_weights`` -- and give one view. A scale
    on another device than ``device`` is still refused."""
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError as U

    C = BatchInvariantFp4Config
    E, H, I = 4, 256, 128
    idx = torch.cuda.current_device()
    spellings = ("cuda", torch.device("cuda"), f"cuda:{idx}", torch.device("cuda", idx))
    w1, s1, w2, s2, g1, g2 = (
        t.cuda() for t in _fp4_checkpoint(NVFP4, E, H, I, seed=40)
    )
    scales = torch.exp2(torch.arange(E, dtype=torch.float32) % 3 - 1).cuda()

    def quantized(device):
        return C.prepare_quantized_weights(
            w1,
            s1,
            w2,
            s2,
            w1_global_scale=g1,
            w2_global_scale=g2,
            intermediate="static",
            intermediate_scales=scales,
            device=device,
        )

    g = torch.Generator().manual_seed(41)
    b1 = torch.randn(E, 2 * I, H, generator=g).to(torch.bfloat16).cuda()
    b2 = torch.randn(E, H, I, generator=g).to(torch.bfloat16).cuda()

    def from_bf16(device):
        return C.prepare_weights(
            b1, b2, intermediate="static", intermediate_scales=scales, device=device
        )

    for prep in (quantized, from_bf16):
        ref = prep(None)
        for device in spellings:
            view = prep(device)
            assert all(_same(ref.get(k), view.get(k)) for k in FP4_KEYS), (
                prep.__name__,
                device,
            )
    with pytest.raises(U, match="w1_global_scale on cuda"):
        C.prepare_quantized_weights(
            w1.cpu(),
            s1.cpu(),
            w2.cpu(),
            s2.cpu(),
            w1_global_scale=g1,
            w2_global_scale=g2.cpu(),
            device="cpu",
        )
    if torch.cuda.device_count() > 1:
        other = (idx + 1) % torch.cuda.device_count()
        with pytest.raises(U, match="w1_global_scale on cuda"):
            quantized(f"cuda:{other}")
    # "cuda" naming another index than the scales' (the current device moved): refused, on a single GPU too
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "current_device", lambda: idx + 1)
        with pytest.raises(U, match="w1_global_scale on cuda"):
            quantized("cuda")


@needs_device
def test_misaligned_in_place_w1_is_refused_before_any_write():
    """The base-alignment refusal on its other paths, for the fp8 backend and every fp4 pair: an ungated ``w1`` (kept in
    place without ``inplace``) and an ``inplace=True`` ``w1``, refused before it is written, both at offset 8 (below every
    entry's alignment). Host tensors are not checked: no TMA reads them, and their move to the device is a fresh
    allocation."""
    E, H, I = 4, 512, 256
    match = "w1 must start at a"
    prep8 = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights
    w1, s1, w2, s2, sx, si = (t.cuda() for t in _fp8_checkpoint(E, H, I, seed=22))
    kw8 = dict(w1_input_scale=sx, w2_input_scale=si)
    w1u, s1u, w2u, s2u, _, _ = (
        t.cuda() for t in _fp8_checkpoint(E, H, I, seed=23, gated=False)
    )
    with pytest.raises(ValueError, match=match):
        prep8(_at_offset(w1u, 8), s1u, w2u, s2u, activation=ReLU2(), **kw8)
    mine = _at_offset(w1, 8)
    with pytest.raises(ValueError, match=match):
        prep8(mine, s1, w2, s2, inplace=True, **kw8)
    assert torch.equal(bits(mine), bits(w1))  # refused before any write
    w2h = _at_offset(w2.cpu(), 8)
    host = dict(w1_input_scale=sx.cpu(), w2_input_scale=si.cpu())
    view = prep8(w1.cpu(), s1.cpu(), w2h, s2.cpu(), **host)
    assert view["w2q"].data_ptr() == w2h.data_ptr()  # a host view keeps it as given
    assert prep8(w1.cpu(), s1.cpu(), w2h, s2.cpu(), device="cuda", **host)[
        "w2q"
    ].is_cuda
    prep4 = BatchInvariantFp4Config.prepare_quantized_weights
    for pair in (NVFP4, MXFP4, MXFP4W8A):
        for gated in (True, False):
            c1, b1, c2, b2, g1, g2 = (
                None if t is None else t.cuda()
                for t in _fp4_checkpoint(pair, E, H, I, seed=24, gated=gated)
            )
            kw = dict(quant=T4._QUANT[pair], activation=SwiGLU() if gated else ReLU2())
            if pair.scaled:
                kw.update(w1_global_scale=g1, w2_global_scale=g2)
            mine4 = _at_offset(c1, 8)
            with pytest.raises(ValueError, match=match):
                prep4(mine4, b1, c2, b2, inplace=gated, **kw)
            assert torch.equal(mine4, c1), (pair.name, gated)


@needs_device
def test_off_device_inplace_w1_is_refused_without_a_device_copy():
    """``inplace=True`` with a host ``w1`` and ``device="cuda"`` is refused before any weight is moved: the call's peak
    device allocation stays below ``w2``'s size, the smaller expert tensor (no device copy of ``w1`` or ``w2``), for the
    fp8 backend and every fp4 pair."""

    def peak_of(call) -> int:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with pytest.raises(ValueError, match="contiguous on cuda"):
            call()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    E, H, I = 4, 512, 256
    prep8 = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights
    w1, s1, w2, s2, sx, si = _fp8_checkpoint(E, H, I, seed=26)
    kw8 = dict(w1_input_scale=sx, w2_input_scale=si, device="cuda", inplace=True)
    assert peak_of(lambda: prep8(w1, s1, w2, s2, **kw8)) < w2.numel()
    prep4 = BatchInvariantFp4Config.prepare_quantized_weights
    for pair in (NVFP4, MXFP4, MXFP4W8A):
        c1, b1, c2, b2, g1, g2 = _fp4_checkpoint(pair, E, H, I, seed=27)
        kw = dict(quant=T4._QUANT[pair], device="cuda", inplace=True)
        if pair.scaled:
            kw.update(w1_global_scale=g1, w2_global_scale=g2)
        assert peak_of(lambda: prep4(c1, b1, c2, b2, **kw)) < c2.numel(), pair.name


@needs_device
@pytest.mark.parametrize(
    "entry", ("fp8", NVFP4, MXFP4, MXFP4W8A), ids=("fp8", "nvfp4", "mxfp4", "mxfp4w8a")
)
def test_in_place_weights_at_the_kernels_base_alignment(entry):
    """On the device, ``w2`` and an ``inplace=True`` ``w1`` at the entry's base alignment past an allocation are used in
    place and give the aligned call's bits; at half of it they are refused at preparation. The alignment is 16 bytes,
    and 32 for the MXFP4 x MXFP8 pair on SM100 / SM103, whose TMA unpacks the e2m1 weight (a 16-byte offset passes the
    kernel binding there and faults: misaligned address)."""
    from flashinfer.fused_moe.batch_invariant.api_mxfp4w8a import mx_class_of

    T, k, H, I, E = 64, 4, 512, 256, 16
    g = torch.Generator().manual_seed(42)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = (torch.randn(T, E, generator=g) * 2).float().cuda()
    if entry == "fp8":
        c1, s1, c2, s2, sx, si = (t.cuda() for t in _fp8_checkpoint(E, H, I, seed=43))
        align = 16

        def run(w1, w2, inplace=False):
            view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
                w1, s1, w2, s2, w1_input_scale=sx, w2_input_scale=si, inplace=inplace
            )
            xq = T8._xq(x, view["m_x"])
            return view, T8._layer(k, E, I)(
                T8._logits_pack(xq, logits), _fp8_pack(view)
            )

    else:
        pair = entry
        c1, s1, c2, s2, g1, g2 = (
            None if t is None else t.cuda()
            for t in _fp4_checkpoint(pair, E, H, I, seed=43)
        )
        kw = dict(w1_global_scale=g1, w2_global_scale=g2) if pair.scaled else {}
        mixed_sm100 = pair is MXFP4W8A and mx_class_of(c1.device) == "mxfp4w8a"
        align = 32 if mixed_sm100 else 16

        def run(w1, w2, inplace=False):
            view = BatchInvariantFp4Config.prepare_quantized_weights(
                w1, s1, w2, s2, quant=T4._QUANT[pair], inplace=inplace, **kw
            )
            layer = T4._layer(k, E, I, quant=T4._QUANT[pair])
            return view, layer(T4._lp(pair, x, logits), _fp4_pack(view))

    w1_key, w2_key = (
        ("w1q", "w2q") if entry == "fp8" else ("gemm1_weights", "gemm2_weights")
    )
    _, ref = run(c1, c2)
    w2a = _at_offset(c2, align)
    view, out = run(c1, w2a)
    assert view[w2_key].data_ptr() == w2a.data_ptr()
    assert torch.equal(bits(out), bits(ref))
    w1a = _at_offset(c1, align)
    view, out = run(w1a, c2, inplace=True)
    assert view[w1_key].data_ptr() == w1a.data_ptr()
    assert torch.equal(bits(out), bits(ref))
    match = f"must start at a {align}-byte-aligned"
    with pytest.raises(ValueError, match="w2 " + match):
        run(c1, _at_offset(c2, align // 2))
    with pytest.raises(ValueError, match="w1 " + match):
        run(_at_offset(c1, align // 2), c2, inplace=True)


@needs_device
@each_pair
def test_fp4_checkpoint_codes_and_scales_are_read_as_given(pair):
    """An arbitrary fp4 checkpoint (random codes and block scales, NVFP4 with random dequantization global scales) gives the
    class composed from its own pieces on the given codes and scales, bit for bit."""
    T, k, H, I, E = 120, 4, 512, 256, 16
    w1, s1, w2, s2, g1, g2 = _fp4_checkpoint(pair, E, H, I, seed=11)
    kw = (
        dict(w1_global_scale=g1.cuda(), w2_global_scale=g2.cuda())
        if pair.scaled
        else {}
    )
    view = BatchInvariantFp4Config.prepare_quantized_weights(
        w1.cuda(), s1.cuda(), w2.cuda(), s2.cuda(), quant=T4._QUANT[pair], **kw
    )
    g = torch.Generator().manual_seed(12)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = (torch.randn(T, E, generator=g) * 2).float().cuda()
    layer = T4._layer(k, E, I, quant=T4._QUANT[pair])
    out = layer(T4._logits_pack(x, logits), _fp4_pack(view))
    ids, weights = T4._reference_route(logits, k, RoutingMethodType.Renormalize)
    W = MoEWeightsFp4.from_view(view)
    ref = T4._reference_ffn(
        T4._quantized(x, pair=pair),
        ids.cuda(),
        weights,
        W,
        activation_of(SwiGLU()),
        W.classes(T4._family()),
    )
    assert torch.equal(bits(out.cpu()), bits(ref))
    assert torch.isfinite(out.float()).all() and out.float().abs().amax() > 0


@needs_device
@all_pairs
def test_fp4_quantized_load_is_batch_invariant(pair):
    """With a checkpoint's fp4 experts and scales, a token's bits do not depend on the batch: alone, prefixes, a permutation
    and sub-batches of 500 tokens."""
    T, k, H, I, E = 500, 8, 512, 256, 64
    w1, s1, w2, s2, g1, g2 = _fp4_checkpoint(pair, E, H, I, seed=13)
    kw = (
        dict(w1_global_scale=g1.cuda(), w2_global_scale=g2.cuda())
        if pair.scaled
        else {}
    )
    view = BatchInvariantFp4Config.prepare_quantized_weights(
        w1.cuda(), s1.cuda(), w2.cuda(), s2.cuda(), quant=T4._QUANT[pair], **kw
    )
    g = torch.Generator().manual_seed(14)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = (torch.randn(T, E, generator=g) * 2).float().cuda()
    _assert_batch_invariant(
        T4._layer(k, E, I, quant=T4._QUANT[pair]),
        _fp4_pack(view),
        x,
        logits,
        lambda xs, lg: T4._lp(pair, xs, lg),
    )
