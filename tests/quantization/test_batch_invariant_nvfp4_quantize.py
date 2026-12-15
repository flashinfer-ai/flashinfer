# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""``flashinfer.nvfp4_quantize(a, a_global_sf, ..., backend="auto", batch_invariant=True)``: the classes ``nvfp4.quant``
(the per-tensor global scale is an input) and ``nvfp4.quant.pertoken`` (``per_token_activation=True``: the global scale
is derived from the row's amax and returned as the per-token scale).

Device-free: the pinned fingerprints, the dispatcher's membership in the enumerated space and the device check. On an
SM100 / SM103 / SM107 device with the CuTe DSL: bit equality with the exact CPU oracle of the specification
(``quantization/nvfp4_reference.py``: the vectorised model over a shape sweep and the Fractions evaluation of the
symbolic spec on a few rows) in the three scale-factor layouts and bf16 / f16 / fp32; determinism including CUDA-graph replay
and PDL; configuration and SM-count independence; the batch-invariance guarantee itself (a row's bits do not depend on
the batch it is quantized in); M = 0 and the error contract. Every assertion is bitwise, against the classes' own
specification: FlashInfer's other quantizer backends are not a reference for them.
"""

import pytest
import torch

import flashinfer
from flashinfer import SfLayout
from flashinfer import batch_invariant as bi
from flashinfer.batch_invariant.quantization import layout as L
from flashinfer.batch_invariant.quantization import nvfp4_reference as R
from flashinfer.batch_invariant.quantization import nvfp4_schedule as C
from flashinfer.batch_invariant.quantization import nvfp4_spec as S
from flashinfer.batch_invariant.fp_interface import exact as fp32
from flashinfer.batch_invariant.quantization.nvfp4_api import (
    NVFP4_QUANT_ARCHS,
    nvfp4_quantize_batch_invariant,
    nvfp4_quantize_rows,
    recipe_of,
)
from tests.quantization.test_helpers.batch_invariant_quant import (
    FI_LAYOUTS,
    adversarial_inputs,
    same_bits,
)

BLOCK = 16
DT = [torch.bfloat16, torch.float16, torch.float32]
SWEEP = {
    torch.bfloat16: [
        (1, 16),
        (3, 48),
        (37, 256),
        (130, 1024),
        (8, 2048),
        (200, 4096),
        (37, 7168),
        (5, 16384),
    ],
    torch.float16: [(37, 256), (130, 1024), (5, 16384)],
    torch.float32: [(37, 256), (130, 1024), (5, 16384)],
}
SM_COUNTS = [148, 152, 204, 224]  # B200 / B300 (SM100 / SM103), Rubin (SM107) parts
#: Configuration agreement: the whole space in the 128x4 layout at two row lengths, every third member elsewhere.
CONFIG_CASES = [
    (48, "128x4", 1),
    (1024, "128x4", 1),
    (4096, "128x4", 3),
    (1024, "8x4", 3),
    (1024, "linear", 3),
]
_supported = torch.cuda.is_available() and bi.is_supported_device(
    torch.device("cuda"), NVFP4_QUANT_ARCHS
)
needs_device = pytest.mark.skipif(
    not _supported,
    reason="needs a CUDA device of SM100 / SM103 / SM107 with the CuTe DSL",
)


def _gs(x, per_token):
    """The global scale: per token the inverse base scale of the recipe, per tensor ``448 * 6 / amax`` (finite values)."""
    if per_token:
        return 1.0 / (448.0 * 6.0)
    amax = float(x.float().abs().nan_to_num(posinf=0.0, neginf=0.0).max())
    return 448.0 * 6.0 / amax if amax > 0 else 1.0


def _quantize(x, gs, layout="128x4", per_token=False, **kw):
    """The batch-invariant path through the public API; the outputs on the host."""
    outs = flashinfer.nvfp4_quantize(
        x,
        gs,
        sfLayout=FI_LAYOUTS[layout],
        per_token_activation=per_token,
        batch_invariant=True,
        **kw,
    )
    assert outs[0].dtype == torch.uint8 and outs[1].dtype == torch.uint8
    assert outs[1].dim() == 2
    return tuple(o.cpu() for o in outs)


def _logical(outs, M, K, layout):
    """Per-row views whatever the storage layout: the codes ``(M, K / 2)``, the scale bytes ``(M, K / 16)`` and, per
    token, the scales ``(M,)``."""
    sf = L.unswizzle_sf(outs[1].reshape(-1), M, K, BLOCK, layout)
    return (outs[0].reshape(M, K // 2), sf) + tuple(outs[2:])


# ----------------------------------------------------------------------------------------------- device-free


def test_fingerprints_are_pinned_and_separate_the_classes():
    """The receipts: the per-tensor class takes no dimension (its row tree is per block); the per-token class's row
    tree spans the row, so its fingerprint takes K and separates row lengths with different trees."""
    assert bi.fingerprint("nvfp4_quantize") == "nvfp4quant-f94e79cf6ea00452"
    assert (
        bi.fingerprint("nvfp4_quantize_per_token", K=4096)
        == "nvfp4quant-64f082cd689bf7f9"
    )
    assert bi.class_name("nvfp4_quantize") == "nvfp4.quant"
    assert bi.class_name("nvfp4_quantize_per_token") == "nvfp4.quant.pertoken"
    per_token = {
        bi.fingerprint("nvfp4_quantize_per_token", K=K) for K in (16, 48, 1024, 4096)
    }
    assert len(per_token) == 4 and bi.fingerprint("nvfp4_quantize") not in per_token
    with pytest.raises(TypeError):
        bi.fingerprint("nvfp4_quantize", K=4096)
    with pytest.raises(TypeError):
        bi.fingerprint("nvfp4_quantize_per_token")


@pytest.mark.parametrize("per_token", [False, True])
def test_dispatcher_picks_are_members_of_the_space(per_token):
    """R3 membership: every configuration the closed-form dispatcher returns, for every layout, element width and the
    SM counts of the SM100 / SM103 / SM107 parts, is a member of the enumerated space the agreement test covers; the
    tile placement serves the per-tensor class in the 128x4 layout only."""
    for K in (16, 48, 256, 1024, 4096, 16384):
        for eb in (2, 4):
            space = set(C.all_valid_configs(K, eb, per_token))
            assert space
            for layout in L.LAYOUTS:
                for sm in SM_COUNTS + [None]:
                    for M in (1, 2, 16, 37, 128, 1024, 16384):
                        cfg = C.default_config(K, M, eb, per_token, sm, layout)
                        assert cfg in space, (K, eb, layout, sm, M, cfg.describe())
                        assert cfg.mode != "tile" or (
                            layout == "128x4" and not per_token
                        )


def test_unsupported_device_raises_before_any_kernel():
    x = torch.zeros(4, 64, dtype=torch.bfloat16)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="nvfp4.quant"):
        nvfp4_quantize_batch_invariant(x, 1.0)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="nvfp4.quant.pertoken"):
        nvfp4_quantize_batch_invariant(x, 1.0, per_token_activation=True)


# ----------------------------------------------------------------------------------------------- on the device


@needs_device
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("layout", L.LAYOUTS)
@pytest.mark.parametrize("dtype", DT)
def test_matches_exact_reference(dtype, layout, per_token):
    """Codes, scale bytes (compared in logical row order, whatever the storage layout) and per-token scales equal the
    exact CPU oracle over the shape sweep, with the recipe's corners in the inputs; the scale view has the documented
    padded shape with zero padding; a few rows equal the Fractions evaluation of the symbolic spec."""
    for M, K in SWEEP[dtype]:
        x = adversarial_inputs(M, K, dtype, seed=M + K)
        gs = _gs(x, per_token)
        outs = _quantize(x, gs, layout, per_token)
        assert outs[0].shape == (M, K // 2)
        assert outs[1].shape == (
            L.padded_sf_rows(M, layout),
            L.padded_sf_cols(K, BLOCK, layout),
        )
        got = _logical(outs, M, K, layout)
        ref_codes, ref_sf, ref_pts = R.quantize_reference(x, gs, per_token=per_token)
        assert torch.equal(got[0], ref_codes), ("codes", M, K)
        assert torch.equal(got[1], R.unswizzle_sf_128x4(ref_sf, M, K)), ("scales", M, K)
        assert int(outs[1].sum()) == int(got[1].sum()), "padding bytes are not zero"
        if per_token:
            assert torch.equal(got[2].view(torch.int32), ref_pts.view(torch.int32)), (
                "per-token scales",
                M,
                K,
            )
    rows = [0, 1, 4, 36]
    x = adversarial_inputs(37, 256, dtype, seed=7)
    gs = _gs(x, per_token)
    got = _logical(_quantize(x, gs, layout, per_token), 37, 256, layout)
    ex_codes, ex_sf, ex_pts = R.exact_rows(x, gs, rows, per_token=per_token)
    assert torch.equal(got[0][rows], ex_codes) and torch.equal(got[1][rows], ex_sf)
    if per_token:
        assert torch.equal(got[2][rows].view(torch.int32), ex_pts.view(torch.int32))


@needs_device
@pytest.mark.parametrize("per_token", [False, True])
def test_determinism_graph_replay_and_pdl(per_token):
    x = adversarial_inputs(37, 1024, torch.bfloat16)
    gs = torch.full((1,), _gs(x, per_token), dtype=torch.float32, device="cuda")
    ref = _quantize(x, gs, "128x4", per_token)
    for _ in range(5):
        assert same_bits(_quantize(x, gs, "128x4", per_token), ref)
    for pdl in (False, True):
        assert same_bits(_quantize(x, gs, "128x4", per_token, enable_pdl=pdl), ref)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        outs = flashinfer.nvfp4_quantize(
            x, gs, per_token_activation=per_token, batch_invariant=True
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            outs = flashinfer.nvfp4_quantize(
                x, gs, per_token_activation=per_token, batch_invariant=True
            )
    for _ in range(2):
        for o in outs:
            o.view(torch.uint8).fill_(
                0xA5
            )  # a nonzero pattern: a skipped store cannot pass as a zero
        g.replay()
        torch.cuda.synchronize()
        assert same_bits(tuple(o.cpu() for o in outs), ref)


@needs_device
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("layout", L.LAYOUTS)
def test_batch_permutation_subbatch_invariance(layout, per_token):
    """A row's bits do not depend on the batch it is quantized in. Against a batch of 300 rows: every row alone at the
    padding boundaries, rows embedded among unrelated rows and in a much larger batch, random orders and the reverse,
    sub-batches of every size class (random, contiguous, strided, with repeated rows). The sizes span the dispatcher's
    regimes, so different sub-batches run under different configurations."""
    K, M = 1024, 300
    g = torch.Generator().manual_seed(K)
    xb = adversarial_inputs(M, K, torch.bfloat16, seed=1)
    gs = _gs(xb, per_token)

    def rows(x):
        return _logical(
            _quantize(x.contiguous(), gs, layout, per_token), x.shape[0], K, layout
        )

    def check(got, idx):
        idx = torch.as_tensor(idx)
        assert same_bits(got, tuple(t[idx] for t in full))

    full = rows(xb)
    for i in (0, 1, 7, 31, 127, 128, 129, 255, 256, 299):
        check(rows(xb[i : i + 1]), [i])
    other = adversarial_inputs(23, K, torch.bfloat16, seed=5, special=False)
    for pos, i in ((0, 17), (4, 130), (22, 299)):
        xo = other.clone()
        xo[pos] = xb[i]
        check(tuple(t[pos : pos + 1] for t in rows(xo)), [i])
    big = adversarial_inputs(2048, K, torch.bfloat16, seed=9, special=False)
    where = torch.randperm(2048, generator=g)[:M]
    big[where.cuda()] = xb
    check(tuple(t[where] for t in rows(big)), torch.arange(M))
    for seed in range(3):
        perm = torch.randperm(M, generator=torch.Generator().manual_seed(seed))
        check(rows(xb[perm.cuda()]), perm)
    rev = torch.arange(M - 1, -1, -1)
    check(rows(xb[rev.cuda()]), rev)
    for n in (1, 2, 3, 5, 8, 16, 31, 64, 100, 127, 128, 129, 200, 257, 299):
        idx = torch.randperm(M, generator=g)[:n]
        check(rows(xb[idx.cuda()]), idx)
    for lo, hi in ((0, 16), (0, 129), (37, 101), (128, 256), (171, 300), (299, 300)):
        check(rows(xb[lo:hi]), torch.arange(lo, hi))
    for step, start in ((2, 0), (3, 1), (7, 5), (128, 3)):
        idx = torch.arange(start, M, step)
        check(rows(xb[idx.cuda()]), idx)
    idx = torch.tensor([17, 17, 130, 17, 299, 130, 0, 0])
    check(rows(xb[idx.cuda()]), idx)


@needs_device
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("K,layout,stride", CONFIG_CASES)
def test_config_agreement(K, layout, stride, per_token):
    """R3: the members of the enumerated configuration space (lanes per block, blocks per thread, rows per CTA, the
    register / shared staging, the tile placements of the 128x4 layout) give the same bits; fp32 inputs over their
    space at one row length."""
    for dtype, eb in ((torch.bfloat16, 2), (torch.float32, 4)):
        if dtype == torch.float32 and (K != 1024 or layout != "128x4"):
            continue
        x = adversarial_inputs(37, K, dtype, seed=K)
        gs = _gs(x, per_token)
        ref = tuple(
            o.cpu() for o in nvfp4_quantize_rows(x, gs, layout, per_token=per_token)
        )
        cfgs = [
            c
            for c in C.all_valid_configs(K, eb, per_token)
            if c.mode != "tile" or layout == "128x4"
        ]
        picked = C.default_config(K, 37, eb, per_token, None, layout)
        assert picked in cfgs
        for cfg in cfgs[::stride] + [picked]:
            got = nvfp4_quantize_rows(x, gs, layout, per_token=per_token, config=cfg)
            assert same_bits(tuple(o.cpu() for o in got), ref), (layout, cfg.describe())
        assert len(cfgs) >= 4


@needs_device
def test_sm_count_does_not_change_bits():
    """The dispatcher takes the device's SM count; its picks for the SM100 / SM103 / SM107 parts may differ, the bits
    never."""
    x = adversarial_inputs(2048, 4096, torch.bfloat16, seed=9)
    for per_token in (False, True):
        gs = _gs(x, per_token)
        ref = tuple(
            o.cpu()
            for o in nvfp4_quantize_batch_invariant(
                x, gs, per_token_activation=per_token
            )
        )
        picks = set()
        for sm in SM_COUNTS:
            got = nvfp4_quantize_batch_invariant(
                x, gs, per_token_activation=per_token, sm_count=sm
            )
            assert same_bits(tuple(o.cpu() for o in got), ref), sm
            picks.add(
                C.default_config(4096, 2048, 2, per_token, sm, "128x4").describe()
            )
        print(
            f"per_token={per_token}: dispatcher picks over {SM_COUNTS}: {sorted(picks)}"
        )


@needs_device
def test_widenings_and_layouts_carry_the_same_bits():
    """One class per variant: fp32 inputs give the bits of the 16-bit inputs they exactly widen, and the three layouts
    carry the same bytes (the layout is a placement of the store)."""
    for per_token in (False, True):
        for dtype in (torch.bfloat16, torch.float16):
            x = adversarial_inputs(130, 2048, dtype, seed=3)
            gs = _gs(x, per_token)
            for layout in L.LAYOUTS:
                assert same_bits(
                    _quantize(x.float(), gs, layout, per_token),
                    _quantize(x, gs, layout, per_token),
                ), (dtype, layout)
        for M, K in ((300, 1024), (37, 96), (1000, 4096)):
            x = adversarial_inputs(M, K, torch.bfloat16, seed=M)
            gs = _gs(x, per_token)
            ref = _logical(_quantize(x, gs, "128x4", per_token), M, K, "128x4")
            for layout in ("8x4", "linear"):
                assert same_bits(
                    _logical(_quantize(x, gs, layout, per_token), M, K, layout), ref
                ), layout


@needs_device
def test_zero_rows_and_unsupported_inputs():
    """M = 0 returns the documented shapes without a launch; a 3-D input keeps its leading shape; a view with an
    under-aligned row stride gives the bits of its contiguous copy; inputs outside the class raise
    BatchInvariantUnsupportedError through the public API (never an assertion, never a fallback)."""
    for layout in L.LAYOUTS:
        x0 = torch.empty(0, 64, dtype=torch.bfloat16, device="cuda")
        fp4, sf, pts = flashinfer.nvfp4_quantize(
            x0,
            1.0 / 2688,
            sfLayout=FI_LAYOUTS[layout],
            per_token_activation=True,
            batch_invariant=True,
        )
        assert fp4.shape == (0, 32) and sf.shape == (0, 4) and pts.shape == (0,)
        fp4, sf = flashinfer.nvfp4_quantize(
            torch.empty(0, 3, 64, dtype=torch.bfloat16, device="cuda"),
            1.0,
            sfLayout=FI_LAYOUTS[layout],
            batch_invariant=True,
        )
        assert fp4.shape == (0, 3, 32) and sf.shape == (0, 4)
    x3 = adversarial_inputs(36, 48, torch.bfloat16, seed=3).view(3, 12, 48)
    gs = _gs(x3, False)
    c = _quantize(x3, gs)
    d = _quantize(x3.view(36, 48), gs)
    assert (
        c[0].shape == (3, 12, 24)
        and torch.equal(c[0].view(36, 24), d[0])
        and torch.equal(c[1], d[1])
    )
    wide = adversarial_inputs(8, 4100, torch.bfloat16, seed=7)
    view = wide[:, :4096]
    assert view.stride(0) * 2 % 16 != 0
    assert same_bits(_quantize(view, gs), _quantize(view.contiguous(), gs))
    x = adversarial_inputs(4, 1024, torch.bfloat16)
    E = bi.BatchInvariantUnsupportedError
    with pytest.raises(ValueError, match="requires backend='auto'"):
        flashinfer.nvfp4_quantize(x, gs, backend="cuda", batch_invariant=True)
    with pytest.raises(E, match="multiple of 16"):
        flashinfer.nvfp4_quantize(x[:, :1016], gs, batch_invariant=True)
    with pytest.raises(E, match="rows of at most"):
        flashinfer.nvfp4_quantize(
            torch.zeros(2, 65552, dtype=torch.bfloat16, device="cuda"),
            gs,
            batch_invariant=True,
        )
    with pytest.raises(E, match="dtype"):
        flashinfer.nvfp4_quantize(x.to(torch.float8_e4m3fn), gs, batch_invariant=True)
    with pytest.raises(E, match="CUDA device"):
        flashinfer.nvfp4_quantize(x.cpu(), gs, batch_invariant=True)
    with pytest.raises(E, match="sf_vec_size"):
        flashinfer.nvfp4_quantize(x, gs, sf_vec_size=32, batch_invariant=True)
    with pytest.raises(E, match="do_shuffle"):
        flashinfer.nvfp4_quantize(
            x, gs, sfLayout=FI_LAYOUTS["8x4"], do_shuffle=True, batch_invariant=True
        )
    with pytest.raises(E, match="multiple of 32 rows"):
        flashinfer.nvfp4_quantize(
            adversarial_inputs(300, 1024, torch.bfloat16),
            gs,
            do_shuffle=True,
            batch_invariant=True,
        )
    with pytest.raises(E, match="expanded_idx_to_permuted_idx"):
        flashinfer.nvfp4_quantize(
            x,
            gs,
            per_token_activation=True,
            batch_invariant=True,
            expanded_idx_to_permuted_idx=torch.arange(
                4, device="cuda", dtype=torch.int32
            ),
        )
    with pytest.raises(E, match="4over6"):
        nvfp4_quantize_batch_invariant(x, gs, nvfp4_4over6=object())
    with pytest.raises(E, match="out_scale"):
        nvfp4_quantize_batch_invariant(x, gs, out_scale=torch.ones(4, device="cuda"))


@needs_device
def test_global_scale_forms_and_the_float_scale_cache():
    """The global scale in every form the API takes -- a Python float, a 1-element fp32 device tensor (passed through as
    it stands), a 0-d tensor, an fp64 tensor, a CPU tensor, a 1-element view of a wider tensor -- gives the same bits. A
    Python float is a cached device constant (one fill per (device, value), :mod:`flashinfer.batch_invariant.const_tensor`):
    a call on ANOTHER stream must not read it before the creating stream's fill has run (the entry carries its fill's event
    and other streams wait on it, device side), and a CUDA-graph capture bypasses the cache (the fill is captured into the
    graph) even when the value already has an entry."""
    x = adversarial_inputs(130, 1024, torch.bfloat16, seed=7)
    gs = _gs(x, False)
    ref = _quantize(x, gs)
    gs_t = torch.full((1,), gs, dtype=torch.float32, device="cuda")
    wide = torch.tensor([gs, 0.0], dtype=torch.float32, device="cuda")
    for form in (gs_t, gs_t[0], gs_t.double(), gs_t.cpu(), wide[:1]):
        assert same_bits(_quantize(x, form), ref), form
    # a value of this test's own: its first use as a float is on a busy stream, the second read from another stream
    v = gs * (1.0 + 2.0**-12)
    ref_v = _quantize(x, torch.full((1,), v, dtype=torch.float32, device="cuda"))
    torch.cuda.synchronize()
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(a):
        busy = torch.randn(8192, 8192, device="cuda")
        for _ in range(
            4
        ):  # tens of milliseconds: the scale's fill queues behind it on this stream
            busy = busy @ busy / 128.0
        out_a = flashinfer.nvfp4_quantize(x, v, batch_invariant=True)
    with torch.cuda.stream(b):  # the cached tensor, before the fill on stream a has run
        out_b = flashinfer.nvfp4_quantize(x, v, batch_invariant=True)
    torch.cuda.synchronize()
    assert same_bits(tuple(t.cpu() for t in out_a), ref_v)
    assert same_bits(tuple(t.cpu() for t in out_b), ref_v), (
        "the second stream read the cached global scale before its fill"
    )
    del busy
    # a graph captured with the float form, after the value has an entry: the capture fills its own tensor
    w = gs * (1.0 + 2.0**-11)
    ref_w = _quantize(x, torch.full((1,), w, dtype=torch.float32, device="cuda"))
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        outs = flashinfer.nvfp4_quantize(
            x, w, batch_invariant=True
        )  # creates the entry for w
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            outs = flashinfer.nvfp4_quantize(x, w, batch_invariant=True)
    for _ in range(2):
        for o in outs:
            o.view(torch.uint8).fill_(
                0xA5
            )  # a nonzero pattern: a skipped store cannot pass as a zero
        g.replay()
        torch.cuda.synchronize()
        assert same_bits(tuple(o.cpu() for o in outs), ref_w)


@needs_device
def test_float_scale_cache_keys_and_bound():
    """The cached float scale is keyed by the value's bits: ``+0.0`` and ``-0.0`` are different tensors (each the bits of
    the tensor-scale path with the same signed zero; ``0.0 == -0.0`` as a dict key would make the result depend on which
    was filled first), a NaN is one entry (a NaN never equals itself as a key), and the bound is per user of the cache:
    exhausting the quantizer's own bound leaves another user's entries cacheable. Every other value is its own key and
    the forms of a device name one entry. A 2-D buffer of another width (the same element count) is viewed to the
    kernel's rows, not passed through."""
    from flashinfer.batch_invariant import const_tensor as CT
    from flashinfer.batch_invariant.quantization.mx_api import _rows

    x = adversarial_inputs(37, 256, torch.bfloat16, seed=11)
    for z in (0.0, -0.0):
        zt = torch.tensor([z], dtype=torch.float32, device="cuda")
        assert same_bits(_quantize(x, z), _quantize(x, zt)), z
    assert not same_bits(_quantize(x, 0.0), _quantize(x, -0.0))
    p = CT.const_fill((1,), 0.0, torch.float32, "cuda", kind="test_keys")
    n = CT.const_fill((1,), -0.0, torch.float32, "cuda", kind="test_keys")
    assert p is not n and not torch.signbit(p).item() and torch.signbit(n).item()
    nan1 = CT.const_fill((1,), float("nan"), torch.float32, "cuda", kind="test_keys")
    nan2 = CT.const_fill((1,), float("nan"), torch.float32, "cuda", kind="test_keys")
    assert nan1 is nan2 and torch.isnan(nan1).item()
    # the hit path uses an indexed device and a nonzero number as they stand: the device forms are one entry, equal
    # values one tensor, and a zero of another type never answers for a signed float zero
    dev = p.device
    f32, i32 = torch.float32, torch.int32
    for value, dtype in ((0.9, f32), (float("inf"), f32), (40, i32), (-3, i32)):
        first = CT.const_fill((2,), value, dtype, "cuda", kind="test_keys")
        for device in (dev, torch.device("cuda"), f"cuda:{dev.index}"):
            assert CT.const_fill((2,), value, dtype, device, kind="test_keys") is first
        assert first.dtype == dtype and bool((first == value).all())
    zero_i = CT.const_fill((1,), 0, f32, dev, kind="test_keys")
    assert not torch.signbit(zero_i).item()
    assert CT.const_fill((1,), -0.0, f32, dev, kind="test_keys") is n
    assert CT.const_fill((1,), 0.0, f32, dev, kind="test_keys") is p
    assert CT.const_fill((1,), True, i32, dev, kind="test_keys").item() == 1
    assert CT.const_fill((1,), False, i32, dev, kind="test_keys").item() == 0
    for i in range(CT._CACHE_MAX + 8):
        CT.const_fill(
            (1,), 1.0 + i * 2.0**-20, torch.float32, "cuda", kind="test_bound"
        )
    assert CT._COUNTS["test_bound"] == CT._CACHE_MAX
    extra = 7.0
    a = CT.const_fill((1,), extra, torch.float32, "cuda", kind="test_bound")
    b = CT.const_fill((1,), extra, torch.float32, "cuda", kind="test_bound")
    assert a is not b, "past its bound a kind fills a fresh tensor per call"
    other = CT.const_fill((1,), extra, torch.float32, "cuda", kind="test_other")
    assert CT.const_fill((1,), extra, torch.float32, "cuda", kind="test_other") is other
    for k in [k for k in CT._CACHE if k[0].startswith("test_")]:
        del CT._CACHE[k]
    for k in [k for k in CT._COUNTS if k.startswith("test_")]:
        del CT._COUNTS[k]
    t = torch.empty(16, 512, device="cuda")
    assert _rows(t, 256, "t").shape == (32, 256) and _rows(t, 512, "t") is t


@needs_device
def test_float_scale_cache_single_publication():
    """Threads missing the same key together publish ONE entry: every caller receives the same tensor object and the kind's
    count moves by one (a second publication would replace the first entry and drop the cache reference that keeps the
    first tensor alive for a reader on another stream; #9912's review)."""
    import threading

    CT = __import__("flashinfer.batch_invariant.const_tensor", fromlist=["const_fill"])
    base = 2.0**-17
    for rnd in range(20):
        v = base * (1.0 + rnd * 2.0**-20)
        n = 8
        barrier = threading.Barrier(n)
        got = [None] * n
        before = CT._COUNTS.get("test_race", 0)

        def worker(i):
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                barrier.wait()
                got[i] = CT.const_fill((1,), v, torch.float32, "cuda", kind="test_race")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        torch.cuda.synchronize()
        assert all(g is got[0] for g in got), (
            f"round {rnd}: {len({id(g) for g in got})} tensors published for one key"
        )
        assert CT._COUNTS.get("test_race", 0) == before + 1, (
            "the count moved by more than the one insert"
        )
        assert all(
            float(g.item()) == float(torch.tensor(v, dtype=torch.float32)) for g in got
        )
    for k in [k for k in CT._CACHE if k[0].startswith("test_")]:
        del CT._CACHE[k]
    for k in [k for k in CT._COUNTS if k.startswith("test_")]:
        del CT._COUNTS[k]


@needs_device
def test_fp4_quantize_entry_point_runs_the_class():
    """``flashinfer.fp4_quantize(..., batch_invariant=True)``, the entry point behind ``nvfp4_quantize``, runs the per-tensor
    class with its own argument forms: the layout flags, ``global_scale`` None as the scale 1.0, ``is_global_scale_inversed``
    as one correctly rounded division, a column-major input quantized as the transpose of its row-major view with the
    outputs transposed back; the same bytes and views as ``nvfp4_quantize``; the recipes it does not have raise."""
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    x = adversarial_inputs(128, 1024, torch.bfloat16, seed=5)
    gs_t = torch.full((1,), _gs(x, False), dtype=torch.float32, device="cuda")

    def host(outs):
        return tuple(t.cpu() for t in outs)

    for layout, flags in (
        ("128x4", dict(is_sf_swizzled_layout=True)),
        ("8x4", dict(is_sf_swizzled_layout=True, is_sf_8x4_layout=True)),
        ("linear", dict(is_sf_swizzled_layout=False)),
    ):
        got = flashinfer.fp4_quantize(x, gs_t, 16, batch_invariant=True, **flags)
        ref = flashinfer.nvfp4_quantize(
            x, gs_t, sfLayout=FI_LAYOUTS[layout], batch_invariant=True
        )
        assert got[0].shape == ref[0].shape and got[1].shape == ref[1].shape
        assert same_bits(host(got), host(ref)), layout
    one = flashinfer.fp4_quantize(x, None, 16, batch_invariant=True)
    assert same_bits(
        host(one), host(flashinfer.nvfp4_quantize(x, 1.0, batch_invariant=True))
    )
    inv_t = 1.0 / gs_t
    inv = flashinfer.fp4_quantize(
        x, inv_t, 16, is_global_scale_inversed=True, batch_invariant=True
    )
    assert same_bits(
        host(inv), host(flashinfer.nvfp4_quantize(x, 1.0 / inv_t, batch_invariant=True))
    )
    y = x.t().contiguous()  # row-major (1024, 128)
    xc = y.t()  # x's values as a column-major (128, 1024) view
    assert xc.stride(-2) == 1 and torch.equal(xc, x)
    cm = flashinfer.fp4_quantize(xc, gs_t, 16, batch_invariant=True)
    rm = flashinfer.fp4_quantize(y, gs_t, 16, batch_invariant=True)
    assert torch.equal(cm[0], rm[0].t()) and torch.equal(cm[1], rm[1].t())
    E = bi.BatchInvariantUnsupportedError
    with pytest.raises(ValueError, match="requires backend='auto'"):
        flashinfer.fp4_quantize(x, gs_t, 16, backend="cuda", batch_invariant=True)
    with pytest.raises(E, match="sf_vec_size = 32 with sf_use_ue8m0 = False"):
        flashinfer.fp4_quantize(x, gs_t, 32, sf_use_ue8m0=False, batch_invariant=True)
    with pytest.raises(E, match="sf_vec_size = 16 with sf_use_ue8m0 = True"):
        flashinfer.fp4_quantize(x, None, 16, sf_use_ue8m0=True, batch_invariant=True)
    with pytest.raises(E, match="dtype"):
        flashinfer.fp4_quantize(
            x.to(torch.float8_e4m3fn), gs_t, 16, batch_invariant=True
        )
    # the 4over6 recipe runs its class through this entry point too: the same bits as the nvfp4_quantize entry
    cfg46 = NVFP44Over6Config(e4m3_max=448, err_mode="MAE", err_use_fast_math=False)
    c46, s46 = flashinfer.fp4_quantize(
        x, gs_t, 16, nvfp4_4over6=cfg46, batch_invariant=True
    )
    r46 = flashinfer.nvfp4_quantize(x, gs_t, nvfp4_4over6=cfg46, batch_invariant=True)
    assert torch.equal(
        c46.view(torch.uint8).reshape(-1), r46[0].view(torch.uint8).reshape(-1)
    )
    assert torch.equal(
        s46.view(torch.uint8).reshape(-1), r46[1].view(torch.uint8).reshape(-1)
    )


# ------------------------------------------------------------------------------------------------- the 4over6 classes
RECIPES = [
    S.Recipe("mae"),
    S.Recipe("mse"),
    S.Recipe("mae", 256),
]  # the error modes; e4m3_max 256 (a per-token class of its own)
KS_4OVER6 = [48, 1024, 4096, 16384]
KS_SPACE_4OVER6 = [48, 1024, 8192]  # 8192: the 512-lane per-token placements (Kbp 512)


def _rid(r):
    return f"{r.err_mode}{r.e4m3_max}"


def _gs_4over6(x, per_token, recipe):
    """The global scale the recipe implies: per token ``1 / (6 * e4m3_max)``; per tensor ``e4m3_max * 6 / amax``
    (``make_nvfp4_global_scale(..., nvfp4_4over6_config=)``)."""
    if per_token:
        return 1.0 / (6.0 * recipe.e4m3_max)
    amax = float(x.float().abs().nan_to_num(posinf=0.0, neginf=0.0).max())
    return recipe.e4m3_max * 6.0 / amax if amax > 0 else 1.0


def _fi_cfg(recipe):
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    return NVFP44Over6Config(
        e4m3_max=recipe.e4m3_max,
        err_mode=recipe.err_mode.upper(),
        err_use_fast_math=False,
    )


def test_4over6_classes_are_registered_and_pinned():
    """Six classes: per-tensor mae / mse (e4m3_max is not in their term) and per-token mae / mse x e4m3_max 448 / 256
    (K a dimension, as for the plain per-token class). Pinned at the first build; separate from the plain classes'."""
    assert (
        bi.fingerprint("nvfp4_quantize_4over6", err_mode="mae")
        == "nvfp4quant-bfed5b4dae7e5206"
    )
    assert (
        bi.fingerprint("nvfp4_quantize_4over6", err_mode="mse")
        == "nvfp4quant-f38cb68367096e58"
    )
    assert bi.fingerprint("nvfp4_quantize_4over6", err_mode="MAE") == bi.fingerprint(
        "nvfp4_quantize_4over6", err_mode="mae"
    )
    assert (
        bi.fingerprint(
            "nvfp4_quantize_4over6_per_token", err_mode="mae", e4m3_max=448, K=1024
        )
        == "nvfp4quant-105eb3ee0518df01"
    )
    assert (
        bi.fingerprint(
            "nvfp4_quantize_4over6_per_token", err_mode="mae", e4m3_max=256, K=1024
        )
        == "nvfp4quant-8d67eef4671b3d18"
    )
    assert (
        bi.fingerprint(
            "nvfp4_quantize_4over6_per_token", err_mode="mse", e4m3_max=448, K=1024
        )
        == "nvfp4quant-c849aab355e0912e"
    )
    assert (
        bi.fingerprint(
            "nvfp4_quantize_4over6_per_token", err_mode="mse", e4m3_max=256, K=1024
        )
        == "nvfp4quant-8d87a788889e046d"
    )
    assert bi.class_name("nvfp4_quantize_4over6") == "nvfp4.quant.4over6"
    assert (
        bi.class_name("nvfp4_quantize_4over6_per_token")
        == "nvfp4.quant.4over6.pertoken"
    )
    plain = {
        bi.fingerprint("nvfp4_quantize"),
        bi.fingerprint("nvfp4_quantize_per_token", K=1024),
    }
    new = {
        bi.fingerprint("nvfp4_quantize_4over6", err_mode=m) for m in ("mae", "mse")
    } | {
        bi.fingerprint(
            "nvfp4_quantize_4over6_per_token", err_mode=m, e4m3_max=e, K=1024
        )
        for m in ("mae", "mse")
        for e in (448, 256)
    }
    assert len(new) == 6 and not (new & plain)
    assert S.Variant(False, S.Recipe("mae", 256)).recipe == S.Recipe("mae", 448)
    with pytest.raises(TypeError):
        bi.fingerprint("nvfp4_quantize_4over6")
    assert all(c.elems_per_thread == 16 for c in C.valid_configs_4over6(4096, 2, False))
    for K in (48, 1024, 4096, 16384):
        for eb in (2, 4):
            for pt in (False, True):
                space = C.valid_configs_4over6(K, eb, pt)
                for M in (1, 64, 4096, 32768):
                    for sm in (148, 152, 204, 224):
                        for layout in ("128x4", "8x4", "linear"):
                            pick = C.default_config(
                                K, M, eb, pt, sm, layout, recipe=S.Recipe("mae")
                            )
                            assert pick in space, (
                                K,
                                eb,
                                pt,
                                M,
                                sm,
                                layout,
                                pick.describe(),
                            )
                            assert pick == C.default_config(
                                K, M, eb, pt, sm, layout, recipe=S.Recipe("mse", 256)
                            )
                            # one block per lane (as many lanes as blocks, 512 at most); the one-block tile only at
                            # M x K >= TILE46_MIN_ELEMS for the per-tensor class in the 128x4 layout
                            if pick.mode == "tile":
                                assert (
                                    not pt
                                    and layout == "128x4"
                                    and M * K >= C.TILE46_MIN_ELEMS
                                    and pick.tile_bpt == 1
                                )
                            else:
                                assert pick.blocks_per_thread(K) == max(
                                    1, C.padded_blocks(K) // C.ROW_LANES_MAX
                                )
                            if (
                                sm > 148
                            ):  # monotone in the SM count: the tile is never admitted only at the larger count
                                prev = C.default_config(
                                    K, M, eb, pt, 148, layout, recipe=S.Recipe("mae")
                                )
                                assert pick == prev or (
                                    pick.mode != "tile" and prev.mode == "tile"
                                )


@needs_device
@pytest.mark.parametrize("recipe", RECIPES, ids=_rid)
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("K", KS_4OVER6)
@pytest.mark.parametrize("dtype", DT)
def test_4over6_matches_exact_reference(dtype, K, per_token, recipe):
    """GPU == the vectorised model of the recipe (both candidates, the two error chains in element order, the selection,
    the zero rule) for every row, and == the symbolic spec evaluated exactly on two rows at the small sizes."""
    for M in (1, 37, 130):
        x = adversarial_inputs(M, K, dtype, seed=M + K)
        gs = _gs_4over6(x, per_token, recipe)
        outs = _quantize(x, gs, "128x4", per_token, nvfp4_4over6=_fi_cfg(recipe))
        ref = R.quantize_reference(x, gs, per_token, recipe=recipe)
        assert torch.equal(outs[0], ref[0].reshape(M, K // 2)), (
            f"codes != model ({M}, {K}, {dtype}, {_rid(recipe)})"
        )
        assert torch.equal(outs[1].reshape(-1), ref[1].reshape(-1)), (
            f"scales != model ({M}, {K}, {dtype}, {_rid(recipe)})"
        )
        if per_token:
            assert torch.equal(outs[2].view(torch.int32), ref[2].view(torch.int32)), (
                "pts != model"
            )
        if K <= 1024:
            rows = list(range(min(M, 2)))
            ep, esf, epts = R.exact_rows(x, gs, rows, per_token, recipe=recipe)
            assert torch.equal(outs[0][rows], ep), "codes != exact spec"
            assert torch.equal(
                R.unswizzle_sf_128x4(outs[1].reshape(-1), M, K)[rows], esf
            ), "scales != exact spec"
            if per_token:
                assert torch.equal(
                    outs[2][rows].view(torch.int32), epts.view(torch.int32)
                ), "pts != exact spec"


@needs_device
@pytest.mark.parametrize("recipe", RECIPES[:2], ids=_rid)
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("K", KS_SPACE_4OVER6)
def test_4over6_config_agreement_whole_space(K, per_token, recipe):
    """Every placement of the 4over6 space (the one-thread-per-block subset, incl. the tile placements) gives the same bits."""
    x = adversarial_inputs(130, K, torch.bfloat16, seed=K)
    gs = _gs_4over6(x, per_token, recipe)
    ref = _quantize(x, gs, "128x4", per_token, nvfp4_4over6=_fi_cfg(recipe))
    space = C.valid_configs_4over6(K, 2, per_token)
    assert space
    for cfg in space:
        outs = nvfp4_quantize_rows(
            x,
            torch.tensor([gs], dtype=torch.float32, device="cuda"),
            "128x4",
            per_token=per_token,
            config=cfg,
            recipe=recipe,
        )
        got = (outs[0].reshape(130, K // 2).cpu(), outs[1].reshape(-1).cpu()) + (
            (outs[2].cpu(),) if per_token else ()
        )
        assert same_bits(got, (ref[0], ref[1].reshape(-1)) + tuple(ref[2:])), (
            cfg.describe(),
            K,
            per_token,
            _rid(recipe),
        )


@needs_device
@pytest.mark.parametrize("recipe", RECIPES[:2], ids=_rid)
@pytest.mark.parametrize("per_token", [False, True])
def test_4over6_determinism_graph_replay_and_batch_invariance(per_token, recipe):
    """R1 / R2 for the recipe: repeated calls, CUDA-graph replay and PDL give the same bits; a row's outputs do not depend on
    the rows around it (permutation, sub-batch)."""
    K = 1024
    x = adversarial_inputs(37, K, torch.bfloat16, seed=3)
    gs = _gs_4over6(x, per_token, recipe)
    cfg = _fi_cfg(recipe)
    ref = _quantize(x, gs, "128x4", per_token, nvfp4_4over6=cfg)
    for pdl in (None, True, False):
        assert same_bits(
            _quantize(x, gs, "128x4", per_token, nvfp4_4over6=cfg, enable_pdl=pdl), ref
        )
    gs_t = torch.full((1,), gs, dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        outs = flashinfer.nvfp4_quantize(
            x,
            gs_t,
            per_token_activation=per_token,
            nvfp4_4over6=cfg,
            batch_invariant=True,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            outs = flashinfer.nvfp4_quantize(
                x,
                gs_t,
                per_token_activation=per_token,
                nvfp4_4over6=cfg,
                batch_invariant=True,
            )
    for _ in range(2):
        for o in outs:
            o.view(torch.uint8).fill_(
                0xA5
            )  # a nonzero pattern: a skipped store cannot pass as a zero
        g.replay()
        torch.cuda.synchronize()
        got = (outs[0].reshape(37, K // 2).cpu(), outs[1].reshape(-1).cpu()) + (
            (outs[2].cpu(),) if per_token else ()
        )
        assert same_bits(got, (ref[0], ref[1].reshape(-1)) + tuple(ref[2:]))
    perm = torch.randperm(37, generator=torch.Generator().manual_seed(1))
    permuted = _quantize(x[perm.cuda()], gs, "128x4", per_token, nvfp4_4over6=cfg)
    assert torch.equal(permuted[0], ref[0][perm])
    assert torch.equal(
        R.unswizzle_sf_128x4(permuted[1].reshape(-1), 37, K),
        R.unswizzle_sf_128x4(ref[1].reshape(-1), 37, K)[perm],
    )
    sub = _quantize(x[5:12], gs, "128x4", per_token, nvfp4_4over6=cfg)
    assert torch.equal(sub[0], ref[0][5:12])
    assert torch.equal(
        R.unswizzle_sf_128x4(sub[1].reshape(-1), 7, K),
        R.unswizzle_sf_128x4(ref[1].reshape(-1), 37, K)[5:12],
    )
    if per_token:
        assert torch.equal(
            permuted[2].view(torch.int32), ref[2][perm].view(torch.int32)
        )
        assert torch.equal(sub[2].view(torch.int32), ref[2][5:12].view(torch.int32))


@needs_device
def test_4over6_zero_rule_and_unsupported_forms():
    """A block of amax 0 (zeros, -0) gives the scale byte 0 and +0 codes; a zero row per token gives the per-token scale 0
    (the plain classes keep the -0 codes and give ``1 / FLT_MAX``); ``err_use_fast_math=True`` raises
    BatchInvariantUnsupportedError (approximate arithmetic) through both public entries, as does a 4over6 recipe on the
    MXFP4 class of ``fp4_quantize``; a per-token host scale that contradicts the recipe, or is NaN, raises ValueError."""
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    x = adversarial_inputs(8, 256, torch.bfloat16, seed=9)
    x[1] = 0
    x[2, :16] = -0.0
    x[3, 16:32] = 0
    for per_token in (False, True):
        r = S.Recipe("mae")
        gs = _gs_4over6(x, per_token, r)
        outs = _quantize(x, gs, "128x4", per_token, nvfp4_4over6=_fi_cfg(r))
        sf = R.unswizzle_sf_128x4(outs[1].reshape(-1), 8, 256)
        assert int(outs[0][1].abs().sum()) == 0 and int(sf[1].abs().sum()) == 0
        assert int(outs[0][2, :8].abs().sum()) == 0 and int(sf[2, 0]) == 0
        assert int(outs[0][3, 8:16].abs().sum()) == 0 and int(sf[3, 1]) == 0
        if per_token:
            assert outs[2][1].item() == 0.0 and outs[2][0].item() != 0.0
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="fast_math"):
        flashinfer.nvfp4_quantize(
            x,
            1.0,
            nvfp4_4over6=NVFP44Over6Config(err_use_fast_math=True),
            batch_invariant=True,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="fast_math"):
        flashinfer.fp4_quantize(
            x,
            None,
            16,
            False,
            nvfp4_4over6=NVFP44Over6Config(err_use_fast_math=True),
            batch_invariant=True,
        )
    with pytest.raises((bi.BatchInvariantUnsupportedError, ValueError), match="4over6"):
        flashinfer.fp4_quantize(
            x, None, 32, True, nvfp4_4over6=NVFP44Over6Config(), batch_invariant=True
        )
    # a NaN host scale fails the pairing check (a comparison with NaN is false: the check is written to refuse it)
    for nan in (float("nan"), torch.tensor([float("nan")], dtype=torch.float32)):
        with pytest.raises(ValueError, match="does not match"):
            flashinfer.nvfp4_quantize(
                x,
                nan,
                per_token_activation=True,
                nvfp4_4over6=NVFP44Over6Config(err_use_fast_math=False),
                batch_invariant=True,
            )
    # a per-token host scale that contradicts the recipe's e4m3_max (the operator's wrapper refuses it the same way)
    for e4m3_max, wrong in ((448, 1.0 / (6 * 256)), (256, 1.0 / (6 * 448))):
        with pytest.raises(ValueError, match="does not match"):
            flashinfer.nvfp4_quantize(
                x,
                wrong,
                per_token_activation=True,
                nvfp4_4over6=NVFP44Over6Config(
                    e4m3_max=e4m3_max, err_use_fast_math=False
                ),
                batch_invariant=True,
            )
        with pytest.raises(ValueError, match="does not match"):
            flashinfer.nvfp4_quantize(
                x,
                torch.tensor([wrong], dtype=torch.float32),
                per_token_activation=True,
                nvfp4_4over6=NVFP44Over6Config(
                    e4m3_max=e4m3_max, err_use_fast_math=False
                ),
                batch_invariant=True,
            )
    # a malformed scale keeps the typed refusal on the 4over6 path (the pairing check runs after the form checks)
    for bad in (None, [1.0], "abc", 1.0 + 2.0j):
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            flashinfer.nvfp4_quantize(
                x,
                bad,
                per_token_activation=True,
                nvfp4_4over6=NVFP44Over6Config(err_use_fast_math=False),
                batch_invariant=True,
            )
    # a forced placement outside the 4over6 space (two lanes per block) is refused before any kernel is requested
    with pytest.raises(ValueError, match="4over6 placement"):
        nvfp4_quantize_rows(
            x,
            torch.tensor([1.0], dtype=torch.float32, device="cuda"),
            "128x4",
            config=C.QuantConfig(32, 4, 8),
            recipe=S.Recipe("mae"),
        )


def test_4over6_fingerprints_take_the_config_enum_and_a_recipe_object_fails_closed():
    """``NVFP44Over6Config`` normalises ``err_mode`` to an ``IntEnum`` whose ``str()`` is its value on Python 3.11+: the
    fingerprints read the member's name, as ``recipe_of`` does. The per-tensor classes are one class (one kernel) for both
    e4m3 clamps, the per-token ones two. A recipe object without one of its three fields is refused, never completed with
    a default."""
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    for mode in ("mae", "mse"):
        cfg = NVFP44Over6Config(
            err_mode=mode.upper(), e4m3_max=256, err_use_fast_math=False
        )
        assert not isinstance(cfg.err_mode, str)
        assert bi.fingerprint(
            "nvfp4_quantize_4over6", err_mode=cfg.err_mode
        ) == bi.fingerprint("nvfp4_quantize_4over6", err_mode=mode)
        assert bi.fingerprint(
            "nvfp4_quantize_4over6_per_token",
            err_mode=cfg.err_mode,
            e4m3_max=cfg.e4m3_max,
            K=1024,
        ) == bi.fingerprint(
            "nvfp4_quantize_4over6_per_token", err_mode=mode, e4m3_max=256, K=1024
        )
        assert recipe_of(cfg, "nvfp4.quant") == S.Recipe(mode, 256)
        assert S.Variant(False, S.Recipe(mode, 256)) == S.Variant(
            False, S.Recipe(mode, 448)
        )
        assert S.Variant(True, S.Recipe(mode, 256)) != S.Variant(
            True, S.Recipe(mode, 448)
        )
        assert (
            S.Variant(False, S.Recipe(mode, 256)).name
            == S.Variant(False, S.Recipe(mode, 448)).name
        )
    assert recipe_of(None, "nvfp4.quant") is None

    class NoClamp:
        err_mode, err_use_fast_math = "MAE", False

    class NoFastMath:
        err_mode, e4m3_max = "MAE", 448

    class NoMode:
        e4m3_max, err_use_fast_math = 448, False

    for obj in (NoClamp(), NoFastMath(), NoMode(), object()):
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="4over6 recipe object"
        ):
            recipe_of(obj, "nvfp4.quant")

    class OtherClamp:
        err_mode, e4m3_max, err_use_fast_math = "MAE", 300, False

    class OtherMode:
        err_mode, e4m3_max, err_use_fast_math = "RMS", 448, False

    for obj in (OtherClamp(), OtherMode()):
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="4over6 recipe"):
            recipe_of(obj, "nvfp4.quant")


def test_4over6_dispatcher_covers_the_admitted_row_lengths_and_the_smem_bound():
    """The public entry admits every ``K`` that is a multiple of 16 with at most 128 KiB per row: the 4over6 dispatcher
    returns a member of the 4over6 space for each (no ``ValueError`` of the closed form can reach a caller). And the
    shared memory a 4over6 kernel asks for -- per token the reconstruction table, 64 bytes per thread, plus the row-amax
    exchange -- stays under the 48 KiB a CTA has without an opt-in, over the whole space of every block bucket."""
    for eb in (2, 4):
        bound = 131072 // eb
        ks = list(range(16, 4097, 16)) + list(range(4096, bound + 1, 1024))
        for K in ks:
            for pt in (False, True):
                for M, sm, layout in (
                    (1, 148, "128x4"),
                    (4096, 204, "128x4"),
                    (1 << 17, 224, "128x4"),
                    (64, 152, "linear"),
                ):
                    cfg = C.default_config(
                        K, M, eb, pt, sm, layout, recipe=S.Recipe("mse", 256)
                    )
                    assert cfg.elems_per_thread == BLOCK, (K, eb, pt, M, cfg.describe())
    pytest.importorskip("cutlass")
    from cudnn.quantize.batch_invariant import nvfp4_schedule as cudnn_sched
    from cudnn.quantize.batch_invariant import nvfp4_spec as cudnn_spec
    from cudnn.quantize.batch_invariant.fp_interface.cute import get_cutlass_dtype
    from cudnn.quantize.batch_invariant.nvfp4_kernel import NvFP4QuantKernel

    worst = 0
    for ds, eb in (("bf16", 2), ("f32", 4)):
        dtype = get_cutlass_dtype(ds)
        Kbp = 1
        while Kbp * BLOCK * eb <= 131072:
            K = Kbp * BLOCK
            for pt in (False, True):
                v = cudnn_spec.Variant(pt, cudnn_spec.Recipe("mae", 256))
                for cfg in cudnn_sched.valid_configs_4over6(K, eb, pt):
                    k = NvFP4QuantKernel(dtype, cfg.bucket(K), cfg, v, "128x4")
                    assert k.lut_words == (
                        16 * k.num_threads if pt and cfg.mode != "tile" else 0
                    )
                    assert k._smem_bytes() <= 48 * 1024, (
                        cfg.describe(),
                        K,
                        k._smem_bytes(),
                    )
                    worst = max(worst, k._smem_bytes())
            Kbp *= 2
    assert worst == 512 * 64 + 2048  # 512 threads: the table 32 KiB, the exchange 2 KiB


def _special_rows(M, K, dtype, seed, max_row=True):
    """``adversarial_inputs`` (zero rows and blocks, -0, tiny rows, infinities, the dtype's maximum, subnormals) plus,
    from row 8: an all-NaN row, a row with one NaN element, a row whose LAST block is NaN, an all -0 row and a constant row
    (both candidates reconstruct it exactly: a tie, which keeps the "6" candidate). ``max_row=False`` replaces the row of
    the dtype's maximum by an ordinary large one (a per-tensor global scale built from that maximum is near ``FLT_MIN``)."""
    assert M >= 13
    x = adversarial_inputs(M, K, dtype, seed=seed).cpu().float()
    if not max_row:
        x[7] = x[0] * 1024.0
    x[8] = float("nan")
    x[9, 5] = float("nan")
    x[10, K - BLOCK :] = float("nan")
    x[11] = -0.0
    x[12] = 0.75
    return x.to(dtype).cuda()


@needs_device
@pytest.mark.parametrize(
    "recipe", RECIPES + [S.Recipe("mse", 256)], ids=_rid
)  # incl. mse at the 256 clamp
@pytest.mark.parametrize("per_token", [False, True])
def test_4over6_special_rows_match_the_reference_at_padded_row_lengths(
    per_token, recipe
):
    """NaN rows (all NaN, one element, one block), infinities, zero and -0 rows, subnormals and an exact tie, at row
    lengths that do not fill their power-of-two block bucket (48: three of four, 80: five of eight, 1040: 65 of 128) and
    at ones that do: codes, scale bytes and per-token scales equal the vectorised model, and the exact spec on the NaN
    rows. Per token an all-NaN row's scale is ``RN(1 / FLT_MAX)`` at EVERY length -- a block slot beyond the row's blocks
    does not enter the row maximum (it would read 0 there and take the zero rule) -- and a zero row's is ``+0``; the tie
    keeps the "6" candidate (every code is 6). Over the whole 4over6 space at the padded lengths."""
    pts_nan = torch.tensor([1.0 / torch.finfo(torch.float32).max]).view(torch.int32)
    for K in (48, 64, 80, 1024, 1040):
        for dtype in (torch.bfloat16, torch.float32):
            M = 13
            x = _special_rows(M, K, dtype, seed=K)
            gs = _gs_4over6(x, per_token, recipe)
            outs = _quantize(x, gs, "128x4", per_token, nvfp4_4over6=_fi_cfg(recipe))
            ref = R.quantize_reference(x, gs, per_token, recipe=recipe)
            tag = (K, dtype, per_token, _rid(recipe))
            assert torch.equal(outs[0], ref[0].reshape(M, K // 2)), ("codes", tag)
            assert torch.equal(outs[1].reshape(-1), ref[1].reshape(-1)), (
                "scales",
                tag,
            )
            assert bool((outs[0][12] == 0x77).all()), "a tie keeps the 6 candidate"
            if per_token:
                assert torch.equal(
                    outs[2].view(torch.int32), ref[2].view(torch.int32)
                ), (
                    "pts",
                    tag,
                )
                assert outs[2][8:9].view(torch.int32).item() == pts_nan.item(), tag
                assert outs[2][1].item() == 0.0 and outs[2][11].item() == 0.0, tag
            if K <= 80 and dtype == torch.bfloat16:
                rows = [8, 9, 10]
                ep, esf, epts = R.exact_rows(x, gs, rows, per_token, recipe=recipe)
                assert torch.equal(outs[0][rows], ep), ("codes != exact spec", tag)
                assert torch.equal(
                    R.unswizzle_sf_128x4(outs[1].reshape(-1), M, K)[rows], esf
                ), ("scales != exact spec", tag)
                if per_token:
                    assert torch.equal(
                        outs[2][rows].view(torch.int32), epts.view(torch.int32)
                    ), ("pts != exact spec", tag)
            if K in (48, 80) and dtype == torch.bfloat16:
                for cfg in C.valid_configs_4over6(K, 2, per_token):
                    o = nvfp4_quantize_rows(
                        x,
                        torch.tensor([gs], dtype=torch.float32, device="cuda"),
                        "128x4",
                        per_token=per_token,
                        config=cfg,
                        recipe=recipe,
                    )
                    got = (o[0].reshape(M, K // 2).cpu(), o[1].reshape(-1).cpu()) + (
                        (o[2].cpu(),) if per_token else ()
                    )
                    assert same_bits(
                        got, (outs[0], outs[1].reshape(-1)) + tuple(outs[2:])
                    ), (cfg.describe(), tag)


@needs_device
def test_4over6_environment_only_recipe_is_refused(monkeypatch):
    """The class is selected by the call's arguments, never by the environment: with ``FLASHINFER_NVFP4_4OVER6=1`` set and
    ``nvfp4_4over6`` omitted the batch-invariant entries raise (they ran the plain class before the 4over6 classes existed
    and must not start running another class, with other bits, because a variable is set); an explicit ``None`` is the
    plain class and an explicit config its 4over6 class, whatever the environment says. MXFP4 never reads it."""
    import warnings

    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    x = adversarial_inputs(8, 256, torch.bfloat16, seed=3)
    gs = _gs(x, False)
    cfg = NVFP44Over6Config(err_use_fast_math=False)
    plain = _quantize(x, gs)
    explicit = _quantize(x, gs, nvfp4_4over6=cfg)
    assert not same_bits(plain, explicit)
    monkeypatch.setenv("FLASHINFER_NVFP4_4OVER6", "1")
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore", FutureWarning
        )  # the variables' own deprecation notice
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="environment"):
            flashinfer.nvfp4_quantize(x, gs, batch_invariant=True)
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="environment"):
            flashinfer.nvfp4_quantize(
                x, 1.0 / (448.0 * 6.0), per_token_activation=True, batch_invariant=True
            )
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="environment"):
            flashinfer.fp4_quantize(x, None, 16, False, batch_invariant=True)
        assert same_bits(_quantize(x, gs, nvfp4_4over6=None), plain)
        assert same_bits(_quantize(x, gs, nvfp4_4over6=cfg), explicit)
        codes, sf = flashinfer.fp4_quantize(
            x, None, 16, False, nvfp4_4over6=None, batch_invariant=True
        )
        assert codes.shape == (8, 128)
        flashinfer.fp4_quantize(x, None, 32, True, batch_invariant=True)
    # the generic entry: a recipe marked as not explicit is refused, the default (a direct caller's recipe) runs
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="environment"):
        nvfp4_quantize_batch_invariant(
            x, gs, nvfp4_4over6=cfg, nvfp4_4over6_is_explicit=False
        )


@needs_device
def test_4over6_per_token_device_scale_is_taken_as_given():
    """A DEVICE global scale is not read (no synchronization; the call stays capturable): a per-token call whose device
    scale contradicts the recipe's clamp computes the class's term at that value -- the model evaluated with the same
    scale, bit for bit -- where the same value as a host float is refused. The caller keeps the two paired
    (``make_nvfp4_global_scale(..., nvfp4_4over6_config=)``)."""
    recipe = S.Recipe("mae", 256)
    x = adversarial_inputs(37, 256, torch.bfloat16, seed=5)
    paired, other = 1.0 / (6.0 * 256), 1.0 / (6.0 * 448)
    for value in (paired, other):
        outs = _quantize(
            x,
            torch.tensor([value], dtype=torch.float32, device="cuda"),
            "128x4",
            True,
            nvfp4_4over6=_fi_cfg(recipe),
        )
        ref = R.quantize_reference(x, value, True, recipe=recipe)
        assert torch.equal(outs[0], ref[0].reshape(37, 128)), value
        assert torch.equal(outs[1].reshape(-1), ref[1].reshape(-1)), value
        assert torch.equal(outs[2].view(torch.int32), ref[2].view(torch.int32)), value
    with pytest.raises(ValueError, match="does not match"):
        _quantize(x, other, "128x4", True, nvfp4_4over6=_fi_cfg(recipe))


@needs_device
@pytest.mark.parametrize("recipe", RECIPES + [S.Recipe("mse", 256)], ids=_rid)
@pytest.mark.parametrize("per_token", [False, True])
def test_4over6_flashinfer_cuda_kernel_exact_path_is_bitwise_identical(
    monkeypatch, per_token, recipe
):
    """FlashInfer's own CUDA kernel with the explicit recipe (``err_use_fast_math=False``) under
    ``FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH=1`` computes the class: codes, scale bytes and per-token scales equal, on the
    special rows too (zero rows and blocks, -0, infinities, the dtype's maximum, NaN elements, blocks and rows, an exact
    tie) and for every recipe incl. MSE at the 256 clamp -- with ONE exception: per token, an all-NaN row's scale is
    ``RN(1 / FLT_MAX)`` here (the class's term: a NaN row maximum is not the zero the zero rule tests for) and ``0`` from
    the CUDA kernel; that row's codes and scale bytes agree. That build flushes subnormals to zero: subnormal inputs are
    zeroed here as in the plain class's comparison, and the inputs keep the per-tensor global scale away from ``FLT_MIN``
    (no row of the dtype's maximum) -- a block whose scale saturates under such a global scale (an infinite element) has
    a subnormal encode scale, which the build flushes: it then encodes the infinite element as ``+6`` where the class and
    its model give ``-6``."""
    monkeypatch.setenv("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "1")
    cfg = _fi_cfg(recipe)
    pts_nan = torch.tensor([1.0 / torch.finfo(torch.float32).max]).view(torch.int32)
    for M, K in [(37, 256), (130, 1024), (3, 4096), (13, 48), (200, 5120)]:
        if M >= 13:
            x = _special_rows(M, K, torch.bfloat16, seed=M, max_row=False)
        else:
            x = adversarial_inputs(M, K, torch.bfloat16, seed=M, special=False)
        all_nan = torch.isnan(x.float()).all(dim=1).cpu()
        tiny = (x.float().abs() < 2.0**-126) & (x != 0)
        x = torch.where(tiny, torch.zeros_like(x), x)
        gs = _gs_4over6(x, per_token, recipe)
        ours = _quantize(x, gs, "128x4", per_token, nvfp4_4over6=cfg)
        gs_t = torch.tensor([gs], dtype=torch.float32, device="cuda")
        outs = flashinfer.nvfp4_quantize(
            x,
            gs_t,
            sfLayout=SfLayout.layout_128x4,
            backend="cuda",
            per_token_activation=per_token,
            nvfp4_4over6=cfg,
        )
        theirs = (
            outs[0].view(torch.uint8).reshape(M, K // 2).cpu(),
            outs[1].view(torch.uint8).reshape(-1).cpu(),
        ) + ((outs[2].cpu(),) if per_token else ())
        assert torch.equal(ours[0], theirs[0]), (
            f"codes differ from FlashInfer's exact 4over6 kernel (M={M}, K={K}, {_rid(recipe)})"
        )
        assert torch.equal(ours[1].reshape(-1), theirs[1]), (
            f"scales differ from FlashInfer's exact 4over6 kernel (M={M}, K={K}, {_rid(recipe)})"
        )
        if per_token:
            keep = ~all_nan
            assert torch.equal(
                ours[2][keep].view(torch.int32), theirs[2][keep].view(torch.int32)
            ), "per-token scales differ"
            if bool(all_nan.any()):
                assert bool(
                    (ours[2][all_nan].view(torch.int32) == pts_nan.item()).all()
                ), "an all-NaN row's per-token scale is RN(1 / FLT_MAX) in the class"
                assert bool((theirs[2][all_nan] == 0).all()), (
                    "the CUDA kernel's all-NaN rows changed: restate the exception"
                )


def test_4over6_table_reconstruction_identity():
    """The per-token kernel reads the reconstruction ``div(mul(mul(q, sfd), ramax), 6 e4m3_max)`` from a table of the eight
    e2m1 magnitudes and negates the entry under the code's sign bit (``nvfp4_kernel._quantize_block_4over6``): RN
    multiplication and division are odd in their first operand, so ``recon(-m) == neg(recon(m))`` bit for bit on the exact
    backend for every e2m1 magnitude, e4m3 scale value, row amax across the binary32 range (0, subnormal, inf) and both
    ``e4m3_max`` values; a NaN reconstruction (an infinite row amax at the zero magnitude) is NaN on both sides (the error
    terms and the selection do not read its sign)."""
    E = R.ExactF32
    sfds = sorted(
        {
            fp32.to_fp8(v, "e4m3")
            for v in (0.0, 2.0**-9, 2.0**-6, 0.3, 0.5, 1.0, 1.5, 7.0, 100.0, 448.0, 1e6)
        }
    )
    ramaxes = [
        0.0,
        2.0**-149,
        2.0**-126,
        1e-3,
        1.0,
        3.0,
        448.0,
        65504.0,
        3.3e38,
        float("inf"),
    ]
    checked = 0
    for e4m3_max in (448, 256):
        for sfd in sfds:
            for ramax in ramaxes:
                for m in fp32.E2M1_MAGNITUDES:
                    pos = S.recon(E, E.const(m), sfd, E.const(1.0), ramax, e4m3_max)
                    negq = S.recon(E, E.const(-m), sfd, E.const(1.0), ramax, e4m3_max)
                    if pos != pos:
                        assert negq != negq, (e4m3_max, sfd, ramax, m)
                    else:
                        assert fp32.f32_bits(negq) == fp32.f32_bits(E.neg(pos)), (
                            e4m3_max,
                            sfd,
                            ramax,
                            m,
                        )
                    checked += 1
    assert checked == 2 * len(sfds) * len(ramaxes) * 8


@needs_device
def test_public_entries_route_through_cudnn_ops(monkeypatch):
    """``nvfp4_quantize`` and ``fp4_quantize(..., sf_vec_size=16, sf_use_ue8m0=False)`` under ``batch_invariant=True``
    delegate to ``cudnn.ops.nvfp4_quantize_forward`` for plain, per-token, ``do_shuffle`` and ``4over6`` calls (no
    in-tree NVFP4 quantizer kernel)."""
    import importlib.util

    import cudnn
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    assert (
        importlib.util.find_spec("flashinfer.batch_invariant.quantization.nvfp4_kernel")
        is None
    )
    calls = []
    orig_nvfp4 = cudnn.ops.nvfp4_quantize_forward

    def spy_nvfp4(*args, **kwargs):
        calls.append((args[2], kwargs.get("nvfp4_4over6"), kwargs.get("per_token")))
        return orig_nvfp4(*args, **kwargs)

    monkeypatch.setattr(cudnn.ops, "nvfp4_quantize_forward", spy_nvfp4)

    x = adversarial_inputs(128, 256, torch.bfloat16, seed=21)
    cfg46 = NVFP44Over6Config(e4m3_max=256, err_mode="MSE", err_use_fast_math=False)
    o_plain = flashinfer.nvfp4_quantize(x, 0.37, batch_invariant=True)
    o_pt46 = flashinfer.nvfp4_quantize(
        x,
        1.0 / (6.0 * 256),
        per_token_activation=True,
        nvfp4_4over6=cfg46,
        batch_invariant=True,
    )
    o_shuf = flashinfer.nvfp4_quantize(
        x,
        0.37,
        sfLayout=SfLayout.layout_128x4,
        do_shuffle=True,
        nvfp4_4over6=cfg46,
        batch_invariant=True,
    )
    o_shuf_pt = flashinfer.nvfp4_quantize(
        x,
        1.0 / (6.0 * 256),
        sfLayout=SfLayout.layout_128x4,
        do_shuffle=True,
        per_token_activation=True,
        nvfp4_4over6=cfg46,
        batch_invariant=True,
    )
    o_alias = flashinfer.fp4_quantize(
        x,
        torch.tensor([0.37], dtype=torch.float32, device="cuda"),
        16,
        sf_use_ue8m0=False,
        batch_invariant=True,
    )
    assert len(calls) == 5
    assert calls[0] == ("128x4", None, False)
    assert calls[1][0] == "128x4" and calls[1][1] is not None and calls[1][2] is True
    assert calls[2][0] == "linear" and calls[2][1] is not None and calls[2][2] is False
    assert calls[3][0] == "linear" and calls[3][1] is not None and calls[3][2] is True
    assert calls[4] == ("128x4", None, False)
    assert torch.equal(o_plain[0], o_alias[0]) and torch.equal(o_plain[1], o_alias[1])
    ref_pt46 = R.quantize_reference(
        x, 1.0 / (6.0 * 256), per_token=True, recipe=S.Recipe("mse", 256)
    )
    assert torch.equal(o_pt46[0].cpu(), ref_pt46[0])
    assert torch.equal(o_pt46[1].cpu(), ref_pt46[1])
    assert torch.equal(o_pt46[2].cpu().view(torch.int32), ref_pt46[2].view(torch.int32))

    # Byte-level verification of shuffled NVFP4 codes, 128x4 scales, and per-token scales against an independent
    # closed-form 32-row permutation oracle (never calling shuffle_matrix_a / shuffle_matrix_sf_a / get_shuffle_matrix_a_row_indices).
    M, K = x.shape
    perm = torch.tensor(
        [
            (b * 32) + ((r % 8) * 4 + (r // 8))
            for b in range(M // 32)
            for r in range(32)
        ],
        dtype=torch.long,
    )
    assert not torch.equal(perm, torch.arange(M))

    ref_128 = R.quantize_reference(
        x, 0.37, per_token=False, recipe=S.Recipe("mse", 256)
    )
    ref_lin_sf = R.unswizzle_sf_128x4(ref_128[1], M, K)
    exp_fp4 = ref_128[0][perm]
    exp_sf = R.swizzle_sf_128x4(ref_lin_sf[perm], M, K)
    assert torch.equal(o_shuf[0].cpu(), exp_fp4)
    assert torch.equal(o_shuf[1].cpu(), exp_sf)

    ref_128_pt = R.quantize_reference(
        x,
        1.0 / (6.0 * 256),
        per_token=True,
        recipe=S.Recipe("mse", 256),
    )
    ref_lin_sf_pt = R.unswizzle_sf_128x4(ref_128_pt[1], M, K)
    exp_fp4_pt = ref_128_pt[0][perm]
    exp_sf_pt = R.swizzle_sf_128x4(ref_lin_sf_pt[perm], M, K)
    exp_pts_pt = ref_128_pt[2][perm]
    assert torch.equal(o_shuf_pt[0].cpu(), exp_fp4_pt)
    assert torch.equal(o_shuf_pt[1].cpu(), exp_sf_pt)
    assert torch.equal(
        o_shuf_pt[2].cpu().view(torch.int32), exp_pts_pt.view(torch.int32)
    )


@needs_device
def test_nvfp4_provider_capability_and_legacy_signature_guards(monkeypatch):
    """Provider capability ``ImportError`` / ``NotImplementedError`` refusals translate to ``BatchInvariantUnsupportedError``,
    a pre-4over6 ``cudnn`` signature without ``nvfp4_4over6`` / ``recipe`` still serves plain NVFP4 and declines 4over6 with
    ``BatchInvariantUnsupportedError``, and inconsistent host per-token 4over6 scales still raise ``ValueError``."""
    import cudnn
    from cudnn.quantize.batch_invariant import nvfp4_api as cudnn_nvfp4_api
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    x = adversarial_inputs(32, 64, torch.bfloat16, seed=41)
    cfg46 = NVFP44Over6Config(e4m3_max=448, err_mode="MAE", err_use_fast_math=False)

    # Host per-token scale mismatch raises ValueError before touching provider.
    with pytest.raises(ValueError, match="does not match"):
        flashinfer.nvfp4_quantize(
            x,
            1.0 / (6.0 * 256),
            per_token_activation=True,
            nvfp4_4over6=cfg46,
            batch_invariant=True,
        )

    # Legacy pre-4over6 signature simulation: plain NVFP4 works, 4over6 raises BatchInvariantUnsupportedError.
    orig_fwd = cudnn.ops.nvfp4_quantize_forward
    orig_rows = cudnn_nvfp4_api.nvfp4_quantize_rows
    seen_fwd_kwargs = []
    seen_rows_kwargs = []

    def legacy_fwd(
        a,
        global_scale,
        sf_layout="128x4",
        enable_pdl=None,
        per_token=False,
        *,
        config=None,
        sm_count=None,
    ):
        seen_fwd_kwargs.append((sf_layout, per_token))
        return orig_fwd(
            a,
            global_scale,
            sf_layout,
            enable_pdl=enable_pdl,
            per_token=per_token,
            config=config,
            sm_count=sm_count,
        )

    def legacy_rows(
        a,
        a_global_sf,
        layout="128x4",
        *,
        per_token=False,
        out=None,
        config=None,
        enable_pdl=False,
        sm_count=None,
    ):
        seen_rows_kwargs.append((layout, per_token))
        return orig_rows(
            a,
            a_global_sf,
            layout,
            per_token=per_token,
            out=out,
            config=config,
            enable_pdl=enable_pdl,
            sm_count=sm_count,
        )

    monkeypatch.setattr(cudnn.ops, "nvfp4_quantize_forward", legacy_fwd)
    out_plain = flashinfer.nvfp4_quantize(x, 0.5, batch_invariant=True)
    assert seen_fwd_kwargs == [("128x4", False)]
    with pytest.raises(
        bi.BatchInvariantUnsupportedError, match="nvfp4.quant.4over6.mae"
    ):
        flashinfer.nvfp4_quantize(x, 0.5, nvfp4_4over6=cfg46, batch_invariant=True)

    monkeypatch.setattr(cudnn.ops, "nvfp4_quantize_forward", orig_fwd)
    monkeypatch.setattr(cudnn_nvfp4_api, "nvfp4_quantize_rows", legacy_rows)
    out_rows = nvfp4_quantize_rows(x, 0.5, "128x4")
    assert seen_rows_kwargs == [("128x4", False)]
    assert torch.equal(out_plain[0], out_rows[0])
    with pytest.raises(
        bi.BatchInvariantUnsupportedError, match="nvfp4.quant.4over6.mae"
    ):
        nvfp4_quantize_rows(x, 0.5, "128x4", recipe=S.Recipe("mae", 448))
    monkeypatch.setattr(cudnn_nvfp4_api, "nvfp4_quantize_rows", orig_rows)

    # Provider ImportError translates to BatchInvariantUnsupportedError.
    def boom_import(*args, **kwargs):
        raise ImportError("CuTe DSL compiler floor unmet")

    monkeypatch.setattr(cudnn.ops, "nvfp4_quantize_forward", boom_import)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="nvfp4.quant"):
        flashinfer.nvfp4_quantize(x, 0.5, batch_invariant=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="nvfp4.quant"):
        flashinfer.fp4_quantize(
            x,
            torch.tensor([0.5], dtype=torch.float32, device="cuda"),
            16,
            sf_use_ue8m0=False,
            batch_invariant=True,
        )

    # Missing cudnn.quantize.batch_invariant in MoE quant_nvfp4 also translates to BatchInvariantUnsupportedError.
    import importlib
    import sys

    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "flashinfer.fused_moe.batch_invariant.blocks.quant_nvfp4"
        or k.startswith("cudnn.quantize.batch_invariant")
    }
    sys.modules["cudnn.quantize.batch_invariant.nvfp4_kernel"] = None
    try:
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="moe.nvfp4"):
            importlib.import_module(
                "flashinfer.fused_moe.batch_invariant.blocks.quant_nvfp4"
            )
    finally:
        sys.modules.pop("cudnn.quantize.batch_invariant.nvfp4_kernel", None)
        sys.modules.update(saved)


@needs_device
def test_nvfp4_provider_dispatcher_and_const_cache_parity():
    """cuDNN's ``nvfp4_schedule.default_config`` matches FlashInfer's schedule across plain and 4over6 classes (including
    the ``grid.y <= 65535`` tile ceiling), and ``nvfp4_quantize`` populates ``cudnn.quantize.batch_invariant.const_tensor``."""
    from cudnn.quantize.batch_invariant import const_tensor as cudnn_ct
    from cudnn.quantize.batch_invariant import nvfp4_schedule as cudnn_sched
    from cudnn.quantize.batch_invariant import nvfp4_spec as cudnn_spec

    for K in (16, 48, 256, 4096):
        for eb in (2, 4):
            for pt in (False, True):
                for layout in L.LAYOUTS:
                    for sm in SM_COUNTS:
                        for M in (1, 37, 128, 4096, 8_388_480, 8_388_481):
                            fi_c = C.default_config(K, M, eb, pt, sm, layout)
                            cu_c = cudnn_sched.default_config(K, M, eb, pt, sm, layout)
                            assert fi_c.describe() == cu_c.describe(), (
                                K,
                                M,
                                eb,
                                pt,
                                sm,
                                layout,
                            )
                            fi_46 = C.default_config(
                                K, M, eb, pt, sm, layout, recipe=S.Recipe("mse", 256)
                            )
                            cu_46 = cudnn_sched.default_config(
                                K,
                                M,
                                eb,
                                pt,
                                sm,
                                layout,
                                recipe=cudnn_spec.Recipe("mse", 256),
                            )
                            assert fi_46.describe() == cu_46.describe()

    x = torch.ones(4, 32, dtype=torch.bfloat16, device="cuda")
    unique_scale = 0.314159265 + 2.0**-19
    before = len(cudnn_ct._CACHE)
    flashinfer.nvfp4_quantize(x, unique_scale, batch_invariant=True)
    assert len(cudnn_ct._CACHE) >= before
    key = ("nvfp4_global_scale", x.device, torch.float32, unique_scale, (1,))
    assert key in cudnn_ct._CACHE
