# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant FP8 BMM: reference accuracy, scaling, row and batch invariance, and CUDA Graph replay."""

from unittest.mock import patch

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.autotuner import autotune
from flashinfer.gemm import gemm_base
from flashinfer.gemm.batch_invariant.api import (
    BMM_FP8_SM90,
    bmm_fp8_batch_invariant,
    mm_fp8_batch_invariant,
)
from flashinfer.gemm.batch_invariant.blocks.operands import can_implement
from flashinfer.gemm.batch_invariant.heuristic import PARTS
from flashinfer.gemm.batch_invariant.generator import (
    REFERENCE_SHAPE,
    enumerate_space,
    knob_product,
)
from flashinfer.gemm.batch_invariant.schedule import (
    chunks_for,
    default_config,
    rank_topk,
)
from flashinfer.utils import get_compute_capability

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
needs_device = pytest.mark.usefixtures("cudnn_batch_invariant_fe136_device")
# SM90 runs the class too (a K-major weight only): the tests that use that layout run there as well
needs_fp8_device = pytest.mark.usefixtures("cudnn_batch_invariant_fp8_device")


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def adv_fp8(*shape, seed: int, dt=E4, cancel: bool = True) -> torch.Tensor:
    """Adversarial fp8 operand: the format's exponent range, random signs, near-cancelling neighbour pairs, zeros of
    both signs, so that any accumulation-order or scaling difference reaches the output bits."""
    g = torch.Generator().manual_seed(seed)
    span = 7 if dt == E4 else 14
    e = (torch.rand(*shape, generator=g) * 2 - 1) * span
    x = (torch.rand(*shape, generator=g) * 2 - 1) * torch.exp2(e)
    if cancel and shape[-1] >= 8:
        k = torch.arange(0, shape[-1] - 1, 8)
        x[..., k + 1] = -x[..., k] * (1 + 2.0**-3)
    z = torch.randint(0, 61, shape, generator=g)
    x[z == 0] = 0.0
    x[z == 1] = -0.0
    return x.to(dt).cuda()


def weights(b: int, N: int, K: int, seed: int, dt=E4) -> torch.Tensor:
    """``bmm_fp8``'s weight: (b, K, N) column-major, the transpose of a row-major (b, N, K) tensor (the kernel's ``k`` layout)."""
    return adv_fp8(b, N, K, seed=seed, dt=dt, cancel=False).transpose(1, 2)


def scales(sa: float = 2**-3 * 1.3, sb: float = 2**2 * 0.7):
    return (
        torch.tensor([sa], dtype=torch.float32, device="cuda"),
        torch.tensor([sb], dtype=torch.float32, device="cuda"),
    )


def bi_bmm(A, B, sa, sb, dtype=torch.bfloat16, **kw):
    return flashinfer.bmm_fp8(
        A, B, sa, sb, dtype, backend="auto", batch_invariant=True, **kw
    )


def ref64(a, b, sa, sb):
    return (a.float().double() @ b.float().double()) * (sa.double() * sb.double())


def norm_rel_err(c, a, b, sa, sb) -> float:
    ref = ref64(a, b, sa, sb)
    scale = (a.float().double().abs() @ b.float().double().abs()) * abs(
        float(sa) * float(sb)
    )
    return ((c.double() - ref).abs() / (scale + 1e-30)).max().item()


# ----------------------------------------------------------------------------------------------- device-free


def test_chunk_rule_takes_no_m_and_counts_32_wide_steps():
    import inspect

    params = list(inspect.signature(chunks_for).parameters)
    assert params == ["N", "K", "in_fmt"] and "M" not in params
    assert chunks_for(4096, 4096, "e4m3") == 1 and chunks_for(8192, 8192, "e5m2") == 1
    assert chunks_for(128, 4096, "e4m3") == 2 and chunks_for(64, 8192, "e4m3") == 8
    # a chunk is a whole number of 32-wide steps: where the bf16 rule splits 16640 into 16 chunks of 1040 (65 bf16 steps),
    # the fp8 rule stops at 8 (1040 is not a multiple of 32)
    assert chunks_for(64, 16640) == 16 and chunks_for(64, 16640, "e4m3") == 8
    for N, K in [(64, 64), (512, 65536), (2048, 2048), (64, 8208), (8, 1040)]:
        C = chunks_for(N, K, "e4m3")
        assert C & (C - 1) == 0 and (C == 1 or (K % (32 * C) == 0 and K // C >= 256))


def test_fp8_space_has_no_8_wide_tile():
    """``kind::f8f6f4`` admits tile N >= 16: 840 fp8 records against the bf16 class's 888; an MN-major B drops the 2-CTA
    16-wide decode tile (816), a K-major one keeps it."""
    assert len(knob_product(in_fmt="e4m3")) == 840 and len(knob_product()) == 888
    assert all(k.tile_n >= 16 for k in knob_product(in_fmt="e5m2"))
    assert len(enumerate_space(*REFERENCE_SHAPE, b_major="k", in_fmt="e4m3")) == 840
    assert len(enumerate_space(*REFERENCE_SHAPE, b_major="n", in_fmt="e4m3")) == 816


@pytest.mark.parametrize("family,sm_count", PARTS)
def test_dispatcher_picks_are_members_of_the_space(family, sm_count):
    """R3 membership: every configuration the dispatcher or the tuner's candidate list returns for the fp8 classes is a
    well-formed record the kernel accepts for the shape, format and layout; the candidates are distinct and the default
    is their first."""
    spaces = {
        lay: set(enumerate_space(*REFERENCE_SHAPE, b_major=lay, in_fmt="e4m3"))
        for lay in ("n", "k")
    }
    for M in (1, 16, 300, 4096):
        for N, K in [
            (4096, 4096),
            (14336, 4096),
            (128, 4096),
            (64, 8192),
            (2048, 16384),
        ]:
            C = chunks_for(N, K, "e4m3")
            for b_major in ("n", "k"):
                top = rank_topk(M, N, K, C, b_major, sm_count, 10, family, "e4m3")
                assert 1 <= len(top) <= 10 and len(set(top)) == len(top)
                assert top[0] == default_config(
                    M, N, K, C, b_major, sm_count, family, "e4m3"
                )
                for cfg in top:
                    assert cfg.well_formed("e4m3") and can_implement(
                        cfg, M, N, K, b_major, C, "e4m3"
                    ), cfg.describe()
                    if not cfg.cta_chunks:
                        assert cfg in spaces[b_major], cfg.describe()


def test_unsupported_device_raises_before_any_kernel():
    a = torch.zeros(2, 4, 64).to(E4)
    w = torch.zeros(2, 64, 64).to(E4).transpose(1, 2)
    s = torch.ones(1)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="gemm.fp8"):
        bmm_fp8_batch_invariant(a, w, s, s, torch.bfloat16)


# ----------------------------------------------------------------------------------------------- on the device


@needs_device
@pytest.mark.parametrize(
    "M,N,K,dt", [(1000, 4096, 4096, E4), (512, 4000, 1024, E5), (300, 128, 4096, E4)]
)
def test_matches_reference(M, N, K, dt):
    """Accuracy yardstick: the max norm-relative error against the exact scaled product is of the size of the fp8 backends'
    (cuBLAS / cuDNN through ``bmm_fp8``, whichever runs the format: cuBLASLt rejects e5m2 x e5m2), for the unsplit class and
    the split class (N = 128: C = 2); where no backend runs the format, the error is bounded by the output rounding."""
    A, B = adv_fp8(1, M, K, seed=11, dt=dt, cancel=False), weights(1, N, K, 12, dt)
    sa, sb = scales()
    ours = norm_rel_err(bi_bmm(A, B, sa, sb)[0], A[0], B[0], sa, sb)
    refs = []
    for backend in ("cublas", "cudnn"):
        try:
            c = flashinfer.bmm_fp8(A, B, sa, sb, torch.bfloat16, backend=backend)
        except Exception:  # noqa: BLE001  (the backend does not run this format)
            continue
        refs.append(norm_rel_err(c[0], A[0], B[0], sa, sb))
    if refs:
        assert ours <= 1.1 * min(refs) + 1e-6, (ours, refs)
    else:
        assert ours <= 2.0**-8, (
            ours
        )  # the bf16 output's rounding bounds the norm-relative error of an fp32 accumulation


@needs_fp8_device
@pytest.mark.parametrize("dt", [E4, E5], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("od", [torch.bfloat16, torch.float16], ids=["bf16", "f16"])
@pytest.mark.parametrize("b,M,N,K", [(3, 300, 4096, 4096), (2, 37, 128, 8192)])
def test_determinism_and_graph_replay(b, M, N, K, od, dt):
    """Run to run and under CUDA-graph replay, for both fp8 formats and both output dtypes: the batched unsplit launch
    (N = 4096) and the per-element split launch (N = 128, C = 4)."""
    A, B = adv_fp8(b, M, K, seed=21, dt=dt), weights(b, N, K, 22, dt=dt)
    sa, sb = scales() if od == torch.bfloat16 else scales(2**-9 * 1.3, 2**-6 * 0.7)
    ref = bits(bi_bmm(A, B, sa, sb, od)).clone()
    for _ in range(3):
        assert torch.equal(bits(bi_bmm(A, B, sa, sb, od)), ref)
    out = torch.empty(b, M, N, dtype=od, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bi_bmm(
            A, B, sa, sb, od, out=out
        )  # warm-up on the side stream: the compile happens outside the capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            bi_bmm(A, B, sa, sb, od, out=out)
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(2):
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), ref)


@needs_fp8_device
def test_batch_invariance_along_rows_and_batch():
    """R2 along both axes: a row's bits do not depend on the number of rows, its position or the other rows; a batch
    element's bits do not depend on the batch size, its position in the batch or the other elements (one element alone,
    through b = 1, equals its slice of the batched call); the dispatcher's M-dependent picks change no bit."""
    N, K = 4096, 4096
    A, B = adv_fp8(1, 2049, K, seed=31), weights(1, N, K, 32)
    sa, sb = scales()
    full = bits(bi_bmm(A, B, sa, sb))[0]
    for M in (1, 16, 37, 64, 128, 256, 512, 1000, 2049):
        assert torch.equal(
            bits(bi_bmm(A[:, :M].contiguous(), B, sa, sb))[0], full[:M]
        ), f"M={M}"
    x = torch.cat(
        [adv_fp8(1, 5, K, seed=33), A[:, 100:101], adv_fp8(1, 7, K, seed=34)], dim=1
    )
    assert torch.equal(bits(bi_bmm(x, B, sa, sb))[0, 5], full[100])
    # along the batch: five elements, different weights per element
    A5, B5 = adv_fp8(5, 64, K, seed=35), weights(5, N, K, 36)
    out5 = bits(bi_bmm(A5, B5, sa, sb))
    for i in range(5):
        alone = bits(bi_bmm(A5[i : i + 1].contiguous(), B5[i : i + 1], sa, sb))[0]
        assert torch.equal(alone, out5[i]), f"element {i}"
    sub = bits(bi_bmm(A5[1:4].contiguous(), B5[1:4], sa, sb))
    assert torch.equal(sub, out5[1:4])
    perm = torch.tensor([3, 0, 4, 1, 2], device="cuda")
    assert torch.equal(
        bits(bi_bmm(A5[perm].contiguous(), B5[perm], sa, sb)), out5[perm]
    )


@needs_fp8_device
@pytest.mark.parametrize("N,K", [(2048, 4096), (128, 8192)])
def test_permutation_and_subbatch_invariance(N, K):
    """R2 in both forms along the rows, for the unsplit (N = 2048) and the split (N = 128, C = 4) class."""
    A, B = adv_fp8(1, 512, K, seed=41), weights(1, N, K, 42)
    sa, sb = scales()
    full = bits(bi_bmm(A, B, sa, sb))[0]
    perm = torch.randperm(512, generator=torch.Generator().manual_seed(1)).cuda()
    assert torch.equal(bits(bi_bmm(A[:, perm].contiguous(), B, sa, sb))[0], full[perm])
    for k in (1, 2, 4, 8, 16, 37):
        idx = torch.randperm(512, generator=torch.Generator().manual_seed(k))[:k].cuda()
        assert torch.equal(
            bits(bi_bmm(A[:, idx].contiguous(), B, sa, sb))[0], full[idx]
        ), f"k={k}"


@needs_device
def test_weight_layouts_agree():
    """R4: the column-major (b, K, N) weight (the transpose of a row-major (b, N, K) tensor, ``bmm_fp8``'s documented
    layout) and the row-major (b, K, N) weight give the same bits, through the API and the one-product entry; M = 1 with a
    non-contiguous row too."""
    A, B = adv_fp8(2, 300, 4000, seed=51), weights(2, 1024, 4000, 52)
    sa, sb = scales()
    c_k = bi_bmm(A, B, sa, sb)
    c_n = bi_bmm(A, B.contiguous(), sa, sb)
    assert B.stride(1) == 1 and B.contiguous().stride(2) == 1
    assert torch.equal(bits(c_k), bits(c_n))
    row = A[0, 7:8, :]
    assert torch.equal(
        bits(mm_fp8_batch_invariant(row, B[0], sa, sb)), bits(c_k[0, 7:8])
    ) and torch.equal(
        bits(mm_fp8_batch_invariant(row, B[0].contiguous(), sa, sb)), bits(c_k[0, 7:8])
    )


@needs_fp8_device
def test_scale_chain_is_exact():
    """Integer operands give exact partial sums, isolating both FP32 scale multiplies and the final conversion."""
    rng = torch.Generator(device="cuda").manual_seed(81)
    for (M, N, K), od in [
        ((300, 2048, 1024), torch.bfloat16),
        ((64, 4096, 4096), torch.float16),
        ((16, 64, 65536), torch.bfloat16),
        ((16, 64, 65536), torch.float16),
    ]:
        a = torch.randint(-4, 5, (M, K), device="cuda", generator=rng).to(E4)
        B = torch.randint(-4, 5, (N, K), device="cuda", generator=rng).to(E4).t()
        sa, sb = scales()
        acc = (a.double() @ B.double()).float().cpu()
        exact = (acc * (sa.cpu() * sb.cpu())).to(od)
        got = bi_bmm(a[None], B[None], sa, sb, dtype=od)[0].cpu()
        assert torch.equal(bits(got), bits(exact)), (
            M,
            N,
            K,
            od,
            chunks_for(N, K, "e4m3"),
        )


@needs_fp8_device
def test_lazy_negative_views_are_refused():
    """The plan reads a scale or the output through its data pointer, and a lazy negative view's storage holds the opposite
    sign: such a tensor raises, after a warm call of the layout too, instead of negating the product."""
    A, B = adv_fp8(2, 16, 4096, seed=191), weights(2, 256, 4096, 192)
    sa, sb = scales()
    out = bi_bmm(A, B, sa, sb)
    for name, run in (
        ("A's scale", lambda: bi_bmm(A, B, torch._neg_view(sa), sb)),
        ("B's scale", lambda: bi_bmm(A, B, sa, torch._neg_view(sb))),
        ("the output", lambda: bi_bmm(A, B, sa, sb, out=torch._neg_view(out))),
    ):
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match=f"{name} with the negative bit"
        ):
            run()


@needs_device
@pytest.mark.parametrize("b,N,K,layout", [(1, 4096, 4096, "k"), (4, 64, 8192, "n")])
def test_public_rows_keep_their_bits_inside_autotune(b, N, K, layout):
    """The public batch-invariant entry agrees before, during and after autotuning."""
    A = adv_fp8(b, 300, K, seed=101)
    B = weights(b, N, K, 102)
    B = B if layout == "k" else B.contiguous()
    sa, sb = scales()
    ref = [bits(bi_bmm(A[:, :M].contiguous(), B, sa, sb)) for M in (1, 16, 300)]
    with autotune(True):
        tuned = [bits(bi_bmm(A[:, :M].contiguous(), B, sa, sb)) for M in (1, 16, 300)]
    post = [bits(bi_bmm(A[:, :M].contiguous(), B, sa, sb)) for M in (1, 16, 300)]
    for r, t, p in zip(ref, tuned, post, strict=True):
        assert torch.equal(r, t) and torch.equal(r, p)
    assert torch.equal(post[1], post[2][:, :16])


@needs_fp8_device
def test_sm90_takes_a_k_major_weight_only():
    """SM90 runs the class on the transpose of a row-major (b, N, K) weight (wgmma reads 8-bit operands K-major): the
    product meets the bf16 output's rounding bound there, and a row-major (b, K, N) weight raises instead of being copied,
    through the batched and the one-product entries."""
    if get_compute_capability(torch.device("cuda")) != BMM_FP8_SM90:
        pytest.skip("the K-major requirement is SM90's")
    A, B = adv_fp8(2, 300, 4096, seed=171), weights(2, 1024, 4096, 172)
    sa, sb = scales()
    out = bi_bmm(A, B, sa, sb)
    for i in range(2):
        assert norm_rel_err(out[i], A[i], B[i], sa, sb) <= 2.0**-8
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="SM90"):
        bi_bmm(A, B.contiguous(), sa, sb)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="SM90"):
        mm_fp8_batch_invariant(A[0], B[0].contiguous(), sa, sb)


@needs_device
@pytest.mark.parametrize("N", [24, 40, 136])
def test_n_a_multiple_of_8_with_a_k_major_weight(N):
    """The typed checks require N as a multiple of 8 (the output's 16-byte rows) and a multiple of 16 only for an N-major B
    (its 16-byte rows); the compiled kernel declares the same, so these shapes run (the split class at N = 24 / 40, the
    unsplit at N = 136) through the one-product and the batched entries, and the N-major layout still raises."""
    M, K = 16, 4096
    a, Bk = adv_fp8(M, K, seed=161), weights(1, N, K, 162)[0]
    sa, sb = scales()
    out = mm_fp8_batch_invariant(a, Bk, sa, sb)
    assert out.shape == (M, N) and norm_rel_err(out, a, Bk, sa, sb) <= 2.0**-8
    batched = bmm_fp8_batch_invariant(a[None], Bk[None], sa, sb, torch.bfloat16)
    assert torch.equal(bits(batched[0]), bits(out))
    assert torch.equal(bits(bi_bmm(a[None], Bk[None], sa, sb)), bits(batched))
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="multiple of 16"):
        mm_fp8_batch_invariant(a, Bk.contiguous(), sa, sb)


@needs_device
def test_trace_apply_does_not_replace_the_class():
    """A Trace Apply solution registered for the call's definition name replaces the plain API call (the control); under
    ``batch_invariant=True`` it must not: the flag fixes the call's dataflow to the class, and the wrapper passes the call
    through to the operator, whose flag path runs the class."""
    import flashinfer.trace_apply as ta
    from flashinfer.trace_apply.apply import (
        _registry_by_fi_api,
        bind_namespace,
        build_extractor_maps,
        extract_axes,
    )

    b, M, N, K = 1, 16, 4096, 4096
    A, B = adv_fp8(b, M, K, seed=171), weights(b, N, K, 172)
    sa, sb = scales()
    ref = bits(bi_bmm(A, B, sa, sb)).clone()
    reg = _registry_by_fi_api()
    key = next(k for k in reg if k.endswith(".bmm_fp8"))
    original, templates = reg[key]
    ns = bind_namespace(original, (A, B, sa, sb, torch.bfloat16), {})
    name = templates[0].definition_name(
        extract_axes(build_extractor_maps(templates), ns)
    )
    calls: list = []

    def solution(*args, **kwargs):
        calls.append(1)
        return torch.full((b, M, N), 2.0, dtype=torch.bfloat16, device="cuda")

    ta.enable_apply({name: solution})
    try:
        plain = flashinfer.bmm_fp8(A, B, sa, sb, torch.bfloat16)
        assert calls and bool(torch.all(plain == 2.0)), (
            "the control: the solution replaces the plain call"
        )
        seen = len(calls)
        got = flashinfer.bmm_fp8(
            A, B, sa, sb, torch.bfloat16, backend="auto", batch_invariant=True
        )
        assert len(calls) == seen, (
            "the registered solution ran under batch_invariant=True"
        )
        assert torch.equal(bits(got), ref)
        assert ta.stats().get(key, {}).get("fallback_batch_invariant", 0) >= 1
    finally:
        ta.disable_apply()


@needs_device
def test_public_api_skips_backend_selection(monkeypatch):
    """batch_invariant=True uses the cuDNN plan directly, so the @backend_requirement wrapper must not run the auto selection
    for it (host cost only): a selecting call rewrites `bmm_fp8.suitable_auto_backends`, a bypassed one leaves it."""
    A, B = adv_fp8(2, 16, 4096, seed=131), weights(2, 4096, 4096, 132)
    sa, sb = scales()
    sentinel = ["sentinel"]
    # the wrapper creates the attribute at its first auto selection, so it may not exist yet
    monkeypatch.setattr(
        flashinfer.bmm_fp8, "suitable_auto_backends", sentinel, raising=False
    )
    bi_bmm(A, B, sa, sb)
    assert flashinfer.bmm_fp8.suitable_auto_backends is sentinel


@needs_device
@pytest.mark.parametrize("b,M,N,K", [(2, 16, 4096, 4096), (2, 16, 64, 8192)])
def test_public_output_buffer_and_graph_replay(b, M, N, K):
    """A caller-provided output survives graph replay and must be disjoint from the inputs."""
    rng = torch.Generator(device="cuda").manual_seed(181)
    A = torch.randint(-4, 5, (b, M, K), device="cuda", generator=rng).to(E4)
    B = (
        torch.randint(-4, 5, (b, N, K), device="cuda", generator=rng)
        .to(E4)
        .transpose(1, 2)
    )
    sa, sb = scales()
    ref = bits(((A.double() @ B.double()).float() * (sa * sb)).to(torch.bfloat16))
    assert torch.equal(bits(bi_bmm(A, B, sa, sb)), ref)
    out = torch.empty(b, M, N, dtype=torch.bfloat16, device="cuda")
    assert bi_bmm(A, B, sa, sb, out=out) is out and torch.equal(bits(out), ref)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bi_bmm(A, B, sa, sb, out=out)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            bi_bmm(A, B, sa, sb, out=out)
    torch.cuda.current_stream().wait_stream(s)
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(out), ref)
    # a caller's output over an operand's bytes is refused on both paths: the unsplit class's one launch over the batch
    # and the split classes' launch per element (one byte buffer sized for the larger of the two views)
    buf = torch.empty(b * M * max(K + 1, 2 * N), dtype=torch.uint8, device="cuda")
    out_alias = buf[: 2 * b * M * N].view(torch.bfloat16).view(b, M, N)
    for pitch in (K, K + 1):
        a_alias = buf.view(E4).as_strided((b, M, K), (M * pitch, pitch, 1))
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="A overlapping the output"
        ):
            bi_bmm(a_alias, B, sa, sb, out=out_alias)
    scale_alias = out_alias.view(torch.float32).reshape(-1)[:1]
    for name, lhs, rhs in (("a_scale", scale_alias, sb), ("b_scale", sa, scale_alias)):
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match=f"{name} overlapping the output"
        ):
            bi_bmm(A, B, lhs, rhs, out=out_alias)


@needs_device
def test_unsupported_inputs_raise_and_nothing_falls_back():
    A, B = adv_fp8(2, 16, 4096, seed=121), weights(2, 4096, 4096, 122)
    sa, sb = scales()
    with pytest.raises(bi.BatchInvariantUnsupportedError, match='backend="auto"'):
        flashinfer.bmm_fp8(
            A, B, sa, sb, torch.bfloat16, backend="cublas", batch_invariant=True
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="both float8"):
        bi_bmm(A, weights(2, 4096, 4096, 123, E5), sa, sb)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="1-element float32"):
        bi_bmm(A, B, torch.ones(2, device="cuda"), sb)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="1-element float32"):
        bi_bmm(A, B, sa, sb.to(torch.bfloat16))
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="on A's device"):
        bi_bmm(A, B, sa, sb.cpu())
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="multiple of 16"):
        bi_bmm(adv_fp8(2, 16, 4104, seed=124), weights(2, 64, 4104, 125), sa, sb)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="matching batch"):
        bi_bmm(A, weights(3, 4096, 4096, 126), sa, sb)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="3-D operands"):
        bmm_fp8_batch_invariant(A[0], B[0], sa, sb, torch.bfloat16)
    # the public API hands batch-invariant calls to the class without running the backend checks: the class's typed
    # error (a ValueError, as before)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="bf16 or fp16 output"):
        bi_bmm(A, B, sa, sb, torch.float32)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="out"):
        bi_bmm(
            A,
            B,
            sa,
            sb,
            out=torch.empty(2, 16, 4096, dtype=torch.float16, device="cuda"),
        )
    # nothing to launch: no rows, or no batch elements
    out = bi_bmm(A[:, :0], B, sa, sb)
    assert out.shape == (2, 0, 4096) and out.dtype == torch.bfloat16
    out = bi_bmm(A[:0], B[:0], sa, sb, torch.float16)
    assert out.shape == (0, 16, 4096) and out.dtype == torch.float16


@needs_device
def test_chunk_count_and_workspace_checks():
    # The same cuDNN plan reuses the scratch region for each batch element.
    b, m, n, k = 3, 37, 128, 8192
    a = torch.zeros(b, m, k, dtype=E4, device="cuda")
    a.view(torch.uint8)[:, :, 0] = 0x38  # E4M3 1.0
    weight = weights(b, n, k, seed=132)
    sa, sb = scales()
    expected = (
        ((weight[:, :1, :].float() + 0.0) * (sa * sb))
        .to(torch.bfloat16)
        .expand(b, m, n)
    )
    chunks = chunks_for(n, k, "e4m3")
    storage = torch.full((chunks * m * n + 4,), float("nan"), device=a.device)
    scratch = storage[:-4]
    out = torch.empty(b, m, n, dtype=torch.bfloat16, device=a.device)
    with patch.object(
        gemm_base,
        "_execute_cudnn_batch_invariant",
        wraps=gemm_base._execute_cudnn_batch_invariant,
    ) as execute:
        assert (
            bmm_fp8_batch_invariant(
                a, weight, sa, sb, torch.bfloat16, out=out, workspace=scratch
            )
            is out
        )
    used = execute.call_args.args[0].get_workspace_size() // scratch.element_size()
    assert torch.equal(bits(out), bits(expected))
    assert torch.isnan(storage[used:]).all()
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="chunks"):
        bmm_fp8_batch_invariant(a, weight, sa, sb, torch.bfloat16, chunks=0)
    if used:
        assert torch.isfinite(scratch[:used]).any()
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="workspace"):
            bmm_fp8_batch_invariant(
                a, weight, sa, sb, torch.bfloat16, workspace=scratch[:1]
            )
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="workspace"):
            bmm_fp8_batch_invariant(
                a, weight, scratch[:1], sb, torch.bfloat16, workspace=scratch
            )
        # A copy fixes the row pitch, but caller scratch still cannot overwrite its source.
        source = torch.empty(b * m * (k + 1), dtype=torch.uint8, device=a.device)
        pitched = source.view(E4).as_strided((b, m, k), (m * (k + 1), k + 1, 1))
        scratch_alias = source[: scratch.nbytes].view(torch.float32)
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="A overlapping the workspace"
        ):
            bmm_fp8_batch_invariant(pitched, weight, sa, sb, workspace=scratch_alias)
        # The plan writes only the used prefix: B in the unused tail is not the error.
        tail = -(-used * scratch.element_size() // 16) * 16
        pool = torch.empty(
            -(-max(source.nbytes, tail + weight.nbytes) // 16) * 16,
            dtype=torch.uint8,
            device=a.device,
        )
        pitched = (
            pool[: source.nbytes].view(E4).as_strided(pitched.shape, pitched.stride())
        )
        tail_weight = pool[tail:].view(E4).as_strided(weight.shape, weight.stride())
        with pytest.raises(
            bi.BatchInvariantUnsupportedError, match="A overlapping the workspace"
        ):
            bmm_fp8_batch_invariant(
                pitched, tail_weight, sa, sb, workspace=pool.view(torch.float32)
            )


@needs_device
def test_singleton_row_output_takes_any_row_stride():
    """At M = 1 the output's row stride is a size-1 mode's: a (b, 1, N) output with strides (N, 1, 1) gets the bits of a
    contiguous one."""
    b, N, K = 2, 2048, 4096
    A, B = adv_fp8(b, 1, K, seed=141), weights(b, N, K, 142)
    sa, sb = scales()
    ref = bits(bi_bmm(A, B, sa, sb)).clone()
    out = torch.empty(b, N, 1, dtype=torch.bfloat16, device="cuda").permute(0, 2, 1)
    assert out.stride() == (N, 1, 1)
    assert torch.equal(bits(bi_bmm(A, B, sa, sb, out=out)), ref)
