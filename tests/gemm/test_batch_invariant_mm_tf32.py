# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant fp32-weight GEMM (an lm_head or router weight read as TF32): ``flashinfer.mm_tf32(a, b,
backend="auto", batch_invariant=True)``, the class ``gemm.tf32`` on cuDNN's batch-invariant plan. Both operands are read
as TF32 and accumulated in fp32 in an order the weight shape fixes, then converted once.

On dyadic operands (small integers times a power of two per row) every product and partial sum is exact in fp32 in any
order, so the output is the exact product bit for bit. On adversarial operands: a bf16 activation and its fp32 copy give
the same bits; the bf16 output is the fp32 result rounded; R1 (determinism, CUDA-graph replay) and R2 (row count,
position, neighbours); the binary64 product as an accuracy yardstick; the public entry, a caller's workspace and the
error contract. The GPU tests need SM100 / SM103 / SM107 and ``nvidia-cudnn-frontend >= 1.36``.
"""

from unittest.mock import patch

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.autotuner import autotune
from flashinfer.gemm import gemm_base
from flashinfer.gemm.batch_invariant.api import mm_tf32_batch_invariant
from flashinfer.utils import get_compute_capability

needs_device = pytest.mark.usefixtures("cudnn_batch_invariant_fe136_device")


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32 if t.element_size() == 4 else torch.int16)


def act(M: int, K: int, seed: int, dtype=torch.float32) -> torch.Tensor:
    """Adversarial activation: a wide exponent range, random signs, near-cancelling neighbour pairs and zeros of both
    signs, so that any accumulation-order difference reaches the output bits."""
    g = torch.Generator().manual_seed(seed)
    e = (torch.rand(M, K, generator=g) * 2 - 1) * 12
    x = (torch.rand(M, K, generator=g) * 2 - 1) * torch.exp2(e)
    k = torch.arange(0, K - 1, 8)
    x[:, k + 1] = -x[:, k] * (1 + 2.0**-7)
    z = torch.randint(0, 61, (M, K), generator=g)
    x[z == 0] = 0.0
    x[z == 1] = -0.0
    return x.to(dtype).cuda()


def weight(N: int, K: int, seed: int) -> torch.Tensor:
    """``mm_tf32``'s weight: (K, N), the transpose of a row-major (N, K) fp32 tensor whose 23 mantissa bits are all live
    (the TF32 read rounds them), with a per-row power-of-two scale."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(N, K, generator=g) * torch.exp2(
        torch.randint(-8, 9, (N, 1), generator=g).float()
    )
    return w.cuda().t()


def dyadic(rows: int, K: int, g: torch.Generator) -> torch.Tensor:
    return torch.randint(-4, 5, (rows, K), generator=g).float() * torch.exp2(
        torch.randint(-20, 21, (rows, 1), generator=g).float()
    )


def ours(a, b, **kw):
    return mm_tf32_batch_invariant(a, b, **kw)


def api(a, b, **kw):
    return flashinfer.mm_tf32(a, b, backend="auto", batch_invariant=True, **kw)


# ----------------------------------------------------------------------------------------------- device-free


def test_unsupported_device_raises_before_any_kernel():
    a, b = torch.zeros(4, 64), torch.zeros(32, 64).t()
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="gemm.tf32"):
        ours(a, b)


def test_public_entry_needs_auto_and_takes_no_tactic():
    a, b = torch.zeros(4, 64), torch.zeros(32, 64).t()
    with pytest.raises(bi.BatchInvariantUnsupportedError, match='backend="auto"'):
        flashinfer.mm_tf32(a, b, backend="cublas", batch_invariant=True)
    with pytest.raises(ValueError, match="tactic"):
        flashinfer.mm_tf32(
            a, b, backend="auto", tactic=(128, 128, 2, 1, 128), batch_invariant=True
        )


# ----------------------------------------------------------------------------------------------- on the device


@needs_device
@pytest.mark.parametrize("M,N,K", [(37, 128, 1024), (300, 256, 7168), (16, 4104, 2048)])
def test_exact_on_dyadic_operands(M, N, K):
    """Dyadic operands are TF32 values whose products and partial sums (integers below 2^17 times the element's power of
    two) fp32 holds exactly in any order: the fp32 output is the exact product, the bf16 output that product rounded once,
    for an fp32 and a bf16 activation alike."""
    g = torch.Generator().manual_seed(M + N + K)
    a, w = dyadic(M, K, g), dyadic(N, K, g)
    exact = a.double() @ w.double().t()
    assert torch.equal(exact, exact.float().double())
    a, b = a.cuda(), w.cuda().t()
    f32 = bits(exact.float().cuda())
    assert torch.equal(bits(ours(a, b)), f32)
    assert torch.equal(bits(ours(a.bfloat16(), b)), f32)  # the values are bf16's too
    assert torch.equal(
        bits(ours(a, b, out_dtype=torch.bfloat16)),
        bits(exact.float().to(torch.bfloat16).cuda()),
    )


@needs_device
@pytest.mark.parametrize("M,N,K", [(300, 1024, 4096), (5, 256, 7168)])
def test_bf16_activation_gives_its_fp32_copys_bits(M, N, K):
    """The activation dtype is not a dimension of the class: a bf16 activation is widened exactly, so it computes its fp32
    copy's bits, in both output dtypes."""
    a16, b = act(M, K, seed=61, dtype=torch.bfloat16), weight(N, K, seed=62)
    for od in (torch.float32, torch.bfloat16):
        assert torch.equal(
            bits(ours(a16, b, out_dtype=od)), bits(ours(a16.float(), b, out_dtype=od))
        ), od


@needs_device
@pytest.mark.parametrize("M,N,K", [(37, 128, 1024), (300, 256, 7168)])
def test_bf16_output_is_the_fp32_result_rounded(M, N, K):
    a, b = act(M, K, seed=71), weight(N, K, seed=72)
    f32 = ours(a, b)
    assert torch.equal(
        bits(ours(a, b, out_dtype=torch.bfloat16)), bits(f32.to(torch.bfloat16))
    )


@needs_device
@pytest.mark.parametrize("od", [torch.float32, torch.bfloat16], ids=["f32", "bf16"])
@pytest.mark.parametrize("M,N,K", [(300, 4096, 4096), (37, 64, 16384)])
def test_determinism_and_graph_replay(M, N, K, od):
    a, b = act(M, K, seed=21), weight(N, K, seed=22)
    ref = bits(ours(a, b, out_dtype=od)).clone()
    for _ in range(3):
        assert torch.equal(bits(ours(a, b, out_dtype=od)), ref)
    out = torch.empty(M, N, dtype=od, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ours(
            a, b, out=out, out_dtype=od
        )  # warm-up: the plan is built outside the capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ours(a, b, out=out, out_dtype=od)
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(2):
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), ref)


@needs_device
@pytest.mark.parametrize("N,K", [(256, 7168), (4104, 2048), (64, 16384)])
def test_row_permutation_and_subbatch_invariance(N, K):
    """R2: a row's bits do not depend on the row count, its position or its neighbours."""
    a, b = act(512, K, seed=41), weight(N, K, seed=42)
    full = bits(ours(a, b))
    for M in (1, 3, 16, 37, 64, 65, 128, 256, 500):
        assert torch.equal(bits(ours(a[:M].contiguous(), b)), full[:M]), f"M={M}"
    perm = torch.randperm(512, generator=torch.Generator().manual_seed(1)).cuda()
    assert torch.equal(bits(ours(a[perm].contiguous(), b)), full[perm])
    for k in (1, 2, 8, 37):
        idx = torch.randperm(512, generator=torch.Generator().manual_seed(k))[:k].cuda()
        assert torch.equal(bits(ours(a[idx].contiguous(), b)), full[idx]), f"k={k}"
    x = torch.cat([act(5, K, seed=43), a[100:101], act(7, K, seed=44)])
    assert torch.equal(bits(ours(x, b))[5], full[100])


@needs_device
@pytest.mark.parametrize("M,N,K", [(1, 1024, 256), (300, 256, 7168), (64, 8192, 4096)])
def test_matches_the_binary64_product(M, N, K):
    """Within TF32 error of the binary64 product, the bound ``mm_tf32``'s other backends meet."""
    g = torch.Generator(device="cuda").manual_seed(M + N + K)
    a = torch.randn((M, K), device="cuda", generator=g)
    w = torch.randn((N, K), device="cuda", generator=g) / K**0.5
    ref = a.double() @ w.double().t()
    err = (ours(a, w.t()).double() - ref).abs().max().item() / ref.abs().max().item()
    assert err < 2e-3, err


@needs_device
def test_public_entry_is_the_class():
    """``flashinfer.mm_tf32(..., backend="auto", batch_invariant=True)`` computes the class entry's bits: with its own
    output (fp32), into a caller's fp32 or bf16 output, with ``pdl`` (a placement the plan ignores), for a bf16
    activation, and under ``autotune(True)``."""
    M, N, K = 300, 512, 2048
    a, b = act(M, K, seed=81), weight(N, K, seed=82)
    ref = bits(ours(a, b))
    assert torch.equal(bits(api(a, b)), ref)
    assert torch.equal(bits(api(a, b, pdl=True)), ref)
    out = torch.empty(M, N, device="cuda")
    assert api(a, b, out=out) is out and torch.equal(bits(out), ref)
    out16 = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    assert api(a, b, out=out16) is out16
    assert torch.equal(bits(out16), bits(ours(a, b, out_dtype=torch.bfloat16)))
    assert torch.equal(bits(api(a.bfloat16(), b)), bits(ours(a.bfloat16(), b)))
    with autotune(True):
        assert torch.equal(bits(api(a, b)), ref)


@needs_device
def test_caller_workspace_keeps_the_bits():
    """A caller's scratch serves the plan (a short-N, long-K weight, where the plan may split K): the same bits, nothing
    past the plan's workspace size written, and a short scratch refused."""
    a, b = act(37, 16384, seed=99), weight(64, 16384, seed=100)
    ref = bits(ours(a, b))
    storage = torch.full((1 << 22,), float("nan"), device="cuda")
    with patch.object(
        gemm_base,
        "_execute_cudnn_batch_invariant",
        wraps=gemm_base._execute_cudnn_batch_invariant,
    ) as execute:
        got = ours(a, b, workspace=storage)
    used = execute.call_args.args[0].get_workspace_size() // storage.element_size()
    assert torch.equal(bits(got), ref)
    assert torch.isnan(storage[used:]).all()
    if used > 1:
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="workspace"):
            ours(a, b, workspace=storage[: used - 1])


@needs_device
def test_unsupported_inputs_raise_and_nothing_falls_back():
    M, N, K = 16, 256, 512
    a, b = act(M, K, seed=91), weight(N, K, seed=92)
    E = bi.BatchInvariantUnsupportedError
    with pytest.raises(E, match="transpose"):
        ours(a, b.contiguous())  # a row-major (K, N) weight
    with pytest.raises(E, match="fp32 B"):
        ours(a, b.to(torch.bfloat16))
    with pytest.raises(E, match="fp32 or bf16 A"):
        ours(a.half(), b)
    with pytest.raises(E, match="multiples of 8"):
        ours(act(M, 516, seed=93), weight(N, 516, seed=94))
    with pytest.raises(E, match="multiples of 8"):
        ours(a, weight(260, K, seed=95))
    with pytest.raises(E, match="matching K"):
        ours(a, weight(N, 2 * K, seed=96))
    with pytest.raises(E, match="fp32 or bf16 output"):
        ours(a, b, out_dtype=torch.float16)
    buf = torch.empty(M * max(K, N), device="cuda")
    with pytest.raises(E, match="A overlapping the output"):
        ours(buf[: M * K].view(M, K), b, out=buf[: M * N].view(M, N))
    # A lazy negative view's storage holds the opposite sign: refused after a warm call of the layout too.
    out = ours(a, b)
    for name, run in (
        ("A", lambda: ours(torch._neg_view(a), b)),
        ("B", lambda: ours(a, torch._neg_view(b))),
        ("the output", lambda: api(a, b, out=torch._neg_view(out))),
    ):
        with pytest.raises(E, match=f"{name} with the negative bit"):
            run()
    out = ours(a[:0], b)
    assert out.shape == (0, N) and out.dtype == torch.float32


@pytest.mark.usefixtures("cudnn_batch_invariant_fp8_device")
def test_sm90_is_refused():
    """cuDNN runs the class on SM100 / SM103 / SM107 only: on SM90 the call raises instead of falling back."""
    if get_compute_capability(torch.device("cuda")) != (9, 0):
        pytest.skip("SM90 only")
    a, b = act(16, 512, seed=97), weight(256, 512, seed=98)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="gemm.tf32"):
        api(a, b)
