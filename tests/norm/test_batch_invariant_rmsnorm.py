# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""``rmsnorm(..., batch_invariant=True)``: the cuDNN Frontend's batch-invariant RMSNorm class (``rmsnorm.bi.v1``).

The assertions on the class are bitwise:
- against an exact model of the class (its granule ``V`` and lane count ``L`` read from the class name, each FP32
  operation correctly rounded), for 2-D rows, slices of wider rows, ``[tokens, heads, hidden]`` views and an FP32 out;
- across batches (reordered, duplicated and truncated rows);
- across CUDA-graph replay at a row count never run eagerly, and with and without PDL.

The per-head views of a fused projection and ``out`` being ``input`` are checked where the installed frontend serves
them, and otherwise must raise naming the frontend that does. FlashInfer's regular kernels are a tolerance check of
the semantics only.
"""

import re

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.batch_invariant import BatchInvariantUnsupportedError
from flashinfer.norm.batch_invariant import ARCHS, class_name
from flashinfer.utils import get_compute_capability

EPS = 1e-6
_BITS = {2: torch.int16, 4: torch.int32}


@pytest.fixture(scope="module", autouse=True)
def batch_invariant_rmsnorm_device():
    if (
        not torch.cuda.is_available()
        or get_compute_capability(torch.device("cuda")) not in ARCHS
    ):
        pytest.skip("requires SM100, SM103 or SM107")
    try:
        bi.fingerprint("rmsnorm", hidden=128, dtype=torch.bfloat16)
    except BatchInvariantUnsupportedError as exc:
        pytest.skip(str(exc))


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and torch.equal(
        a.contiguous().view(_BITS[a.element_size()]),
        b.contiguous().view(_BITS[b.element_size()]),
    )


def varied(rows: int, hidden: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """Values over a wide exponent range with zeros of both signs, so any change of the summation order reaches the
    output bits."""
    g = torch.Generator().manual_seed(seed)
    e = (torch.rand(rows, hidden, generator=g) * 2 - 1) * 8
    x = (torch.rand(rows, hidden, generator=g) * 2 - 1) * torch.exp2(e)
    z = torch.randint(0, 61, (rows, hidden), generator=g)
    x[z == 0] = 0.0
    x[z == 1] = -0.0
    return x.to(dtype).cuda()


def weight(hidden: int, dtype: torch.dtype, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(hidden, generator=g) + 0.5).to(dtype).cuda()


# ------------------------------------------------------------------------------------------------ exact model


def _f32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float32)


def _add(a, b):
    return _f32(a.double() + b.double())


def _mul(a, b):
    return _f32(a.double() * b.double())


def _fma(a, b, c):
    """Correctly rounded fp32 ``a * b + c``: the fp64 product is exact, the fp64 sum is corrected by its TwoSum error
    where it lands on an fp32 midpoint."""
    p = a.double() * b.double()
    c64 = c.double()
    s = p + c64
    bb = s - p
    err = (p - (s - bb)) + (c64 - bb)
    r = _f32(s)
    r64 = r.double()
    inf = torch.full_like(r, float("inf"))
    toward = torch.nextafter(r, torch.where(s > r64, inf, -inf))
    on_mid = (
        torch.isfinite(s)
        & (r64 != s)
        & (s == (r64 + toward.double()) * 0.5)
        & (err != 0)
    )
    up = toward > r
    return torch.where(on_mid & (((err > 0) & up) | ((err < 0) & ~up)), toward, r)


def reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The class's FP32 Y for rows ``x`` ``[rows, H]`` and the weight ``w``: lane ``l`` of ``L`` folds granules ``l,
    l + L, ...`` of ``V`` elements with ``fma.rn`` from ``+0``, groups of ``min(L, 32)`` lanes sum by a butterfly, the
    group sums are added in blocks of 32 in order, then ``rstd = 1 / sqrt(ssq / H + eps)`` and ``y = x * rstd * w``,
    each operation rounded to FP32 on its own."""
    rows, hidden = x.shape
    v, lanes = (
        int(n)
        for n in re.search(r"V=(\d+),L=(\d+)", class_name(hidden, x.dtype)).groups()
    )
    x32, w32 = _f32(x), _f32(w)
    xg = x32.reshape(rows, hidden // v, v)
    acc = torch.zeros(rows, lanes, dtype=torch.float32, device=x.device)
    lane = torch.arange(lanes, device=x.device)
    for j in range(-(-(hidden // v) // lanes)):
        g = lane + j * lanes
        valid = g < hidden // v
        for e in range(v):
            val = xg[:, g.clamp(max=hidden // v - 1), e]
            acc = torch.where(valid, _fma(val, val, acc), acc)
    group = min(lanes, 32)
    offset = 1
    while offset < group:
        acc = _add(acc, acc[:, lane ^ offset])
        offset *= 2
    sums = acc[:, ::group]
    total = None
    for first in range(0, sums.shape[1], 32):
        block = sums[:, first]
        for k in range(first + 1, min(first + 32, sums.shape[1])):
            block = _add(block, sums[:, k])
        total = block if total is None else _add(total, block)
    mean = _f32(total.double() / hidden)
    root = _f32(torch.sqrt(_add(mean, torch.tensor(EPS, dtype=torch.float32)).double()))
    rstd = _f32(1.0 / root.double())
    return _mul(_mul(x32, rstd[:, None]), w32[None, :])


#: Relative distance to FlashInfer's regular kernels (their approximate ``rsqrt``): about one unit in the last place.
_REGULAR_RTOL = {torch.bfloat16: 2**-7, torch.float16: 2**-10, torch.float32: 2**-20}


def close_to_regular(a: torch.Tensor, b: torch.Tensor) -> None:
    """The semantics of the regular kernel: ``a`` within about one unit in the last place of ``b``."""
    torch.testing.assert_close(
        a.float(), b.float(), rtol=_REGULAR_RTOL[a.dtype], atol=1e-30
    )


# ------------------------------------------------------------------------------------------------ the receipt


def test_the_receipt_names_the_class_and_its_software_stack():
    """The fingerprint is a cuDNN receipt over the frontend's class name and the stack; the class name fixes ``V`` and
    ``L`` from the hidden size and the input dtype."""
    assert class_name(4096, torch.bfloat16) == "rmsnorm.bi.v1[bf16,H=4096,V=8,L=128]"
    receipt = bi.fingerprint("rmsnorm", hidden=4096, dtype=torch.bfloat16)
    assert re.fullmatch(r"rmsnorm-cudnn-bf16-h4096-[0-9a-f]{16}", receipt), receipt
    assert bi.fingerprint("rmsnorm", hidden=4096, dtype="bf16") == receipt
    others = {
        bi.fingerprint("rmsnorm", hidden=h, dtype=d)
        for h, d in (
            (4096, torch.float16),
            (5120, torch.bfloat16),
            (4096, torch.float32),
        )
    }
    assert receipt not in others and len(others) == 3
    assert bi.class_name("rmsnorm") == "rmsnorm.bi"


# ------------------------------------------------------------------------------------------------ the class


CASES = [
    pytest.param(torch.bfloat16, 4096, 37, id="bf16-h4096"),
    pytest.param(torch.float16, 5120, 9, id="fp16-h5120"),
    pytest.param(torch.float32, 2048, 5, id="fp32-h2048"),
    pytest.param(torch.bfloat16, 100, 33, id="bf16-h100-4-element-granules"),
]


@pytest.mark.parametrize("dtype, hidden, rows", CASES)
def test_rmsnorm_matches_the_exact_model(dtype, hidden, rows):
    x, w = varied(rows, hidden, dtype, 1), weight(hidden, dtype)
    y = flashinfer.rmsnorm(x, w, EPS, batch_invariant=True)
    assert same(y, reference(x, w).to(dtype))
    close_to_regular(y, flashinfer.rmsnorm(x, w, EPS))


def test_an_fp32_out_holds_the_unrounded_y():
    x, w = varied(19, 4096, torch.bfloat16, 2), weight(4096, torch.bfloat16)
    out = torch.empty(19, 4096, dtype=torch.float32, device="cuda")
    flashinfer.rmsnorm(x, w, EPS, out=out, batch_invariant=True)
    assert same(out, reference(x, w))


def test_rows_of_wider_rows_and_heads_that_continue_the_token():
    """Rows at one stride: slices of wider rows, and a ``[tokens, heads, hidden]`` view whose heads continue the token."""
    wide = varied(23, 6144, torch.bfloat16, 3)
    w = weight(4096, torch.bfloat16)
    rows = wide[:, :4096]
    assert same(
        flashinfer.rmsnorm(rows, w, EPS, batch_invariant=True),
        reference(rows, w).to(torch.bfloat16),
    )
    heads = varied(31 * 8, 128, torch.bfloat16, 4)
    w128 = weight(128, torch.bfloat16)
    y = flashinfer.rmsnorm(heads.view(31, 8, 128), w128, EPS, batch_invariant=True)
    assert y.shape == (31, 8, 128) and same(
        y.reshape(-1, 128), reference(heads, w128).to(torch.bfloat16)
    )


def test_a_row_does_not_depend_on_its_batch():
    """Reordered, duplicated and truncated rows get the bytes they get in the full batch."""
    rows, hidden, dtype = 300, 4096, torch.bfloat16
    x, w = varied(rows, hidden, dtype, 5), weight(hidden, dtype)
    full = flashinfer.rmsnorm(x, w, EPS, batch_invariant=True)
    for index in ([299, 0, 7, 7, 150], list(range(64)), [123]):
        index = torch.tensor(index, device="cuda")
        assert same(
            flashinfer.rmsnorm(x[index].contiguous(), w, EPS, batch_invariant=True),
            full[index],
        )


def test_cuda_graph_replays_a_row_count_never_run_eagerly():
    """After one eager call of a layout, a capture at another row count builds and compiles nothing and replays the
    eager bytes of that row count."""
    x, w = varied(512, 4096, torch.bfloat16, 6), weight(4096, torch.bfloat16)
    flashinfer.rmsnorm(x[:8], w, EPS, batch_invariant=True)
    xs = x[:333].clone()
    ys = torch.empty_like(xs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer.rmsnorm(xs, w, EPS, out=ys, batch_invariant=True)
    graph.replay()
    torch.cuda.synchronize()
    assert same(ys, flashinfer.rmsnorm(x[:333], w, EPS, batch_invariant=True))


def test_pdl_launch_keeps_the_bits():
    """``enable_pdl`` is a launch request: with or without it (and on a frontend whose ``rmsnorm`` takes no
    ``enable_pdl``) the bits are the same."""
    x, w = varied(77, 4096, torch.bfloat16, 7), weight(4096, torch.bfloat16)
    plain = flashinfer.rmsnorm(x, w, EPS, enable_pdl=False, batch_invariant=True)
    for pdl in (True, None):
        assert same(
            flashinfer.rmsnorm(x, w, EPS, enable_pdl=pdl, batch_invariant=True), plain
        )


def test_no_rows_launch_nothing():
    w = weight(4096, torch.bfloat16)
    y = flashinfer.rmsnorm(
        torch.empty(0, 4096, dtype=torch.bfloat16, device="cuda"),
        w,
        EPS,
        batch_invariant=True,
    )
    assert y.shape == (0, 4096)


# ------------------------------------------------------------------------------------------------ frontend-dependent


def served_or_named(run, what: str):
    """``run()``'s result where the installed frontend serves ``what``; otherwise its error must name the frontend
    that does (and None is returned)."""
    try:
        return run()
    except BatchInvariantUnsupportedError as exc:
        assert "nvidia-cudnn-frontend >= 1.35" in str(exc), (what, str(exc))
        return None


def test_qk_norm_on_the_heads_of_a_fused_projection():
    tokens, heads, hd, dtype = 41, 8, 128, torch.bfloat16
    fused = varied(tokens, (heads + 4) * hd, dtype, 8)
    q = fused[:, : heads * hd].view(tokens, heads, hd)
    w = weight(hd, dtype)
    y = served_or_named(
        lambda: flashinfer.rmsnorm(q, w, EPS, batch_invariant=True), "per-head views"
    )
    if y is not None:
        assert same(y.reshape(-1, hd), reference(q.reshape(-1, hd), w).to(dtype))


def test_in_place():
    x, w = varied(29, 4096, torch.bfloat16, 9), weight(4096, torch.bfloat16)
    want = reference(x, w).to(torch.bfloat16)
    xb = x.clone()
    if (
        served_or_named(
            lambda: flashinfer.rmsnorm(xb, w, EPS, out=xb, batch_invariant=True),
            "in place",
        )
        is not None
    ):
        assert same(xb, want)


# ------------------------------------------------------------------------------------------------ the error contract


def test_unsupported_calls_raise():
    x, w = varied(8, 4096, torch.bfloat16, 10), weight(4096, torch.bfloat16)
    with pytest.raises(ValueError, match="backend='auto'"):
        flashinfer.rmsnorm(x, w, EPS, backend="cute-dsl", batch_invariant=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="weight"):
        flashinfer.rmsnorm(x, w[:2048], EPS, batch_invariant=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="dtype"):
        flashinfer.rmsnorm(x.to(torch.float8_e4m3fn), w, EPS, batch_invariant=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="rank"):
        flashinfer.rmsnorm(x.view(2, 2, 2, 4096), w, EPS, batch_invariant=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="out"):
        flashinfer.rmsnorm(
            x,
            w,
            EPS,
            out=torch.empty(4, 4096, dtype=torch.bfloat16, device="cuda"),
            batch_invariant=True,
        )
