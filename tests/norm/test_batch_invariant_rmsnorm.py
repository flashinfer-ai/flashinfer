# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant RMSNorm, ``rmsnorm(..., batch_invariant=True)``: the cuDNN Frontend's class ``rmsnorm.bi.v1``.

Every assertion on the class is bitwise, on adversarial rows (exponents over a wide range, outliers, zeros of both
signs, subnormals):

- the class: an exact model of it (its granule ``V`` and lane count ``L`` read from the class name, each FP32
  operation correctly rounded), with an accuracy yardstick against the regular kernel;
- R1: repeated calls and CUDA-graph replay, captured on a side stream;
- R2: a row's bits across batch sizes, positions, permutations and sub-batches; the row counts reach the engine's
  different placements;
- R3: rows wide enough for the engine to spread a row over a thread-block cluster;
- R4: the operand layouts the API takes (2-D rows, slices of wider rows, packed ``[tokens, heads, hidden]``), an FP32
  ``out`` against a 16-bit one, and a weight against its exact FP32 widening.

FlashInfer's regular kernels are a tolerance check of the semantics only.
"""

import gc
import re

import pytest
import torch

import flashinfer
from flashinfer.batch_invariant import BatchInvariantUnsupportedError
from flashinfer.gemm import gemm_base
from flashinfer.norm.batch_invariant.api import rmsnorm_batch_invariant
from flashinfer.norm.batch_invariant import cudnn_rmsnorm
from flashinfer.norm.batch_invariant.cudnn_rmsnorm import class_name

needs_device = pytest.mark.usefixtures("cudnn_batch_invariant_device")

EPS = 1e-6
_BITS = {2: torch.int16, 4: torch.int32}


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and torch.equal(
        a.contiguous().view(_BITS[a.element_size()]),
        b.contiguous().view(_BITS[b.element_size()]),
    )


#: The exponent span and outlier scale of adversarial rows: wide for BF16 and FP32, within FP16's range for FP16.
_SPAN = {torch.bfloat16: (20, 12), torch.float32: (20, 12), torch.float16: (7, 4)}


def adversarial(rows: int, hidden: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """Rows whose bits any change of the summation order reaches: exponents over a wide range, outliers, zeros of both
    signs and subnormals of the dtype."""
    span, outlier = _SPAN[dtype]
    g = torch.Generator().manual_seed(seed)
    e = (torch.rand(rows, hidden, generator=g) * 2 - 1) * span
    x = (torch.rand(rows, hidden, generator=g) * 2 - 1) * torch.exp2(e)
    x[torch.randint(0, 64, (rows, hidden), generator=g) == 0] *= 2.0**outlier
    z = torch.randint(0, 97, (rows, hidden), generator=g)
    x[z == 0] = 0.0
    x[z == 1] = -0.0
    x[z == 2] = torch.finfo(dtype).tiny / 4
    return x.to(dtype).cuda()


def weight(hidden: int, dtype: torch.dtype, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(hidden, generator=g) + 0.5).to(dtype).cuda()


def bi_rmsnorm(x, w, **kw):
    return flashinfer.rmsnorm(x, w, EPS, batch_invariant=True, **kw)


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


def max_rel_err(y: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> float:
    """The largest relative error of ``y`` against the RMSNorm of ``x`` and ``w`` computed in FP64, over the outputs
    that are normal numbers of ``y``'s dtype."""
    xd = x.double()
    ref = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + EPS) * w.double()
    normal = ref.abs() >= torch.finfo(y.dtype).tiny
    return ((y.double() - ref).abs() / ref.abs().clamp_min(1e-300))[normal].max().item()


def test_unsupported_device_raises_before_any_kernel():
    x, w = (
        torch.zeros(4, 64, dtype=torch.bfloat16),
        torch.ones(64, dtype=torch.bfloat16),
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="rmsnorm.*CUDA device"):
        rmsnorm_batch_invariant(x, w)
    # A named backend, known or not, raises the class's typed error before any other check.
    for backend in ("cute-dsl", "cudnn", "no-such-backend"):
        with pytest.raises(BatchInvariantUnsupportedError, match='backend="auto"'):
            flashinfer.rmsnorm(x, w, EPS, backend=backend, batch_invariant=True)


# ------------------------------------------------------------------------------------------------ on the device


CASES = [
    pytest.param(torch.bfloat16, 4096, 37, id="bf16-h4096"),
    pytest.param(torch.float16, 5120, 9, id="fp16-h5120"),
    pytest.param(torch.float32, 2048, 5, id="fp32-h2048"),
    pytest.param(torch.bfloat16, 100, 33, id="bf16-h100-4-element-granules"),
]


@needs_device
@pytest.mark.parametrize("dtype, hidden, rows", CASES)
def test_matches_the_exact_reference(dtype, hidden, rows):
    x, w = adversarial(rows, hidden, dtype, 1), weight(hidden, dtype)
    y = bi_rmsnorm(x, w)
    assert same(y, reference(x, w).to(dtype))
    close_to_regular(y, flashinfer.rmsnorm(x, w, EPS))


@needs_device
@pytest.mark.parametrize("dtype, hidden, rows", CASES[:3])
def test_matches_reference(dtype, hidden, rows):
    """Accuracy yardstick: the largest relative error against an FP64 RMSNorm is of the size of the regular kernel's."""
    x, w = adversarial(rows, hidden, dtype, 2), weight(hidden, dtype)
    ours, theirs = (
        max_rel_err(bi_rmsnorm(x, w), x, w),
        max_rel_err(flashinfer.rmsnorm(x, w, EPS), x, w),
    )
    assert ours <= 1.5 * max(theirs, torch.finfo(dtype).eps), (ours, theirs)


@needs_device
def test_an_fp32_out_holds_the_unrounded_y():
    x, w = adversarial(19, 4096, torch.bfloat16, 3), weight(4096, torch.bfloat16)
    out = torch.empty(19, 4096, dtype=torch.float32, device="cuda")
    assert bi_rmsnorm(x, w, out=out) is out
    assert same(out, reference(x, w))


@needs_device
def test_no_rows_launch_nothing():
    y = bi_rmsnorm(
        torch.empty(0, 4096, dtype=torch.bfloat16, device="cuda"),
        weight(4096, torch.bfloat16),
    )
    assert y.shape == (0, 4096)


# ------------------------------------------------------------------------------------------------ R1


@needs_device
def test_determinism_and_graph_replay():
    """Repeated calls give the same bits, and so does a CUDA graph captured on a side stream (the warm-up call, which
    builds the graph, outside the capture), replayed twice over a cleared output."""
    x, w = adversarial(1000, 4096, torch.bfloat16, 4), weight(4096, torch.bfloat16)
    ref = bi_rmsnorm(x, w)
    for _ in range(3):
        assert same(bi_rmsnorm(x, w), ref)
    out = torch.empty_like(x)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bi_rmsnorm(x, w, out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            bi_rmsnorm(x, w, out=out)
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert same(out, ref)


@needs_device
def test_cuda_graph_replays_a_row_count_never_run_eagerly():
    """After one eager call of a layout, a capture at another row count builds and compiles nothing and replays the
    eager bytes of that row count, also once the validated layouts are dropped (the captured graph stays alive)."""
    x, w = adversarial(512, 4096, torch.bfloat16, 5), weight(4096, torch.bfloat16)
    bi_rmsnorm(x[:8], w)
    xs = x[:333].clone()
    ys = torch.empty_like(xs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bi_rmsnorm(xs, w, out=ys)
    cudnn_rmsnorm.clear_layouts()
    gc.collect()
    graph.replay()
    torch.cuda.synchronize()
    assert same(ys, bi_rmsnorm(x[:333], w))


@needs_device
def test_a_new_layout_is_not_built_inside_a_capture(monkeypatch):
    """A layout's graph is built outside CUDA-graph capture: its first call under capture raises (warm it up eagerly),
    and the eager call after it builds the graph and computes the class."""
    monkeypatch.setattr(gemm_base, "_ALLOW_CUDNN_PLAN_BUILD_IN_CAPTURE", False)
    bi_rmsnorm(adversarial(2, 128, torch.bfloat16, 16), weight(128, torch.bfloat16))
    x, w = adversarial(8, 3072, torch.bfloat16, 17), weight(3072, torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with (
        pytest.raises(gemm_base.CudnnPlanBuildInCaptureError, match="RMSNorm"),
        torch.cuda.graph(graph),
    ):
        bi_rmsnorm(x, w)
    assert same(bi_rmsnorm(x, w), reference(x, w).to(torch.bfloat16))


@pytest.mark.gpu_resources(count=2)
@needs_device
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_a_capture_on_the_operands_gpu_is_seen_from_another_gpu(monkeypatch):
    """A capture on the operands' GPU refuses a graph build even while another GPU is current, and the eager call after
    it builds the graph and computes the class. The capture stream is GPU 1's own: ``torch.cuda.graph`` otherwise reuses
    a process-wide stream created on whichever GPU was current at its first use."""
    from flashinfer.norm.batch_invariant.api import ARCHS
    from flashinfer.utils import get_compute_capability

    dev = torch.device("cuda", 1)
    if get_compute_capability(dev) not in ARCHS:
        pytest.skip("requires SM100, SM103 or SM107 on GPU 1")
    monkeypatch.setattr(gemm_base, "_ALLOW_CUDNN_PLAN_BUILD_IN_CAPTURE", False)
    x, w = (
        adversarial(4, 2304, torch.bfloat16, 19).to(dev),
        weight(2304, torch.bfloat16).to(dev),
    )
    with torch.cuda.device(dev):
        bi_rmsnorm(x[:, :64].contiguous(), w[:64].contiguous())  # another layout
        graph = torch.cuda.CUDAGraph()
        with (
            pytest.raises(gemm_base.CudnnPlanBuildInCaptureError, match="RMSNorm"),
            torch.cuda.graph(graph, stream=torch.cuda.Stream(dev)),
            torch.cuda.device(0),
        ):
            bi_rmsnorm(x, w)
    assert same(bi_rmsnorm(x, w), reference(x, w).to(torch.bfloat16))


@needs_device
def test_enable_pdl_is_accepted_and_keeps_the_bits():
    """``enable_pdl`` is accepted and has no effect: the class launches without PDL, so every value gives the same
    bits."""
    x, w = adversarial(77, 4096, torch.bfloat16, 6), weight(4096, torch.bfloat16)
    plain = bi_rmsnorm(x, w, enable_pdl=False)
    for pdl in (True, None):
        assert same(bi_rmsnorm(x, w, enable_pdl=pdl), plain)


@needs_device
def test_concurrent_first_calls_share_one_graph():
    """Threads making the first calls of one graph's layouts at once get one graph instance, the one the process keeps
    (a captured CUDA graph may launch the graph of any of those layouts)."""
    import threading

    hidden = 2816  # no other test builds this graph: the calls below are its first
    x, w = adversarial(8, hidden, torch.bfloat16, 21), weight(hidden, torch.bfloat16)
    barrier, results = threading.Barrier(4), {}

    def first_call(rows):
        barrier.wait()
        results[rows] = bi_rmsnorm(x[:rows].clone(), w)

    threads = [
        threading.Thread(target=first_call, args=(rows,)) for rows in (2, 3, 5, 7)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    graphs = {
        id(call.graph)
        for key, call in cudnn_rmsnorm._LAYOUTS.items()
        if key[0][0][-1] == hidden
    }
    assert len(graphs) == 1, len(graphs)
    kept = [g for spec, g in cudnn_rmsnorm._GRAPHS.items() if spec.hidden == hidden]
    assert graphs == {id(kept[0])} and len(kept) == 1
    for rows, y in results.items():
        assert same(y, reference(x[:rows], w).to(torch.bfloat16)), rows


@needs_device
def test_a_fresh_epsilon_under_a_cuda_default_device():
    """Epsilon stays a host scalar under a CUDA default device, for that call and every later call with the same
    epsilon."""
    x, w = adversarial(3, 128, torch.bfloat16, 18), weight(128, torch.bfloat16)
    eps = 3.25e-6  # no other test uses it: the call below is its first
    with torch.device("cuda"):
        y = flashinfer.rmsnorm(x, w, eps, batch_invariant=True)
    assert same(flashinfer.rmsnorm(x, w, eps, batch_invariant=True), y)
    close_to_regular(y, flashinfer.rmsnorm(x, w, eps))


# ------------------------------------------------------------------------------------------------ R2


@needs_device
def test_batch_invariance():
    """Prefixes of ten lengths, from one row to the whole 8192-row batch, give those rows of the whole batch; the row
    counts span the engine's placements. A row among other rows gives its bits too."""
    x, w = adversarial(8192, 4096, torch.bfloat16, 7), weight(4096, torch.bfloat16)
    full = bi_rmsnorm(x, w)
    for rows in (1, 16, 37, 64, 128, 256, 512, 1000, 2049, 8192):
        assert same(bi_rmsnorm(x[:rows].clone(), w), full[:rows]), rows
    among = torch.cat(
        [
            adversarial(5, 4096, torch.bfloat16, 8),
            x[100:101],
            adversarial(7, 4096, torch.bfloat16, 9),
        ]
    )
    assert same(bi_rmsnorm(among, w)[5], full[100])


@needs_device
def test_permutation_and_subbatch_invariance():
    """Permuting rows permutes the outputs row-wise, and any subset of rows reproduces exactly its rows' outputs."""
    x, w = adversarial(512, 4096, torch.bfloat16, 10), weight(4096, torch.bfloat16)
    full = bi_rmsnorm(x, w)
    perm = torch.randperm(512, generator=torch.Generator().manual_seed(1)).cuda()
    assert same(bi_rmsnorm(x[perm].contiguous(), w), full[perm])
    for k in (1, 2, 4, 8, 16, 37):
        idx = torch.randperm(512, generator=torch.Generator().manual_seed(k))[:k].cuda()
        assert same(bi_rmsnorm(x[idx].contiguous(), w), full[idx]), k


# ------------------------------------------------------------------------------------------------ R3


@needs_device
@pytest.mark.parametrize("hidden", [16384, 32768, 131072])
def test_wide_rows_match_the_exact_model_and_their_prefixes(hidden):
    """Rows the engine may spread over a thread-block cluster (a short launch of wide rows, or a row of more than 65536
    elements): three rows match the exact model, and prefixes of 1, 2, 3 and 16 rows match the 64-row batch."""
    x, w = adversarial(64, hidden, torch.bfloat16, 11), weight(hidden, torch.bfloat16)
    full = bi_rmsnorm(x, w)
    assert same(full[:3], reference(x[:3], w).to(torch.bfloat16))
    for rows in (1, 2, 3, 16):
        assert same(bi_rmsnorm(x[:rows].clone(), w), full[:rows]), rows


# ------------------------------------------------------------------------------------------------ R4


@needs_device
def test_operand_layouts_and_output_and_weight_dtypes_agree():
    """The same rows give the same bits as 2-D rows, as slices of wider rows and as a packed ``[tokens, heads, hidden]``
    view; an FP32 ``out`` rounded to BF16 is the BF16 ``out``; a BF16 weight and its FP32 widening give the same bits."""
    x, w = adversarial(256, 128, torch.bfloat16, 12), weight(128, torch.bfloat16)
    y = bi_rmsnorm(x, w)
    wide = torch.zeros(256, 384, dtype=torch.bfloat16, device="cuda")
    wide[:, 128:256] = x
    assert same(bi_rmsnorm(wide[:, 128:256], w), y)
    assert same(bi_rmsnorm(x.view(32, 8, 128), w).view(256, 128), y)
    out32 = torch.empty(256, 128, dtype=torch.float32, device="cuda")
    assert bi_rmsnorm(x, w, out=out32) is out32
    assert same(out32.to(torch.bfloat16), y)
    assert same(bi_rmsnorm(x, w.float()), y)


# ------------------------------------------------------------------------------------------------ the error contract


@needs_device
def test_lazy_negative_views_raise_cold_and_warm():
    """An operand with the negative bit set has the layout and the storage of the tensor it negates, so it would compute
    with the wrong sign: it raises on a layout's first call and after a warm call of that layout."""
    x, w = adversarial(3, 192, torch.bfloat16, 20), weight(192, torch.bfloat16)
    out = torch.empty_like(x)
    negated = {
        "input": lambda: bi_rmsnorm(torch._neg_view(x), w, out=out),
        "weight": lambda: bi_rmsnorm(x, torch._neg_view(w), out=out),
        "out": lambda: bi_rmsnorm(x, w, out=torch._neg_view(out)),
    }
    with pytest.raises(BatchInvariantUnsupportedError, match="negative bit"):
        negated["input"]()  # the layout's first call
    assert bi_rmsnorm(x, w, out=out) is out
    want = out.clone()
    for name, run in negated.items():
        with pytest.raises(
            BatchInvariantUnsupportedError, match=f"{name} with the negative bit"
        ):
            run()
    assert same(bi_rmsnorm(x, w, out=out), want)


@needs_device
def test_unsupported_inputs_raise_and_nothing_falls_back():
    x, w = adversarial(16, 4096, torch.bfloat16, 15), weight(4096, torch.bfloat16)
    with pytest.raises(BatchInvariantUnsupportedError, match="weight"):
        bi_rmsnorm(x, w[:2048])
    with pytest.raises(BatchInvariantUnsupportedError, match="weight"):
        bi_rmsnorm(x, torch.ones(4096, 2, dtype=torch.bfloat16, device="cuda")[:, 0])
    with pytest.raises(BatchInvariantUnsupportedError, match="dtype"):
        bi_rmsnorm(x.to(torch.float8_e4m3fn), w)
    with pytest.raises(BatchInvariantUnsupportedError, match="rank"):
        bi_rmsnorm(x.view(2, 2, 4, 4096), w)
    with pytest.raises(BatchInvariantUnsupportedError, match="out"):
        bi_rmsnorm(x, w, out=torch.empty(4, 4096, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(BatchInvariantUnsupportedError, match="weight"):
        bi_rmsnorm(x, w.cpu())
    # Addresses the kernel cannot access by its granules, and an output over part of the input, are refused at the call.
    flat = torch.empty(16 * 4096 + 8, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(BatchInvariantUnsupportedError, match="align"):
        bi_rmsnorm(flat[1 : 1 + 16 * 4096].view(16, 4096), w)
    # The per-head view of the query heads of a fused QKV projection: its rows are not at one stride.
    fused = torch.empty(16, 12 * 128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(BatchInvariantUnsupportedError, match="one stride"):
        bi_rmsnorm(fused[:, : 8 * 128].view(16, 8, 128), weight(128, torch.bfloat16))
    with pytest.raises(BatchInvariantUnsupportedError, match="hidden size 0"):
        bi_rmsnorm(x[:, :0], w[:0])
    rows = torch.empty(17, 4096, dtype=torch.bfloat16, device="cuda")
    rows[:16] = x
    with pytest.raises(BatchInvariantUnsupportedError, match="overlap|disjoint"):
        bi_rmsnorm(rows[:16], w, out=rows[1:17])
