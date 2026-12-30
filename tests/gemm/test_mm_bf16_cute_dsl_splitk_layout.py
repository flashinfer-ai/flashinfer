"""Layout validation and TMA stride alignment tests for ``run_splitk_dense``.

Covers ``flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py``:
- Rejects unaligned pure column-major ``a`` (``M % 8 != 0``) and pure row-major
  ``b`` (``N % 8 != 0``) at input validation rather than silently miscomputing
  under TMA 16-byte stride alignment.
- Verifies numerical accuracy across valid row-major and column-major ``a``,
  ``b``, and ``out`` layouts (with/without bias, PDL, split-K, BF16/FP16).
- Verifies degenerate ``M == 1`` / ``N == 1`` views (including ``stride=(1, 1)``,
  arbitrary size-1 strides, and nonzero storage offsets) produce canonical
  swapped views, expected leading dimensions, and numerically correct outputs
  without overwriting adjacent memory.
- Verifies CUDA graph capture and replay for non-default and degenerate layouts.
"""

import pytest
import torch

from flashinfer.utils import get_compute_capability


def _require_splitk():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    cc = get_compute_capability(torch.device("cuda"))
    if cc not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("The cluster split-K kernel requires SM100/SM103/SM107.")
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_arch_supported,
        is_cute_dsl_experimental_available,
    )

    if not is_cute_dsl_experimental_available():
        pytest.skip("nvidia-cutlass-dsl with cutlass.experimental is not available.")
    if not is_cute_dsl_arch_supported(*cc, native_only=True):
        pytest.skip(f"nvidia-cutlass-dsl does not support SM{cc[0]}{cc[1]}.")


def _make_a(m: int, k: int, layout: str, dtype: torch.dtype, gen: torch.Generator):
    ref = torch.randn((m, k), device="cuda", dtype=dtype, generator=gen)
    if layout == "row":
        return ref, ref
    if layout == "col":
        buf = torch.empty((k, m), device="cuda", dtype=dtype)
        buf.copy_(ref.t())
        return ref, buf.t()
    raise ValueError(f"unknown layout {layout}")


def _make_b(k: int, n: int, layout: str, dtype: torch.dtype, gen: torch.Generator):
    w = (
        torch.randn((n, k), device="cuda", dtype=dtype, generator=gen) * 0.05
    ).contiguous()
    ref = w.t()
    if layout == "col":
        return ref, ref
    if layout == "row":
        buf = torch.empty((k, n), device="cuda", dtype=dtype)
        buf.copy_(ref)
        return ref, buf
    raise ValueError(f"unknown layout {layout}")


def _make_out(m: int, n: int, layout: str, dtype: torch.dtype):
    if layout == "row":
        return torch.empty((m, n), device="cuda", dtype=dtype)
    if layout == "col":
        return torch.empty((n, m), device="cuda", dtype=dtype).t()
    raise ValueError(f"unknown layout {layout}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [2, 3, 7, 17, 31])
@pytest.mark.parametrize("use_bias", [False, True])
def test_rejects_unaligned_col_major_a(dtype, m, use_bias):
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    n, k = 256, 512
    gen = torch.Generator(device="cuda").manual_seed(m)
    _, a = _make_a(m, k, "col", dtype, gen)
    _, b = _make_b(k, n, "col", dtype, gen)
    out = _make_out(m, n, "row", dtype)
    bias = (
        torch.randn((n,), device="cuda", dtype=dtype, generator=gen)
        if use_bias
        else None
    )

    with pytest.raises(ValueError, match=r"column-major a requires a 16-byte-aligned"):
        s.run_splitk_dense(a, b, bias, out, False, s.default_tactic(m, n, k))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n", [2, 3, 7, 17, 63])
def test_rejects_unaligned_row_major_b(dtype, n):
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    m, k = 8, 512
    gen = torch.Generator(device="cuda").manual_seed(n)
    _, a = _make_a(m, k, "row", dtype, gen)
    _, b = _make_b(k, n, "row", dtype, gen)
    out = _make_out(m, n, "row", dtype)

    with pytest.raises(ValueError, match=r"row-major b requires a 16-byte-aligned"):
        s.run_splitk_dense(a, b, None, out, False, s.default_tactic(m, n, k))


@pytest.mark.parametrize(
    "m,n,a_layout,b_layout,out_layout,expected_err",
    [
        (3, 64, "col", "col", "row", r"column-major a requires a 16-byte-aligned"),
        (17, 64, "col", "col", "row", r"column-major a requires a 16-byte-aligned"),
        (8, 7, "row", "row", "row", r"row-major b requires a 16-byte-aligned"),
        (8, 64, "row", "col", "col", r"row-major out"),
    ],
)
def test_peer_store_layout_validation(
    m, n, a_layout, b_layout, out_layout, expected_err
):
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    k = 512
    gen = torch.Generator(device="cuda").manual_seed(10 + m + n)
    _, a = _make_a(m, k, a_layout, torch.bfloat16, gen)
    _, b = _make_b(k, n, b_layout, torch.bfloat16, gen)
    out = _make_out(m, n, out_layout, torch.bfloat16)
    peer_bufs = [torch.zeros(4096, dtype=torch.uint8, device="cuda") for _ in range(2)]
    epoch = torch.zeros(1, dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match=expected_err):
        s.run_splitk_dense_peer_store(
            a,
            b,
            out,
            s.default_tactic(m, n, k),
            peer_ptrs=[buf.data_ptr() for buf in peer_bufs],
            epoch_ptr=epoch.data_ptr(),
            slot_bytes=1024,
            rank=0,
            world_size=2,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("a_layout", ["row", "col"])
@pytest.mark.parametrize("b_layout", ["col", "row"])
@pytest.mark.parametrize("out_layout", ["row", "col"])
@pytest.mark.parametrize("use_bias", [False, True])
def test_valid_layout_matrix_correctness(
    dtype, a_layout, b_layout, out_layout, use_bias
):
    """All 8 (a, b, out) layout combinations produce numerically correct results on aligned shapes."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    # Non-tile-aligned N=136 (multiple of 8, not 64/128) and M=24 (multiple of 8)
    # with K=1536 (12 tiles of 128) so split_k=3 exercises DSMEM reduction too.
    m, n, k = 24, 136, 1536
    gen = torch.Generator(device="cuda").manual_seed(100)
    a_ref, a = _make_a(m, k, a_layout, dtype, gen)
    b_ref, b = _make_b(k, n, b_layout, dtype, gen)
    out = _make_out(m, n, out_layout, dtype)
    out.fill_(float("nan"))
    bias = (
        torch.randn((n,), device="cuda", dtype=dtype, generator=gen)
        if use_bias
        else None
    )

    # The internal A loader reads b before the PDL wait: publish inputs first.
    torch.cuda.synchronize()
    tactic = s.SplitKTactic(mma_m=64, mma_n=16, split_k=3, ab_stages=2)
    s.run_splitk_dense(a, b, bias, out, True, tactic)
    torch.cuda.synchronize()

    ref = a_ref.float() @ b_ref.float() + (bias.float() if use_bias else 0.0)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [8, 16, 24, 32])
@pytest.mark.parametrize("mma_m,mma_n,split_k", [(64, 8, 2), (128, 32, 4)])
def test_aligned_col_major_a_across_tactics(m, mma_m, mma_n, split_k):
    """Aligned column-major a works across MMA tile sizes and split-K ranks."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    n, k = 256, 1024
    gen = torch.Generator(device="cuda").manual_seed(200 + m + split_k)
    a_ref, a = _make_a(m, k, "col", torch.bfloat16, gen)
    b_ref, b = _make_b(k, n, "col", torch.bfloat16, gen)
    out = _make_out(m, n, "col", torch.bfloat16)
    out.fill_(float("nan"))

    tactic = s.SplitKTactic(mma_m=mma_m, mma_n=mma_n, split_k=split_k, ab_stages=2)
    s.run_splitk_dense(a, b, None, out, False, tactic)
    torch.cuda.synchronize()

    ref = a_ref.float() @ b_ref.float()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [1, 3, 7, 17, 32])
@pytest.mark.parametrize("n", [1, 3, 7, 17, 64])
@pytest.mark.parametrize("out_layout", ["row", "col"])
def test_unaligned_shapes_with_k_major_operands(m, n, out_layout):
    """Row-major a and column-major b support arbitrary 1 <= M <= 32 and N >= 1."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    k = 512
    gen = torch.Generator(device="cuda").manual_seed(300 + m * 31 + n)
    a_ref, a = _make_a(m, k, "row", torch.bfloat16, gen)
    b_ref, b = _make_b(k, n, "col", torch.bfloat16, gen)
    out = _make_out(m, n, out_layout, torch.bfloat16)
    out.fill_(float("nan"))
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16, generator=gen)

    s.run_splitk_dense(a, b, bias, out, False, s.default_tactic(m, n, k))
    torch.cuda.synchronize()

    ref = a_ref.float() @ b_ref.float() + bias.float()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


_DEGENERATE_CASES = [
    # (m, n, a_kind, b_kind)
    *(
        (1, 1, ak, bk)
        for ak in ("std", "unit_stride", "weird_stride", "zero_stride", "offset")
        for bk in ("std", "unit_stride", "weird_stride", "zero_stride", "offset")
    ),
    *(
        (1, n, ak, "std")
        for n in (7, 64)
        for ak in ("std", "unit_stride", "weird_stride", "zero_stride", "offset")
    ),
    *(
        (m, 1, "std", bk)
        for m in (3, 8)
        for bk in ("std", "unit_stride", "weird_stride", "zero_stride", "offset")
    ),
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m,n,a_kind,b_kind", _DEGENERATE_CASES)
@pytest.mark.parametrize("use_bias", [False, True])
def test_degenerate_m1_n1_strides_and_offsets(dtype, m, n, a_kind, b_kind, use_bias):
    """Degenerate M==1 / N==1 tensors canonicalize to 16-byte-aligned K-major TMA views."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    k = 512
    gen = torch.Generator(device="cuda").manual_seed(400 + m * 17 + n)
    a_ref = torch.randn((m, k), device="cuda", dtype=dtype, generator=gen)
    if a_kind == "std":
        a = a_ref
    elif a_kind == "unit_stride":
        buf = torch.empty((k, 1), device="cuda", dtype=dtype)
        buf.copy_(a_ref.t())
        a = buf.t()
        assert a.stride() == (1, 1)
    elif a_kind == "weird_stride":
        a = a_ref.as_strided((1, k), (3, 1))
    elif a_kind == "zero_stride":
        a = a_ref.as_strided((1, k), (0, 1))
    else:
        padded = torch.zeros((4, k), device="cuda", dtype=dtype)
        padded[2].copy_(a_ref[0])
        a = padded[2:3].as_strided((1, k), (1, 1), padded[2:3].storage_offset())
        assert a.storage_offset() > 0

    b_ref = (torch.randn((n, k), device="cuda", dtype=dtype, generator=gen) * 0.05).t()
    if b_kind == "std":
        b = b_ref
    elif b_kind == "unit_stride":
        buf = torch.empty((k, 1), device="cuda", dtype=dtype)
        buf.copy_(b_ref)
        b = buf
        assert b.stride() == (1, 1)
    elif b_kind == "weird_stride":
        b = b_ref.as_strided((k, 1), (1, 3))
    elif b_kind == "zero_stride":
        b = b_ref.as_strided((k, 1), (1, 0))
    else:
        padded = torch.zeros((4, k), device="cuda", dtype=dtype)
        padded[1].copy_(b_ref[:, 0])
        b = padded[1:2].t().as_strided((k, 1), (1, 1), padded[1:2].storage_offset())
        assert b.storage_offset() > 0

    # Place out inside a canary-guarded buffer (aligned offset >= 16 elements = 32 B)
    # to verify the epilogue does not overwrite neighboring memory on size-1 dims.
    canary = 13.5
    out_backing = torch.full((64 + m * n + 64,), canary, device="cuda", dtype=dtype)
    out_slice = out_backing[64 : 64 + m * n]
    if m == 1 and n == 1:
        out = out_slice.as_strided((1, 1), (3, 7), out_slice.storage_offset())
    elif m == 1:
        out = out_slice.as_strided((1, n), (1, 1), out_slice.storage_offset())
    elif n == 1:
        out = out_slice.as_strided((m, 1), (1, 1), out_slice.storage_offset())
    else:
        out = out_slice.view(m, n)

    bias = (
        torch.randn((n,), device="cuda", dtype=dtype, generator=gen)
        if use_bias
        else None
    )

    # Check swapped views (zero-copy pointer identity, aligned PyTorch outer
    # strides) and explicit expected leading dimensions.
    expected_ld = (2, 1, 2 if m > 1 and n == 1 else 1)
    sw_b, sw_a, sw_out = s._swapped_tensors(a, b, out)
    assert (sw_b.data_ptr(), sw_a.data_ptr(), sw_out.data_ptr()) == (
        b.data_ptr(),
        a.data_ptr(),
        out.data_ptr(),
    )
    ld_b, ld_a, ld_out = s._leading_dims(a, b, out)
    assert (ld_b, ld_a, ld_out) == expected_ld
    for sw, ld in ((sw_b, ld_b), (sw_a, ld_a)):
        for dim in range(sw.ndim):
            if dim != ld:
                assert (sw.stride(dim) * sw.element_size()) % 16 == 0
    assert s._to_cute_swap(a, b, out, bias)[4] == expected_ld

    s.run_splitk_dense(a, b, bias, out, False, s.default_tactic(m, n, k))
    torch.cuda.synchronize()

    ref = a_ref.float() @ b_ref.float() + (bias.float() if use_bias else 0.0)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    assert torch.equal(
        out_backing[:64], torch.full((64,), canary, device="cuda", dtype=dtype)
    )
    assert torch.equal(
        out_backing[64 + m * n :], torch.full((64,), canary, device="cuda", dtype=dtype)
    )


def test_detect_leading_dim_prefers_non_degenerate_axis():
    """Directly verify _detect_leading_dim on ambiguous size-1 stride-1 tensors."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    buf = torch.empty((512,), device="cuda", dtype=torch.bfloat16)
    assert s._detect_leading_dim(buf.as_strided((1, 1, 512), (512, 1, 1))) == 2
    assert s._detect_leading_dim(buf.as_strided((1, 512, 1), (512, 1, 1))) == 1
    assert s._detect_leading_dim(buf.as_strided((1, 1, 1), (1, 1, 1))) == 1
    with pytest.raises(ValueError, match="no stride-1 dimension"):
        s._detect_leading_dim(buf.as_strided((1, 4, 4), (32, 8, 2)))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_bias", [False, True])
def test_degenerate_n1_multirank_splitk(dtype, use_bias):
    """Degenerate N=1 stride=(1, 1) row-major b runs multi-rank DSMEM split-K."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    m, n, k = 3, 1, 1536
    gen = torch.Generator(device="cuda").manual_seed(450)
    a = torch.randn((m, k), device="cuda", dtype=dtype, generator=gen)
    b = torch.randn((k, n), device="cuda", dtype=dtype, generator=gen) * 0.05
    assert b.stride() == (1, 1)
    out = torch.empty((m, n), device="cuda", dtype=dtype)
    assert out.stride() == (1, 1)
    out.fill_(float("nan"))
    bias = (
        torch.randn((n,), device="cuda", dtype=dtype, generator=gen)
        if use_bias
        else None
    )

    assert s._leading_dims(a, b, out) == (2, 1, 2)
    tactic = s.SplitKTactic(mma_m=64, mma_n=8, split_k=3, ab_stages=2)
    s.run_splitk_dense(a, b, bias, out, False, tactic)
    torch.cuda.synchronize()

    ref = a.float() @ b.float() + (bias.float() if use_bias else 0.0)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "m,a_layout,b_layout,a_unit_stride",
    [
        (8, "col", "row", False),
        (1, "col", "col", True),
    ],
)
def test_peer_store_accepts_aligned_and_singleton_layouts(
    m, a_layout, b_layout, a_unit_stride
):
    """Peer store works with aligned col-major a, row-major b, and M=1 stride=(1, 1)."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    n, k = 64, 512
    gen = torch.Generator(device="cuda").manual_seed(500 + m)
    a_ref, a = _make_a(m, k, a_layout, torch.bfloat16, gen)
    if a_unit_stride:
        assert a.stride() == (1, 1)
    b_ref, b = _make_b(k, n, b_layout, torch.bfloat16, gen)
    ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    tactic = s.default_tactic(m, n, k)
    # Publish async input copies before launching with PDL enabled.
    torch.cuda.synchronize()
    s.run_splitk_dense(a, b, None, ref, True, tactic)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        ref.float(), a_ref.float() @ b_ref.float(), rtol=2e-2, atol=2e-2
    )

    world_size, rank = 2, 1
    canary = 0xA5
    slot_bytes = m * n * 2 + 64
    start = rank * slot_bytes
    dest = slice(start, start + m * n * 2)
    buffers = []
    for _ in range(world_size):
        buf = torch.full(
            (2 * world_size * slot_bytes,), canary, dtype=torch.uint8, device="cuda"
        )
        buf[dest].zero_()
        buffers.append(buf)
    epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
    if m == 1:
        out = torch.full((n, m), 1, dtype=torch.bfloat16, device="cuda").t()
        assert out.stride() == (1, 1)
    else:
        out = torch.full_like(ref, 1)
    s.run_splitk_dense_peer_store(
        a,
        b,
        out,
        tactic,
        peer_ptrs=[buf.data_ptr() for buf in buffers],
        epoch_ptr=epoch.data_ptr(),
        slot_bytes=slot_bytes,
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.synchronize()

    # out is untouched; peer buffers hold canonicalized ref at rank's slot and
    # keep the canary untouched everywhere else.
    torch.testing.assert_close(out, torch.full_like(ref, 1), rtol=0, atol=0)
    bits = ref.view(torch.int32)
    expected_slot = torch.where(bits == 0, torch.full_like(bits, 0x8000), bits).view(
        torch.uint8
    )
    expected = torch.full(
        (2 * world_size * slot_bytes,), canary, dtype=torch.uint8, device="cuda"
    )
    expected[dest] = expected_slot.flatten()
    for buf in buffers:
        torch.testing.assert_close(buf, expected, rtol=0, atol=0)


def test_cuda_graph_replay_non_default_and_degenerate_layouts():
    """CUDA graph capture/replay stays valid across aligned col-A/row-B and M=1/N=1."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    gen = torch.Generator(device="cuda").manual_seed(600)

    # Case 1: aligned col-major a, row-major b, col-major out, bias, split_k=3.
    m1, n1, k1 = 8, 136, 1536
    a1_ref, a1 = _make_a(m1, k1, "col", torch.bfloat16, gen)
    b1_ref, b1 = _make_b(k1, n1, "row", torch.bfloat16, gen)
    out1 = _make_out(m1, n1, "col", torch.bfloat16)
    bias1 = torch.randn((n1,), device="cuda", dtype=torch.bfloat16, generator=gen)
    tactic1 = s.SplitKTactic(mma_m=64, mma_n=8, split_k=3, ab_stages=2)

    # Case 2: degenerate M=1 (stride (1, 1)) and N=1 (stride (1, 1)) with split_k=3.
    k2 = 1536
    a2_buf = torch.randn((k2, 1), device="cuda", dtype=torch.bfloat16, generator=gen)
    a2 = a2_buf.t()
    b2 = torch.randn((k2, 1), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.05
    out2 = torch.empty((1, 1), device="cuda", dtype=torch.bfloat16)
    tactic2 = s.SplitKTactic(mma_m=64, mma_n=8, split_k=3, ab_stages=2)

    # Publish inputs before PDL warm-up and CUDA graph capture.
    torch.cuda.synchronize()
    s.run_splitk_dense(a1, b1, bias1, out1, True, tactic1)
    s.run_splitk_dense(a2, b2, None, out2, False, tactic2)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        s.run_splitk_dense(a1, b1, bias1, out1, True, tactic1)
        s.run_splitk_dense(a2, b2, None, out2, False, tactic2)

    for _ in range(3):
        new_a1 = torch.randn(
            (m1, k1), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        a1.copy_(new_a1)
        new_a2 = torch.randn(
            (1, k2), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        a2.copy_(new_a2)
        out1.fill_(float("nan"))
        out2.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize()

        ref1 = new_a1.float() @ b1_ref.float() + bias1.float()
        ref2 = new_a2.float() @ b2.float()
        torch.testing.assert_close(out1.float(), ref1, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out2.float(), ref2, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [1, 3, 7, 17, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_long_k_col_major_a_reproducer(m, dtype):
    """Long-K split-K reproducer: aligned/M=1 col-major a pass; unaligned M reject."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    n, k = 256, 8192
    gen = torch.Generator(device="cuda").manual_seed(700 + m)
    a_ref, a = _make_a(m, k, "col", dtype, gen)
    b_ref, b = _make_b(k, n, "col", dtype, gen)
    out = _make_out(m, n, "row", dtype)
    tactic = s.default_tactic(m, n, k)

    if m > 1 and m % 8 != 0:
        with pytest.raises(
            ValueError, match=r"column-major a requires a 16-byte-aligned"
        ):
            s.run_splitk_dense(a, b, None, out, False, tactic)
        return

    s.run_splitk_dense(a, b, None, out, False, tactic)
    torch.cuda.synchronize()
    ref = a_ref.float() @ b_ref.float()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "m,n,k,mma_m,mma_n,split_k,ab_stages",
    [
        (8, 8, 128, 128, 32, 1, 1),
        (24, 72, 512, 128, 32, 4, 2),
    ],
)
def test_partial_tile_one_stage_and_nan_guarded_inputs(
    dtype, m, n, k, mma_m, mma_n, split_k, ab_stages
):
    """Partial MMA tiles and K=128 (ab_stages=1) with NaN-guarded buffers and nonzero offsets."""
    _require_splitk()
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s

    pad = 128  # 256 B (32-byte aligned storage offset)
    gen = torch.Generator(device="cuda").manual_seed(800 + m + n + k)

    a_ref = torch.randn((m, k), device="cuda", dtype=dtype, generator=gen)
    a_bak = torch.full((pad + m * k + pad,), float("nan"), device="cuda", dtype=dtype)
    a_col = a_bak[pad : pad + m * k].view(k, m)
    a_col.copy_(a_ref.t())
    a = a_col.t()

    b_ref = (torch.randn((n, k), device="cuda", dtype=dtype, generator=gen) * 0.05).t()
    b_bak = torch.full((pad + k * n + pad,), float("nan"), device="cuda", dtype=dtype)
    b = b_bak[pad : pad + k * n].view(k, n)
    b.copy_(b_ref)

    out_canary = 13.5
    out_bak = torch.full((pad + m * n + pad,), out_canary, device="cuda", dtype=dtype)
    out = out_bak[pad : pad + m * n].view(n, m).t()
    out.fill_(float("nan"))

    bias_ref = torch.randn((n,), device="cuda", dtype=dtype, generator=gen)
    bias_bak = torch.full((pad + n + pad,), float("nan"), device="cuda", dtype=dtype)
    bias = bias_bak[pad : pad + n]
    bias.copy_(bias_ref)

    tactic = s.SplitKTactic(
        mma_m=mma_m, mma_n=mma_n, split_k=split_k, ab_stages=ab_stages
    )
    s.run_splitk_dense(a, b, bias, out, False, tactic)
    torch.cuda.synchronize()

    ref = a_ref.float() @ b_ref.float() + bias_ref.float()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    expected_guard = torch.full((pad,), out_canary, device="cuda", dtype=dtype)
    assert torch.equal(out_bak[:pad], expected_guard)
    assert torch.equal(out_bak[pad + m * n :], expected_guard)


@pytest.mark.parametrize("m,n", [(1, 1), (3, 1), (1, 7)])
def test_mm_bf16_cute_dsl_degenerate_n1_m1(m, n):
    """Public mm_bf16(backend='cute-dsl') handles degenerate stride=(1, 1) M=1/N=1 views."""
    _require_splitk()
    from flashinfer.gemm import mm_bf16

    k = 512
    gen = torch.Generator(device="cuda").manual_seed(900 + m * 13 + n)
    a_ref, a = _make_a(m, k, "col" if m == 1 else "row", torch.bfloat16, gen)
    b_ref, b = _make_b(k, n, "row" if n == 1 else "col", torch.bfloat16, gen)
    if m == 1:
        assert a.stride() == (1, 1)
    if n == 1:
        assert b.stride() == (1, 1)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16, generator=gen)

    out = mm_bf16(a, b, bias=bias, backend="cute-dsl")
    torch.cuda.synchronize()

    ref = a_ref.float() @ b_ref.float() + bias.float()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    pytest.main([__file__])
