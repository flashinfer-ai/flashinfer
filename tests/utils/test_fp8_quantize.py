import dataclasses
import gc

import pytest
import torch

from flashinfer import (
    mxfp8_grouped_quantize,
    mxfp8_quantize,
    SfLayout,
    silu_and_mul,
    silu_and_mul_mxfp8_experts_quantize,
)
from flashinfer.utils import get_compute_capability
from tests.utils_fp8 import (
    assert_mxfp8_quantize_exact as _assert_mxfp8_quantize_exact,
    mxfp8_quantize_reference,
)


def is_cute_dsl_available():
    """Check if CuTe-DSL is available."""
    try:
        from flashinfer.cute_dsl import is_cute_dsl_available as _is_available

        if not _is_available():
            return False
        import torch as _torch

        if _torch.cuda.is_available():
            from flashinfer.cute_dsl.utils import is_cute_dsl_arch_supported

            return is_cute_dsl_arch_supported(*_torch.cuda.get_device_capability(0))
        return True
    except ImportError:
        return False


def is_cutile_available():
    """Check if the cuTile backend is available for grouped MXFP8 quantization."""
    try:
        from flashinfer.cutile import is_cuda_tile_available

        return is_cuda_tile_available()
    except ImportError:
        return False


def is_cake_grouped_mxfp8_available(dtype):
    """Check whether a generated Cake profile is installed for this GPU."""
    if not torch.cuda.is_available():
        return False
    try:
        from flashinfer.quantization.fp8_quantization import (
            is_cake_grouped_mxfp8_quantize_available,
        )

        return is_cake_grouped_mxfp8_quantize_available(
            dtype, torch.device("cuda", torch.cuda.current_device())
        )
    except (ImportError, RuntimeError):
        return False


def _is_mxfp8_supported(device: torch.device) -> bool:
    """Check if MXFP8 quantization is supported on this device.

    The public ``mxfp8_quantize`` and ``mxfp8_grouped_quantize`` APIs gate on
    "SM100 or newer" (the grouped wrapper raises for ``major < 10``), so use a
    forward-compatible minimum-compute-capability check.
    """
    return get_compute_capability(device)[0] >= 10


def _skip_unless_grouped_backend(backend: str, dtype=torch.bfloat16) -> None:
    """Skip when ``mxfp8_grouped_quantize`` cannot run ``backend`` on this machine."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 grouped quantization requires compute capability >= 10")
    if backend == "cutile" and not is_cutile_available():
        pytest.skip("cuda.tile is not available")
    if backend == "cake" and not is_cake_grouped_mxfp8_available(dtype):
        pytest.skip(
            f"a generated Cake grouped MXFP8 profile for {dtype} is not installed"
        )


def _unswizzle_mxfp8_scales_128x4(
    sf: torch.Tensor,
    row: int,
    col: int,
) -> torch.Tensor:
    scale_vec_size = 32
    factor = scale_vec_size * 4
    num_m_tiles = (row + 128 - 1) // 128
    num_k_tiles = (col + factor - 1) // factor
    sf_reshaped = sf.view(num_m_tiles, num_k_tiles, 32, 4, 4)
    sf_unswizzled = sf_reshaped.transpose(1, 3)
    sf_unswizzled = sf_unswizzled.reshape(num_m_tiles * 32 * 4, num_k_tiles * 4)
    return sf_unswizzled[:row, : (col // scale_vec_size)].contiguous()


@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
@pytest.mark.parametrize("device", ["cuda", "cpu"])
@pytest.mark.parametrize("is_sf_swizzled_layout", [False, True])
@torch.inference_mode()
def test_mxfp8_preserves_min_scale_blocks(
    backend: str,
    device: str,
    is_sf_swizzled_layout: bool,
) -> None:
    if not torch.cuda.is_available() or not _is_mxfp8_supported(torch.device("cuda")):
        pytest.skip("MXFP8 quantization requires SM100 or newer")
    if backend == "cute-dsl":
        if device == "cpu":
            pytest.skip("CuTe-DSL only supports CUDA")
        if not is_cute_dsl_available():
            pytest.skip("CuTe-DSL is not available")

    values: torch.Tensor = torch.tensor(
        [20, -20, 448, 896, 0.5, -0.5, 640, 0],
        dtype=torch.float64,
        device=device,
    ) * (2.0**-127)
    x: torch.Tensor = (
        values.to(torch.bfloat16 if device == "cuda" else torch.float32)
        .repeat_interleave(32)
        .repeat((32, 1))
    )
    torch.testing.assert_close(
        actual=x[0, ::32].double(), expected=values, rtol=0, atol=0
    )

    quantized, scales = mxfp8_quantize(
        input=x, backend=backend, is_sf_swizzled_layout=is_sf_swizzled_layout
    )
    linear_scales: torch.Tensor = (
        _unswizzle_mxfp8_scales_128x4(sf=scales, row=x.shape[0], col=x.shape[1])
        if is_sf_swizzled_layout
        else scales.reshape((x.shape[0], -1))
    )
    expected_scales: torch.Tensor = torch.tensor(
        [0, 0, 0, 1, 0, 0, 1, 0], dtype=torch.uint8, device=device
    ).expand_as(linear_scales)
    torch.testing.assert_close(
        actual=linear_scales, expected=expected_scales, rtol=0, atol=0
    )

    decoded: torch.Tensor = quantized.view(torch.float8_e4m3fn).double() * torch.exp2(
        linear_scales.double() - 127
    ).repeat_interleave(repeats=32, dim=1)
    torch.testing.assert_close(actual=decoded, expected=x.double(), rtol=0, atol=0)
    _assert_mxfp8_quantize_exact(
        a=x,
        a_fp8=quantized,
        a_sf=scales,
        is_sf_swizzled_layout=is_sf_swizzled_layout,
    )


@pytest.mark.parametrize("m", [1, 3, 16, 64, 1024])
@pytest.mark.parametrize("k", [128, 1024, 8192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("device", ["cuda", "cpu"])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_torch(m, k, dtype, is_sf_swizzled_layout, device, backend):
    if device == "cuda" and not (
        _is_mxfp8_supported(torch.device(device))
        or get_compute_capability(torch.device(device))[0] == 8
    ):
        pytest.skip("mxfp8 quantization requires SM8x or SM100+")

    # Skip cute-dsl backend for CPU or if not available
    if backend == "cute-dsl":
        if device == "cpu":
            pytest.skip("cute-dsl backend only supports CUDA")
        if not is_cute_dsl_available():
            pytest.skip("CuTe-DSL is not available")

    if dtype == torch.float32 and backend == "cuda" and device == "cuda":
        pytest.skip("fp32 input is only supported by the cute-dsl backend")

    a = 16 * torch.randn([m, k], dtype=dtype).to(device).contiguous()

    if device == "cpu":
        a = a.float()

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, backend=backend)

    _assert_mxfp8_quantize_exact(
        a,
        a_fp8,
        a_sf,
        is_sf_swizzled_layout=is_sf_swizzled_layout,
    )

    if device == "cuda":
        torch.cuda.synchronize()


@pytest.mark.parametrize("m", [1, 3, 127, 1024, 8192])
@pytest.mark.parametrize(
    "k,alignment",
    [(2880, 128), (2880, 256), (96, 128), (32, 256), (1056, 1024), (4064, 4096)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_mxfp8_quantize_cute_dsl_linear_pads_in_kernel(
    m, k, alignment, dtype, enable_pdl
):
    """The linear layout zero-fills the padded columns and scales in the kernel.

    The result must equal quantizing an explicitly zero-padded input, byte for byte,
    including the padding. The output buffers are allocated uninitialized, so the
    allocator is first handed a block full of 0xFF of the same size: padding that
    the kernel does not write shows up as nonzero bytes.
    """
    device = torch.device("cuda")
    if not _is_mxfp8_supported(device):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")
    if not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    padded_k = (k + alignment - 1) // alignment * alignment
    a = 16 * torch.randn([m, k], dtype=dtype, device=device)
    a_padded = torch.nn.functional.pad(a, (0, padded_k - k))

    want_fp8, want_sf = mxfp8_quantize(
        a_padded, False, alignment=32, enable_pdl=enable_pdl, backend="cute-dsl"
    )

    poison = torch.full((m, padded_k), 0xFF, dtype=torch.uint8, device=device)
    poison_sf = torch.full(
        (m * padded_k // 32,), 0xFF, dtype=torch.uint8, device=device
    )
    del poison, poison_sf
    got_fp8, got_sf = mxfp8_quantize(
        a, False, alignment=alignment, enable_pdl=enable_pdl, backend="cute-dsl"
    )
    torch.cuda.synchronize()

    assert got_fp8.shape == (m, padded_k)
    assert got_sf.shape == want_sf.shape
    assert torch.equal(got_fp8.view(torch.uint8), want_fp8.view(torch.uint8))
    assert torch.equal(got_sf, want_sf)
    assert not got_fp8[:, k:].view(torch.uint8).any()
    assert not got_sf.view(m, -1)[:, k // 32 :].any()


@pytest.mark.parametrize("sf_layout", [SfLayout.layout_linear, SfLayout.layout_128x4])
def test_mxfp8_quantize_empty(sf_layout):
    if not torch.cuda.is_available() or not _is_mxfp8_supported(torch.device("cuda")):
        pytest.skip("MXFP8 quantization requires SM100 or newer")
    x = torch.empty((0, 512), dtype=torch.bfloat16, device="cuda")
    q, sf = mxfp8_quantize(x, sf_swizzle_layout=sf_layout)
    assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
    assert sf.numel() == 0 and sf.dtype == torch.uint8
    with pytest.raises(NotImplementedError, match="fp16/bf16"):
        mxfp8_quantize(x.float(), sf_swizzle_layout=sf_layout)
    # A rejected zero-grid launch must not surface in the next CUDA operation.
    probe = torch.ones(16, device="cuda")
    torch.testing.assert_close(probe + 1, torch.full_like(probe, 2))
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "shape,sf_layout",
    [
        ((0, 128), SfLayout.layout_128x4),
        ((0, 96), SfLayout.layout_8x4),
        ((2, 0, 96), SfLayout.layout_linear),
    ],
)
def test_mxfp8_quantize_cute_dsl_empty(shape, sf_layout):
    if not torch.cuda.is_available() or not _is_mxfp8_supported(torch.device("cuda")):
        pytest.skip("MXFP8 quantization requires SM100 or newer")
    if not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    x = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    q, sf = mxfp8_quantize(
        x, backend="cute-dsl", alignment=128, sf_swizzle_layout=sf_layout
    )
    assert q.shape == (0, 128) and q.dtype == torch.float8_e4m3fn
    assert sf.shape == (0,) and sf.dtype == torch.uint8
    assert q.device == sf.device == x.device
    torch.cuda.synchronize()


def _mxfp8_grouped_test_input(batch_shape, dtype, init_data):
    if init_data == "random":
        return (torch.randn(batch_shape, dtype=torch.float32, device="cuda") * 16).to(
            dtype
        )
    elif init_data == "boundaries":
        assert dtype == torch.bfloat16
        # Build on CPU so input construction itself preserves subnormals and -0.
        tiny = torch.finfo(dtype).tiny
        threshold = torch.tensor(448.0 * 2.0**-127, dtype=dtype)
        maxima = torch.tensor(
            [0.0, 2.0**-133, tiny, 2.0**-118, 448 * tiny, torch.finfo(dtype).max],
            dtype=dtype,
        )
        maxima = torch.cat(
            (
                maxima,
                torch.stack(
                    (
                        torch.nextafter(threshold, torch.tensor(0.0, dtype=dtype)),
                        threshold,
                        torch.nextafter(
                            threshold, torch.tensor(torch.inf, dtype=dtype)
                        ),
                    )
                ),
            )
        )
        blocks = maxima[:, None].expand(-1, 32).clone()
        blocks[:, 1::2] = -blocks[:, 1::2]
        # Test tiny nonzero payloads inside blocks with a nonzero scale byte.
        blocks[3:5, 2:6] = torch.tensor(
            [2.0**-127, -(2.0**-127), 2.0**-133, -(2.0**-133)], dtype=dtype
        )
        blocks[:, 6] = 0.0
        blocks[:, 7] = -0.0
        num_blocks = batch_shape[0] * batch_shape[1] * batch_shape[2] // 32
        return (
            blocks[torch.arange(num_blocks) % blocks.shape[0]]
            .reshape(batch_shape)
            .cuda()
        )
    else:
        raise ValueError(f"Unsupported grouped MXFP8 input pattern: {init_data}")


@pytest.mark.parametrize("batch_shape", [(1, 120, 64), (2, 128, 128), (3, 256, 160)])
@pytest.mark.parametrize(
    "dtype,init_data",
    [
        (torch.float16, "random"),
        (torch.bfloat16, "random"),
        (torch.bfloat16, "boundaries"),
    ],
)
@pytest.mark.parametrize("backend", ["cuda", "cutile"])
@torch.inference_mode()
def test_mxfp8_grouped_quantize(batch_shape, dtype, init_data, backend):
    _skip_unless_grouped_backend(backend)

    torch.manual_seed(0)
    b, m, k = batch_shape
    x = _mxfp8_grouped_test_input(batch_shape, dtype, init_data)
    x = x.contiguous()
    mask = torch.randint(low=1, high=m + 1, size=(b,), dtype=torch.int32, device="cuda")
    if init_data == "boundaries":
        mask[0] = m

    out, out_scale = mxfp8_grouped_quantize(x, mask, backend=backend)
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)

    padded_m = (m + 127) // 128 * 128
    padded_k = (k + 127) // 128 * 128
    assert out.shape == (b, m, padded_k)
    assert out.dtype == torch.float8_e4m3fn
    assert out_scale.shape == (b, padded_m // 128, padded_k // 128, 32, 4, 4)
    assert out_scale.dtype == torch.uint8

    for i in range(b):
        mask_i = int(mask[i].item())
        single_out, single_scale = mxfp8_quantize_reference(
            x[i],
            alignment=128,
            sf_swizzle_layout=SfLayout.layout_128x4,
        )
        torch.testing.assert_close(
            out[i, :mask_i].contiguous().view(torch.uint8),
            single_out[:mask_i].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )

        scale_ref = _unswizzle_mxfp8_scales_128x4(single_scale, m, padded_k)
        scale_ans = _unswizzle_mxfp8_scales_128x4(out_scale[i], m, padded_k)
        torch.testing.assert_close(
            scale_ans[:mask_i],
            scale_ref[:mask_i],
            rtol=0,
            atol=0,
        )

    torch.cuda.synchronize()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("backend", ["cuda", "cutile"])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_empty_group(dtype, backend):
    """A zero-token group (mask=0) must not corrupt its non-empty neighbors."""
    _skip_unless_grouped_backend(backend)

    torch.manual_seed(0)
    b, m, k = 4, 160, 256
    x = (torch.randn((b, m, k), dtype=torch.float32, device="cuda") * 16).to(dtype)
    x = x.contiguous()
    # Groups 0 and 2 are empty; groups 1 and 3 are full.
    mask = torch.tensor([0, m, 0, m], dtype=torch.int32, device="cuda")

    # Must not raise even with empty groups interleaved.
    out, out_scale = mxfp8_grouped_quantize(x, mask, backend=backend)
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)

    padded_m = (m + 127) // 128 * 128
    padded_k = (k + 127) // 128 * 128
    assert out.shape == (b, m, padded_k)
    assert out_scale.shape == (b, padded_m // 128, padded_k // 128, 32, 4, 4)

    for i in range(b):
        mask_i = int(mask[i].item())
        if mask_i == 0:
            continue
        single_out, single_scale = mxfp8_quantize_reference(
            x[i],
            alignment=128,
            sf_swizzle_layout=SfLayout.layout_128x4,
        )
        torch.testing.assert_close(
            out[i, :mask_i].contiguous().view(torch.uint8),
            single_out[:mask_i].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        scale_ref = _unswizzle_mxfp8_scales_128x4(single_scale, m, padded_k)
        scale_ans = _unswizzle_mxfp8_scales_128x4(out_scale[i], m, padded_k)
        torch.testing.assert_close(
            scale_ans[:mask_i],
            scale_ref[:mask_i],
            rtol=0,
            atol=0,
        )

    torch.cuda.synchronize()


# Regression for int32 element-offset overflow. Top groups start past 2**31
# elements, so input and output base offsets require int64 indexing.
# K and M are 128-aligned, avoiding a padded-input copy.
_OVERFLOW_B = 64
_OVERFLOW_M = 2176
_OVERFLOW_K = 16384
_OVERFLOW_DTYPE = torch.bfloat16
assert _OVERFLOW_M % 128 == 0 and _OVERFLOW_K % 128 == 0
assert (_OVERFLOW_B - 1) * _OVERFLOW_M * _OVERFLOW_K > 2**31


def _skip_if_low_vram_for_grouped_overflow():
    """Skip when free VRAM cannot hold the grouped overflow buffers."""
    elems = _OVERFLOW_B * _OVERFLOW_M * _OVERFLOW_K
    scale_bytes = _OVERFLOW_B * _OVERFLOW_M * (_OVERFLOW_K // 32)
    # bf16 input + fp8 output + uint8 scales.
    need = elems * 3 + scale_bytes
    # Drop cached blocks so mem_get_info sees driver-level free memory.
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < int(need * 1.2):
        pytest.skip(
            f"Requires ~{need / 1024**3:.1f}GB free VRAM, "
            f"only {free / 1024**3:.1f}GB available"
        )


@pytest.mark.parametrize("backend", ["cuda", "cutile", "cake"])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_int32_offset_overflow(backend):
    """Grouped MXFP8 quantize must handle group bases above 2**31 elements."""
    _skip_unless_grouped_backend(backend, _OVERFLOW_DTYPE)
    _skip_if_low_vram_for_grouped_overflow()

    torch.manual_seed(0)
    b, m, k = _OVERFLOW_B, _OVERFLOW_M, _OVERFLOW_K
    padded_k = k  # K is 128-aligned.
    x = torch.randn((b, m, k), dtype=_OVERFLOW_DTYPE, device="cuda")
    x.mul_(16.0)
    # Full masks make the overflowing groups write output.
    mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    out, _out_scale = mxfp8_grouped_quantize(x, mask, backend=backend)
    out = out.permute(2, 0, 1)  # -> [b, m, padded_k]
    torch.cuda.synchronize()  # Surface async illegal-address errors.
    assert out.shape == (b, m, padded_k)

    # Check a control row, the first overflowing group, and the last row.
    group_stride = m * padded_k
    first_overflow_group = (2**31 + group_stride - 1) // group_stride
    assert first_overflow_group < b
    candidate_rows = sorted(
        {
            0,
            first_overflow_group * m,
            first_overflow_group * m + 1,
            b * m - 1,
        }
    )
    for global_row in candidate_rows:
        g, local = divmod(global_row, m)
        # A single-row reference is enough because quantization is row-local.
        single_out, _single_scale = mxfp8_quantize_reference(
            x[g, local : local + 1],
            alignment=128,
            sf_swizzle_layout=SfLayout.layout_128x4,
        )
        torch.testing.assert_close(
            out[g, local : local + 1].contiguous().view(torch.uint8),
            single_out.contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )

    torch.cuda.synchronize()


@pytest.mark.parametrize("batch_shape", [(2, 128, 256), (3, 256, 128)])
@pytest.mark.parametrize("backend", ["cuda", "cutile"])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_cuda_graph(batch_shape, backend):
    """Grouped MXFP8 quantize must be CUDA-graph capturable and replay correctly."""
    _skip_unless_grouped_backend(backend)

    torch.manual_seed(0)
    b, m, _ = batch_shape
    x = torch.randn(batch_shape, dtype=torch.bfloat16, device="cuda")
    mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    # Eager warmup: triggers the JIT compile so the first launch does not happen
    # mid-capture. The cuTile prefix scratch buffer is allocated per call from
    # the stream-ordered caching allocator, so there is no buffer to prepopulate.
    out_eager, sf_eager = mxfp8_grouped_quantize(x, mask, backend=backend)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph, sf_graph = mxfp8_grouped_quantize(x, mask, backend=backend)

    g.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(
        out_graph.contiguous().view(torch.uint8),
        out_eager.contiguous().view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(sf_graph, sf_eager, rtol=0, atol=0)


@pytest.mark.parametrize("batch_shape", [(2, 128, 256), (3, 256, 128)])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_cuda_graph_pool_reuse(batch_shape):
    """Replay a captured graph many times with interleaved allocator churn.

    The per-call ``tile_offsets`` scratch is allocated and freed inside the
    capture region, so it returns to the graph private pool during capture.
    This stresses graph-pool isolation: the recorded prefix table must stay
    reserved across replays even when unrelated allocations and frees happen in
    between.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 grouped quantization requires compute capability >= 10")
    if not is_cutile_available():
        pytest.skip("cuda.tile is not available")

    from flashinfer.quantization.kernels.cutile.mxfp8_grouped_quantize_cutile import (
        MAX_GROUPS_FUSED,
    )

    torch.manual_seed(0)
    b, m, _ = batch_shape
    x = torch.randn(batch_shape, dtype=torch.bfloat16, device="cuda")
    mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    # Eager reference. Also triggers the cuTile JIT compile before capture.
    out_eager, sf_eager = mxfp8_grouped_quantize(x, mask)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph, sf_graph = mxfp8_grouped_quantize(x, mask)

    scratch_numel = MAX_GROUPS_FUSED + 1
    for _ in range(8):
        # Churn the caching allocator with same-sized blocks as the prefix
        # scratch (the most likely candidates to grab a non-isolated address)
        # plus a large block, writing a sentinel so any reuse would corrupt the
        # next replay rather than silently match.
        churn = [
            torch.full((scratch_numel,), -1, dtype=torch.int32, device="cuda")
            for _ in range(32)
        ]
        churn.append(torch.full((1 << 22,), -1, dtype=torch.int32, device="cuda"))
        del churn

        g.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(
            out_graph.contiguous().view(torch.uint8),
            out_eager.contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(sf_graph, sf_eager, rtol=0, atol=0)


@torch.inference_mode()
def test_mxfp8_grouped_quantize_concurrent_streams():
    """Two streams on one device must not share prefix-schedule scratch.

    The op allocates its ``tile_offsets`` prefix table per call. This test
    guards against regressing to a per-device cached buffer, which would be
    shared across streams and race: one launch prefix table could overwrite the
    other between the build kernel and the persistent read (see
    flashinfer-ai/flashinfer#3618).
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 grouped quantization requires compute capability >= 10")
    if not is_cutile_available():
        pytest.skip("cuda.tile is not available")

    torch.manual_seed(0)
    dtype = torch.bfloat16

    # Distinct group counts, shapes, and masks so a prefix table built by one
    # stream would mis-tile the other stream output.
    shape_a, mask_vals_a = (3, 256, 256), [256, 128, 200]
    shape_b, mask_vals_b = (5, 128, 512), [128, 64, 96, 32, 100]
    x_a = torch.randn(shape_a, dtype=dtype, device="cuda")
    x_b = torch.randn(shape_b, dtype=dtype, device="cuda")
    mask_a = torch.tensor(mask_vals_a, dtype=torch.int32, device="cuda")
    mask_b = torch.tensor(mask_vals_b, dtype=torch.int32, device="cuda")

    def valid_views(q, sf, masks, m, k):
        padded_k = (k + 127) // 128 * 128
        q_groups = q.permute(2, 0, 1)
        sf_groups = sf.permute(5, 2, 4, 0, 1, 3)
        q_valid = []
        sf_valid = []
        for i, mask_i in enumerate(masks):
            q_valid.append(q_groups[i, :mask_i].contiguous().view(torch.uint8))
            sf_un = _unswizzle_mxfp8_scales_128x4(sf_groups[i], m, padded_k)
            sf_valid.append(sf_un[:mask_i].contiguous())
        return q_valid, sf_valid

    # Per-stream eager references. Also triggers the cuTile JIT compile so the
    # concurrent loop does not compile on a side stream.
    ref_qa, ref_sa = mxfp8_grouped_quantize(x_a, mask_a)
    ref_qb, ref_sb = mxfp8_grouped_quantize(x_b, mask_b)
    torch.cuda.synchronize()
    ref_qa_v, ref_sa_v = valid_views(
        ref_qa, ref_sa, mask_vals_a, shape_a[1], shape_a[2]
    )
    ref_qb_v, ref_sb_v = valid_views(
        ref_qb, ref_sb, mask_vals_b, shape_b[1], shape_b[2]
    )

    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()

    # Interleave launches on both streams without syncing inside the loop so
    # the two launch sequences actually overlap on the device.
    outs_a = []
    outs_b = []
    for _ in range(32):
        with torch.cuda.stream(stream_a):
            outs_a.append(mxfp8_grouped_quantize(x_a, mask_a))
        with torch.cuda.stream(stream_b):
            outs_b.append(mxfp8_grouped_quantize(x_b, mask_b))
    torch.cuda.synchronize()

    def assert_stream_matches(outs, ref_q_v, ref_s_v, masks, m, k):
        for q, sf in outs:
            q_v, s_v = valid_views(q, sf, masks, m, k)
            for got, ref in zip(q_v, ref_q_v, strict=True):
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
            for got, ref in zip(s_v, ref_s_v, strict=True):
                torch.testing.assert_close(got, ref, rtol=0, atol=0)

    assert_stream_matches(
        outs_a, ref_qa_v, ref_sa_v, mask_vals_a, shape_a[1], shape_a[2]
    )
    assert_stream_matches(
        outs_b, ref_qb_v, ref_sb_v, mask_vals_b, shape_b[1], shape_b[2]
    )


@pytest.mark.parametrize("batch_shape", [(2, 256, 512), (3, 200, 160), (4, 128, 2048)])
@pytest.mark.parametrize("backend", ["cuda", "cutile"])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_matches_gemm_sfa_layout(batch_shape, backend):
    """Contract test for the grouped MXFP8 quantizer -> masked grouped GEMM seam.

    ``grouped_gemm_nt_masked`` consumes ``(A, SFA)`` in a specific physical
    layout (``A`` logical ``(m, k, l)`` / physical ``(l, m, k)``; ``SFA``
    logical ``(m32, m4, rm, k4, rk, l)`` / physical ``(l, rm, rk, m32, m4, k4)``).
    This test asserts that every ``mxfp8_grouped_quantize`` backend emits the
    same layout.

    The oracle is the GEMM module's canonical scale builder
    ``create_scale_factor_tensor``, so a failure points unambiguously at the
    quantizer's output format rather than GEMM math. The per-element swizzle
    values are covered separately by ``test_mxfp8_grouped_quantize``.
    """
    _skip_unless_grouped_backend(backend)
    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available")

    from flashinfer.cute_dsl.utils import get_cutlass_dtype
    from flashinfer.gemm import create_scale_factor_tensor

    torch.manual_seed(0)
    b, m, k = batch_shape
    sf_vec_size = 32
    device = torch.device("cuda:0")

    x = torch.randn(batch_shape, dtype=torch.bfloat16, device=device)
    mask = torch.full((b,), m, dtype=torch.int32, device=device)

    out, sf = mxfp8_grouped_quantize(x, mask, backend=backend)

    # Activation contract: A is logical (m, padded_k, l), physical (l, m, padded_k),
    # i.e. K-contiguous, matching grouped_gemm_nt_masked's a_major="k".
    padded_k = (k + 127) // 128 * 128
    assert out.dtype == torch.float8_e4m3fn
    assert out.shape == (m, padded_k, b)
    assert out.stride() == (padded_k, 1, m * padded_k)

    # Scale contract: match the GEMM's own canonical SFA tensor for the same
    # (l, m, k, sf_vec_size). The batch/group dimension l maps to b.
    _, _, sfa_oracle = create_scale_factor_tensor(
        b, m, k, sf_vec_size, get_cutlass_dtype("float8_e8m0fnu"), device
    )
    assert sf.shape == tuple(sfa_oracle.shape)
    assert sf.stride() == tuple(sfa_oracle.stride())
    # E8M0 scales are byte-sized: the quantizer stores them as uint8 while the
    # GEMM types them as float8_e8m0fnu, so only the element size is compared.
    # The call site reinterprets uint8 <-> float8_e8m0fnu via a dtype view.
    assert sf.element_size() == sfa_oracle.element_size()


@pytest.mark.parametrize(
    "batch_shape", [(1, 120, 64), (2, 128, 128), (3, 256, 160), (4, 200, 2048)]
)
def test_mxfp8_grouped_quantize_fake_op_metadata(batch_shape):
    """Portable metadata check for the grouped MXFP8 fake (meta) op.

    The fake op only allocates empty tensors and applies the layout
    permutes, so it runs on the meta device and needs no GPU, cuTile, or
    SM100. This validates the metadata contract independently of the kernel.
    """
    from flashinfer.quantization.fp8_quantization import (
        get_mxfp8_grouped_quantization_module,
    )

    fake_op = get_mxfp8_grouped_quantization_module()._fake_mxfp8_grouped_quantize

    b, m, k = batch_shape
    a = torch.empty((b, m, k), dtype=torch.bfloat16, device="meta")
    mask = torch.empty((b,), dtype=torch.int32, device="meta")

    out, sf = fake_op(a, mask)

    padded_k = (k + 127) // 128 * 128
    padded_m = (m + 127) // 128 * 128
    assert out.shape == (m, padded_k, b)
    assert out.dtype == torch.float8_e4m3fn
    assert out.stride() == (padded_k, 1, m * padded_k)
    assert sf.shape == (32, 4, padded_m // 128, 4, padded_k // 128, b)
    assert sf.dtype == torch.uint8


def test_mxfp8_grouped_quantize_backend_validation():
    """Reject unknown backends before attempting device-specific dispatch."""
    a = torch.empty((2, 4, 32), dtype=torch.bfloat16, device="meta")
    mask = torch.empty((2,), dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="Unsupported backend"):
        mxfp8_grouped_quantize(a, mask, backend="unknown")


@pytest.mark.parametrize("batch_shape", [(1, 120, 64), (2, 256, 4096), (3, 200, 160)])
def test_mxfp8_grouped_quantize_cake_fake_op_metadata(batch_shape):
    """The Cake registered fake preserves the public grouped-GEMM ABI."""
    from flashinfer.quantization.fp8_quantization import (
        get_cake_mxfp8_grouped_quantization_module,
    )

    b, m, k = batch_shape
    a = torch.empty((b, m, k), dtype=torch.bfloat16, device="meta")
    mask = torch.empty((b,), dtype=torch.int32, device="meta")
    out, sf = (
        get_cake_mxfp8_grouped_quantization_module()._fake_cake_mxfp8_grouped_quantize(
            a, mask
        )
    )

    padded_k = (k + 127) // 128 * 128
    padded_m = (m + 127) // 128 * 128
    assert out.shape == (m, padded_k, b)
    assert out.dtype == torch.float8_e4m3fn
    assert out.stride() == (padded_k, 1, m * padded_k)
    assert sf.shape == (32, 4, padded_m // 128, 4, padded_k // 128, b)
    assert sf.dtype == torch.uint8


@pytest.mark.parametrize(
    ("b", "m", "blocks_per_row", "expected_x"),
    [
        (1, 1, 4, 1),  # K = 128: four blocks fill one partial CTA
        (2, 120, 128, 1),  # exactly one CTA per row
        (3, 200, 129, 2),  # one block past the CTA width
        (4, 128, 255, 2),  # one block short of two full CTAs
        (2, 256, 1000, 8),  # 1000 / 128 = 7.8125 rounds up
        (65535, 65535, 4, 1),  # the CUDA grid.y / grid.z limits
    ],
)
def test_cake_grouped_mxfp8_quantize_grid_formula(b, m, blocks_per_row, expected_x):
    """The public grid helper spells the launch: ceil(blocks / CTA width) CTAs per
    row, one CTA row per M and one grid slice per group, for every program that
    is not row-tiled."""
    from flashinfer.jit.cake_grouped_mxfp8_quantize import PROGRAMS
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_grid,
    )

    assert len(PROGRAMS) == 16
    untiled = [program for program in PROGRAMS if "ROWS" not in program.args]
    assert len(untiled) == 8
    for program in untiled:
        threads = program.block[0]
        assert threads == 128
        grid = cake_grouped_mxfp8_quantize_grid(program, b, m, blocks_per_row)
        assert grid == (expected_x, m, b)
        assert (grid[0] - 1) * threads < blocks_per_row <= grid[0] * threads


@pytest.mark.parametrize(
    ("b", "m", "blocks_per_row", "expected"),
    [
        (32, 1024, 224, (2, 512, 32)),  # two rows a thread, one row a CTA
        (32, 1024, 128, (1, 512, 32)),
        (32, 1024, 8, (1, 32, 32)),  # 16 rows side by side, 32 rows a CTA
        (17, 1000, 36, (1, 167, 17)),  # 3 rows side by side: the last CTA runs past M
        (4, 1, 4, (1, 1, 4)),
    ],
)
def test_cake_grouped_mxfp8_quantize_grid_of_the_tiled_programs(
    b, m, blocks_per_row, expected
):
    """A tiled program's CTA row covers two rows a thread times the rows side by
    side (128 // blocks_per_row for rows of fewer than 128 blocks)."""
    from flashinfer.jit.cake_grouped_mxfp8_quantize import TILED_BF16, TILED_F16
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_grid,
    )

    for program in (TILED_BF16, TILED_F16):
        assert "ROWS" in program.args and "SUBROWS" in program.args
        assert (
            cake_grouped_mxfp8_quantize_grid(program, b, m, blocks_per_row) == expected
        )


@pytest.mark.parametrize(
    ("b", "m", "blocks_per_row", "expected"),
    [
        (32, 1024, 224, (1, 512, 32)),  # two rows a thread, one 224-thread CTA a row
        (16, 1025, 224, (1, 513, 16)),
        (32, 1024, 200, (1, 512, 32)),  # 24 threads idle
        (32, 1024, 256, (2, 512, 32)),  # a second, partial CTA a row
        (32, 1024, 8, (1, 19, 32)),  # 28 rows side by side, 56 rows a CTA
        (17, 1000, 36, (1, 84, 17)),  # 6 rows side by side: the last CTA runs past M
    ],
)
def test_cake_grouped_mxfp8_quantize_grid_of_the_wide_programs(
    b, m, blocks_per_row, expected
):
    """A wide tiled program has 224-thread CTAs: rows of fewer than 224 blocks sit
    224 // blocks_per_row side by side."""
    from flashinfer.jit.cake_grouped_mxfp8_quantize import (
        TILED_BF16,
        TILED_WIDE_BF16,
        TILED_WIDE_F16,
    )
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_grid,
    )

    for program in (TILED_WIDE_BF16, TILED_WIDE_F16):
        assert program.block == (224, 1, 1) and program.args == TILED_BF16.args
        assert (
            cake_grouped_mxfp8_quantize_grid(program, b, m, blocks_per_row) == expected
        )


@pytest.mark.parametrize(
    ("stem", "threads", "b", "m", "blocks_per_row", "expected"),
    [
        ("TILED_K4096", 256, 16, 1024, 128, (1, 256, 16)),  # 2 rows side by side
        ("TILED_K4096", 256, 32, 1025, 128, (1, 257, 32)),
        ("TILED_K2048", 128, 32, 1024, 64, (1, 256, 32)),  # 2 rows side by side
        ("TILED_K2048", 128, 16, 1023, 64, (1, 256, 16)),
    ],
)
def test_cake_grouped_mxfp8_quantize_grid_of_the_k_routed_programs(
    stem, threads, b, m, blocks_per_row, expected
):
    """The K = 4096 and K = 2048 tiled programs take the tiled kernel's
    arguments; their CTAs hold two rows of their K side by side."""
    import flashinfer.jit.cake_grouped_mxfp8_quantize as loader
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_grid,
    )

    for suffix in ("BF16", "F16"):
        program = getattr(loader, f"{stem}_{suffix}")
        assert program.block == (threads, 1, 1)
        assert program.args == loader.TILED_BF16.args
        assert (
            cake_grouped_mxfp8_quantize_grid(program, b, m, blocks_per_row) == expected
        )


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((2, 256, 4096), "BULK"),  # 4 MiB of input: the largest bulk problem
        ((3, 200, 160), "BULK"),
        ((2, 257, 4096), "ROW2D"),  # one row past 4 MiB
        ((8, 512, 2048), "HEAD2048"),  # the head-window shapes, exactly
        ((64, 128, 4096), "HEAD4096"),
        ((7, 512, 2048), "ROW2D"),
        ((9, 512, 2048), "ROW2D"),
        ((8, 511, 2048), "ROW2D"),
        ((8, 513, 2048), "ROW2D"),
        ((8, 512, 4096), "ROW2D"),
        ((64, 128, 2048), "ROW2D"),
        ((63, 128, 4096), "ROW2D"),
        ((65, 128, 4096), "ROW2D"),
        ((64, 127, 4096), "ROW2D"),
        ((64, 129, 4096), "ROW2D"),
        ((64, 128, 4128), "ROW2D"),
        ((4, 1024, 2048), "ROW2D"),
        ((16, 1024, 4096), "TILED_K4096"),  # 16384 rows
        ((32, 1024, 4096), "TILED_K4096"),
        ((16, 1024, 2048), "TILED_K2048"),
        ((32, 1024, 2048), "TILED_K2048"),
        ((32, 1024, 4128), "TILED"),  # the K-routed programs take their K only
        ((32, 1024, 8192), "TILED"),
        ((32, 1024, 7168), "TILED_WIDE"),  # 224 blocks a row: one 224-thread CTA
        ((16, 1024, 7168), "TILED_WIDE"),
        ((16, 1023, 7168), "ROW2D"),  # one row short of 16384
        ((32, 1024, 6144), "TILED"),
        ((32, 1024, 7136), "TILED"),
        ((32, 1024, 7200), "TILED"),
        ((1, 16384, 256), "TILED"),
        ((4, 4, 0), "ROW2D"),  # no K block: the row-2D kernel writes the padding
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cake_grouped_mxfp8_quantize_program_selection(shape, expected, dtype):
    """The host selects the program from B, M, K and the dtype alone."""
    import flashinfer.jit.cake_grouped_mxfp8_quantize as loader
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_program,
    )

    suffix = "BF16" if dtype == torch.bfloat16 else "F16"
    name = suffix if expected == "ROW2D" else f"{expected}_{suffix}"
    assert cake_grouped_mxfp8_quantize_program(dtype, *shape) is getattr(loader, name)


@pytest.mark.parametrize(
    ("shape", "padded_k", "expected"),
    [
        ((2, 128, 128), 128, "BULK"),  # round_up(K, 128): the bulk program
        ((2, 128, 128), 4224, "ROW2D"),  # 132 blocks a row: a second CTA past K
        ((3, 200, 160), 256, "BULK"),
        ((3, 200, 160), 384, "ROW2D"),
        ((16, 1024, 4096), 4096, "TILED_K4096"),
        ((16, 1024, 4096), 4224, "ROW2D"),
        ((16, 1024, 2048), 2048, "TILED_K2048"),
        ((16, 1024, 2048), 2176, "ROW2D"),
        ((16, 1024, 7168), 7168, "TILED_WIDE"),
        ((16, 1024, 7168), 7296, "ROW2D"),
        ((8, 512, 2048), 2048, "HEAD2048"),
        ((8, 512, 2048), 2176, "ROW2D"),
        ((64, 128, 4096), 4096, "HEAD4096"),
        ((64, 128, 4096), 4224, "ROW2D"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cake_grouped_mxfp8_quantize_program_selection_padded_rows(
    shape, padded_k, expected, dtype
):
    """Rows padded wider than round_up(K, 128) keep the row-2D program."""
    import flashinfer.jit.cake_grouped_mxfp8_quantize as loader
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_program,
    )

    suffix = "BF16" if dtype == torch.bfloat16 else "F16"
    name = suffix if expected == "ROW2D" else f"{expected}_{suffix}"
    program = cake_grouped_mxfp8_quantize_program(dtype, *shape, padded_k)
    assert program is getattr(loader, name)


@pytest.mark.parametrize("shape", [(8, 512, 2048), (64, 128, 4096)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cake_grouped_mxfp8_quantize_head_window_needs_an_aligned_mask(shape, dtype):
    """A mask whose address is not a multiple of 16 bytes keeps the row-2D
    program: the head-window programs prefetch the mask in bulk."""
    import flashinfer.jit.cake_grouped_mxfp8_quantize as loader
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_program,
    )

    suffix = "BF16" if dtype == torch.bfloat16 else "F16"
    stem = "HEAD2048" if shape[2] == 2048 else "HEAD4096"
    aligned = cake_grouped_mxfp8_quantize_program(dtype, *shape, None, True)
    misaligned = cake_grouped_mxfp8_quantize_program(dtype, *shape, None, False)
    assert aligned is getattr(loader, f"{stem}_{suffix}")
    assert misaligned is getattr(loader, suffix)


@pytest.mark.parametrize("stem", ["HEAD2048", "HEAD4096"])
def test_cake_grouped_mxfp8_quantize_head_window_programs_launch_as_row2d(stem):
    """The head-window programs take the row-2D program's arguments, CTA width
    and grid."""
    import flashinfer.jit.cake_grouped_mxfp8_quantize as loader
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_grid,
    )

    for suffix in ("BF16", "F16"):
        program = getattr(loader, f"{stem}_{suffix}")
        row2d = getattr(loader, suffix)
        assert program.args == row2d.args and program.block == row2d.block
        for b, m, blocks_per_row in ((8, 512, 64), (64, 128, 128), (3, 200, 129)):
            assert cake_grouped_mxfp8_quantize_grid(
                program, b, m, blocks_per_row
            ) == cake_grouped_mxfp8_quantize_grid(row2d, b, m, blocks_per_row)


def test_cake_grouped_mxfp8_quantize_grid_reads_the_program_block():
    """The CTA width comes from the program's block, not from a constant."""
    from flashinfer.jit.cake_grouped_mxfp8_quantize import BF16
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_grid,
    )

    narrow = dataclasses.replace(BF16, block=(64, 1, 1))
    assert cake_grouped_mxfp8_quantize_grid(BF16, 2, 3, 129) == (2, 3, 2)
    assert cake_grouped_mxfp8_quantize_grid(narrow, 2, 3, 129) == (3, 3, 2)


@pytest.mark.parametrize("batch_shape", [(2, 256, 4096), (3, 200, 160)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_cake_exact(batch_shape, dtype):
    """Generated Cake profiles must match valid output bits and scale bytes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not is_cake_grouped_mxfp8_available(dtype):
        pytest.skip(
            f"a generated Cake grouped MXFP8 profile for {dtype} is not installed"
        )

    torch.manual_seed(20260829)
    b, m, k = batch_shape
    x = (torch.randn(batch_shape, dtype=torch.float32, device="cuda") * 16).to(dtype)
    mask_values = [0, m] if b == 2 else [m, m // 2, max(1, m - 7)]
    mask = torch.tensor(mask_values, dtype=torch.int32, device="cuda")
    out, out_scale = mxfp8_grouped_quantize(x, mask, backend="cake")
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)
    padded_k = (k + 127) // 128 * 128

    for group, valid_rows in enumerate(mask_values):
        if valid_rows == 0:
            continue
        ref, ref_scale = mxfp8_quantize_reference(
            x[group], alignment=128, sf_swizzle_layout=SfLayout.layout_128x4
        )
        torch.testing.assert_close(
            out[group, :valid_rows].contiguous().view(torch.uint8),
            ref[:valid_rows].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        got_scale = _unswizzle_mxfp8_scales_128x4(out_scale[group], m, padded_k)
        expected_scale = _unswizzle_mxfp8_scales_128x4(ref_scale, m, padded_k)
        torch.testing.assert_close(
            got_scale[:valid_rows], expected_scale[:valid_rows], rtol=0, atol=0
        )


def _cake_mask_values(b: int, m: int) -> list:
    """Full, half, nearly full, empty and single-row groups in turn."""
    pattern = [m, m // 2, max(1, m - 7), 0, 1]
    return [pattern[group % len(pattern)] for group in range(b)]


@pytest.mark.parametrize(
    "batch_shape",
    [
        (8, 512, 2048),  # head window, 2 MiB
        (64, 128, 4096),  # head window, 4 MiB
        (4, 1024, 2048),  # row-2D
        (16, 1024, 4096),  # K = 4096, two rows side by side
        (17, 1000, 1056),  # tiled, three rows side by side, the last CTA past M
        (32, 1024, 256),  # tiled, sixteen rows side by side
        (16, 1024, 8192),  # tiled, two K tiles a row
        (16, 1025, 7168),  # wide, one CTA a row, odd M
        (16, 1024, 2048),  # K = 2048, two rows side by side
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_cake_exact_programs(batch_shape, dtype):
    """The row-2D, head-window and row-tiled programs match the reference's valid
    output bits and scale bytes (the bulk program is
    test_mxfp8_grouped_quantize_cake_exact's)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not is_cake_grouped_mxfp8_available(dtype):
        pytest.skip(
            f"a generated Cake grouped MXFP8 profile for {dtype} is not installed"
        )

    torch.manual_seed(20261025)
    b, m, k = batch_shape
    x = (torch.randn(batch_shape, dtype=torch.float32, device="cuda") * 16).to(dtype)
    mask_values = _cake_mask_values(b, m)
    mask = torch.tensor(mask_values, dtype=torch.int32, device="cuda")
    out, out_scale = mxfp8_grouped_quantize(x, mask, backend="cake")
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)
    padded_k = (k + 127) // 128 * 128

    for group, valid_rows in enumerate(mask_values):
        if valid_rows == 0:
            continue
        ref, ref_scale = mxfp8_quantize_reference(
            x[group], alignment=128, sf_swizzle_layout=SfLayout.layout_128x4
        )
        torch.testing.assert_close(
            out[group, :valid_rows].contiguous().view(torch.uint8),
            ref[:valid_rows].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        got_scale = _unswizzle_mxfp8_scales_128x4(out_scale[group], m, padded_k)
        expected_scale = _unswizzle_mxfp8_scales_128x4(ref_scale, m, padded_k)
        torch.testing.assert_close(
            got_scale[:valid_rows], expected_scale[:valid_rows], rtol=0, atol=0
        )


@pytest.mark.parametrize("batch_shape", [(8, 512, 2048), (64, 128, 4096)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_cake_exact_misaligned_mask(batch_shape, dtype):
    """A mask view 4 bytes past a 16-byte boundary takes the row-2D program
    for the head-window shapes and matches the reference's valid output bits
    and scale bytes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not is_cake_grouped_mxfp8_available(dtype):
        pytest.skip(
            f"a generated Cake grouped MXFP8 profile for {dtype} is not installed"
        )

    torch.manual_seed(20261025)
    b, m, k = batch_shape
    x = (torch.randn(batch_shape, dtype=torch.float32, device="cuda") * 16).to(dtype)
    mask_values = _cake_mask_values(b, m)
    storage = torch.zeros(b + 4, dtype=torch.int32, device="cuda")
    mask = storage[1 : b + 1]
    mask.copy_(torch.tensor(mask_values, dtype=torch.int32))
    assert mask.data_ptr() % 16 != 0
    out, out_scale = mxfp8_grouped_quantize(x, mask, backend="cake")
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)
    padded_k = (k + 127) // 128 * 128

    for group, valid_rows in enumerate(mask_values):
        if valid_rows == 0:
            continue
        ref, ref_scale = mxfp8_quantize_reference(
            x[group], alignment=128, sf_swizzle_layout=SfLayout.layout_128x4
        )
        torch.testing.assert_close(
            out[group, :valid_rows].contiguous().view(torch.uint8),
            ref[:valid_rows].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        got_scale = _unswizzle_mxfp8_scales_128x4(out_scale[group], m, padded_k)
        expected_scale = _unswizzle_mxfp8_scales_128x4(ref_scale, m, padded_k)
        torch.testing.assert_close(
            got_scale[:valid_rows], expected_scale[:valid_rows], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    ("batch_shape", "program"),
    [
        ((3, 200, 160), "BULK"),
        ((7, 512, 2048), "ROW2D"),
        ((8, 512, 2048), "HEAD2048"),
        ((64, 128, 4096), "HEAD4096"),
        ((32, 1024, 256), "TILED"),
        ((16, 1024, 2048), "TILED_K2048"),
        ((16, 1024, 4096), "TILED_K4096"),
        ((16, 1024, 7168), "TILED_WIDE"),
    ],
)
@torch.inference_mode()
def test_mxfp8_grouped_quantize_cake_keeps_scale_byte_zero_blocks(batch_shape, program):
    """A nonzero BF16 block whose amax is at most 448 * 2**-127 gets scale byte
    0, and every program quantizes it with the reciprocal 2**127 instead of
    writing zero codes."""
    dtype = torch.bfloat16
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not is_cake_grouped_mxfp8_available(dtype):
        pytest.skip(
            f"a generated Cake grouped MXFP8 profile for {dtype} is not installed"
        )
    import flashinfer.jit.cake_grouped_mxfp8_quantize as loader
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_program,
    )

    b, m, k = batch_shape
    x = _mxfp8_grouped_test_input(batch_shape, dtype, "boundaries")
    mask_values = _cake_mask_values(b, m)
    mask = torch.tensor(mask_values, dtype=torch.int32, device="cuda")
    name = "BF16" if program == "ROW2D" else f"{program}_BF16"
    selected = cake_grouped_mxfp8_quantize_program(
        dtype, b, m, k, None, mask.data_ptr() % 16 == 0
    )
    assert selected is getattr(loader, name)
    out, out_scale = mxfp8_grouped_quantize(x, mask, backend="cake")
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)
    padded_k = (k + 127) // 128 * 128

    for group, valid_rows in enumerate(mask_values):
        if valid_rows == 0:
            continue
        ref, ref_scale = mxfp8_quantize_reference(
            x[group], alignment=128, sf_swizzle_layout=SfLayout.layout_128x4
        )
        expected_scale = _unswizzle_mxfp8_scales_128x4(ref_scale, m, padded_k)
        # The reference writes zero codes for scale byte 0; the reciprocal
        # 2**127 is exact and keeps every payload of such a block in range.
        blocks = torch.zeros((m, padded_k), dtype=torch.float32, device="cuda")
        blocks[:, :k] = x[group].float()
        blocks = blocks.reshape(m, padded_k // 32, 32)
        byte0 = (expected_scale == 0).unsqueeze(-1)
        kept = (blocks * 2.0**127).to(torch.float8_e4m3fn)
        expected = torch.where(
            byte0, kept.view(torch.uint8), ref.reshape(m, -1, 32).view(torch.uint8)
        ).reshape(m, padded_k)
        if group == 0:
            nonzero_byte0 = byte0.squeeze(-1) & (blocks.abs().amax(dim=-1) > 0)
            assert nonzero_byte0[:valid_rows].any()
        torch.testing.assert_close(
            out[group, :valid_rows].contiguous().view(torch.uint8),
            expected[:valid_rows],
            rtol=0,
            atol=0,
        )
        got_scale = _unswizzle_mxfp8_scales_128x4(out_scale[group], m, padded_k)
        torch.testing.assert_close(
            got_scale[:valid_rows], expected_scale[:valid_rows], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    ("batch_shape", "padded_k"),
    [
        ((2, 128, 128), 4224),  # 132 blocks a row: one CTA of each row past K
        ((3, 200, 160), 384),
        ((16, 1024, 256), 512),  # 16384 rows
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_cake_grouped_mxfp8_quantize_launch_wider_padded_rows(
    batch_shape, padded_k, dtype
):
    """Caller-owned rows padded wider than round_up(K, 128) match the reference
    of the zero-padded input on every valid row, the padding included."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not is_cake_grouped_mxfp8_available(dtype):
        pytest.skip(
            f"a generated Cake grouped MXFP8 profile for {dtype} is not installed"
        )
    from flashinfer.quantization.fp8_quantization import (
        cake_grouped_mxfp8_quantize_launch,
    )

    torch.manual_seed(20261025)
    b, m, k = batch_shape
    padded_m = (m + 127) // 128 * 128
    x = (torch.randn(batch_shape, dtype=torch.float32, device="cuda") * 16).to(dtype)
    mask_values = _cake_mask_values(b, m)
    mask = torch.tensor(mask_values, dtype=torch.int32, device="cuda")
    quantized = torch.empty((b, m, padded_k), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty(
        (b, padded_m, padded_k // 32), dtype=torch.uint8, device="cuda"
    )
    cake_grouped_mxfp8_quantize_launch(x, mask, quantized, scales)
    scales = scales.view(b, padded_m // 128, padded_k // 128, 32, 4, 4)

    for group, valid_rows in enumerate(mask_values):
        if valid_rows == 0:
            continue
        ref, ref_scale = mxfp8_quantize_reference(
            x[group], alignment=padded_k, sf_swizzle_layout=SfLayout.layout_128x4
        )
        torch.testing.assert_close(
            quantized[group, :valid_rows].view(torch.uint8),
            ref[:valid_rows].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        got_scale = _unswizzle_mxfp8_scales_128x4(scales[group], m, padded_k)
        expected_scale = _unswizzle_mxfp8_scales_128x4(ref_scale, m, padded_k)
        torch.testing.assert_close(
            got_scale[:valid_rows], expected_scale[:valid_rows], rtol=0, atol=0
        )


@torch.inference_mode()
def test_mxfp8_grouped_quantize_cake_cuda_graph_and_streams():
    """Cake launches use the caller stream and remain CUDA-graph replay safe."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not is_cake_grouped_mxfp8_available(torch.bfloat16):
        pytest.skip("a generated Cake BF16 grouped MXFP8 profile is not installed")

    torch.manual_seed(20260829)
    shape = (2, 256, 4096)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    mask = torch.full((shape[0],), shape[1], dtype=torch.int32, device="cuda")
    eager_q, eager_sf = mxfp8_grouped_quantize(x, mask, backend="cake")
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_q, graph_sf = mxfp8_grouped_quantize(x, mask, backend="cake")
    graph.replay()

    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    with torch.cuda.stream(stream_a):
        stream_a_q, stream_a_sf = mxfp8_grouped_quantize(x, mask, backend="cake")
    with torch.cuda.stream(stream_b):
        stream_b_q, stream_b_sf = mxfp8_grouped_quantize(x, mask, backend="cake")
    torch.cuda.synchronize()

    for got, expected in (
        (graph_q, eager_q),
        (graph_sf, eager_sf),
        (stream_a_q, eager_q),
        (stream_a_sf, eager_sf),
        (stream_b_q, eager_q),
        (stream_b_sf, eager_sf),
    ):
        torch.testing.assert_close(
            got.contiguous().view(torch.uint8),
            expected.contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("batch_shape", [(2, 128, 128), (3, 256, 160)])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_fake_op_matches_real(batch_shape):
    """The fake op's output metadata must match the real op's (drift guard).

    This test pins the meta kernel to the cuTile kernel:
    a failure means the two have diverged in shape/dtype/stride.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 grouped quantization requires compute capability >= 10")
    if not is_cutile_available():
        pytest.skip("cuda.tile is not available")

    from flashinfer.quantization.fp8_quantization import (
        get_mxfp8_grouped_quantization_module,
    )

    torch.manual_seed(0)
    b, m, _ = batch_shape
    x = torch.randn(batch_shape, dtype=torch.bfloat16, device="cuda")
    mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    module = get_mxfp8_grouped_quantization_module()
    out_real, sf_real = module.mxfp8_grouped_quantize_impl(x, mask)
    out_fake, sf_fake = module._fake_mxfp8_grouped_quantize(x, mask)

    assert out_fake.shape == out_real.shape
    assert out_fake.dtype == out_real.dtype
    assert out_fake.stride() == out_real.stride()
    assert sf_fake.shape == sf_real.shape
    assert sf_fake.dtype == sf_real.dtype
    assert sf_fake.stride() == sf_real.stride()


def _mxfp8_dequantize_grouped(x_q, sf, m, k):
    """Dequantize grouped MXFP8 operands to fp32 ``[B, m, k]``.

    ``x_q`` is the logical ``[m, padded_k, B]`` e4m3 tensor and ``sf`` the
    logical ``[32, 4, rm, 4, rk, B]`` UE8M0 tensor of the masked grouped GEMM.
    """
    padded_k = x_q.shape[1]
    values = x_q.permute(2, 0, 1)[:, :, :k].float()
    sf_grouped = sf.permute(5, 2, 4, 0, 1, 3).contiguous()
    scales = torch.stack(
        [
            _unswizzle_mxfp8_scales_128x4(sf_grouped[i], m, padded_k)
            for i in range(sf_grouped.shape[0])
        ]
    )[:, :, : k // 32]
    scales = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)
    return values * scales


@pytest.mark.parametrize(
    "batch_shape",
    [
        (1, 120, 64),
        (2, 128, 128),
        (3, 256, 160),
        (4, 200, 2048),
        # Two column passes per row, ending in padding (K = 4160) or full (K = 7168).
        (3, 40, 4160),
        (2, 72, 7168),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_silu_and_mul_mxfp8_experts_quantize(batch_shape, dtype):
    """Exact match with the MXFP8 reference of ``silu_and_mul`` on the valid rows."""
    _skip_unless_grouped_backend("cuda")

    torch.manual_seed(0)
    b, m, k = batch_shape
    a = (torch.randn((b, m, 2 * k), dtype=torch.float32, device="cuda") * 4).to(dtype)
    mask = torch.randint(low=1, high=m + 1, size=(b,), dtype=torch.int32, device="cuda")
    mask[0] = m
    if b > 2:
        mask[1] = 0

    out, out_scale = silu_and_mul_mxfp8_experts_quantize(a, mask)

    padded_m = (m + 127) // 128 * 128
    padded_k = (k + 127) // 128 * 128
    assert out.shape == (m, padded_k, b)
    assert out.stride() == (padded_k, 1, m * padded_k)
    assert out.dtype == torch.float8_e4m3fn
    assert out_scale.shape == (32, 4, padded_m // 128, 4, padded_k // 128, b)
    assert out_scale.dtype == torch.uint8

    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)
    for i in range(b):
        mask_i = int(mask[i].item())
        ref_out, ref_scale = mxfp8_quantize_reference(
            silu_and_mul(a[i]),
            alignment=128,
            sf_swizzle_layout=SfLayout.layout_128x4,
        )
        torch.testing.assert_close(
            out[i, :mask_i].contiguous().view(torch.uint8),
            ref_out[:mask_i].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        scale_ref = _unswizzle_mxfp8_scales_128x4(ref_scale, m, padded_k)
        scale_ans = _unswizzle_mxfp8_scales_128x4(out_scale[i], m, padded_k)
        torch.testing.assert_close(
            scale_ans[:mask_i], scale_ref[:mask_i], rtol=0, atol=0
        )


def _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul):
    """Run the CUDA masked-expert MXFP8 kernel with or without SiLU-and-mul."""
    if use_silu_and_mul:
        return silu_and_mul_mxfp8_experts_quantize(a, mask)
    return mxfp8_grouped_quantize(a, mask, backend="cuda")


@pytest.mark.parametrize("use_silu_and_mul", [True, False])
@torch.inference_mode()
def test_mxfp8_experts_quantize_cuda_graph_mask_update(use_silu_and_mul):
    """A captured call reads ``mask`` on the device, so replays follow its updates."""
    _skip_unless_grouped_backend("cuda")

    torch.manual_seed(0)
    b, m, k = 4, 192, 256
    in_k = 2 * k if use_silu_and_mul else k
    a = torch.randn((b, m, in_k), dtype=torch.bfloat16, device="cuda")
    mask = torch.zeros(b, dtype=torch.int32, device="cuda")
    _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph, sf_graph = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)

    for mask_values in ([m, 0, 7, 130], [1, m, 0, 64]):
        mask.copy_(torch.tensor(mask_values, dtype=torch.int32))
        g.replay()
        out_eager, sf_eager = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)
        torch.cuda.synchronize()

        values_graph = out_graph.permute(2, 0, 1).contiguous().view(torch.uint8)
        values_eager = out_eager.permute(2, 0, 1).contiguous().view(torch.uint8)
        sf_graph_grouped = sf_graph.permute(5, 2, 4, 0, 1, 3)
        sf_eager_grouped = sf_eager.permute(5, 2, 4, 0, 1, 3)
        for i, mask_i in enumerate(mask_values):
            torch.testing.assert_close(
                values_graph[i, :mask_i], values_eager[i, :mask_i], rtol=0, atol=0
            )
            torch.testing.assert_close(
                _unswizzle_mxfp8_scales_128x4(sf_graph_grouped[i], m, k)[:mask_i],
                _unswizzle_mxfp8_scales_128x4(sf_eager_grouped[i], m, k)[:mask_i],
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("batch_shape", [(2, 128, 256, 512), (3, 200, 384, 256)])
@pytest.mark.parametrize("use_silu_and_mul", [True, False])
@torch.inference_mode()
def test_mxfp8_experts_quantize_masked_gemm(batch_shape, use_silu_and_mul):
    """The outputs feed ``grouped_gemm_nt_masked`` as the MXFP8 ``(A, SFA)`` operand."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    device = torch.device("cuda:0")
    if get_compute_capability(device) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("grouped_gemm_nt_masked MXFP8 requires SM100/SM103/SM107")
    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available")

    from flashinfer.gemm import grouped_gemm_nt_masked

    torch.manual_seed(0)
    b, m, k, n = batch_shape
    in_k = 2 * k if use_silu_and_mul else k
    a = torch.randn((b, m, in_k), dtype=torch.bfloat16, device=device)
    mask = torch.randint(low=1, high=m + 1, size=(b,), dtype=torch.int32, device=device)
    a_q, a_sf = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)

    # Per-expert MXFP8 weights [n, k] with 128x4-swizzled scales, stacked into
    # the GEMM's logical (n, k, l) values and (n32, n4, rn, k4, rk, l) scales.
    w = torch.randn((b, n, k), dtype=torch.bfloat16, device=device)
    w_quant = [
        mxfp8_quantize(w[i], is_sf_swizzled_layout=True, alignment=128)
        for i in range(b)
    ]
    w_q = torch.stack([q for q, _ in w_quant]).permute(1, 2, 0)
    w_sf = (
        torch.stack([sf for _, sf in w_quant])
        .view(b, (n + 127) // 128, k // 128, 32, 4, 4)
        .permute(3, 4, 1, 5, 2, 0)
    )

    out = torch.zeros((b, m, n), dtype=torch.bfloat16, device=device).permute(1, 2, 0)
    grouped_gemm_nt_masked(
        (a_q, a_sf.view(torch.float8_e8m0fnu)),
        (w_q, w_sf.view(torch.float8_e8m0fnu)),
        out,
        mask,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
    )
    out = out.permute(2, 0, 1)

    a_deq = _mxfp8_dequantize_grouped(a_q, a_sf, m, k)
    w_deq = _mxfp8_dequantize_grouped(w_q, w_sf, n, k)
    for i in range(b):
        mask_i = int(mask[i].item())
        ref = a_deq[i, :mask_i] @ w_deq[i].T
        torch.testing.assert_close(
            out[i, :mask_i].float(),
            ref,
            rtol=1e-2,
            atol=1e-2 * ref.abs().max().item(),
        )


@pytest.mark.parametrize(
    "batch_shape",
    [
        (1, 120, 64),
        (3, 200, 160),
        (4, 256, 2048),
        (2, 128, 4096),
        (3, 40, 4160),
        (2, 64, 7168),
    ],
)
@pytest.mark.parametrize(
    "dtype,init_data",
    [
        (torch.float16, "random"),
        (torch.bfloat16, "random"),
        (torch.bfloat16, "boundaries"),
    ],
)
@pytest.mark.parametrize("other_backend", ["cutile", "cake"])
@torch.inference_mode()
def test_mxfp8_grouped_quantize_cuda_matches_other_backends(
    batch_shape, dtype, init_data, other_backend
):
    """The ``cuda`` backend reproduces the other backends' valid-row bits."""
    _skip_unless_grouped_backend("cuda")
    _skip_unless_grouped_backend(other_backend, dtype)
    # The cuda backend writes zero codes for blocks with scale byte 0, while
    # the cake programs quantize them with the reciprocal 2**127 (see
    # test_mxfp8_grouped_quantize_cake_keeps_scale_byte_zero_blocks).
    skip_byte0_codes = other_backend == "cake"

    torch.manual_seed(0)
    b, m, k = batch_shape
    x = _mxfp8_grouped_test_input(batch_shape, dtype, init_data)
    mask_values = [m, 0, m // 2, max(1, m - 7)][:b]
    mask = torch.tensor(mask_values, dtype=torch.int32, device="cuda")

    got_q, got_sf = mxfp8_grouped_quantize(x, mask, backend="cuda")
    ref_q, ref_sf = mxfp8_grouped_quantize(x, mask, backend=other_backend)
    assert got_q.shape == ref_q.shape and got_q.stride() == ref_q.stride()
    assert got_sf.shape == ref_sf.shape and got_sf.stride() == ref_sf.stride()

    padded_k = (k + 127) // 128 * 128
    got_q = got_q.permute(2, 0, 1).contiguous().view(torch.uint8)
    ref_q = ref_q.permute(2, 0, 1).contiguous().view(torch.uint8)
    got_sf = got_sf.permute(5, 2, 4, 0, 1, 3)
    ref_sf = ref_sf.permute(5, 2, 4, 0, 1, 3)
    for i, mask_i in enumerate(mask_values):
        ref_scale = _unswizzle_mxfp8_scales_128x4(ref_sf[i], m, padded_k)[:mask_i]
        torch.testing.assert_close(
            _unswizzle_mxfp8_scales_128x4(got_sf[i], m, padded_k)[:mask_i],
            ref_scale,
            rtol=0,
            atol=0,
        )
        keep = torch.ones_like(got_q[i, :mask_i], dtype=torch.bool)
        if skip_byte0_codes:
            keep = (ref_scale != 0).repeat_interleave(32, dim=-1)
        torch.testing.assert_close(
            got_q[i, :mask_i][keep], ref_q[i, :mask_i][keep], rtol=0, atol=0
        )


def _grouped_mxfp8_scales(sf: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """UE8M0 scales ``[B, m, k // 32]`` from the logical ``[32, 4, rm, 4, rk, B]`` layout."""
    b, rm, rk = sf.shape[5], sf.shape[2], sf.shape[4]
    scales = sf.permute(5, 2, 1, 0, 4, 3).reshape(b, rm * 128, rk * 4)
    return scales[:, :m, : k // 32]


@pytest.mark.parametrize(
    "batch_shape",
    [
        # As many experts as one warp scans at a time, then one more.
        (32, 64, 128),
        (33, 64, 128),
        # More experts than one warp scans at a time; the last group is partial.
        (100, 64, 128),
        (1024, 200, 128),
        # More valid rows than the grid holds at once.
        (2, 8192, 1024),
    ],
)
@pytest.mark.parametrize("rows_in", ["spread", "first", "last"])
@pytest.mark.parametrize("use_silu_and_mul", [True, False])
@torch.inference_mode()
def test_mxfp8_experts_quantize_grid_stride(batch_shape, rows_in, use_silu_and_mul):
    """Every valid row is quantized exactly, however the rows spread over the experts."""
    _skip_unless_grouped_backend("cuda")

    torch.manual_seed(0)
    b, m, k = batch_shape
    in_k = 2 * k if use_silu_and_mul else k
    a = torch.randn((b, m, in_k), dtype=torch.bfloat16, device="cuda") * 4
    if rows_in == "spread":
        mask = torch.randint(0, m + 1, (b,), dtype=torch.int32, device="cuda")
        mask[0] = m
        mask[2::3] = 0  # Some experts have no rows.
    else:
        # Only the first or the last expert has rows.
        mask = torch.zeros((b,), dtype=torch.int32, device="cuda")
        mask[0 if rows_in == "first" else -1] = m

    out, out_scale = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)

    x = a.reshape(b * m, in_k)
    if use_silu_and_mul:
        x = silu_and_mul(x)
    ref_out, ref_scale = mxfp8_quantize_reference(
        x, sf_swizzle_layout=SfLayout.layout_linear
    )
    valid = torch.arange(m, device="cuda") < mask.unsqueeze(1)
    torch.testing.assert_close(
        out.permute(2, 0, 1)[:, :, :k][valid].contiguous().view(torch.uint8),
        ref_out.reshape(b, m, k)[valid].view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        _grouped_mxfp8_scales(out_scale, m, k)[valid],
        ref_scale.reshape(b, m, k // 32)[valid],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("use_silu_and_mul", [True, False])
@torch.inference_mode()
def test_mxfp8_experts_quantize_non_finite(use_silu_and_mul):
    """NaN and infinities quantize to 448 with the scales of ``mxfp8_quantize``."""
    _skip_unless_grouped_backend("cuda")

    torch.manual_seed(0)
    b, m, k = 2, 128, 256
    in_k = 2 * k if use_silu_and_mul else k
    a = torch.randn((b, m, in_k), dtype=torch.bfloat16, device="cuda") * 4
    # Gate values, then up values when fused.
    a[0, 0, 0] = float("nan")
    a[0, 1, 3] = float("inf")
    a[0, 1, 9] = float("-inf")
    a[1, 7, 200] = float("-inf")
    a[1, 64, in_k - 7] = float("inf")
    a[1, 127, in_k - 1] = float("nan")
    mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    out, out_scale = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)
    out = out.permute(2, 0, 1).contiguous().view(torch.uint8)
    out_scale = _grouped_mxfp8_scales(out_scale, m, k)
    assert out[0, 0, 0].item() == 0x7E  # E4M3 448
    for i in range(b):
        x = silu_and_mul(a[i]) if use_silu_and_mul else a[i]
        ref_out, ref_scale = mxfp8_quantize(x, is_sf_swizzled_layout=False)
        torch.testing.assert_close(out[i], ref_out.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(
            out_scale[i], ref_scale.view(m, k // 32), rtol=0, atol=0
        )


@pytest.mark.parametrize("b", [3, 40])
@pytest.mark.parametrize("use_silu_and_mul", [True, False])
@torch.inference_mode()
def test_mxfp8_experts_quantize_mask_out_of_range(b, use_silu_and_mul):
    """``mask`` values are clamped to ``[0, M]``: larger values select every row."""
    _skip_unless_grouped_backend("cuda")

    torch.manual_seed(0)
    m, k = 200, 160
    in_k = 2 * k if use_silu_and_mul else k
    a = torch.randn((b, m, in_k), dtype=torch.bfloat16, device="cuda")
    mask_values = [m + 5, -3, 2**31 - 1] * (b // 3) + [m + 5] * (b % 3)
    mask = torch.tensor(mask_values, dtype=torch.int32, device="cuda")
    full_mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    got_q, got_sf = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)
    ref_q, ref_sf = _run_mxfp8_experts_quantize(a, full_mask, use_silu_and_mul)
    torch.cuda.synchronize()  # Surface out-of-bounds accesses.

    padded_k = (k + 127) // 128 * 128
    selected = mask > 0
    torch.testing.assert_close(
        got_q.permute(2, 0, 1)[selected].view(torch.uint8),
        ref_q.permute(2, 0, 1)[selected].view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        _grouped_mxfp8_scales(got_sf, m, padded_k)[selected],
        _grouped_mxfp8_scales(ref_sf, m, padded_k)[selected],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("batch_shape", [(0, 16, 64), (2, 0, 64), (2, 16, 0)])
@pytest.mark.parametrize("use_silu_and_mul", [True, False])
@torch.inference_mode()
def test_mxfp8_experts_quantize_empty(batch_shape, use_silu_and_mul):
    """Empty batches return empty outputs in the masked grouped GEMM layout."""
    _skip_unless_grouped_backend("cuda")

    b, m, k = batch_shape
    in_k = 2 * k if use_silu_and_mul else k
    a = torch.empty((b, m, in_k), dtype=torch.bfloat16, device="cuda")
    mask = torch.zeros((b,), dtype=torch.int32, device="cuda")

    out, out_scale = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)
    padded_m = (m + 127) // 128 * 128
    padded_k = (k + 127) // 128 * 128
    assert out.shape == (m, padded_k, b)
    assert out_scale.shape == (32, 4, padded_m // 128, 4, padded_k // 128, b)


@pytest.mark.gpu_resources(count=2)
@pytest.mark.parametrize("use_silu_and_mul", [True, False])
@torch.inference_mode()
def test_mxfp8_experts_quantize_non_current_device(use_silu_and_mul):
    """Inputs on a device other than the current one run on their own device."""
    _skip_unless_grouped_backend("cuda")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    if not _is_mxfp8_supported(torch.device("cuda:1")):
        pytest.skip("mxfp8 quantization requires compute capability >= 10")

    torch.manual_seed(0)
    b, m, k = 4, 256, 2048
    in_k = 2 * k if use_silu_and_mul else k
    a = torch.randn((b, m, in_k), dtype=torch.bfloat16, device="cuda:1")
    mask = torch.tensor([m, 100, 0, 7], dtype=torch.int32, device="cuda:1")
    with torch.cuda.device(1):
        ref_q, ref_sf = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)
    with torch.cuda.device(0):
        got_q, got_sf = _run_mxfp8_experts_quantize(a, mask, use_silu_and_mul)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    assert got_q.device == a.device and got_sf.device == a.device
    padded_k = (k + 127) // 128 * 128
    got_q = got_q.permute(2, 0, 1).contiguous().view(torch.uint8)
    ref_q = ref_q.permute(2, 0, 1).contiguous().view(torch.uint8)
    got_sf = got_sf.permute(5, 2, 4, 0, 1, 3)
    ref_sf = ref_sf.permute(5, 2, 4, 0, 1, 3)
    for i, mask_i in enumerate(mask.tolist()):
        torch.testing.assert_close(got_q[i, :mask_i], ref_q[i, :mask_i], rtol=0, atol=0)
        torch.testing.assert_close(
            _unswizzle_mxfp8_scales_128x4(got_sf[i], m, padded_k)[:mask_i],
            _unswizzle_mxfp8_scales_128x4(ref_sf[i], m, padded_k)[:mask_i],
            rtol=0,
            atol=0,
        )
    with pytest.raises(ValueError, match="same CUDA device"):
        _run_mxfp8_experts_quantize(a, mask.to("cuda:0"), use_silu_and_mul)


@pytest.mark.gpu_resources(count=2)
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@torch.inference_mode()
def test_mxfp8_quantize_non_current_device(is_sf_swizzled_layout):
    """mxfp8_quantize(backend='cuda') runs on the input tensor's device when another GPU is current."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    if not _is_mxfp8_supported(torch.device("cuda:1")):
        pytest.skip("mxfp8 quantization requires compute capability >= 10")

    torch.manual_seed(0)
    dev1 = torch.device("cuda:1")
    a = torch.randn((256, 2048), dtype=torch.bfloat16, device=dev1)
    with torch.cuda.device(1):
        ref_q, ref_sf = mxfp8_quantize(a, is_sf_swizzled_layout, 32, backend="cuda")
    non_default_stream = torch.cuda.Stream(device=dev1)
    for stream_ctx in (
        torch.cuda.stream(torch.cuda.default_stream(dev1)),
        torch.cuda.stream(non_default_stream),
    ):
        with stream_ctx, torch.cuda.device(0):
            got_q, got_sf = mxfp8_quantize(a, is_sf_swizzled_layout, 32, backend="cuda")
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

        assert got_q.device == dev1 and got_sf.device == dev1
        assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(got_sf.view(torch.uint8), ref_sf.view(torch.uint8))


@torch.inference_mode()
def test_silu_and_mul_mxfp8_experts_quantize_invalid_inputs():
    """Inputs the kernel cannot read raise ``ValueError`` before any launch."""
    _skip_unless_grouped_backend("cuda")

    b, m, k = 2, 64, 128
    a = torch.randn((b, m, 2 * k), dtype=torch.bfloat16, device="cuda")
    mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match="3D"):
        silu_and_mul_mxfp8_experts_quantize(a[0], mask)
    with pytest.raises(ValueError, match="CUDA tensor"):
        silu_and_mul_mxfp8_experts_quantize(a.cpu(), mask)
    with pytest.raises(ValueError, match="K divisible by 32"):
        silu_and_mul_mxfp8_experts_quantize(a[..., :96].contiguous(), mask)
    with pytest.raises(ValueError, match="contiguous"):
        silu_and_mul_mxfp8_experts_quantize(a[:, ::2], mask)
    flat = torch.randn(b * m * 2 * k + 8, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned"):
        silu_and_mul_mxfp8_experts_quantize(flat[8:].view(b, m, 2 * k), mask)
    with pytest.raises(ValueError, match="dtype"):
        silu_and_mul_mxfp8_experts_quantize(a.float(), mask)
    with pytest.raises(ValueError, match="one entry per expert"):
        silu_and_mul_mxfp8_experts_quantize(a, mask[:1])
    with pytest.raises(ValueError, match="one entry per expert"):
        silu_and_mul_mxfp8_experts_quantize(a, mask.view(b, 1))
    with pytest.raises(ValueError, match="int32"):
        silu_and_mul_mxfp8_experts_quantize(a, mask.long())
    with pytest.raises(ValueError, match="same CUDA device"):
        silu_and_mul_mxfp8_experts_quantize(a, mask.cpu())
    with pytest.raises(ValueError, match="mask must be contiguous"):
        silu_and_mul_mxfp8_experts_quantize(a, mask.repeat_interleave(2)[::2])


@torch.inference_mode()
def test_mxfp8_grouped_quantize_cuda_invalid_inputs():
    """Inputs the ``cuda`` backend cannot read raise ``ValueError``."""
    _skip_unless_grouped_backend("cuda")

    b, m, k = 2, 64, 128
    x = torch.randn((b, m, k), dtype=torch.bfloat16, device="cuda")
    mask = torch.full((b,), m, dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match="3D"):
        mxfp8_grouped_quantize(x[0], mask, backend="cuda")
    with pytest.raises(ValueError, match="CUDA tensor"):
        mxfp8_grouped_quantize(x.cpu(), mask, backend="cuda")
    with pytest.raises(ValueError, match="divisible by 32"):
        mxfp8_grouped_quantize(x[..., :48].contiguous(), mask, backend="cuda")
    with pytest.raises(ValueError, match="dtype"):
        mxfp8_grouped_quantize(x.float(), mask, backend="cuda")
    with pytest.raises(ValueError, match="one entry per group"):
        mxfp8_grouped_quantize(x, mask[:1], backend="cuda")
    with pytest.raises(ValueError, match="one entry per group"):
        mxfp8_grouped_quantize(x, mask.view(b, 1), backend="cuda")
    with pytest.raises(ValueError, match="int32"):
        mxfp8_grouped_quantize(x, mask.long(), backend="cuda")
    with pytest.raises(ValueError, match="CUDA tensor"):
        mxfp8_grouped_quantize(x, mask.cpu(), backend="cuda")
    with pytest.raises(ValueError, match="contiguous"):
        strided = torch.randn((b, m, 2 * k), dtype=x.dtype, device="cuda")[..., :k]
        mxfp8_grouped_quantize(strided, mask, backend="cuda")
    with pytest.raises(ValueError, match="contiguous"):
        mxfp8_grouped_quantize(x, mask.repeat_interleave(2)[::2], backend="cuda")
    with pytest.raises(ValueError, match="32-byte"):
        # Contiguous, but 16 bytes past a 32-byte boundary.
        flat = torch.randn(b * m * k + 8, dtype=x.dtype, device="cuda")
        mxfp8_grouped_quantize(flat[8:].view(b, m, k), mask, backend="cuda")


@pytest.mark.parametrize("m", [1, 2, 16, 1024])
@pytest.mark.parametrize("k", [512, 1024])
@pytest.mark.parametrize("input_case", ["random", "boundaries"])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
def test_mxfp8_quantize_torch_host(m, k, input_case, is_sf_swizzled_layout):
    torch.random.manual_seed(0)
    a = (torch.randn([m, k], dtype=torch.float) * 16).cpu().contiguous()
    if input_case == "boundaries":
        zero = torch.tensor(0.0)
        infinity = torch.tensor(float("inf"))
        thresholds = torch.tensor([448.0 * 2.0**-127, 448.0 * 2.0**-126, 448.0])
        maxima = torch.cat(
            (
                torch.stack(
                    (
                        torch.nextafter(thresholds, zero),
                        thresholds,
                        torch.nextafter(thresholds, infinity),
                    ),
                    dim=1,
                ).flatten(),
                torch.tensor(
                    [
                        0.0,
                        2.0**-149,
                        2.0**-133,
                        2.0**-126,
                        2.0**-118,
                        torch.finfo(torch.float32).max,
                        torch.finfo(torch.bfloat16).max,
                    ]
                ),
            )
        )
        blocks = maxima[:, None].expand(-1, 32).clone()
        blocks[:, 1::2].neg_()
        # Positive SF must preserve subnormal payloads; byte zero keeps -0.
        blocks[4, 1:4] = torch.tensor([2.0**-127, -(2.0**-127), -0.0])
        a = blocks.flatten().repeat(m * k // blocks.numel()).reshape(m, k)

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout)

    _assert_mxfp8_quantize_exact(
        a, a_fp8, a_sf, is_sf_swizzled_layout=is_sf_swizzled_layout
    )


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("elem_offset", [1, 4, 8])
def test_mxfp8_quantize_cute_dsl_underaligned_view(dtype, elem_offset):
    """Contiguous views with a storage offset must not fault the vector loads.

    `.contiguous()` preserves contiguous views whose data_ptr is only
    element-aligned (e.g. ``pool[off:off + m * k].view(m, k)``); the CuTe-DSL
    kernels use 16B (fp16/bf16) or 32B (fp32) vectorized loads, so the wrapper
    must materialize an aligned copy for such inputs.
    """
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")
    if not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    torch.random.manual_seed(0)
    m, k = 128, 1024
    pool = (torch.randn(m * k + 64, dtype=torch.float) * 16).to(dtype).cuda()
    a = pool[elem_offset : elem_offset + m * k].view(m, k)
    assert a.is_contiguous()

    a_fp8, a_sf = mxfp8_quantize(a, True, 32, backend="cute-dsl")

    _assert_mxfp8_quantize_exact(a, a_fp8, a_sf, is_sf_swizzled_layout=True)
    torch.cuda.synchronize()


@pytest.mark.parametrize("m", [1, 2, 3, 16, 64, 1024])
@pytest.mark.parametrize("k", [128, 512, 1024, 8192])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_torch_device(m, k, dtype, is_sf_swizzled_layout, backend):
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if backend == "cute-dsl" and not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    if dtype == torch.float32 and backend == "cuda":
        pytest.skip("fp32 input is only supported by the cute-dsl backend")

    torch.random.manual_seed(0)
    a = (torch.randn([m, k], dtype=torch.float) * 16).to(dtype).cuda().contiguous()

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, 32, backend=backend)

    _assert_mxfp8_quantize_exact(
        a, a_fp8, a_sf, is_sf_swizzled_layout=is_sf_swizzled_layout
    )
    torch.cuda.synchronize()


@pytest.mark.parametrize("m", [1, 2, 16, 1024])
@pytest.mark.parametrize("k", [1568])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("alignment", [64, 128])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_alignment_torch_device(
    m, k, dtype, is_sf_swizzled_layout, alignment, backend
):
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if backend == "cute-dsl" and not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    if dtype == torch.float32 and backend == "cuda":
        pytest.skip("fp32 input is only supported by the cute-dsl backend")

    torch.random.manual_seed(0)
    a = (torch.randn([m, k], dtype=torch.float) * 16).to(dtype).cuda().contiguous()
    padded_k = ((k + alignment - 1) // alignment) * alignment

    # Quantize it on device.
    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, alignment, backend=backend)
    assert a_fp8.shape[1] == padded_k

    # Check if the bits of paddings are zero.
    paddings = a_fp8.view(torch.int8)[:, k:]
    assert torch.all(paddings == 0), "Paddings should be zero"

    _assert_mxfp8_quantize_exact(
        a,
        a_fp8,
        a_sf,
        is_sf_swizzled_layout=is_sf_swizzled_layout,
        alignment=alignment,
    )
    torch.cuda.synchronize()


@pytest.mark.parametrize("m", [1, 3, 128, 2048])
@pytest.mark.parametrize("k", [128, 1024])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_denormal_inputs(m, k, dtype, is_sf_swizzled_layout, backend):
    """Test that very small denormalized inputs do not produce NaN.

    This test covers a bug where inputs small enough to cause E8M0 scale factor
    underflow would result in NaN outputs due to 0 * infinity computations.
    """
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if backend == "cute-dsl" and not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    torch.random.manual_seed(42)

    # Create very small denormalized values (below float32 normal range ~1.17e-38)
    # These values caused NaN in the original buggy implementation
    a = (torch.randn([m, k], dtype=torch.float32) * 1e-38).to(dtype).cuda().contiguous()

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, backend=backend)

    # The primary check: no NaN values should be produced
    nan_count = torch.isnan(a_fp8.float()).sum().item()
    assert nan_count == 0, f"Found {nan_count} NaN values in output (expected 0)"

    # Secondary check: no Inf values should be produced
    inf_count = torch.isinf(a_fp8.float()).sum().item()
    assert inf_count == 0, f"Found {inf_count} Inf values in output (expected 0)"

    _assert_mxfp8_quantize_exact(
        a, a_fp8, a_sf, is_sf_swizzled_layout=is_sf_swizzled_layout
    )


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_all_zeros(dtype, is_sf_swizzled_layout, backend):
    """Test that all-zero inputs produce all-zero outputs without NaN."""
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if backend == "cute-dsl" and not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    m, k = 128, 1024
    a = torch.zeros([m, k], dtype=dtype, device="cuda").contiguous()

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, backend=backend)

    # No NaN values
    assert not torch.isnan(a_fp8.float()).any(), "NaN found in output for zero input"

    # All outputs should be zero
    assert (a_fp8.float() == 0).all(), "Non-zero output for zero input"

    _assert_mxfp8_quantize_exact(
        a, a_fp8, a_sf, is_sf_swizzled_layout=is_sf_swizzled_layout
    )


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_mixed_magnitude(dtype, is_sf_swizzled_layout, backend):
    """Test mixed inputs: some blocks with normal values, some with denormals.

    This mimics real-world scenarios where different regions of a tensor
    may have vastly different magnitudes.
    """
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if backend == "cute-dsl" and not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    torch.random.manual_seed(123)

    m, k = 256, 1024
    a = torch.randn([m, k], dtype=torch.float32)

    # Make some rows have very small values (denormals)
    # Rows 0-63: normal magnitude
    # Rows 64-127: very small (denormal range)
    # Rows 128-191: normal magnitude
    # Rows 192-255: extremely small
    a[64:128, :] *= 1e-38
    a[192:256, :] *= 1e-40

    a = a.to(dtype).cuda().contiguous()

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, backend=backend)

    # No NaN values should be produced anywhere
    nan_mask = torch.isnan(a_fp8.float())
    nan_count = nan_mask.sum().item()
    if nan_count > 0:
        nan_positions = torch.where(nan_mask)
        first_nan_row = nan_positions[0][0].item()
        first_nan_col = nan_positions[1][0].item()
        pytest.fail(
            f"Found {nan_count} NaN values. First NaN at row={first_nan_row}, col={first_nan_col}"
        )

    _assert_mxfp8_quantize_exact(
        a, a_fp8, a_sf, is_sf_swizzled_layout=is_sf_swizzled_layout
    )


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_single_denormal_in_block(dtype, is_sf_swizzled_layout, backend):
    """Test a block where most values are normal but one is a tiny denormal.

    This specifically tests the scenario from the original bug report where
    a single float32 denormal value in a block would become NaN due to
    0 * infinity when FTZ mode flushes it to zero.
    """
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if backend == "cute-dsl" and not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    m, k = 64, 1024
    # Start with small but normal-range values
    a = torch.full([m, k], 1e-36, dtype=torch.float32)

    # Insert a few extremely small values (float32 denormals) at specific positions
    # These are the values that triggered NaN in the original bug
    denormal_positions = [(0, 498), (0, 911), (32, 100), (63, 512)]
    for row, col in denormal_positions:
        a[row, col] = 9.18e-40  # A float32 denormal value

    a = a.to(dtype).cuda().contiguous()

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, backend=backend)

    # Check that no NaN is produced
    nan_mask = torch.isnan(a_fp8.float())
    assert not nan_mask.any(), f"Found NaN at positions: {torch.where(nan_mask)}"

    _assert_mxfp8_quantize_exact(
        a, a_fp8, a_sf, is_sf_swizzled_layout=is_sf_swizzled_layout
    )


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_mxfp8_quantize_extreme_scale_inputs(dtype, is_sf_swizzled_layout, backend):
    """Scale thresholds and subnormal payloads share one exact backend contract."""
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if backend == "cute-dsl" and not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    # Construct on CPU so input generation preserves BF16 subnormals and -0.
    a = torch.zeros((2, 128), dtype=dtype)
    a[0, 1:32:2] = -0.0
    a[0, 32:64] = float("inf")
    a[0, 64:96] = 448.0
    a[0, 96:128] = -448.0
    zero = torch.tensor(0.0, dtype=dtype)
    infinity = torch.tensor(float("inf"), dtype=dtype)
    threshold = torch.tensor(448.0, dtype=dtype)
    a[1, :32] = torch.nextafter(threshold, zero)
    a[1, 32:64] = torch.nextafter(threshold, infinity)
    a[1, 64:96:2] = torch.finfo(dtype).max
    a[1, 65:96:2] = -torch.finfo(dtype).max
    a[1, 96:128] = -0.0

    if dtype == torch.bfloat16:
        tiny = torch.zeros((2, 128), dtype=dtype)
        # amax / 448 is FP32 subnormal, but its rounded E8M0 byte is 1.
        tiny[0, :32] = 2.0**-118
        # SF=1 gives inverse scale 2**126: ±2**-127 must quantize to ±0.5.
        tiny[0, 32:64] = 448.0 * 2.0**-126
        tiny[0, 33] = 2.0**-127
        tiny[0, 34] = -(2.0**-127)
        tiny[0, 35] = -0.0
        # The minimum E8M0 threshold keeps the midpoint at byte 0 and rounds
        # its successor to byte 1; test both neighboring BF16 inputs.
        threshold = torch.tensor(448.0 * 2.0**-127, dtype=dtype)
        tiny[0, 64:96] = torch.nextafter(threshold, zero)
        tiny[0, 96:128] = threshold
        tiny[1, :32] = torch.nextafter(threshold, infinity)
        tiny[1, 32:64] = torch.finfo(dtype).tiny
        tiny[1, 64:96] = 2.0**-133
        tiny[1, 96:128] = -(2.0**-133)
        a = torch.cat((a, tiny))
    a = a.cuda().contiguous()

    a_fp8, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout, backend=backend)

    _assert_mxfp8_quantize_exact(
        a, a_fp8, a_sf, is_sf_swizzled_layout=is_sf_swizzled_layout
    )


# =============================================================================
# CuTe-DSL Compilation Cache Tests
# =============================================================================


@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
def test_cute_dsl_compilation_cache_m_agnostic(is_sf_swizzled_layout):
    """
    Test that the CuTe-DSL compilation cache is M-agnostic.

    Different M values with the same K should reuse the cached kernel,
    meaning no recompilation occurs when only M changes.
    """
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    from flashinfer.quantization.kernels.mxfp8_quantize import (
        _get_compiled_kernel_mxfp8_linear,
        _get_compiled_kernel_mxfp8_swizzled,
    )

    # Get the appropriate cache based on layout
    if is_sf_swizzled_layout:
        cache_fn = _get_compiled_kernel_mxfp8_swizzled
    else:
        cache_fn = _get_compiled_kernel_mxfp8_linear

    # Clear the cache to start fresh
    cache_fn.cache_clear()

    # Fixed parameters for this test
    K = 1024
    dtype = torch.float16

    # First call with M=1 - should compile
    a1 = torch.randn([1, K], dtype=dtype, device="cuda")
    mxfp8_quantize(a1, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_m1 = cache_fn.cache_info()
    assert cache_info_after_m1.misses == 1, "First call should be a cache miss"
    assert cache_info_after_m1.hits == 0, "First call should have no hits"

    # Second call with M=16 (different M, same K) - should reuse cached kernel
    a2 = torch.randn([16, K], dtype=dtype, device="cuda")
    mxfp8_quantize(a2, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_m16 = cache_fn.cache_info()
    assert cache_info_after_m16.misses == 1, (
        "Second call with different M should still be 1 miss"
    )
    assert cache_info_after_m16.hits == 1, (
        "Second call should be a cache hit (M-agnostic)"
    )

    # Third call with M=1024 (different M again, same K) - should reuse cached kernel
    a3 = torch.randn([1024, K], dtype=dtype, device="cuda")
    mxfp8_quantize(a3, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_m1024 = cache_fn.cache_info()
    assert cache_info_after_m1024.misses == 1, (
        "Third call with different M should still be 1 miss"
    )
    assert cache_info_after_m1024.hits == 2, (
        "Third call should be a cache hit (M-agnostic)"
    )

    # Clean up
    cache_fn.cache_clear()


@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
def test_cute_dsl_compilation_cache_k_specific(is_sf_swizzled_layout):
    """
    Test that the CuTe-DSL compilation cache is K-specific.

    Different K values should create separate cached kernels,
    meaning recompilation occurs when K changes.
    """
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    from flashinfer.quantization.kernels.mxfp8_quantize import (
        _get_compiled_kernel_mxfp8_linear,
        _get_compiled_kernel_mxfp8_swizzled,
    )

    # Get the appropriate cache based on layout
    if is_sf_swizzled_layout:
        cache_fn = _get_compiled_kernel_mxfp8_swizzled
    else:
        cache_fn = _get_compiled_kernel_mxfp8_linear

    # Clear the cache to start fresh
    cache_fn.cache_clear()

    dtype = torch.float16
    M = 16  # Fixed M

    # First call with K=1024 - should compile
    a1 = torch.randn([M, 1024], dtype=dtype, device="cuda")
    mxfp8_quantize(a1, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_k1024 = cache_fn.cache_info()
    assert cache_info_after_k1024.misses == 1, "First call should be a cache miss"

    # Second call with K=2048 (different K) - should compile new kernel
    a2 = torch.randn([M, 2048], dtype=dtype, device="cuda")
    mxfp8_quantize(a2, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_k2048 = cache_fn.cache_info()
    assert cache_info_after_k2048.misses == 2, (
        "Second call with different K should be a cache miss"
    )

    # Third call with K=1024 again - should hit cache
    a3 = torch.randn([M, 1024], dtype=dtype, device="cuda")
    mxfp8_quantize(a3, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_k1024_again = cache_fn.cache_info()
    assert cache_info_after_k1024_again.misses == 2, (
        "Third call with same K=1024 should not add miss"
    )
    assert cache_info_after_k1024_again.hits >= 1, (
        "Third call with same K=1024 should hit cache"
    )

    # Clean up
    cache_fn.cache_clear()


# =============================================================================
# Backend-parity tests across all SF layouts (128x4 / 8x4 / linear)
# =============================================================================

MXFP8_SF_LAYOUTS = [
    SfLayout.layout_128x4,
    SfLayout.layout_8x4,
    SfLayout.layout_linear,
]


@pytest.mark.parametrize("m", [1, 3, 16, 64, 1024])
@pytest.mark.parametrize("k", [128, 1024, 8192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sf_layout", MXFP8_SF_LAYOUTS)
def test_mxfp8_quantize_layout_backend_parity(m, k, dtype, sf_layout):
    """CUDA and CuTe-DSL backends must exactly match element-wise."""
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")
    if not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    torch.random.manual_seed(0)
    a = (torch.randn([m, k], dtype=torch.float) * 16).to(dtype).cuda().contiguous()

    a_fp8_cuda, a_sf_cuda = mxfp8_quantize(
        a, sf_swizzle_layout=sf_layout, backend="cuda"
    )
    a_fp8_cute, a_sf_cute = mxfp8_quantize(
        a, sf_swizzle_layout=sf_layout, backend="cute-dsl"
    )

    _assert_mxfp8_quantize_exact(a, a_fp8_cuda, a_sf_cuda, sf_swizzle_layout=sf_layout)
    _assert_mxfp8_quantize_exact(a, a_fp8_cute, a_sf_cute, sf_swizzle_layout=sf_layout)
    torch.testing.assert_close(
        a_fp8_cuda.contiguous().view(torch.uint8),
        a_fp8_cute.contiguous().view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(a_sf_cuda, a_sf_cute, rtol=0, atol=0)


@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
def test_cute_dsl_compilation_cache_dtype_specific(is_sf_swizzled_layout):
    """
    Test that the CuTe-DSL compilation cache is dtype-specific.

    Different dtypes (fp16 vs bf16) should create separate cached kernels.
    """
    if not _is_mxfp8_supported(torch.device("cuda:0")):
        pytest.skip("mxfp8 quantization is not supported on compute capability < 10")

    if not is_cute_dsl_available():
        pytest.skip("CuTe-DSL is not available")

    from flashinfer.quantization.kernels.mxfp8_quantize import (
        _get_compiled_kernel_mxfp8_linear,
        _get_compiled_kernel_mxfp8_swizzled,
    )

    # Get the appropriate cache based on layout
    if is_sf_swizzled_layout:
        cache_fn = _get_compiled_kernel_mxfp8_swizzled
    else:
        cache_fn = _get_compiled_kernel_mxfp8_linear

    # Clear the cache to start fresh
    cache_fn.cache_clear()

    K = 1024
    M = 16

    # First call with float16 - should compile
    a1 = torch.randn([M, K], dtype=torch.float16, device="cuda")
    mxfp8_quantize(a1, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_fp16 = cache_fn.cache_info()
    assert cache_info_after_fp16.misses == 1, "First call (fp16) should be a cache miss"

    # Second call with bfloat16 (different dtype, same K) - should compile new kernel
    a2 = torch.randn([M, K], dtype=torch.bfloat16, device="cuda")
    mxfp8_quantize(a2, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_bf16 = cache_fn.cache_info()
    assert cache_info_after_bf16.misses == 2, (
        "Second call (bf16) should be a cache miss (dtype-specific)"
    )

    # Third call with float16 again - should hit cache
    a3 = torch.randn([M, K], dtype=torch.float16, device="cuda")
    mxfp8_quantize(a3, is_sf_swizzled_layout, backend="cute-dsl")
    cache_info_after_fp16_again = cache_fn.cache_info()
    assert cache_info_after_fp16_again.misses == 2, (
        "Third call (fp16 again) should not add miss"
    )
    assert cache_info_after_fp16_again.hits >= 1, (
        "Third call (fp16 again) should hit cache"
    )

    # Clean up
    cache_fn.cache_clear()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
