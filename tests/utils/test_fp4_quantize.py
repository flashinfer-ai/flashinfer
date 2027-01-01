import functools
import itertools
import os
from dataclasses import dataclass

import pytest
import torch
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)
from tests.utils.test_helpers.pdl import late_store
from tests.quantization.test_helpers.utils_fp4 import (
    nvfp4_global_decode_scale_te,
    nvfp4_global_encode_scale_te,
    pack_fp4_values,
    ref_fp4_quant,
    ref_fp4_quant_te,
)

from flashinfer import (
    block_scale_interleave,
    e2m1_and_ufp8sf_scale_to_float,
    fp4_quantize,
    mxfp4_quantize,
    mxfp4_dequantize,
    nvfp4_quantize,
    nvfp4_batched_quantize,
    scaled_fp4_grouped_quantize,
    silu_and_mul_nvfp4_quantize,
    silu_and_mul_scaled_nvfp4_experts_quantize,
    silu_and_mul,
    SfLayout,
)
from flashinfer.quantization.nvfp4_quantization_utils import (
    NVFP44Over6Config,
    current_nvfp4_4over6_config,
    make_nvfp4_global_scale,
    nvfp4_e4m3_max,
    resolve_nvfp4_4over6,
)
from flashinfer.quantization.fp4_quantization import NVFP4_QUANT_ENV_VARS
from flashinfer.utils import (
    get_compute_capability,
    is_sm100a_supported,
    is_sm110a_supported,
    is_sm12x_supported,
    version_at_least,
)

pytestmark = pytest.mark.long_running


def _is_fp4_supported(device: torch.device) -> bool:
    """Check if FP4 quantization is supported on this device."""
    return (
        is_sm100a_supported(device)
        or is_sm110a_supported(device)
        or is_sm12x_supported(device)
        or get_compute_capability(device)[0] == 8
        and version_at_least(torch.version.cuda, "12.8")
    )


def _skip_below_sm90(device, feature: str) -> None:
    if get_compute_capability(torch.device(device))[0] < 9:
        pytest.skip(f"{feature} requires SM90+")


DTYPES = [torch.float16, torch.bfloat16]
# The batch dimension doesn't need to be multiple of 128
SHAPES = [
    (128, 64),
    (256, 128),
    (120, 64),
    (200, 256),
    (2048, 2048),
    # 4800 / 8 = 600 column threads: a 512-thread block covers the row in two passes and the
    # second one ends inside a warp (88 = 2 * 32 + 24), so the scale-factor shuffle runs in a
    # partially active warp.
    (8, 4800),
]
BATCH_SHAPES = [
    (1, 256, 128),
    (2, 128, 64),
    (3, 256, 128),
    (1, 120, 64),
    (128, 2048, 2048),
    # TMA path (m >= 1024, k % 512 == 0) with a partial last 16-row tile per batch
    (4, 1040, 1024),
]
SEEDS = [42]
CUDA_DEVICES = ["cuda:0"]

FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max

BLOCK_SIZE = 16
FP4_BACKENDS = ["cuda", "cute-dsl"]


def swizzle_sf(
    unswizzled_sf: torch.Tensor,
    original_row: int,
    original_col: int,
    scaling_vector_size: int = 16,
) -> torch.Tensor:
    """
    Inverse of `unswizzle_sf`. Converts an unswizzled tensor back to swizzled form.

    Args:
        unswizzled_sf: Tensor of shape [row, col // scaling_vector_size].
        original_row: Original row dimension (e.g., 120).
        original_col: Original column dimension (e.g., 64).
        scaling_vector_size: Scaling factor (default 16).

    Returns:
        Swizzled tensor of shape [padded_row, padded_col // scaling_vector_size].
    """
    unswizzled_sf = unswizzled_sf.contiguous()
    factor = scaling_vector_size * 4
    padded_row = ((original_row + 128 - 1) // 128) * 128  # Next multiple of 128
    padded_col = ((original_col + factor - 1) // factor) * factor  # Next multiple of 64

    # Pad the input tensor to [padded_row, padded_col // scaling_vector_size]
    pad_rows = padded_row - original_row
    pad_cols = (padded_col - original_col) // scaling_vector_size
    padded_sf = torch.nn.functional.pad(
        unswizzled_sf,
        (0, pad_cols, 0, pad_rows),
        mode="constant",
        value=0,
    ).contiguous()

    # Reshape and transpose to reverse unswizzle_sf
    num_m_tiles = padded_row // 128
    num_k_tiles = padded_col // factor
    sf_reshaped = padded_sf.view(num_m_tiles, 4, 32, num_k_tiles, 4)  # Reverse reshape
    sf_swizzled = sf_reshaped.transpose(
        1, 3
    )  # Reverse transpose [num_m_tiles, num_k_tiles, 32, 4, 4]
    sf_swizzled = sf_swizzled.reshape(
        padded_row, padded_col // scaling_vector_size
    )  # Flatten to [128, 64]

    return sf_swizzled.contiguous()


def unswizzle_sf(
    sf: torch.Tensor, row: int, col: int, scaling_vector_size: int = 16
) -> torch.Tensor:
    factor = scaling_vector_size * 4
    num_m_tiles = (row + 128 - 1) // 128
    num_k_tiles = (col + factor - 1) // factor
    # SF layout [num_m_tiles, num_k_tiles, 32 (m_tile column major), 4 (m_tile column major), 4(k_tile)]
    sf_reshaped = sf.view(num_m_tiles, num_k_tiles, 32, 4, 4)
    sf_unswizzle = sf_reshaped.transpose(1, 3)
    sf_unswizzle = sf_unswizzle.reshape(num_m_tiles * 32 * 4, num_k_tiles * 4)
    sf_unswizzle_sliced = sf_unswizzle[:row, : (col // scaling_vector_size)]
    return sf_unswizzle_sliced.contiguous()


def _logical_mxfp4_scales(scales, rows, cols, sf_layout):
    """Read only logical SF bytes; physical padding is not a numerical contract."""
    groups = cols // 32
    row = torch.arange(rows, device=scales.device).unsqueeze(1)
    group = torch.arange(groups, device=scales.device).unsqueeze(0)
    if sf_layout == SfLayout.layout_linear:
        offsets = row * groups + group
    elif sf_layout == SfLayout.layout_128x4:
        group_tiles = (groups + 3) // 4
        offsets = (
            (row // 128) * group_tiles * 512
            + (group // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + group % 4
        )
    elif sf_layout == SfLayout.layout_8x4:
        group_tiles = (groups + 3) // 4
        offsets = (
            (row // 8) * group_tiles * 32
            + (group // 4) * 32
            + (row % 8) * 4
            + group % 4
        )
    else:
        raise ValueError(f"Unsupported MXFP4 SF layout: {sf_layout}")
    return scales.reshape(-1)[offsets].contiguous()


def _assert_mxfp4_quantization(x, quantized, scales, sf_layout):
    q_ref, scale_ref = ref_fp4_quant(x, 1.0, 32, True)
    sf_bytes = (scale_ref.contiguous().view(torch.int32) >> 23).to(torch.uint8)
    torch.testing.assert_close(quantized, pack_fp4_values(q_ref), rtol=0, atol=0)
    torch.testing.assert_close(
        _logical_mxfp4_scales(scales, x.shape[0], x.shape[1], sf_layout),
        sf_bytes,
        rtol=0,
        atol=0,
    )
    # The existing host dequantizer decodes UE8M0 by bit shifting, including
    # SF byte zero -> FP32 zero. Multiply on CPU to retain FP32 subnormals.
    decode_scale = (sf_bytes.cpu().to(torch.int32) << 23).view(torch.float32)
    return (
        q_ref.cpu().reshape(x.shape[0], -1, 32) * decode_scale.unsqueeze(-1)
    ).reshape(x.shape)


def _assert_mxfp4_dequantization(actual, expected):
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.cpu().view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
    )


@pytest.mark.parametrize("shape", [(17, 5), (128, 4), (2, 129, 7)])
@torch.inference_mode()
def test_block_scale_interleave_out_graph(shape):
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("requires FP4 block-scale interleave support")
    source = torch.randint(0, 256, shape, dtype=torch.uint8, device=device)
    reference = block_scale_interleave(source)
    output = torch.empty_like(reference)
    assert block_scale_interleave(source, out=output) is output
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        block_scale_interleave(source, out=output)
    for _ in range(3):
        source.random_(0, 256)
        output.fill_(0)
        graph.replay()
        expected = block_scale_interleave(source)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="contiguous flat tensor"):
        block_scale_interleave(source, out=output[:-1])
    with pytest.raises(ValueError, match="contiguous flat tensor"):
        block_scale_interleave(source, out=output.view(1, -1))
    with pytest.raises(ValueError, match="contiguous flat tensor"):
        block_scale_interleave(source, out=output.to(torch.bfloat16))


@pytest.mark.parametrize("backend", FP4_BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("sf_use_ue8m0", [False, True])
@pytest.mark.parametrize("is_swizzled", [False, True])
@torch.inference_mode()
def test_fp4_quantization(
    backend: str,
    dtype: torch.dtype,
    shape: tuple[int, int],
    seed: int,
    device: str,
    sf_use_ue8m0: bool,
    is_swizzled: bool,
    set_nvfp4_quant_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl":
        if not _is_cute_dsl_available():
            pytest.skip("CuTe-DSL not available")
    if not sf_use_ue8m0:
        set_nvfp4_quant_env(disable_quant_fast_math=False)
        monkeypatch.setenv("TRTLLM_DISABLE_FP4_QUANT_FAST_MATH", "0")
    torch.set_default_device(device)
    torch.manual_seed(seed)
    m, n = shape
    sf_vec_size = 32 if sf_use_ue8m0 else 16
    x = torch.randn((m, n), dtype=dtype)
    tensor_amax = torch.abs(x).max().to(torch.float32)
    if sf_use_ue8m0:
        global_scale = torch.tensor(1.0, dtype=torch.float32)
    else:
        global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax
    out, out_scale = fp4_quantize(
        x, global_scale, sf_vec_size, sf_use_ue8m0, is_swizzled, backend=backend
    )
    assert n % sf_vec_size == 0, f"cols needs to be {sf_vec_size} divisible"
    if sf_use_ue8m0:
        sf_layout = SfLayout.layout_128x4 if is_swizzled else SfLayout.layout_linear
        _assert_mxfp4_quantization(x, out, out_scale, sf_layout)
    else:
        out_ref, scale_ref = ref_fp4_quant(x, global_scale, sf_vec_size)
        scale_ref = scale_ref.to(torch.float8_e4m3fn).view(torch.uint8)
        out_ref = pack_fp4_values(out_ref)
        if is_swizzled:
            scale_ans = unswizzle_sf(
                out_scale.reshape(-1, n // sf_vec_size), m, n, sf_vec_size
            )
        else:
            scale_ans = out_scale
        torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(scale_ans, scale_ref, rtol=0, atol=0)


@pytest.mark.parametrize("sf_use_ue8m0", [False, True])
@pytest.mark.parametrize("is_swizzled", [False, True])
@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_fp4_quantize_zero_rows(sf_use_ue8m0, is_swizzled, device):
    """An input with no rows returns empty outputs and leaves no CUDA error behind.

    The launcher used to launch a zero-sized grid, which fails with
    cudaErrorInvalidValue that the next CUDA call then reports.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    n = 64
    sf_vec_size = 32 if sf_use_ue8m0 else 16
    x = torch.empty((0, n), dtype=torch.bfloat16, device=device)
    global_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    out, out_scale = fp4_quantize(
        x, global_scale, sf_vec_size, sf_use_ue8m0, is_swizzled, backend="cuda"
    )
    torch.cuda.synchronize()
    assert out.shape == (0, n // 2)
    assert out_scale.dtype == torch.uint8 and out_scale.device == out.device
    # The next kernel must run: a sticky launch error would surface here.
    assert torch.ones(4, device=device).sum().item() == 4.0


@pytest.mark.parametrize("backend", FP4_BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_scale_swizzling(
    backend: str,
    dtype: torch.dtype,
    shape: tuple[int, int],
    seed: int,
    device: str,
) -> None:
    if not _is_fp4_supported(torch.device("cuda")):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    torch.set_default_device(device)
    torch.manual_seed(seed)
    m, n = shape
    x = torch.randn((m, n), dtype=dtype)
    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    _, unswizzled_scale = fp4_quantize(
        x, global_scale, BLOCK_SIZE, False, False, backend=backend
    )
    _, swizzled_scale = fp4_quantize(
        x, global_scale, BLOCK_SIZE, False, True, backend=backend
    )
    assert n % BLOCK_SIZE == 0, f"cols needs to be {BLOCK_SIZE} divisible"
    recovered_unswizzled_scale = unswizzle_sf(
        swizzle_sf(unswizzled_scale, m, n),
        m,
        n,
    )

    # We don't expect the following since padding:
    # swizzle_sf(unswizzled_scale) == swizzled_scale
    ref_unswizzled_scale = unswizzle_sf(swizzled_scale, m, n)
    assert_equal = functools.partial(torch.testing.assert_close, rtol=0, atol=0)
    assert_equal(recovered_unswizzled_scale, unswizzled_scale)
    assert_equal(ref_unswizzled_scale, unswizzled_scale)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_block_scale_interleave(
    shape: tuple[int, int],
    seed: int,
    device: str,
) -> None:
    """Test the block_scale_interleave function directly."""
    if not _is_fp4_supported(torch.device("cuda")):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    torch.set_default_device(device)
    torch.manual_seed(seed)

    m, n = shape
    sf_vec_size = BLOCK_SIZE

    # Create a test scale factors tensor with uint8 dtype
    # The shape should be [m, n // sf_vec_size] for scale factors
    scale_shape = (m, n // sf_vec_size)
    unswizzled_sf = torch.randint(0, 256, scale_shape, dtype=torch.uint8, device=device)

    # Test the swizzling function
    swizzled_sf = block_scale_interleave(unswizzled_sf)

    # Compare against the reference implementation
    ref_swizzled_sf = swizzle_sf(unswizzled_sf, m, n, sf_vec_size)

    # Basic checks
    assert swizzled_sf.dtype == torch.uint8, f"Expected uint8, got {swizzled_sf.dtype}"
    assert swizzled_sf.device == unswizzled_sf.device, "Device mismatch"

    # Check that the output has the expected padded shape
    factor = sf_vec_size * 4
    padded_row = ((m + 128 - 1) // 128) * 128  # Next multiple of 128
    padded_col = ((n + factor - 1) // factor) * factor  # Next multiple of 64
    expected_shape = (padded_row, padded_col // sf_vec_size)
    expected_size = expected_shape[0] * expected_shape[1]

    assert expected_size == swizzled_sf.shape[0], (
        f"Expected size {expected_size}, got {swizzled_sf.shape[0]}"
    )
    assert_equal = functools.partial(torch.testing.assert_close, rtol=0, atol=0)
    assert_equal(swizzled_sf.reshape(expected_shape), ref_swizzled_sf)


@pytest.mark.parametrize("backend", FP4_BACKENDS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("sf_use_ue8m0", [True, False])
@torch.inference_mode()
def test_e2m1_dequantization(
    backend: str,
    shape: tuple[int, int],
    seed: int,
    device: str,
    sf_use_ue8m0: bool,
) -> None:
    """Test roundtrip: fp4_quantize -> e2m1_and_ufp8sf_scale_to_float."""
    if not _is_fp4_supported(torch.device("cuda")):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    torch.set_default_device(device)
    torch.manual_seed(seed)

    # Create a reasonable test tensor
    m, n = shape
    x = torch.randn((m, n), dtype=torch.float16)

    # Calculate global scale as in the other tests
    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    # Test with default common settings
    is_sf_swizzled_layout = True
    block_size = 32 if sf_use_ue8m0 else 16

    # Step 1: Quantize with fp4_quantize
    quantized_tensor, scale_factors = fp4_quantize(
        x,
        global_scale,
        block_size,
        sf_use_ue8m0,
        is_sf_swizzled_layout,
        backend=backend,
    )

    # Step 2: Dequantize with e2m1_and_ufp8sf_scale_to_float
    ufp8_type = 0 if sf_use_ue8m0 else 1
    dequantized_tensor = e2m1_and_ufp8sf_scale_to_float(
        quantized_tensor,
        scale_factors,
        1 / global_scale,
        sf_vec_size=block_size,
        ufp8_type=ufp8_type,
        is_sf_swizzled_layout=is_sf_swizzled_layout,
    )

    # Move back to device for comparison
    dequantized_tensor = dequantized_tensor.to(device)
    x_float32 = x.to(torch.float32)

    # Step 3: Compare results
    assert dequantized_tensor.shape == x.shape, (
        f"Shape mismatch: expected {x.shape}, got {dequantized_tensor.shape}"
    )
    assert dequantized_tensor.dtype == torch.float32, (
        f"Expected float32, got {dequantized_tensor.dtype}"
    )

    # Check for invalid values
    assert not torch.isnan(dequantized_tensor).any(), (
        "Dequantized tensor contains NaN values"
    )
    assert not torch.isinf(dequantized_tensor).any(), (
        "Dequantized tensor contains Inf values"
    )

    if sf_use_ue8m0:
        expected = _assert_mxfp4_quantization(
            x, quantized_tensor, scale_factors, SfLayout.layout_128x4
        )
        _assert_mxfp4_dequantization(dequantized_tensor, expected)
    else:
        torch.testing.assert_close(
            dequantized_tensor,
            x_float32,
            rtol=0.3,
            atol=0.5,
            msg="Quantize -> dequantize roundtrip failed",
        )


# =============================================================================
# MXFP4 Quantization Tests (Both Backends)
# =============================================================================

MXFP4_SHAPES = [
    # K must be a multiple of 128 so K/32 is a multiple of 4 (CUDA reshape
    # constraint for swizzled layout).
    # Small M with swizzled layout: padded_M >> M (row padding dominance)
    (1, 128),  # padded_M=128, 127 padding rows
    (1, 1024),  # padded_M=128, large K
    (3, 256),  # padded_M=128, odd M
    (16, 128),  # padded_M=128, 112 padding rows
    (64, 128),  # padded_M=128, 64 padding rows
    # Standard sizes
    (128, 128),
    (256, 128),
    (512, 256),
    (128, 1024),
    (1024, 2048),
    # Large K (column loop path in swizzled kernel)
    (128, 16384),
]
MXFP4_BACKENDS = ["cuda", "cute-dsl"]
MXFP4_INIT_DATA = ["random", "midpoints", "sf-transitions", "zeros", "tiny"]


def _mxfp4_test_input(shape, dtype, device, init_data):
    rows, cols = shape
    if init_data == "random":
        return torch.randn(shape, dtype=dtype, device=device)
    elif init_data == "zeros":
        values = torch.tensor(
            [0.0] * 32 + [-0.0] * 32 + [0.0, -0.0] * 16,
            dtype=dtype,
            device=device,
        )
        offsets = torch.arange(rows * cols, device=device) % values.numel()
        return values[offsets].reshape(shape)
    elif init_data == "midpoints":
        values = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=dtype, device=device
        )
        lower = torch.nextafter(values, torch.full_like(values, -torch.inf))
        upper = torch.nextafter(values, torch.full_like(values, torch.inf))
        values = torch.cat((lower, values, upper, -lower, -values, -upper))
        offsets = torch.arange(rows * cols, device=device) % values.numel()
        result = values[offsets].reshape(shape)
        result.reshape(-1, 32)[:, -1] = 6.0  # Fix every block's SF to one.
        return result
    elif init_data == "sf-transitions":
        values = torch.tensor(
            [0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0], dtype=dtype, device=device
        )
        values = torch.cat(
            (
                torch.nextafter(values, torch.full_like(values, -torch.inf)),
                values,
                torch.nextafter(values, torch.full_like(values, torch.inf)),
            )
        )
    elif init_data == "tiny":
        limits = torch.finfo(dtype)
        tiny = limits.tiny
        values = torch.tensor(
            [tiny / 128, tiny / 2, tiny, 2 * tiny, 4 * tiny, 8 * tiny],
            dtype=dtype,
            device=device,
        )
        thresholds = torch.tensor([3 * tiny, 6 * tiny], dtype=dtype, device=device)
        values = torch.cat(
            (
                values,
                torch.nextafter(thresholds, torch.full_like(thresholds, -torch.inf)),
                thresholds,
                torch.nextafter(thresholds, torch.full_like(thresholds, torch.inf)),
                torch.tensor([limits.max], dtype=dtype, device=device),
            )
        )
    else:
        raise ValueError(f"Unsupported MXFP4 input pattern: {init_data}")
    offsets = torch.arange(rows * cols // 32, device=device) % values.numel()
    block_amax = values[offsets].float()
    pattern = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32, device=device)
    return (block_amax[:, None] * pattern).to(dtype).reshape(shape)


def _is_cute_dsl_available():
    """Check if CuTe-DSL is available."""
    try:
        from flashinfer.cute_dsl import is_cute_dsl_available

        if not is_cute_dsl_available():
            return False
        import torch as _torch

        if _torch.cuda.is_available():
            from flashinfer.cute_dsl.utils import is_cute_dsl_arch_supported

            return is_cute_dsl_arch_supported(*_torch.cuda.get_device_capability(0))
        return True
    except ImportError:
        return False


@pytest.mark.parametrize("backend", MXFP4_BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", MXFP4_SHAPES)
@pytest.mark.parametrize("init_data", MXFP4_INIT_DATA)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_mxfp4_quantize_roundtrip(
    backend: str,
    dtype: torch.dtype,
    shape: tuple[int, int],
    init_data: str,
    device: str,
) -> None:
    """Test MXFP4 quantization roundtrip for both backends."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x = _mxfp4_test_input(shape, dtype, device, init_data)

    # Test specified backend
    quant_out, scale_out = mxfp4_quantize(x, backend=backend)

    # Basic shape checks
    assert quant_out.shape == (m, n // 2), (
        f"Expected shape ({m}, {n // 2}), got {quant_out.shape}"
    )
    assert quant_out.dtype == torch.uint8, f"Expected uint8, got {quant_out.dtype}"
    assert scale_out.dtype == torch.uint8, f"Expected uint8, got {scale_out.dtype}"

    # Check roundtrip with mxfp4_dequantize
    dq_out = mxfp4_dequantize(quant_out, scale_out)

    # Compare decoded bits too: rounding maximum BF16 inputs to E2M1 can
    # legitimately overflow FP32 during dequantization.
    expected = _assert_mxfp4_quantization(
        x, quant_out, scale_out, SfLayout.layout_128x4
    )
    _assert_mxfp4_dequantization(dq_out, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", MXFP4_SHAPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_mxfp4_quantize_backend_parity(
    dtype: torch.dtype,
    shape: tuple[int, int],
    device: str,
) -> None:
    """Test that CUDA and CuTe-DSL backends produce matching results."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x = torch.randn((m, n), dtype=dtype)

    # Get results from both backends
    quant_cuda, scale_cuda = mxfp4_quantize(x, backend="cuda")
    quant_cute, scale_cute = mxfp4_quantize(x, backend="cute-dsl")

    # Shape should match
    assert quant_cuda.shape == quant_cute.shape, "Quantized output shape mismatch"
    assert scale_cuda.shape == scale_cute.shape, "Scale output shape mismatch"

    # Dequantize both and compare
    dq_cuda = mxfp4_dequantize(quant_cuda, scale_cuda)
    dq_cute = mxfp4_dequantize(quant_cute, scale_cute)

    expected_cuda = _assert_mxfp4_quantization(
        x, quant_cuda, scale_cuda, SfLayout.layout_128x4
    )
    expected_cute = _assert_mxfp4_quantization(
        x, quant_cute, scale_cute, SfLayout.layout_128x4
    )
    _assert_mxfp4_dequantization(dq_cuda, expected_cuda)
    _assert_mxfp4_dequantization(dq_cute, expected_cute)
    torch.testing.assert_close(quant_cuda, quant_cute, rtol=0, atol=0)
    torch.testing.assert_close(
        _logical_mxfp4_scales(scale_cuda, m, n, SfLayout.layout_128x4),
        _logical_mxfp4_scales(scale_cute, m, n, SfLayout.layout_128x4),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        dq_cuda.view(torch.int32), dq_cute.view(torch.int32), rtol=0, atol=0
    )


MXFP4_SF_LAYOUTS = [
    SfLayout.layout_128x4,
    SfLayout.layout_8x4,
    SfLayout.layout_linear,
]


@pytest.mark.parametrize("sf_layout", MXFP4_SF_LAYOUTS)
@pytest.mark.parametrize("init_data", MXFP4_INIT_DATA)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_mxfp4_quantize_layout(
    sf_layout: SfLayout, init_data: str, device: str
) -> None:
    """Test MXFP4 quantize/dequantize with the requested scale layout."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("MXFP4 requires compute capability >= 10 and CUDA >= 12.8")

    torch.manual_seed(42)
    # Exercise row padding (127 -> 128) and SF-column padding (96 / 32 = 3 -> 4).
    x = _mxfp4_test_input((127, 96), torch.bfloat16, device, init_data)
    quantized, scales = mxfp4_quantize(x, sfLayout=sf_layout)
    dequantized = mxfp4_dequantize(quantized, scales, sfLayout=sf_layout)
    expected = _assert_mxfp4_quantization(x, quantized, scales, sf_layout)
    _assert_mxfp4_dequantization(dequantized, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", MXFP4_SHAPES)
@pytest.mark.parametrize("sf_layout", MXFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_mxfp4_quantize_layout_backend_parity(
    dtype: torch.dtype,
    shape: tuple[int, int],
    sf_layout: SfLayout,
    device: str,
) -> None:
    """Test that CUDA and CuTe-DSL backends agree across MXFP4 SF layouts.

    Uses the low-level fp4_quantize API to verify underlying backend agreement.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x = torch.randn((m, n), dtype=dtype)

    is_sf_swizzled_layout = sf_layout != SfLayout.layout_linear
    is_sf_8x4_layout = sf_layout == SfLayout.layout_8x4

    # MXFP4 uses sf_use_ue8m0=True and sf_vec_size=32. global_scale is unused
    # in the MXFP4 path but the kernel signature still expects a value.
    global_scale = torch.tensor([1.0], dtype=torch.float32, device=device)

    quant_cuda, scale_cuda = fp4_quantize(
        x,
        global_scale,
        sf_vec_size=32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=is_sf_swizzled_layout,
        is_sf_8x4_layout=is_sf_8x4_layout,
        backend="cuda",
    )
    quant_cute, scale_cute = fp4_quantize(
        x,
        global_scale,
        sf_vec_size=32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=is_sf_swizzled_layout,
        is_sf_8x4_layout=is_sf_8x4_layout,
        backend="cute-dsl",
    )

    assert quant_cuda.shape == quant_cute.shape, (
        f"Quantized output shape mismatch for {sf_layout.name}"
    )
    _assert_mxfp4_quantization(x, quant_cuda, scale_cuda, sf_layout)
    _assert_mxfp4_quantization(x, quant_cute, scale_cute, sf_layout)
    torch.testing.assert_close(quant_cuda, quant_cute, rtol=0, atol=0)
    torch.testing.assert_close(
        _logical_mxfp4_scales(scale_cuda, m, n, sf_layout),
        _logical_mxfp4_scales(scale_cute, m, n, sf_layout),
        rtol=0,
        atol=0,
    )


# =============================================================================
# NVFP4 Quantization Tests (Both Backends)
# =============================================================================

NVFP4_SHAPES = [
    # K must be a multiple of 64 so K/16 is a multiple of 4 (CUDA reshape
    # constraint for swizzled layout).
    # Small M with swizzled layout: padded_M >> M (row padding dominance)
    (1, 64),  # padded_M=128, 127 padding rows
    (1, 1024),  # padded_M=128, large K
    (3, 128),  # padded_M=128 (128x4) or 8 (8x4), odd M
    (16, 64),  # padded_M=128, 112 padding rows
    (64, 128),  # padded_M=128, 64 padding rows
    # Standard sizes
    (128, 64),
    (256, 128),
    (512, 256),
    (128, 1024),
    (1024, 2048),
    # Large K (column loop path in swizzled kernel)
    (128, 16384),
]
NVFP4_BACKENDS = ["cuda", "cute-dsl"]
NVFP4_SF_LAYOUTS = [SfLayout.layout_128x4, SfLayout.layout_8x4, SfLayout.layout_linear]
# Roundtrip test only for layouts the dequantizer supports (128x4 and linear)
NVFP4_ROUNDTRIP_SF_LAYOUTS = [SfLayout.layout_128x4, SfLayout.layout_linear]


@dataclass(frozen=True, kw_only=True)
class NVFP44Over6TestConfig(NVFP44Over6Config):
    id: str


NVFP4_TE_REFERENCE_CONFIGS = [
    None,
    NVFP44Over6TestConfig(
        id="4over6-mae-e4m3-448-exact",
        e4m3_max=448,
        err_mode="MAE",
    ),
    NVFP44Over6TestConfig(
        id="4over6-mae-e4m3-448-fp16",
        e4m3_max=448,
        err_mode="MAE",
        err_use_fast_math=True,
    ),
    NVFP44Over6TestConfig(
        id="4over6-mae-e4m3-256-exact",
        e4m3_max=256,
        err_mode="MAE",
    ),
    NVFP44Over6TestConfig(
        id="4over6-mae-e4m3-256-fp16",
        e4m3_max=256,
        err_mode="MAE",
        err_use_fast_math=True,
    ),
    NVFP44Over6TestConfig(
        id="4over6-mse-e4m3-448-exact",
        e4m3_max=448,
        err_mode="MSE",
    ),
    NVFP44Over6TestConfig(
        id="4over6-mse-e4m3-448-fp16",
        e4m3_max=448,
        err_mode="MSE",
        err_use_fast_math=True,
    ),
    NVFP44Over6TestConfig(
        id="4over6-mse-e4m3-256-exact",
        e4m3_max=256,
        err_mode="MSE",
    ),
    NVFP44Over6TestConfig(
        id="4over6-mse-e4m3-256-fp16",
        e4m3_max=256,
        err_mode="MSE",
        err_use_fast_math=True,
    ),
]


def _nvfp4_te_reference_case_id(case) -> str:
    config = case[5]
    return "nvfp4" if config is None else config.id


NVFP4_DEFAULT_4OVER6_CONFIGS = [
    None,
    NVFP44Over6TestConfig(
        id="4over6-mae-e4m3-448",
        e4m3_max=448,
        err_mode="MAE",
        err_use_fast_math=False,
    ),
]


def _te_ref_scale_bytes_for_layout(
    scale_ref: torch.Tensor,
    sf_layout: SfLayout,
) -> torch.Tensor:
    scale_ref = scale_ref.view(torch.uint8)

    if sf_layout == SfLayout.layout_linear:
        return scale_ref
    if sf_layout == SfLayout.layout_128x4:
        rows = ((scale_ref.shape[0] + 127) // 128) * 128
        cols = ((scale_ref.shape[1] + 3) // 4) * 4
        return block_scale_interleave(scale_ref).reshape(rows, cols)
    if sf_layout == SfLayout.layout_8x4:
        rows = ((scale_ref.shape[0] + 7) // 8) * 8
        cols = ((scale_ref.shape[1] + 3) // 4) * 4
        # Vectorized 8x4 swizzle: flat_offset =
        #   m_tile * (cols//4) * 32 + k_tile * 32 + inner_m * 4 + inner_k
        row_idx = torch.arange(scale_ref.shape[0], device=scale_ref.device).unsqueeze(1)
        col_idx = torch.arange(scale_ref.shape[1], device=scale_ref.device).unsqueeze(0)
        flat_offset = (
            (row_idx // 8) * (cols // 4) * 32
            + (col_idx // 4) * 32
            + (row_idx % 8) * 4
            + col_idx % 4
        )
        expected = torch.zeros(
            rows * cols,
            dtype=torch.uint8,
            device=scale_ref.device,
        )
        expected[flat_offset.reshape(-1)] = scale_ref.reshape(-1)
        return expected.view(rows, cols)
    raise ValueError(f"Unknown scale-factor layout: {sf_layout}")


@pytest.fixture(autouse=True)
def restore_default_device():
    """Restore torch's default device, which tests here set and other test files inherit."""
    previous = torch.get_default_device()
    yield
    torch.set_default_device(previous)


@pytest.fixture(autouse=True)
def set_nvfp4_quant_env():
    """Set NVFP4 quantization env vars for one test."""
    env_names = NVFP4_QUANT_ENV_VARS + ("TRTLLM_DISABLE_FP4_QUANT_FAST_MATH",)
    original_values = {name: os.environ.get(name, None) for name in env_names}

    def _set_bool_env(name: str, value: bool | None):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = "1" if value else "0"

    def _set_str_env(name: str, value: str | None):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _set_env(
        nvfp4_4over6_config: NVFP44Over6TestConfig | None = None,
        disable_quant_fast_math: bool | None = None,
    ):
        use_4over6 = nvfp4_4over6_config is not None
        nvfp4_4over6_err_mode = None
        nvfp4_4over6_err_use_fast_math = None
        e4m3_max_is_256 = None
        if nvfp4_4over6_config is not None:
            nvfp4_4over6_err_mode = nvfp4_4over6_config.err_mode_name
            nvfp4_4over6_err_use_fast_math = nvfp4_4over6_config.err_use_fast_math
            e4m3_max_is_256 = nvfp4_4over6_config.e4m3_max == 256
        _set_bool_env("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", disable_quant_fast_math)
        _set_bool_env("TRTLLM_DISABLE_FP4_QUANT_FAST_MATH", disable_quant_fast_math)
        _set_bool_env("FLASHINFER_NVFP4_4OVER6", use_4over6)
        _set_str_env("FLASHINFER_NVFP4_4OVER6_ERR_MODE", nvfp4_4over6_err_mode)
        _set_bool_env(
            "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH",
            nvfp4_4over6_err_use_fast_math,
        )
        _set_bool_env("FLASHINFER_NVFP4_4OVER6_E4M3_USE_256", e4m3_max_is_256)

    _set_env()
    yield _set_env

    for name, value in original_values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.mark.parametrize(
    "disable_fp4_quant_fast_math", [True, False], ids=["quant-strict", "quant-fast"]
)
@parametrize_product(
    {
        "dtype": DTYPES,
        "shape": NVFP4_SHAPES,
        "sf_layout": NVFP4_SF_LAYOUTS,
        "init_data": ["random", "boundary", "zeros", "maxes", "sf-underflow"],
        "per_token_activation": [False, True],
        "nvfp4_4over6_config": NVFP4_TE_REFERENCE_CONFIGS,
        "backend": NVFP4_BACKENDS,
        "device": CUDA_DEVICES,
    },
    regular=pairwise_product_cases,
    ids=_nvfp4_te_reference_case_id,
)
@torch.inference_mode()
def test_nvfp4_quantize_te_reference(
    backend: str,
    dtype: torch.dtype,
    shape: tuple[int, int],
    sf_layout: SfLayout,
    init_data: str,
    per_token_activation: bool,
    nvfp4_4over6_config: NVFP44Over6TestConfig | None,
    disable_fp4_quant_fast_math: bool,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """NVFP4 quantization should match the Python reference bitwise."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    if init_data == "random":
        x = torch.randn((m, n), dtype=dtype)
        if m > 1:
            x[0].zero_()
    elif init_data == "boundary":
        base = torch.linspace(-12.0, 12.0, steps=n // 2, dtype=torch.float32)
        eps = torch.full_like(base, 1e-3)
        eps = torch.maximum(eps, 1e-4 * torch.ones_like(base))
        row = torch.empty(n, dtype=torch.float32)
        row[0::2] = base - eps
        row[1::2] = base + eps
        x = row.unsqueeze(0).repeat(m, 1).to(dtype=dtype)
    elif init_data == "zeros":
        x = torch.zeros((m, n), dtype=dtype)
    elif init_data == "maxes":
        x = torch.full((m, n), torch.finfo(dtype).max, dtype=dtype)
    elif init_data == "sf-underflow":
        x = torch.zeros((m, n), dtype=dtype)
        x[:, :16] = torch.tensor([2**-24, -(2**-24), 0.0, -0.0] * 4, dtype=dtype)
        # Unit standard encode scale with a separate nonzero block whose SF rounds to zero.
        x[:, -1] = 2688.0
    else:
        raise ValueError(f"Unknown init_data: {init_data}")

    per_token_global_scale_inv = None
    if per_token_activation:
        global_amax = torch.abs(x).max(dim=1).values.to(torch.float32)
        per_token_global_scale_inv = nvfp4_global_decode_scale_te(
            torch.ones((), dtype=torch.float32, device=x.device),
            nvfp4_4over6_config,
        )
    else:
        global_amax = torch.abs(x).max().to(torch.float32)
        global_scale = nvfp4_global_encode_scale_te(
            global_amax,
            nvfp4_4over6_config,
        )

    q_ref, scale_ref, decode_ref, _ = ref_fp4_quant_te(
        x,
        global_amax,
        per_token_rowwise=per_token_activation,
        nvfp4_4over6_config=nvfp4_4over6_config,
        disable_fp4_quant_fast_math=disable_fp4_quant_fast_math,
        global_scale_inv=per_token_global_scale_inv,
    )
    expected_scale = _te_ref_scale_bytes_for_layout(scale_ref, sf_layout)

    set_nvfp4_quant_env(
        nvfp4_4over6_config=nvfp4_4over6_config,
        disable_quant_fast_math=disable_fp4_quant_fast_math,
    )
    if per_token_activation:
        q_out, scale_out, per_token_scale = nvfp4_quantize(
            x,
            per_token_global_scale_inv,
            sfLayout=sf_layout,
            per_token_activation=True,
            backend=backend,
        )
        torch.testing.assert_close(
            per_token_scale.view(torch.int32),
            decode_ref.view(torch.int32),
            rtol=0,
            atol=0,
        )
    else:
        q_out, scale_out = nvfp4_quantize(
            x,
            global_scale,
            sfLayout=sf_layout,
            backend=backend,
        )
    torch.testing.assert_close(q_out, pack_fp4_values(q_ref), rtol=0, atol=0)
    torch.testing.assert_close(scale_out, expected_scale, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(128, 64), (1024, 512)])
@pytest.mark.parametrize("scale_offset", [-1, 0, 1], ids=["below", "midpoint", "above"])
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_zero_scale_boundary(
    dtype: torch.dtype,
    shape: tuple[int, int],
    scale_offset: int,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """Preserve the E4M3 zero midpoint in ordinary and TMA quantization paths."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    set_nvfp4_quant_env(disable_quant_fast_math=False)

    m, n = shape
    x = torch.tensor([6.0, -6.0, 0.0, -0.0], dtype=dtype, device=device).repeat(
        m, n // 4
    )
    # With block AMAX 6, the pre-conversion scale equals global_scale. E4M3
    # rounds 2**-10 to even zero; its next FP32 neighbor must remain nonzero.
    global_scale = torch.tensor([2**-10], dtype=torch.float32, device=device)
    if scale_offset:
        global_scale = torch.nextafter(
            global_scale, torch.full_like(global_scale, scale_offset * torch.inf)
        )
    q_ref, scale_ref = ref_fp4_quant(x, global_scale, 16)
    scale_ref = scale_ref.to(torch.float8_e4m3fn)
    torch.testing.assert_close(
        scale_ref.view(torch.uint8),
        torch.full_like(scale_ref, int(scale_offset > 0), dtype=torch.uint8),
        rtol=0,
        atol=0,
    )
    expected_q = pack_fp4_values(q_ref)
    expected_scale = _te_ref_scale_bytes_for_layout(scale_ref, SfLayout.layout_128x4)

    quantized, scales = nvfp4_quantize(
        x, global_scale, backend="cuda", nvfp4_4over6=None
    )
    torch.testing.assert_close(quantized, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scale, rtol=0, atol=0)

    batched_quantized, batched_scales = nvfp4_batched_quantize(
        x.unsqueeze(0).repeat(2, 1, 1), global_scale, nvfp4_4over6=None
    )
    torch.testing.assert_close(
        batched_quantized, expected_q.unsqueeze(0).repeat(2, 1, 1), rtol=0, atol=0
    )
    torch.testing.assert_close(
        batched_scales, expected_scale.reshape(1, -1).repeat(2, 1), rtol=0, atol=0
    )


@pytest.mark.parametrize("backend", NVFP4_BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NVFP4_SHAPES)
@pytest.mark.parametrize("sf_layout", NVFP4_ROUNDTRIP_SF_LAYOUTS)
@pytest.mark.parametrize("per_token_activation", [False, True])
@pytest.mark.parametrize(
    "nvfp4_4over6_config",
    NVFP4_DEFAULT_4OVER6_CONFIGS,
    ids=lambda config: "nvfp4" if config is None else config.id,
)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_roundtrip(
    backend: str,
    dtype: torch.dtype,
    shape: tuple[int, int],
    sf_layout: SfLayout,
    per_token_activation: bool,
    nvfp4_4over6_config: NVFP44Over6TestConfig | None,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """Test NVFP4 quantization roundtrip for both backends and layouts."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    set_nvfp4_quant_env(nvfp4_4over6_config=nvfp4_4over6_config)

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x = torch.randn((m, n), dtype=dtype)

    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = nvfp4_global_encode_scale_te(
        tensor_amax,
        nvfp4_4over6_config,
    )
    per_token_global_scale_inv = nvfp4_global_decode_scale_te(
        torch.ones((), dtype=torch.float32, device=device),
        nvfp4_4over6_config,
    )

    if per_token_activation:
        quant_out, scale_out, per_token_scale = nvfp4_quantize(
            x,
            per_token_global_scale_inv,
            sfLayout=sf_layout,
            backend=backend,
            per_token_activation=True,
        )
        dequant_global_scale = torch.ones(1, dtype=torch.float32, device=device)
    else:
        quant_out, scale_out = nvfp4_quantize(
            x, global_scale, sfLayout=sf_layout, backend=backend
        )
        dequant_global_scale = nvfp4_global_decode_scale_te(
            tensor_amax,
            nvfp4_4over6_config,
        )

    # Basic shape checks
    assert quant_out.shape == (m, n // 2), (
        f"Expected shape ({m}, {n // 2}), got {quant_out.shape}"
    )
    assert quant_out.dtype == torch.uint8, f"Expected uint8, got {quant_out.dtype}"
    assert scale_out.dtype == torch.uint8, f"Expected uint8, got {scale_out.dtype}"

    is_swizzled = sf_layout != SfLayout.layout_linear

    # Dequantize round-trip
    dq_out = e2m1_and_ufp8sf_scale_to_float(
        quant_out,
        scale_out,
        dequant_global_scale,
        sf_vec_size=16,
        ufp8_type=1,
        is_sf_swizzled_layout=is_swizzled,
    )
    dq_out = dq_out.to(device)
    if per_token_activation:
        dq_out *= per_token_scale.view(-1, 1)

    # Compare decoded bits too: rounding maximum BF16 inputs to E2M1 can
    # legitimately overflow FP32 during dequantization.
    # Verify roundtrip is reasonably accurate
    torch.testing.assert_close(
        dq_out.to(torch.float32),
        x.to(torch.float32),
        rtol=0.3,
        atol=0.5,
        msg=f"{backend} {sf_layout.name} NVFP4 quantize -> dequantize roundtrip failed",
    )


@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("m", [1, 17, 130])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_per_token_out_scale_fold(
    sf_layout: SfLayout, m: int, dtype: torch.dtype, device: str
) -> None:
    """``out_scale`` must fold into ``per_token_scale`` alone, and the padding
    rows of the scale buffer (``torch.empty``, filled by the kernel) must still
    come back zeroed. ``m=1`` with ``128x4`` is the sharpest case: 127 of the
    128 rows are padding.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.manual_seed(0)
    k = 256
    x = torch.randn((m, k), dtype=dtype, device=device)
    global_scale_inv = torch.tensor(1.0 / (448 * 6), dtype=torch.float32, device=device)
    out_scale = torch.tensor(3.0, dtype=torch.float32, device=device)

    def _quantize(layout: SfLayout, **kwargs):
        return nvfp4_quantize(
            x,
            global_scale_inv,
            sfLayout=layout,
            per_token_activation=True,
            backend="cute-dsl",
            **kwargs,
        )

    q_base, sf_base, per_token_base = _quantize(sf_layout)
    q_fold, sf_fold, per_token_fold = _quantize(sf_layout, out_scale=out_scale)

    torch.testing.assert_close(q_fold, q_base, rtol=0, atol=0)
    torch.testing.assert_close(sf_fold, sf_base, rtol=0, atol=0)
    # One fp32 multiply on both sides, so the fold is exact.
    torch.testing.assert_close(
        per_token_fold, per_token_base * out_scale, rtol=0, atol=0
    )

    # The linear layout has no padding, so swizzling it with the reference
    # helper (which pads with zeros) gives the full expected buffer, padding
    # rows included.
    if sf_layout != SfLayout.layout_linear:
        _, sf_linear, _ = _quantize(SfLayout.layout_linear)
        expected_sf = _te_ref_scale_bytes_for_layout(sf_linear, sf_layout)
        torch.testing.assert_close(sf_fold, expected_sf, rtol=0, atol=0)


# Row widths that exercise every CTA shape of the register-resident per-token
# CuTe-DSL kernel: 128 threads with masked threads (k=1536: 96 blocks), one
# block per thread at 512 threads (k=7168, 8192), 2..4 blocks per thread
# (k=16384, 18432, 28672) and the two-pass fallback above 8 blocks per thread
# (k=69632: 4352 blocks). m covers a single row, an odd tail and a tail past
# one 128-row scale tile.
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", [1536, 7168, 8192, 16384, 18432, 28672, 69632])
@pytest.mark.parametrize("m", [1, 17, 130])
@pytest.mark.parametrize(
    "sf_layout", [SfLayout.layout_128x4, SfLayout.layout_8x4, SfLayout.layout_linear]
)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_per_token_cute_dsl_wide_rows(
    dtype: torch.dtype, k: int, m: int, sf_layout: SfLayout, device: str
) -> None:
    """The per-token CuTe-DSL kernel must stay bitwise equal to the CUDA
    per-token kernel (fp4 bytes, block scales including padding, per-token
    scales) for every row width the kernel specialises on."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.manual_seed(0)
    x = torch.randn((m, k), dtype=dtype, device=device) * 3.0
    # a zero row and a row with one huge element stress the amax paths
    if m > 1:
        x[1].zero_()
        x[m - 1, k // 2] = 4096.0
    global_scale_inv = torch.tensor(1.0 / (448 * 6), dtype=torch.float32, device=device)

    outs = {}
    for backend in ("cuda", "cute-dsl"):
        outs[backend] = nvfp4_quantize(
            x,
            global_scale_inv,
            sfLayout=sf_layout,
            per_token_activation=True,
            backend=backend,
        )
    q_cuda, sf_cuda, pts_cuda = outs["cuda"]
    q_cute, sf_cute, pts_cute = outs["cute-dsl"]
    torch.testing.assert_close(q_cute, q_cuda, rtol=0, atol=0)
    torch.testing.assert_close(sf_cute.reshape(-1), sf_cuda.reshape(-1), rtol=0, atol=0)
    torch.testing.assert_close(pts_cute, pts_cuda, rtol=0, atol=0)
    # the per-token scale is the row absmax on the [-448*6, 448*6] encode range
    expected = x.float().abs().amax(dim=1) * global_scale_inv
    torch.testing.assert_close(pts_cute, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("m", [1, 17, 300])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_cuda_quantize_partial_warp_and_non_warp_block_dim(
    m: int, dtype: torch.dtype, device: str
) -> None:
    """Regression test for #14668 (cvt_sf_group_shfl_mask): verify the CUDA
    quantization kernels when a warp straddles a swizzled SF column-padding
    boundary or when blockDim.x is not a multiple of 32."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("FP4/MXFP8 requires compute capability >= 10 and CUDA >= 12.8")

    from flashinfer import mxfp8_quantize

    torch.manual_seed(7)
    gs = torch.ones(1, dtype=torch.float32, device=device)

    # 1. MXFP8 (SF_VEC_SIZE=32) with n=96 (3 SF blocks -> 1 padding block in 128x4)
    #    and n=2080 (65 SF blocks -> multi-pass partial warp).
    for n in (96, 2080):
        x = torch.randn((m, n), dtype=dtype, device=device)
        q_swz, sf_swz = mxfp8_quantize(x, is_sf_swizzled_layout=True, backend="cuda")
        q_lin, sf_lin = mxfp8_quantize(x, is_sf_swizzled_layout=False, backend="cuda")
        torch.testing.assert_close(
            q_swz.view(torch.uint8), q_lin.view(torch.uint8), rtol=0, atol=0
        )
        if _is_cute_dsl_available():
            q_cute, sf_cute = mxfp8_quantize(
                x, is_sf_swizzled_layout=True, backend="cute-dsl"
            )
            torch.testing.assert_close(
                q_swz.view(torch.uint8), q_cute.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(
                sf_swz.reshape(-1), sf_cute.reshape(-1), rtol=0, atol=0
            )

    # 2. MXFP4 (SF_VEC_SIZE=32): n=1600 launches blockDim.x=200 (last warp has 8
    #    lanes); FP8->MXFP4 with n=64 launches blockDim.x=4 (4 lanes in warp).
    x_1600 = torch.randn((m, 1600), dtype=dtype, device=device)
    q_mxfp4_swz, _ = fp4_quantize(
        x_1600, gs, sf_vec_size=32, sf_use_ue8m0=True, is_sf_swizzled_layout=True
    )
    q_mxfp4_lin, _ = fp4_quantize(
        x_1600, gs, sf_vec_size=32, sf_use_ue8m0=True, is_sf_swizzled_layout=False
    )
    torch.testing.assert_close(q_mxfp4_swz, q_mxfp4_lin, rtol=0, atol=0)

    x_fp8_64 = torch.randn((m, 64), dtype=dtype, device=device).to(torch.float8_e4m3fn)
    q_fp8_swz, _ = fp4_quantize(
        x_fp8_64, gs, sf_vec_size=32, sf_use_ue8m0=True, is_sf_swizzled_layout=True
    )
    q_fp8_lin, _ = fp4_quantize(
        x_fp8_64, gs, sf_vec_size=32, sf_use_ue8m0=True, is_sf_swizzled_layout=False
    )
    torch.testing.assert_close(q_fp8_swz, q_fp8_lin, rtol=0, atol=0)

    # 3. NVFP4 (SF_VEC_SIZE=16) with n=48 (3 SF blocks -> 1 padding block in 128x4),
    #    both standard and 4over6 recipes.
    x_48 = torch.randn((m, 48), dtype=dtype, device=device)
    for cfg in (None, NVFP44Over6Config(e4m3_max=256)):
        q_nv_swz, _ = nvfp4_quantize(
            x_48, gs, sfLayout=SfLayout.layout_128x4, backend="cuda", nvfp4_4over6=cfg
        )
        q_nv_lin, _ = nvfp4_quantize(
            x_48, gs, sfLayout=SfLayout.layout_linear, backend="cuda", nvfp4_4over6=cfg
        )
        torch.testing.assert_close(q_nv_swz, q_nv_lin, rtol=0, atol=0)


@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_nvfp4_quantize_out_scale_rejected_off_the_fold_path(device: str) -> None:
    """``out_scale`` is only folded by the per-token CuTe-DSL kernel; the paths
    that would drop it silently must refuse it."""
    x = torch.randn((8, 64), dtype=torch.bfloat16, device=device)
    scale = torch.tensor(1.0 / (448 * 6), dtype=torch.float32, device=device)
    out_scale = torch.tensor(2.0, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="out_scale"):
        nvfp4_quantize(
            x, scale, per_token_activation=True, backend="cuda", out_scale=out_scale
        )
    with pytest.raises(ValueError, match="out_scale"):
        nvfp4_quantize(x, scale, backend="cute-dsl", out_scale=out_scale)


# =============================================================================
# Explicit 4over6 recipes via the public ``nvfp4_4over6=`` parameter
# =============================================================================
# Everything above drives 4over6 through ``set_nvfp4_quant_env``, i.e. the
# omitted-argument path that reads the environment.  The tests below drive it
# through the parameter instead.  The headline acceptance criterion of issue
# #5141 is that several recipes can be exercised in ONE process without
# mutating ``os.environ``, so those tests must not call the fixture at all.

# Kept small on purpose: each distinct recipe is a separate CuTe-DSL kernel
# compilation, and the TE-reference test above already sweeps all eight.
EXPLICIT_4OVER6_SETTINGS = [
    None,
    NVFP44Over6Config(),
    NVFP44Over6Config(err_mode="MSE", e4m3_max=256),
]

# One small, forgiving shape: these tests are about which recipe reached the
# kernel, not about shape coverage.
FOUR_OVER_SIX_SHAPE = (256, 128)


def _assert_env_does_not_enable_4over6() -> None:
    """Fail loudly if ambient environment could be supplying the recipe.

    Note the autouse ``set_nvfp4_quant_env`` fixture leaves
    ``FLASHINFER_NVFP4_4OVER6`` *present* with the value ``"0"`` rather than
    deleted, so this asserts the stronger and more meaningful property — the
    environment resolves to "4over6 off" — instead of literal absence.
    """
    assert current_nvfp4_4over6_config() is None, (
        "the environment enables 4over6; this test proves the nvfp4_4over6= "
        "parameter works on its own and would pass for the wrong reason: "
        + repr({name: os.environ.get(name) for name in NVFP4_QUANT_ENV_VARS})
    )


def _quantize_with_setting(x, setting, sf_layout, backend, per_token_activation):
    """Quantize ``x`` with one 4over6 setting, deriving the scale from it.

    The global scale and the kernel MUST come from the same recipe: the E4M3
    clamp appears in both, and a mismatch silently rescales the tensor.
    """
    global_scale = make_nvfp4_global_scale(
        x, per_token_activation, nvfp4_4over6_config=setting
    )
    return nvfp4_quantize(
        x,
        global_scale,
        sfLayout=sf_layout,
        backend=backend,
        per_token_activation=per_token_activation,
        nvfp4_4over6=setting,
    )


@pytest.mark.parametrize("backend", NVFP4_BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_recipes_coexist_in_one_process(
    backend: str,
    dtype: torch.dtype,
    device: str,
) -> None:
    """Three recipes, one process, zero ``os.environ`` mutation.

    Two independent claims:

    * The three recipes really are three different quantizations — if the
      parameter were dropped on the floor they would all be identical.
    * Re-running the FIRST recipe after the other two reproduces it
      bit-for-bit.  That is the regression guard for the caching layers: a
      ``@functools.cache``'d kernel getter keyed on too little, or a CuTe-DSL
      on-disk artifact whose name omits the recipe, would serve recipe #3's
      binary for recipe #1 on the second call.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    _assert_env_does_not_enable_4over6()

    torch.set_default_device(device)
    torch.manual_seed(42)
    m, n = FOUR_OVER_SIX_SHAPE
    x = torch.randn((m, n), dtype=dtype)
    sf_layout = SfLayout.layout_128x4

    first = EXPLICIT_4OVER6_SETTINGS[0]
    baseline = _quantize_with_setting(x, first, sf_layout, backend, False)

    outputs = {repr(first): baseline}
    for setting in EXPLICIT_4OVER6_SETTINGS[1:]:
        outputs[repr(setting)] = _quantize_with_setting(
            x, setting, sf_layout, backend, False
        )

    keys = list(outputs)
    for i, a_key in enumerate(keys):
        for b_key in keys[i + 1 :]:
            q_a, sf_a = outputs[a_key]
            q_b, sf_b = outputs[b_key]
            assert not (torch.equal(q_a, q_b) and torch.equal(sf_a, sf_b)), (
                f"{a_key} and {b_key} produced identical output on {backend}"
            )

    # Re-run the first recipe last: proves recipes 2 and 3 did not poison its
    # in-memory cache entry or its on-disk CuTe-DSL artifact.
    replay_q, replay_sf = _quantize_with_setting(x, first, sf_layout, backend, False)
    torch.testing.assert_close(replay_q, baseline[0], rtol=0, atol=0)
    torch.testing.assert_close(replay_sf, baseline[1], rtol=0, atol=0)


@pytest.mark.parametrize("backend", NVFP4_BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("setting", EXPLICIT_4OVER6_SETTINGS, ids=repr)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_explicit_recipe_matches_te_reference(
    backend: str,
    dtype: torch.dtype,
    setting,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """An explicitly pinned recipe must be *correct*, not merely different.

    Uses the fixture for one thing only — ``disable_quant_fast_math=True``,
    selecting the strict TE arithmetic contract.
    That call leaves ``FLASHINFER_NVFP4_4OVER6`` at ``"0"``, i.e. 4over6 off,
    so any 4over6 behaviour observed here came from the parameter.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)
    m, n = FOUR_OVER_SIX_SHAPE
    x = torch.randn((m, n), dtype=dtype)
    sf_layout = SfLayout.layout_128x4

    resolved = resolve_nvfp4_4over6(setting)
    set_nvfp4_quant_env(disable_quant_fast_math=True)
    assert current_nvfp4_4over6_config() is None

    global_amax = torch.abs(x).max().to(torch.float32)
    global_scale = nvfp4_global_encode_scale_te(global_amax, resolved)
    q_out, scale_out = nvfp4_quantize(
        x,
        global_scale,
        sfLayout=sf_layout,
        backend=backend,
        nvfp4_4over6=setting,
    )

    q_ref, scale_ref, _, _ = ref_fp4_quant_te(
        x,
        global_amax,
        nvfp4_4over6_config=resolved,
        disable_fp4_quant_fast_math=True,
    )
    torch.testing.assert_close(q_out, pack_fp4_values(q_ref), rtol=0, atol=0)
    torch.testing.assert_close(
        scale_out,
        _te_ref_scale_bytes_for_layout(scale_ref, sf_layout),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("backend", NVFP4_BACKENDS)
@pytest.mark.parametrize("per_token_activation", [False, True])
@pytest.mark.parametrize(
    "nvfp4_4over6_config",
    [c for c in NVFP4_TE_REFERENCE_CONFIGS if c is not None],
    ids=lambda config: config.id,
)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_config_equals_env(
    backend: str,
    per_token_activation: bool,
    nvfp4_4over6_config: NVFP44Over6TestConfig,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """The single most important test in the PR.

    ``nvfp4_4over6=NVFP44Over6Config(...)`` with the environment off must be
    bit-identical to leaving the parameter alone with the equivalent
    ``FLASHINFER_NVFP4_4OVER6*`` variables set.  Anything less means the new
    public API is a *different* kernel from the one users have been running,
    and every existing accuracy result would have to be re-established.

    Swept over all eight recipes and both per-token modes on both backends:
    those are the axes that select a different recipe path.  Input dtype is
    fixed instead of parametrized because it selects a different kernel
    *specialization* of the same path — every extra dtype is a full CuTe-DSL
    compile per recipe, and ``test_nvfp4_quantize_te_reference`` above already
    sweeps dtype against the reference.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)
    m, n = FOUR_OVER_SIX_SHAPE
    x = torch.randn((m, n), dtype=torch.bfloat16)
    sf_layout = SfLayout.layout_128x4

    # The pytest-id subclass must resolve to the plain dataclass; pass the
    # canonical value so the two legs cannot differ for that reason.
    setting = resolve_nvfp4_4over6(nvfp4_4over6_config)

    # Leg 1: recipe pinned on the call, environment explicitly 4over6-off.
    set_nvfp4_quant_env()
    assert current_nvfp4_4over6_config() is None
    scale_cfg = make_nvfp4_global_scale(
        x, per_token_activation, nvfp4_4over6_config=setting
    )
    out_cfg = nvfp4_quantize(
        x,
        scale_cfg,
        sfLayout=sf_layout,
        backend=backend,
        per_token_activation=per_token_activation,
        nvfp4_4over6=setting,
    )

    # Leg 2: recipe supplied by the environment, parameter omitted.
    set_nvfp4_quant_env(nvfp4_4over6_config=nvfp4_4over6_config)
    assert current_nvfp4_4over6_config() == setting
    scale_env = make_nvfp4_global_scale(
        x, per_token_activation, nvfp4_4over6_config=current_nvfp4_4over6_config()
    )
    torch.testing.assert_close(scale_env, scale_cfg, rtol=0, atol=0)
    out_env = nvfp4_quantize(
        x,
        scale_env,
        sfLayout=sf_layout,
        backend=backend,
        per_token_activation=per_token_activation,
    )

    assert len(out_cfg) == len(out_env)
    names = ("quantized", "scale_factors", "per_token_scale")[: len(out_cfg)]
    for name, cfg_tensor, env_tensor in zip(names, out_cfg, out_env, strict=True):
        torch.testing.assert_close(
            cfg_tensor,
            env_tensor,
            rtol=0,
            atol=0,
            msg=f"{backend} {name} differs between nvfp4_4over6= and the env",
        )


@pytest.mark.parametrize("backend", NVFP4_BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_setting_overrides_env(
    backend: str,
    dtype: torch.dtype,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """Documented precedence, in both directions.

    ``FLASHINFER_NVFP4_4OVER6=1`` cannot turn an explicit ``None`` back on,
    and an unset environment cannot turn an explicit recipe off.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)
    m, n = FOUR_OVER_SIX_SHAPE
    x = torch.randn((m, n), dtype=dtype)
    sf_layout = SfLayout.layout_128x4
    recipe = NVFP4_DEFAULT_4OVER6_CONFIGS[1]
    canonical = resolve_nvfp4_4over6(recipe)

    # Reference points, taken with the environment agreeing with the parameter.
    set_nvfp4_quant_env()
    standard_ref = _quantize_with_setting(x, None, sf_layout, backend, False)
    set_nvfp4_quant_env(nvfp4_4over6_config=recipe)
    enabled_ref = _quantize_with_setting(x, canonical, sf_layout, backend, False)
    assert not torch.equal(standard_ref[0], enabled_ref[0]), (
        "the two reference points are identical, so this test could not "
        "distinguish the two precedence directions"
    )

    # env ON + explicit None -> standard output.
    set_nvfp4_quant_env(nvfp4_4over6_config=recipe)
    out = _quantize_with_setting(x, None, sf_layout, backend, False)
    torch.testing.assert_close(out[0], standard_ref[0], rtol=0, atol=0)
    torch.testing.assert_close(out[1], standard_ref[1], rtol=0, atol=0)

    # env OFF + explicit recipe -> 4over6 output.
    set_nvfp4_quant_env()
    out = _quantize_with_setting(x, canonical, sf_layout, backend, False)
    torch.testing.assert_close(out[0], enabled_ref[0], rtol=0, atol=0)
    torch.testing.assert_close(out[1], enabled_ref[1], rtol=0, atol=0)

    # An omitted argument still follows the environment, unchanged.
    set_nvfp4_quant_env(nvfp4_4over6_config=recipe)
    out = nvfp4_quantize(
        x,
        make_nvfp4_global_scale(x, False, nvfp4_4over6_config=canonical),
        sfLayout=sf_layout,
        backend=backend,
    )
    torch.testing.assert_close(out[0], enabled_ref[0], rtol=0, atol=0)


@pytest.mark.parametrize("backend", NVFP4_BACKENDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_per_token_scale_recipe_mismatch_raises(
    backend: str,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """A 448-derived per-token scale with a 256 recipe must not run.

    Per-token mode pins the global scale to ``1 / (e4m3_max * 6)``, so the
    clamp lives in both the scale and the kernel's candidate search.  Mixing
    them rescales the whole tensor by 448/256 with no error anywhere - the
    original bug.  The error names both scales so the fix is mechanical.

    The identical mismatch with the argument omitted must still run: that combination has
    always been reachable (a caller hardcoding ``1/(448*6)`` while
    ``FLASHINFER_NVFP4_4OVER6_E4M3_USE_256=1``), and turning it into an
    exception would be a breaking change in a backwards-compatible PR.
    """
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if backend == "cute-dsl" and not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)
    m, n = FOUR_OVER_SIX_SHAPE
    x = torch.randn((m, n), dtype=torch.bfloat16)

    recipe_256 = NVFP44Over6Config(e4m3_max=256)
    # Deliberately built from the *other* recipe. A host float keeps the check
    # reachable on the CuTe-DSL path too, which never reads a device tensor.
    scale_448 = float(
        make_nvfp4_global_scale(x, True, nvfp4_4over6_config=NVFP44Over6Config()).item()
    )
    scale_256 = 1.0 / (nvfp4_e4m3_max(recipe_256) * FLOAT4_E2M1_MAX)

    with pytest.raises(ValueError) as excinfo:
        nvfp4_quantize(
            x,
            scale_448,
            sfLayout=SfLayout.layout_linear,
            backend=backend,
            per_token_activation=True,
            nvfp4_4over6=recipe_256,
        )
    message = str(excinfo.value)
    assert repr(scale_448) in message, message
    assert repr(scale_256) in message, message

    # Legacy behaviour: the same mismatch with the argument omitted is not an error.
    set_nvfp4_quant_env(nvfp4_4over6_config=recipe_256)
    q_out, _, per_token_scale = nvfp4_quantize(
        x,
        scale_448,
        sfLayout=SfLayout.layout_linear,
        backend=backend,
        per_token_activation=True,
    )
    assert q_out.shape == (m, n // 2)
    assert per_token_scale.numel() == m

    # And the correctly paired scale is accepted under the explicit recipe.
    q_ok, _, _ = nvfp4_quantize(
        x,
        scale_256,
        sfLayout=SfLayout.layout_linear,
        backend=backend,
        per_token_activation=True,
        nvfp4_4over6=recipe_256,
    )
    assert q_ok.shape == (m, n // 2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NVFP4_SHAPES)
@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_backend_parity(
    dtype: torch.dtype,
    shape: tuple[int, int],
    sf_layout: SfLayout,
    device: str,
) -> None:
    """Test backend parity and both CuTe-DSL global-scale input forms."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x = torch.randn((m, n), dtype=dtype)

    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    # Get results from both backends
    quant_cuda, scale_cuda = nvfp4_quantize(
        x, global_scale, sfLayout=sf_layout, backend="cuda"
    )
    quant_cute, scale_cute = nvfp4_quantize(
        x, global_scale, sfLayout=sf_layout, backend="cute-dsl"
    )
    quant_cute_host, scale_cute_host = nvfp4_quantize(
        x, global_scale.item(), sfLayout=sf_layout, backend="cute-dsl"
    )

    # Prefer a host-side float while retaining the single-element tensor form.
    torch.testing.assert_close(quant_cute_host, quant_cute, rtol=0, atol=0)
    torch.testing.assert_close(scale_cute_host, scale_cute, rtol=0, atol=0)

    # Shape should match
    assert quant_cuda.shape == quant_cute.shape, (
        f"Quantized output shape mismatch for {sf_layout.name}"
    )
    assert scale_cuda.shape == scale_cute.shape, (
        f"Scale output shape mismatch for {sf_layout.name}"
    )

    # Quantized FP4 values should match exactly (layout-independent)
    quant_match_pct = (quant_cuda == quant_cute).float().mean().item() * 100
    assert quant_match_pct > 95.0, (
        f"Quantized values should match >95%, got {quant_match_pct:.1f}% "
        f"(layout={sf_layout.name})"
    )

    # Scale factors should match exactly (layout-specific indexing)
    scale_match_pct = (scale_cuda == scale_cute).float().mean().item() * 100
    assert scale_match_pct > 95.0, (
        f"Scale factors should match >95%, got {scale_match_pct:.1f}% "
        f"(layout={sf_layout.name})"
    )

    # For layouts that support dequantization, also compare dequantized values
    is_swizzled = sf_layout != SfLayout.layout_linear
    can_dequantize = sf_layout in (SfLayout.layout_128x4, SfLayout.layout_linear)

    if can_dequantize:
        dq_cuda = (
            e2m1_and_ufp8sf_scale_to_float(
                quant_cuda,
                scale_cuda,
                1 / global_scale,
                sf_vec_size=16,
                ufp8_type=1,
                is_sf_swizzled_layout=is_swizzled,
            )
            .to(device)
            .to(torch.float32)
        )
        dq_cute = (
            e2m1_and_ufp8sf_scale_to_float(
                quant_cute,
                scale_cute,
                1 / global_scale,
                sf_vec_size=16,
                ufp8_type=1,
                is_sf_swizzled_layout=is_swizzled,
            )
            .to(device)
            .to(torch.float32)
        )

        abs_diff = (dq_cuda - dq_cute).abs()
        rel_diff = abs_diff / (dq_cuda.abs() + 1e-8)

        error_msg = (
            f"CUDA and CuTe-DSL backends differ after dequantization:\n"
            f"  Shape: {shape}, dtype: {dtype}, layout: {sf_layout.name}\n"
            f"  Quantized match: {quant_match_pct:.1f}%, Scale match: {scale_match_pct:.1f}%\n"
            f"  Abs diff - max: {abs_diff.max().item():.6f}, mean: {abs_diff.mean().item():.6f}\n"
            f"  Rel diff - max: {rel_diff.max().item():.6f}, mean: {rel_diff.mean().item():.6f}\n"
            f"  CUDA dq range: [{dq_cuda.min().item():.4f}, {dq_cuda.max().item():.4f}]\n"
            f"  CuTe dq range: [{dq_cute.min().item():.4f}, {dq_cute.max().item():.4f}]"
        )

        torch.testing.assert_close(
            dq_cuda,
            dq_cute,
            rtol=0,
            atol=0,
            msg=error_msg,
        )


@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_cute_dsl_device_scale_cuda_graph(device: str) -> None:
    """Device-side global scales must not introduce a host sync during capture."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    x = torch.randn((128, 64), dtype=torch.bfloat16, device=device)
    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    # Warm the JIT cache before capture.
    quant_ref, scale_ref = nvfp4_quantize(x, global_scale, backend="cute-dsl")
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quant_graph, scale_graph = nvfp4_quantize(x, global_scale, backend="cute-dsl")
    graph.replay()

    torch.testing.assert_close(quant_graph, quant_ref, rtol=0, atol=0)
    torch.testing.assert_close(scale_graph, scale_ref, rtol=0, atol=0)


# FP8 input pairs two SF blocks per thread when K/16 is even; the extra shapes
# cover the unpaired odd-block path (K=80), pairing with padded scale columns
# (K=96), the linear-layout tail predicate (odd total block count), the
# column-loop path with padding (K=8224), and tiny M.
NVFP4_FP8_SHAPES = [
    (128, 64),
    (256, 128),
    (512, 256),
    (128, 1024),
    (37, 48),
    (64, 80),
    (100, 96),
    (3, 1040),
    (129, 8224),
]


@pytest.mark.parametrize("shape", NVFP4_FP8_SHAPES)
@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_fp8_input_cute_dsl(
    shape: tuple[int, int],
    sf_layout: SfLayout,
    device: str,
) -> None:
    """Test CuTe-DSL NVFP4 quantization with FP8 E4M3 input."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x_fp32 = torch.randn((m, n), dtype=torch.float32)
    x_fp8 = x_fp32.to(torch.float8_e4m3fn)

    tensor_amax = torch.abs(x_fp8.float()).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    quant_out, scale_out = nvfp4_quantize(
        x_fp8, global_scale, sfLayout=sf_layout, backend="cute-dsl"
    )

    assert quant_out.shape == (m, n // 2), (
        f"Expected shape ({m}, {n // 2}), got {quant_out.shape}"
    )
    assert quant_out.dtype == torch.uint8, f"Expected uint8, got {quant_out.dtype}"
    assert scale_out.dtype == torch.uint8, f"Expected uint8, got {scale_out.dtype}"

    assert not torch.all(quant_out == 0), "All quantized values are zero"
    assert not torch.all(scale_out == 0), "All scale factors are zero"

    is_swizzled = sf_layout != SfLayout.layout_linear
    can_dequantize = sf_layout in (SfLayout.layout_128x4, SfLayout.layout_linear)

    if can_dequantize:
        dq_out = (
            e2m1_and_ufp8sf_scale_to_float(
                quant_out,
                scale_out,
                1 / global_scale,
                sf_vec_size=16,
                ufp8_type=1,
                is_sf_swizzled_layout=is_swizzled,
            )
            .to(device)
            .to(torch.float32)
        )
        assert not torch.isnan(dq_out).any(), "Dequantized tensor contains NaN"
        assert not torch.isinf(dq_out).any(), "Dequantized tensor contains Inf"

        # The FP8→FP4 path (matching CUDA cvt_warp_fp8_to_fp4) pre-scales input
        # by 6/global_scale before quantization. Standard dequant (e2m1 * sf / gs)
        # therefore reconstructs x_fp8 * 6/gs, not x_fp8.
        expected = x_fp8.float() * (6.0 / global_scale.item())
        torch.testing.assert_close(
            dq_out,
            expected,
            rtol=0.3,
            atol=0.5,
            msg=f"CuTe-DSL FP8 input NVFP4 roundtrip failed (layout={sf_layout.name})",
        )


@pytest.mark.parametrize("shape", NVFP4_FP8_SHAPES)
@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_fp8_backend_parity(
    shape: tuple[int, int],
    sf_layout: SfLayout,
    device: str,
) -> None:
    """Test FP8 backend parity and both CuTe-DSL global-scale input forms."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x_fp32 = torch.randn((m, n), dtype=torch.float32)
    x_fp8 = x_fp32.to(torch.float8_e4m3fn)

    tensor_amax = torch.abs(x_fp8.float()).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    quant_cuda, scale_cuda = nvfp4_quantize(
        x_fp8, global_scale, sfLayout=sf_layout, backend="cuda"
    )
    quant_cute, scale_cute = nvfp4_quantize(
        x_fp8, global_scale, sfLayout=sf_layout, backend="cute-dsl"
    )
    quant_cute_host, scale_cute_host = nvfp4_quantize(
        x_fp8, global_scale.item(), sfLayout=sf_layout, backend="cute-dsl"
    )

    torch.testing.assert_close(quant_cute_host, quant_cute, rtol=0, atol=0)
    torch.testing.assert_close(scale_cute_host, scale_cute, rtol=0, atol=0)

    assert quant_cuda.shape == quant_cute.shape, (
        f"Quantized output shape mismatch for FP8 input, {sf_layout.name}"
    )
    assert scale_cuda.shape == scale_cute.shape, (
        f"Scale output shape mismatch for FP8 input, {sf_layout.name}"
    )

    quant_match_pct = (quant_cuda == quant_cute).float().mean().item() * 100
    assert quant_match_pct > 95.0, (
        f"FP8 quantized values should match >95%, got {quant_match_pct:.1f}% "
        f"(layout={sf_layout.name})"
    )

    scale_match_pct = (scale_cuda == scale_cute).float().mean().item() * 100
    assert scale_match_pct > 95.0, (
        f"FP8 scale factors should match >95%, got {scale_match_pct:.1f}% "
        f"(layout={sf_layout.name})"
    )


# Input takes the TMA kernel only with m >= 1024, at least 32 MiB of input, n a
# multiple of its column chunk (512 for half/bf16, 1024 for FP8) and at least as
# many b x row tiles as SMs, which 4096 rows give on every supported GPU; the
# other shapes guard that routing. SM107 ignores the size and tile rules: m >= 2048 for
# the 128x4 layout, m >= 3072 for the others.
NVFP4_TMA_SHAPES = [
    (1024, 1024),  # below the size threshold
    (1024, 32768),  # 64 half/bf16 row tiles, fewer than SMs
    (2048, 3072),  # SM107 128x4 takes TMA here
    (3072, 3072),  # SM107 takes TMA in every layout
    (4096, 8192),
    (4096, 8704),  # odd multiple of 512
    (4100, 8192),  # m not a multiple of 128
    (4097, 8192),  # last row tile holds a single row
    (4096, 9216),  # odd number of FP8 column chunks
]
NVFP4_TMA_DTYPES = [torch.float8_e4m3fn, *DTYPES]
NON_TMA_ROWS = 512


def _assert_nvfp4_tma_matches_non_tma(
    x: torch.Tensor,
    sf_layout: SfLayout,
    nvfp4_4over6: NVFP44Over6Config | None = None,
) -> None:
    global_scale = make_nvfp4_global_scale(
        x.float(), False, nvfp4_4over6_config=nvfp4_4over6
    )

    def quantize(x):
        return nvfp4_quantize(
            x,
            global_scale,
            sfLayout=sf_layout,
            backend="cuda",
            nvfp4_4over6=nvfp4_4over6,
        )

    quant, scale = quantize(x)

    # Row blocks of 512 stay on the non-TMA kernel, and every SF layout keeps
    # 512-row blocks contiguous, so concatenating them rebuilds the full result.
    m = x.shape[0]
    blocks = [quantize(x[i : i + NON_TMA_ROWS]) for i in range(0, m, NON_TMA_ROWS)]
    quant_ref = torch.cat([q for q, _ in blocks])
    scale_ref = torch.cat([s.flatten() for _, s in blocks])

    torch.testing.assert_close(
        quant.view(torch.uint8), quant_ref.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        scale.flatten().view(torch.uint8), scale_ref.view(torch.uint8), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", NVFP4_TMA_DTYPES)
@pytest.mark.parametrize("shape", NVFP4_TMA_SHAPES)
@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_tma_matches_non_tma(
    dtype: torch.dtype,
    shape: tuple[int, int],
    sf_layout: SfLayout,
    device: str,
) -> None:
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    _skip_below_sm90(device, "TMA")

    torch.set_default_device(device)
    torch.manual_seed(42)

    _assert_nvfp4_tma_matches_non_tma(torch.randn(shape).to(dtype), sf_layout)


@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_4over6_tma_matches_non_tma(
    sf_layout: SfLayout,
    device: str,
) -> None:
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    _skip_below_sm90(device, "TMA")

    torch.set_default_device(device)
    torch.manual_seed(42)

    x = torch.randn((4096, 4096), dtype=torch.bfloat16)
    _assert_nvfp4_tma_matches_non_tma(x, sf_layout, NVFP44Over6Config())


# Each batch alone is below the size threshold; the whole input is not.
@pytest.mark.parametrize("batch_shape", [(3, 1024, 11264), (2, 1100, 16384)])
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_batched_quantize_fp8_tma_matches_non_tma(
    batch_shape: tuple[int, int, int],
    device: str,
) -> None:
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    _skip_below_sm90(device, "TMA")

    torch.set_default_device(device)
    torch.manual_seed(42)

    b, m, n = batch_shape
    x_fp8 = torch.randn(batch_shape).to(torch.float8_e4m3fn)
    tensor_amax = torch.abs(x_fp8.float()).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    quant, scale = nvfp4_batched_quantize(x_fp8, global_scale)

    blocks = [
        nvfp4_batched_quantize(
            x_fp8[:, i : i + NON_TMA_ROWS].contiguous(), global_scale
        )
        for i in range(0, m, NON_TMA_ROWS)
    ]
    quant_ref = torch.cat([q for q, _ in blocks], dim=1)
    scale_ref = torch.cat([s.view(b, -1) for _, s in blocks], dim=1)

    torch.testing.assert_close(
        quant.view(torch.uint8), quant_ref.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        scale.view(b, -1).view(torch.uint8), scale_ref.view(torch.uint8), rtol=0, atol=0
    )


# =============================================================================
# NVFP4 TMA Kernel Tests
# =============================================================================

NVFP4_TMA_SHAPES = [
    # Shapes that trigger TMA: log2(M)+log2(K) >= 25 and K % 512 == 0
    (4096, 8192),  # log2sum=25, smallest TMA case
    (8192, 4096),  # log2sum=25
    (16384, 2048),  # log2sum=25
    (32768, 1024),  # log2sum=25
    (16384, 4096),  # log2sum=26
    (8192, 8192),  # log2sum=26
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NVFP4_TMA_SHAPES)
@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_tma_backend_parity(
    dtype: torch.dtype,
    shape: tuple[int, int],
    sf_layout: SfLayout,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test TMA backend parity and both CuTe-DSL global-scale input forms."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    _skip_below_sm90(device, "TMA")

    # TMA is opt-in outside SM107's large FP16/BF16 regime; force it on so this
    # test also exercises it on other architectures and input dtypes.
    monkeypatch.setenv("FLASHINFER_NVFP4_QUANTIZE_USE_TMA", "1")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x = torch.randn((m, n), dtype=dtype)

    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    quant_cuda, scale_cuda = nvfp4_quantize(
        x, global_scale, sfLayout=sf_layout, backend="cuda"
    )
    quant_cute, scale_cute = nvfp4_quantize(
        x, global_scale, sfLayout=sf_layout, backend="cute-dsl"
    )
    quant_cute_host, scale_cute_host = nvfp4_quantize(
        x, global_scale.item(), sfLayout=sf_layout, backend="cute-dsl"
    )

    torch.testing.assert_close(quant_cute_host, quant_cute, rtol=0, atol=0)
    torch.testing.assert_close(scale_cute_host, scale_cute, rtol=0, atol=0)

    assert quant_cuda.shape == quant_cute.shape, (
        f"TMA quantized output shape mismatch for {sf_layout.name}"
    )
    assert scale_cuda.shape == scale_cute.shape, (
        f"TMA scale output shape mismatch for {sf_layout.name}"
    )

    quant_match_pct = (quant_cuda == quant_cute).float().mean().item() * 100
    assert quant_match_pct > 95.0, (
        f"TMA quantized values should match >95%, got {quant_match_pct:.1f}% "
        f"(shape={shape}, layout={sf_layout.name})"
    )

    scale_match_pct = (scale_cuda == scale_cute).float().mean().item() * 100
    assert scale_match_pct > 95.0, (
        f"TMA scale factors should match >95%, got {scale_match_pct:.1f}% "
        f"(shape={shape}, layout={sf_layout.name})"
    )


# The CUDA TMA kernel walks rows in tiles of 16 for half/bf16, while 8x4 scale
# factors are allocated for rows padded only to 8; m % 16 in [1, 8] leaves a
# partial tile past that allocation. Each shape is large enough to take TMA.
NVFP4_TMA_PARTIAL_ROW_TILE_SHAPES = [(4097, 4096), (4104, 4096), (4104, 8192)]
# FP8 walks rows in tiles of 8, which the swizzled layouts already pad to; only
# the linear layout leaves a partial tile, at m % 8 in [1, 7].
NVFP4_FP8_TMA_PARTIAL_ROW_TILE_SHAPES = [(4097, 8192), (4103, 8192)]
NVFP4_TMA_PARTIAL_ROW_TILE_CASES = [
    *itertools.product(DTYPES, NVFP4_TMA_PARTIAL_ROW_TILE_SHAPES),
    *itertools.product([torch.float8_e4m3fn], NVFP4_FP8_TMA_PARTIAL_ROW_TILE_SHAPES),
]


@pytest.mark.parametrize(("dtype", "shape"), NVFP4_TMA_PARTIAL_ROW_TILE_CASES)
@pytest.mark.parametrize("sf_layout", NVFP4_SF_LAYOUTS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_tma_scale_stays_in_buffer(
    dtype: torch.dtype,
    shape: tuple[int, int],
    sf_layout: SfLayout,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    _skip_below_sm90(device, "TMA")

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = shape
    x = torch.randn((m, n)).to(dtype)
    tensor_amax = torch.abs(x.float()).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    # Back the scale-factor allocation (the only 1-D uint8 buffer) with a guard
    # region past it, both filled with 0xA5, a negative and so never valid scale:
    # the kernel must overwrite every byte of the buffer and none of the guard.
    guard_bytes = n
    allocations = []
    empty = torch.empty

    def guarded_empty(*args, **kwargs):
        buffer = empty(*args, **kwargs)
        if buffer.dtype != torch.uint8 or buffer.dim() != 1:
            return buffer
        backing = torch.full((buffer.numel() + guard_bytes,), 0xA5, dtype=torch.uint8)
        allocations.append(backing.split([buffer.numel(), guard_bytes]))
        return allocations[-1][0]

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", guarded_empty)
        nvfp4_quantize(x, global_scale, sfLayout=sf_layout, backend="cuda")
    torch.cuda.synchronize()

    assert len(allocations) == 1
    scales, guard = allocations[0]
    unwritten = (scales == 0xA5).sum().item()
    assert unwritten == 0, (
        f"{unwritten} scale-factor bytes left unwritten "
        f"(shape={shape}, layout={sf_layout.name})"
    )
    overwritten = (guard != 0xA5).sum().item()
    assert overwritten == 0, (
        f"{overwritten} bytes written past the scale-factor buffer "
        f"(shape={shape}, layout={sf_layout.name})"
    )


@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_quantize_tma_oob_rows(device: str) -> None:
    """Verify partial and fully-OOB rows for M padded from 8193 to 8320."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    _skip_below_sm90(device, "TMA")

    from flashinfer.quantization.kernels.nvfp4_quantize import (
        SF_LAYOUT_128x4,
        _get_compiled_kernel_nvfp4_tma,
    )

    torch.set_default_device(device)
    torch.manual_seed(42)

    m, n = 8193, 4096
    padded_m = ((m + 127) // 128) * 128
    padded_sf_cols = n // 16
    x = torch.randn((m, n), dtype=torch.bfloat16)
    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax).reshape(1)
    quant_ref, scale_ref = nvfp4_quantize(
        x,
        global_scale,
        sfLayout=SfLayout.layout_128x4,
        backend="cuda",
    )

    kernel_fn, rows_per_block = _get_compiled_kernel_nvfp4_tma(
        "bfloat16", n, SF_LAYOUT_128x4
    )
    num_sm = torch.cuda.get_device_properties(
        torch.device(device)
    ).multi_processor_count
    num_blocks = min(
        (padded_m + rows_per_block - 1) // rows_per_block,
        num_sm * 2,
    )

    quant_output = torch.empty(m, n // 2, dtype=torch.uint8)
    scale_output = torch.full(
        (padded_m * padded_sf_cols,),
        0xA5,
        dtype=torch.uint8,
    )
    kernel_fn(
        x,
        quant_output,
        scale_output,
        m,
        padded_m,
        num_blocks,
        global_scale,
    )
    torch.cuda.synchronize()

    scale_unswizzled = unswizzle_sf(
        scale_output.reshape(padded_m, padded_sf_cols),
        padded_m,
        n,
    )
    scale_ref_unswizzled = unswizzle_sf(scale_ref, padded_m, n)

    quant_match_pct = (quant_output[-1] == quant_ref[-1]).float().mean().item() * 100
    assert quant_match_pct > 95.0
    scale_match_pct = (
        scale_unswizzled[m - 1] == scale_ref_unswizzled[m - 1]
    ).float().mean().item() * 100
    assert scale_match_pct > 95.0
    assert torch.count_nonzero(scale_unswizzled[m:]).item() == 0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch_shape", BATCH_SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_batched_quantize(
    dtype: torch.dtype,
    batch_shape: tuple[int, int, int],
    seed: int,
    device: str,
) -> None:
    """Test nvfp4_batched_quantize function."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability of 10 or above")
    torch.set_default_device(device)
    torch.manual_seed(seed)

    b, m, n = batch_shape
    x = torch.randn(batch_shape, dtype=dtype)
    tensor_amax = torch.abs(x).max().to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax

    # Test the batched quantization
    out, out_scale = nvfp4_batched_quantize(x, global_scale)

    # Basic shape checks
    assert out.shape == (
        b,
        m,
        n // 2,
    ), f"Expected shape {(b, m, n // 2)}, got {out.shape}"
    assert out.dtype == torch.uint8, f"Expected uint8, got {out.dtype}"
    assert out_scale.dtype == torch.uint8, f"Expected uint8, got {out_scale.dtype}"

    # Compare with single tensor quantization for each batch
    for i in range(b):
        single_out, single_scale = fp4_quantize(x[i], global_scale, 16, False, True)
        torch.testing.assert_close(out[i], single_out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            out_scale[i], single_scale.flatten(), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch_shape", BATCH_SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_scaled_fp4_grouped_quantize(
    dtype: torch.dtype,
    batch_shape: tuple[int, int, int],
    seed: int,
    device: str,
) -> None:
    """Test scaled_fp4_grouped_quantize function."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability of 10 or above")
    torch.set_default_device(device)
    torch.manual_seed(seed)

    b, m, n = batch_shape
    x = torch.randn(batch_shape, dtype=dtype)
    tensor_amax = torch.abs(x).amax(dim=(1, 2)).to(torch.float32)
    global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax
    mask = torch.randint(low=1, high=m + 1, size=(b,), dtype=torch.int32, device=device)
    out, out_scale = scaled_fp4_grouped_quantize(x, mask, global_scale)
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)
    # Basic shape checks
    assert out.shape == (
        b,
        m,
        n // 2,
    ), f"Expected shape {(b, m, n // 2)}, got {out.shape}"
    assert out.dtype == torch.uint8, f"Expected uint8, got {out.dtype}"
    assert out_scale.dtype == torch.float8_e4m3fn, (
        f"Expected uint8, got {out_scale.dtype}"
    )

    # Compare with single tensor quantization for each batch
    for i in range(b):
        single_out, single_scale = fp4_quantize(x[i], global_scale[i], 16, False, True)
        torch.testing.assert_close(
            out[i][: mask[i]], single_out[: mask[i]], rtol=1e-5, atol=1e-5
        )
        scale_ref = unswizzle_sf(single_scale.view(torch.float8_e4m3fn), m, n)
        scale_ans = unswizzle_sf(out_scale[i], m, n)
        torch.testing.assert_close(scale_ref[: mask[i]], scale_ans[: mask[i]])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch_shape", BATCH_SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "nvfp4_4over6_config",
    NVFP4_DEFAULT_4OVER6_CONFIGS,
    ids=lambda config: "nvfp4" if config is None else config.id,
)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_scaled_nvfp4_experts_quantize(
    dtype: torch.dtype,
    batch_shape: tuple[int, int, int],
    seed: int,
    nvfp4_4over6_config: NVFP44Over6TestConfig | None,
    device: str,
    set_nvfp4_quant_env,
) -> None:
    """Test silu_and_mul_nvfp4_batched_quantize function."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability of 10 or above")
    set_nvfp4_quant_env(nvfp4_4over6_config=nvfp4_4over6_config)
    torch.set_default_device(device)
    torch.manual_seed(seed)

    b, m, n = batch_shape
    x = torch.randn((b, m, n * 2), dtype=dtype)
    mask = torch.randint(low=1, high=m + 1, size=(b,), dtype=torch.int32, device=device)
    ref_y = silu_and_mul(x)

    tensor_amax = ref_y.abs().amax(dim=(1, 2)).to(torch.float32)
    global_scale = nvfp4_global_encode_scale_te(
        tensor_amax,
        nvfp4_4over6_config,
    )

    out, out_scale = silu_and_mul_scaled_nvfp4_experts_quantize(x, mask, global_scale)

    # Basic shape checks
    out = out.permute(2, 0, 1)
    out_scale = out_scale.permute(5, 2, 4, 0, 1, 3)
    assert out.shape == (b, m, n // 2), f"Expected shape {(b, m, n)}, got {out.shape}"
    assert out.dtype == torch.uint8, f"Expected uint8, got {out.dtype}"
    assert out_scale.dtype == torch.float8_e4m3fn, (
        f"Expected uint8, got {out_scale.dtype}"
    )

    # Compare with single tensor quantization for each batch
    for i in range(b):
        x_silu_mul = silu_and_mul(x[i])
        single_out, single_scale = fp4_quantize(
            x_silu_mul, global_scale[i], 16, False, True
        )
        torch.testing.assert_close(
            out[i][: mask[i]], single_out[: mask[i]], rtol=1e-5, atol=1e-5
        )

        scale_ref = unswizzle_sf(single_scale.view(torch.float8_e4m3fn), m, n)
        scale_ans = unswizzle_sf(out_scale[i], m, n)
        torch.testing.assert_close(scale_ref[: mask[i]], scale_ans[: mask[i]])


# All three scale-factor layouts: LINEAR plus the two swizzled variants (128x4 and 8x4).
SILU_SF_LAYOUTS = [
    SfLayout.layout_linear,
    SfLayout.layout_128x4,
    SfLayout.layout_8x4,
]

# Allow small fused-SiLU differences, matching other backend-parity tests.
_SILU_MIN_MATCH_PCT = 95.0


def _pairwise(*axes):
    """Generate deterministic pairwise cases to limit JIT specializations."""
    import itertools

    ranges = [range(len(a)) for a in axes]
    uncovered = {
        (i, vi, j, vj)
        for i, j in itertools.combinations(range(len(axes)), 2)
        for vi in ranges[i]
        for vj in ranges[j]
    }

    def _covers(combo):
        return {
            (i, combo[i], j, combo[j])
            for i, j in itertools.combinations(range(len(axes)), 2)
        }

    full = list(itertools.product(*ranges))
    cases = []
    while uncovered:
        best = max(full, key=lambda c: len(_covers(c) & uncovered))
        gained = _covers(best) & uncovered
        if not gained:
            break
        uncovered -= gained
        cases.append(tuple(axes[a][best[a]] for a in range(len(axes))))
    return cases


# Use one shape per K; irregular M values cover swizzled row padding.
SILU_SHAPES = [
    (128, 64),
    (256, 128),
    (200, 256),
    (1100, 512),
    (4096, 1024),
    (1536, 1536),
    (2048, 2048),
]

# Use pairwise coverage to limit JIT specializations.
_SILU_CASES = _pairwise(DTYPES, SILU_SHAPES, SILU_SF_LAYOUTS, [False, True])


@pytest.mark.parametrize("dtype, shape, sf_layout, disable_fast_math", _SILU_CASES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_nvfp4_quantize(
    dtype: torch.dtype,
    shape: tuple[int, int],
    seed: int,
    device: str,
    sf_layout: SfLayout,
    disable_fast_math: bool,
    set_nvfp4_quant_env,
) -> None:
    """Compare fused and unfused CuTe-DSL paths across layouts and scale-math modes."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability of 10 or above")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    set_nvfp4_quant_env(disable_quant_fast_math=disable_fast_math)
    torch.set_default_device(device)
    torch.manual_seed(seed)

    is_swizzled = sf_layout != SfLayout.layout_linear
    is_8x4 = sf_layout == SfLayout.layout_8x4

    m, n = shape  # n is output K; input is [m, 2 * n].
    x = torch.randn((m, n * 2), dtype=dtype)
    ref_y = silu_and_mul(x)

    tensor_amax = ref_y.abs().max().to(torch.float32)
    # FLOAT8_E4M3_MAX (448) * FLOAT4_E2M1_MAX (6) / amax.
    global_scale = ((448.0 * 6.0) / tensor_amax).reshape(1)

    out, out_scale = silu_and_mul_nvfp4_quantize(
        x, global_scale, 16, is_swizzled, is_8x4
    )
    assert out.dtype == torch.uint8, f"Expected uint8, got {out.dtype}"

    # Unfused reference: the same CuTe-DSL NVFP4 quantize applied to silu_and_mul(x).
    single_out, single_scale = fp4_quantize(
        ref_y, global_scale, 16, False, is_swizzled, is_8x4, backend="cute-dsl"
    )

    quant_match_pct = (out == single_out).float().mean().item() * 100
    assert quant_match_pct > _SILU_MIN_MATCH_PCT, (
        f"packed FP4 match {quant_match_pct:.1f}% < {_SILU_MIN_MATCH_PCT}% "
        f"(layout={sf_layout.name})"
    )
    scale_match_pct = (out_scale == single_scale).float().mean().item() * 100
    assert scale_match_pct > _SILU_MIN_MATCH_PCT, (
        f"scale-factor match {scale_match_pct:.1f}% < {_SILU_MIN_MATCH_PCT}% "
        f"(layout={sf_layout.name})"
    )


# Cover each K with one small 4over6 shape.
SILU_4OVER6_SHAPES = [(128, 64), (256, 128), (200, 256)]
_SILU_4OVER6_CONFIGS = [c for c in NVFP4_DEFAULT_4OVER6_CONFIGS if c is not None]
# Use pairwise coverage to limit 4over6 specializations.
_SILU_4OVER6_CASES = _pairwise(
    DTYPES, SILU_4OVER6_SHAPES, SILU_SF_LAYOUTS, _SILU_4OVER6_CONFIGS
)


def test_cute_dsl_nvfp4_quantize_resolves_recipe_on_empty_input():
    """Empty inputs must still validate the recipe (and reject fp8 + recipe)."""
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 Requires compute capability of 10 or above")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    from flashinfer.quantization.kernels.nvfp4_quantize import (
        nvfp4_quantize_cute_dsl,
        silu_and_mul_nvfp4_quantize_cute_dsl,
    )

    global_scale = torch.ones(1, dtype=torch.float32, device=device)
    empty_bf16 = torch.empty(0, 64, dtype=torch.bfloat16, device=device)
    empty_fp8 = torch.empty(0, 64, dtype=torch.float8_e4m3fn, device=device)
    with pytest.raises(TypeError, match="nvfp4_4over6"):
        nvfp4_quantize_cute_dsl(empty_bf16, global_scale, nvfp4_4over6="yes")
    with pytest.raises(ValueError, match="requires fp16 or bf16"):
        nvfp4_quantize_cute_dsl(
            empty_fp8, global_scale, nvfp4_4over6=NVFP44Over6Config()
        )
    with pytest.raises(TypeError, match="nvfp4_4over6"):
        silu_and_mul_nvfp4_quantize_cute_dsl(
            torch.empty(0, 128, dtype=torch.bfloat16, device=device),
            global_scale,
            nvfp4_4over6="yes",
        )
    # A valid explicit recipe on an empty input still returns empty outputs.
    q, sf = nvfp4_quantize_cute_dsl(
        empty_bf16, global_scale, nvfp4_4over6=NVFP44Over6Config()
    )
    assert q.shape == (0, 32) and sf.shape[0] == 0


def _silu_4over6_case_id(value):
    """Return a readable ID for 4over6 configurations."""
    return value.id if isinstance(value, NVFP44Over6TestConfig) else None


@pytest.mark.parametrize(
    "dtype, shape, sf_layout, nvfp4_4over6_config",
    _SILU_4OVER6_CASES,
    ids=_silu_4over6_case_id,
)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_nvfp4_quantize_4over6(
    dtype: torch.dtype,
    shape: tuple[int, int],
    seed: int,
    device: str,
    sf_layout: SfLayout,
    nvfp4_4over6_config: NVFP44Over6TestConfig,
    set_nvfp4_quant_env,
) -> None:
    """Compare fused and unfused CuTe-DSL paths with the 4over6 recipe."""
    if not _is_fp4_supported(torch.device(device)):
        pytest.skip("Nvfp4 Requires compute capability of 10 or above")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    set_nvfp4_quant_env(nvfp4_4over6_config=nvfp4_4over6_config)
    torch.set_default_device(device)
    torch.manual_seed(seed)

    is_swizzled = sf_layout != SfLayout.layout_linear
    is_8x4 = sf_layout == SfLayout.layout_8x4

    m, n = shape  # n is output K; input is [m, 2 * n].
    x = torch.randn((m, n * 2), dtype=dtype)
    ref_y = silu_and_mul(x)

    tensor_amax = ref_y.abs().max().to(torch.float32)
    # FLOAT8_E4M3_MAX (448) * FLOAT4_E2M1_MAX (6) / amax.
    global_scale = ((448.0 * 6.0) / tensor_amax).reshape(1)

    out, out_scale = silu_and_mul_nvfp4_quantize(
        x, global_scale, 16, is_swizzled, is_8x4
    )
    single_out, single_scale = fp4_quantize(
        ref_y, global_scale, 16, False, is_swizzled, is_8x4, backend="cute-dsl"
    )

    quant_match_pct = (out == single_out).float().mean().item() * 100
    assert quant_match_pct > _SILU_MIN_MATCH_PCT, (
        f"packed FP4 match {quant_match_pct:.1f}% < {_SILU_MIN_MATCH_PCT}% "
        f"(layout={sf_layout.name})"
    )
    scale_match_pct = (out_scale == single_scale).float().mean().item() * 100
    assert scale_match_pct > _SILU_MIN_MATCH_PCT, (
        f"scale-factor match {scale_match_pct:.1f}% < {_SILU_MIN_MATCH_PCT}% "
        f"(layout={sf_layout.name})"
    )


@pytest.mark.parametrize("m", [128, 256, 384, 512, 1024, 1152, 2048])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_quantize_global_scale_dtype_regression(m: int, scale_dtype: torch.dtype):
    """Regression for issue #3398.

    The CUDA nvfp4 quantize kernel reads `global_scale` as float32. A bf16/fp16
    global scale (e.g. ``(448*6) / x.abs().max()`` inherits x's bf16 dtype) used to
    be misread byte-wise, silently producing all-zero scale factors for a range of
    M (e.g. 384..1024 at K=2048) and under-scaled values elsewhere. The Python
    wrapper now normalizes the global scale to float32, so every dtype must produce
    valid, correctly-scaled scale factors.

    Guards against cosine-only checks: we assert (a) scale factors are NOT all-zero
    and (b) the dequant magnitude matches the input (catches the under-scaling that
    a cosine-only test misses).
    """
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 requires compute capability >= 10 and CUDA >= 12.8")
    torch.manual_seed(0)
    k = 2048
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 5
    # global scale deliberately built in `scale_dtype` (bf16 reproduces the bug)
    global_scale = ((448.0 * 6.0) / x.abs().max()).to(scale_dtype)

    fp4, sf = nvfp4_quantize(
        x,
        global_scale,
        sfLayout=SfLayout.layout_128x4,
        do_shuffle=False,
        backend="cuda",
    )
    sf_u8 = sf.view(torch.uint8).reshape(-1)
    assert (sf_u8 != 0).any(), (
        f"All scale-factor bytes are zero for m={m}, scale_dtype={scale_dtype} "
        "(issue #3398: global scale misread)."
    )

    # Round-trip and check magnitude (not just direction).
    deq = e2m1_and_ufp8sf_scale_to_float(
        fp4.cpu(),
        sf_u8.cpu(),
        (1.0 / global_scale.float()).reshape(1).cpu(),
        sf_vec_size=16,
        ufp8_type=1,
        is_sf_swizzled_layout=True,
    ).to(device)
    xf = x.float()
    mask = xf.abs() > 0.5
    ratio = (deq[mask].abs() / xf[mask].abs()).median().item()
    assert 0.5 < ratio < 2.0, (
        f"Dequant magnitude off (median |deq/x|={ratio:.3f}) for m={m}, "
        f"scale_dtype={scale_dtype} -- global scale not applied correctly."
    )


@pytest.mark.parametrize("dtype", DTYPES)
# m >= 1024 with n % 512 == 0 takes the TMA kernel; smaller m takes the plain one.
@pytest.mark.parametrize("shape", [(256, 2048), (1024, 2048)])
def test_nvfp4_quantize_pdl_waits_for_global_scale(dtype, shape):
    device = torch.device("cuda:0")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 requires compute capability >= 10 and CUDA >= 12.8")
    _skip_below_sm90(device, "PDL")
    torch.manual_seed(0)
    x = torch.randn(shape, device=device, dtype=dtype) * 5
    global_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / x.float().abs().max()
    expected_fp4, expected_sf = nvfp4_quantize(
        x, global_scale, sfLayout=SfLayout.layout_128x4, enable_pdl=False
    )

    # The scale the previous kernel is still producing, as in a dynamic-scale pipeline.
    scale = torch.full_like(global_scale, global_scale.item() / 4)
    late_store(scale, global_scale.item())
    fp4, sf = nvfp4_quantize(x, scale, sfLayout=SfLayout.layout_128x4, enable_pdl=True)

    torch.testing.assert_close(
        sf.view(torch.uint8), expected_sf.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(fp4, expected_fp4, rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m", [1, 7, 64, 129, 512])
@pytest.mark.parametrize("k", [64, 3072, 6144])
@pytest.mark.parametrize("seed", [0, 1])
@torch.inference_mode()
def test_nvfp4_per_token_linear_scales_need_no_zero_fill(dtype, m, k, seed):
    """The per-token NVFP4 quant writes every scale byte of the linear layout,
    so its output does not depend on the scale buffer's previous contents."""
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    from flashinfer.quantization.fp4_quantization import get_fp4_quantization_module

    major, minor = torch.cuda.get_device_capability(device)
    module = get_fp4_quantization_module(f"{major * 10 + minor}")
    torch.manual_seed(seed)
    x = torch.randn((m, k), dtype=dtype, device=device) * 3
    x[0, :16] = 0  # an all-zero block: scale byte 0
    if m > 1:
        x[1] = 0  # an all-zero row: its scale bytes must still be written
    linear = SfLayout.layout_linear.value

    def run(fill):
        out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
        scale = torch.full((m, k // 16), fill, dtype=torch.uint8, device=device)
        per_token = torch.empty((m,), dtype=torch.float32, device=device)
        module.nvfp4_quant_and_per_token_scale_out_sm100(
            x, 1.0, out, scale, per_token, None, linear
        )
        return out, scale, per_token

    ref = run(0)
    for fill in (0xAB, 0xFF):
        for a, b in zip(run(fill), ref, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    got = module.nvfp4_quant_and_per_token_scale_sm100(x, 1.0, None, linear)
    for a, b in zip(got, ref, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.gpu_resources(count=2)
@torch.inference_mode()
def test_fp4_quantize_non_current_device():
    """CUDA FP4 quantization ops run on the input tensor's device when another GPU is current."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    dev1 = torch.device("cuda:1")
    if not _is_fp4_supported(dev1):
        pytest.skip("FP4 quantization requires compute capability >= 10")
    from flashinfer.quantization.fp4_quantization import get_fp4_quantization_module

    major, minor = torch.cuda.get_device_capability(dev1)
    module = get_fp4_quantization_module(f"{major}{minor}")

    torch.manual_seed(0)
    m, k = 256, 2048
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev1)
    gs = ((FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / x.float().abs().max()).reshape(1)
    bx = torch.randn((2, m, k), dtype=torch.bfloat16, device=dev1)
    bgs = ((FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / bx.float().abs().max()).reshape(1)
    ex = torch.randn((2, m, 2 * k), dtype=torch.bfloat16, device=dev1)
    egs = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / silu_and_mul(ex).float().amax(
        dim=(1, 2)
    )
    mask = torch.tensor([m, m], dtype=torch.int32, device=dev1)
    raw_sf = torch.randint(0, 256, (m, k // 16), dtype=torch.uint8, device=dev1)

    with torch.cuda.device(1):
        ref_nvfp4 = fp4_quantize(
            x,
            gs,
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=True,
            backend="cuda",
        )
        ref_mxfp4 = fp4_quantize(
            x,
            None,
            sf_vec_size=32,
            sf_use_ue8m0=True,
            is_sf_swizzled_layout=True,
            backend="cuda",
        )
        ref_nvfp4_wrap = nvfp4_quantize(
            x, gs, sfLayout=SfLayout.layout_128x4, backend="cuda"
        )
        ref_mxfp4_wrap = mxfp4_quantize(
            x, sfLayout=SfLayout.layout_128x4, backend="cuda"
        )
        ref_pt_wrap = nvfp4_quantize(
            x,
            gs,
            sfLayout=SfLayout.layout_128x4,
            per_token_activation=True,
            backend="cuda",
        )
        ref_pt = module.nvfp4_quant_and_per_token_scale_sm100(
            x, 1.0, None, SfLayout.layout_128x4.value
        )
        ref_batched = nvfp4_batched_quantize(bx, bgs)
        ref_experts = silu_and_mul_scaled_nvfp4_experts_quantize(ex, mask, egs)
        ref_interleave = block_scale_interleave(raw_sf)
        has_cute = _is_cute_dsl_available()
        if has_cute:
            ref_nvfp4_cute = nvfp4_quantize(
                x, gs, sfLayout=SfLayout.layout_128x4, backend="cute-dsl"
            )
            ref_mxfp4_cute = mxfp4_quantize(
                x, sfLayout=SfLayout.layout_128x4, backend="cute-dsl"
            )
            ref_pt_cute = nvfp4_quantize(
                x,
                gs,
                sfLayout=SfLayout.layout_128x4,
                per_token_activation=True,
                backend="cute-dsl",
            )

    non_default_stream = torch.cuda.Stream(device=dev1)
    for stream_ctx in (
        torch.cuda.stream(torch.cuda.default_stream(dev1)),
        torch.cuda.stream(non_default_stream),
    ):
        with stream_ctx, torch.cuda.device(0):
            got_nvfp4 = fp4_quantize(
                x,
                gs,
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=True,
                backend="cuda",
            )
            got_mxfp4 = fp4_quantize(
                x,
                None,
                sf_vec_size=32,
                sf_use_ue8m0=True,
                is_sf_swizzled_layout=True,
                backend="cuda",
            )
            got_nvfp4_wrap = nvfp4_quantize(
                x, gs, sfLayout=SfLayout.layout_128x4, backend="cuda"
            )
            got_mxfp4_wrap = mxfp4_quantize(
                x, sfLayout=SfLayout.layout_128x4, backend="cuda"
            )
            got_pt_wrap = nvfp4_quantize(
                x,
                gs,
                sfLayout=SfLayout.layout_128x4,
                per_token_activation=True,
                backend="cuda",
            )
            got_pt = module.nvfp4_quant_and_per_token_scale_sm100(
                x, 1.0, None, SfLayout.layout_128x4.value
            )
            got_batched = nvfp4_batched_quantize(bx, bgs)
            got_experts = silu_and_mul_scaled_nvfp4_experts_quantize(ex, mask, egs)
            got_interleave = block_scale_interleave(raw_sf)
            if has_cute:
                got_nvfp4_cute = nvfp4_quantize(
                    x, gs, sfLayout=SfLayout.layout_128x4, backend="cute-dsl"
                )
                got_mxfp4_cute = mxfp4_quantize(
                    x, sfLayout=SfLayout.layout_128x4, backend="cute-dsl"
                )
                got_pt_cute = nvfp4_quantize(
                    x,
                    gs,
                    sfLayout=SfLayout.layout_128x4,
                    per_token_activation=True,
                    backend="cute-dsl",
                )

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

        pairs = [
            (got_nvfp4, ref_nvfp4),
            (got_mxfp4, ref_mxfp4),
            (got_nvfp4_wrap, ref_nvfp4_wrap),
            (got_mxfp4_wrap, ref_mxfp4_wrap),
            (got_pt_wrap, ref_pt_wrap),
            (got_pt, ref_pt),
            (got_batched, ref_batched),
            (got_experts, ref_experts),
            ((got_interleave,), (ref_interleave,)),
        ]
        if has_cute:
            pairs.extend(
                [
                    (got_nvfp4_cute, ref_nvfp4_cute),
                    (got_mxfp4_cute, ref_mxfp4_cute),
                    (got_pt_cute, ref_pt_cute),
                ]
            )
        for got_tuple, ref_tuple in pairs:
            for g, r in zip(got_tuple, ref_tuple, strict=True):
                assert g.device == dev1
                assert torch.equal(g.view(torch.uint8), r.view(torch.uint8))

    # Verify the launch actually uses dev1's active non-default stream (not stream 0).
    delayed_gs = torch.full_like(gs, gs.item() / 4)
    torch.cuda.synchronize(1)
    with torch.cuda.stream(non_default_stream), torch.cuda.device(0):
        late_store(delayed_gs, gs.item())
        stream_q, stream_sf = nvfp4_quantize(
            x,
            delayed_gs,
            sfLayout=SfLayout.layout_128x4,
            enable_pdl=False,
            backend="cuda",
        )
    non_default_stream.synchronize()
    assert torch.equal(stream_q.view(torch.uint8), ref_nvfp4_wrap[0].view(torch.uint8))
    assert torch.equal(stream_sf.view(torch.uint8), ref_nvfp4_wrap[1].view(torch.uint8))

    with torch.cuda.device(0), pytest.raises((RuntimeError, ValueError)):
        module.fp4_quantize_sm100(x, gs.to("cuda:0"))


@pytest.mark.parametrize("rows_per_group", [32, 48])
@pytest.mark.parametrize("use_4over6", [False, True])
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_per_token_sf_rows_per_group_zeroes_all_inactive_rows(
    rows_per_group: int, use_4over6: bool, device: str
) -> None:
    """Public sf_rows_per_group zeroes every inactive SF row inside each logical
    group, while internal opt-in sf_zero_alignment=16 matches live rows and
    zeroes up to the 16-row alignment boundary."""
    dev = torch.device(device)
    if not _is_fp4_supported(dev):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    from flashinfer.quantization.kernels.nvfp4_quantize import (
        SF_LAYOUT_128x4,
        _nvfp4_quantize_per_token_cute_dsl,
        nvfp4_quantize_per_token_cute_dsl,
    )

    torch.manual_seed(0)
    lives = [9, 20, 0, rows_per_group]
    m = rows_per_group * len(lives)
    k = 256
    sf_rows_per_group = 128
    padded_cols = ((k // 16 + 3) // 4) * 4
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    gs_inv = torch.tensor([1.0], dtype=torch.float32, device=dev)
    row_limits = torch.tensor(
        [g * rows_per_group + lv for g, lv in enumerate(lives)],
        dtype=torch.int32,
        device=dev,
    )
    cfg = NVFP44Over6Config() if use_4over6 else None

    def _row_sf_indices(phys_r: int) -> list[int]:
        m_tile = phys_r // 128
        row_in_tile = phys_r % 128
        r32 = row_in_tile % 32
        g4 = row_in_tile // 32
        return [
            (m_tile * (padded_cols // 4) + c // 4) * 512 + r32 * 16 + g4 * 4 + (c % 4)
            for c in range(padded_cols)
        ]

    # Poison PyTorch's caching allocator so any skipped inactive SF write surfaces.
    poison = torch.full(
        (len(lives) * sf_rows_per_group * padded_cols,),
        0xAA,
        dtype=torch.uint8,
        device=dev,
    )
    del poison

    q_pub, sf_pub, pts_pub = nvfp4_quantize_per_token_cute_dsl(
        x,
        gs_inv,
        sf_layout=SF_LAYOUT_128x4,
        nvfp4_4over6=cfg,
        row_limits=row_limits,
        rows_per_group=rows_per_group,
        sf_rows_per_group=sf_rows_per_group,
    )
    sf_pub_flat = sf_pub.reshape(-1).cpu()
    for g, lv in enumerate(lives):
        for r in range(lv, rows_per_group):
            idxs = _row_sf_indices(g * sf_rows_per_group + r)
            assert (sf_pub_flat[idxs] == 0).all(), (
                f"stale inactive SF at group={g}, row={r} (live={lv}, rpg={rows_per_group})"
            )

    poison = torch.full(
        (len(lives) * sf_rows_per_group * padded_cols,),
        0xAA,
        dtype=torch.uint8,
        device=dev,
    )
    del poison

    q_opt, sf_opt, pts_opt = _nvfp4_quantize_per_token_cute_dsl(
        x,
        gs_inv,
        sf_layout=SF_LAYOUT_128x4,
        nvfp4_4over6=cfg,
        row_limits=row_limits,
        rows_per_group=rows_per_group,
        sf_rows_per_group=sf_rows_per_group,
        sf_zero_alignment=16,
    )
    sf_opt_flat = sf_opt.reshape(-1).cpu()
    for g, lv in enumerate(lives):
        g_start = g * rows_per_group
        if lv > 0:
            assert torch.equal(
                q_opt[g_start : g_start + lv], q_pub[g_start : g_start + lv]
            )
            assert torch.equal(
                pts_opt[g_start : g_start + lv], pts_pub[g_start : g_start + lv]
            )
            for r in range(lv):
                idxs = _row_sf_indices(g * sf_rows_per_group + r)
                assert torch.equal(sf_opt_flat[idxs], sf_pub_flat[idxs])
        zero_end = ((lv + 15) // 16) * 16
        for r in range(lv, zero_end):
            idxs = _row_sf_indices(g * sf_rows_per_group + r)
            assert (sf_opt_flat[idxs] == 0).all()


# Scale-block counts (k / 16 = 65, 97, 450) below the latency CTA's threads per row
# (96, 128, 512), each padded to a multiple of 4 in the 128x4 layout.
@pytest.mark.parametrize("k", [1040, 1552, 7200])
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_nvfp4_per_token_routed_rows_masked_last_block(
    k: int, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The routed-rows per-token kernel (128x4 SF, valid_rows, row_limits,
    sf_zero_alignment=16) must compile and match the CUDA per-token kernel on live
    rows when every thread's only scale block is masked off or padding."""
    dev = torch.device(device)
    if not _is_fp4_supported(dev):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")

    from flashinfer.quantization.kernels.nvfp4_quantize import (
        SF_LAYOUT_128x4,
        _nvfp4_quantize_per_token_cute_dsl,
        _per_token_cta_config,
    )

    # The shape premise below needs the default per-token CTA config.
    monkeypatch.delenv("FLASHINFER_NVFP4_PER_TOKEN_THREADS", raising=False)
    rows_per_group = 128
    expected_rows = 16
    _, threads_per_row = _per_token_cta_config(k, expected_rows)
    assert k // 16 < threads_per_row and (k // 16) % 4 != 0

    torch.manual_seed(0)
    lives = [5, rows_per_group, 0, 40]
    m = rows_per_group * len(lives)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 3.0
    gs_inv = 1.0 / (448 * 6)
    row_limits = torch.tensor(
        [g * rows_per_group + lv for g, lv in enumerate(lives)],
        dtype=torch.int32,
        device=dev,
    )
    q, sf, pts = _nvfp4_quantize_per_token_cute_dsl(
        x,
        torch.tensor([gs_inv], dtype=torch.float32, device=dev),
        sf_layout=SF_LAYOUT_128x4,
        valid_rows=torch.tensor([m], dtype=torch.int32, device=dev),
        row_limits=row_limits,
        rows_per_group=rows_per_group,
        sf_rows_per_group=rows_per_group,
        expected_rows=expected_rows,
        sf_zero_alignment=16,
    )
    q_ref, sf_ref, pts_ref = nvfp4_quantize(
        x,
        torch.tensor(gs_inv, dtype=torch.float32, device=dev),
        sfLayout=SfLayout.layout_128x4,
        per_token_activation=True,
        backend="cuda",
    )

    # sf_rows_per_group == rows_per_group keeps the 128x4 SF rows of the full matrix.
    padded_cols = ((k // 16 + 3) // 4) * 4
    sf_flat, sf_ref_flat = sf.reshape(-1), sf_ref.reshape(-1)
    for g, lv in enumerate(lives):
        rows = slice(g * rows_per_group, g * rows_per_group + lv)
        assert torch.equal(q[rows], q_ref[rows])
        assert torch.equal(pts[rows], pts_ref[rows])
        for r in range(rows.start, rows.stop):
            m_tile, row_in_tile = divmod(r, 128)
            idxs = [
                (m_tile * (padded_cols // 4) + c // 4) * 512
                + (row_in_tile % 32) * 16
                + (row_in_tile // 32) * 4
                + c % 4
                for c in range(padded_cols)
            ]
            assert torch.equal(sf_flat[idxs], sf_ref_flat[idxs])


@pytest.mark.parametrize(
    "is_swizzled,is_8x4",
    [(False, False), (True, False), (True, True)],
    ids=["linear", "128x4", "8x4"],
)
@pytest.mark.parametrize(
    "gs_val,disable_fast_math",
    [(0.25, False), (0.3, False), (0.3, True)],
    ids=["pow2-fast", "nonpow2-fast", "nonpow2-strict"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_fp4_quantize_cute_dsl_inversed_global_scale_matches_cuda(
    is_swizzled: bool,
    is_8x4: bool,
    gs_val: float,
    disable_fast_math: bool,
    dtype: torch.dtype,
    set_nvfp4_quant_env,
) -> None:
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    set_nvfp4_quant_env(disable_quant_fast_math=disable_fast_math)
    torch.manual_seed(42)
    x = torch.randn((128, 64), device=device, dtype=dtype)
    gs_inv = torch.tensor([gs_val], device=device, dtype=torch.float32)

    q_cuda, sf_cuda = fp4_quantize(
        x,
        gs_inv,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=is_swizzled,
        is_sf_8x4_layout=is_8x4,
        is_global_scale_inversed=True,
        backend="cuda",
    )
    q_cute, sf_cute = fp4_quantize(
        x,
        gs_inv,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=is_swizzled,
        is_sf_8x4_layout=is_8x4,
        is_global_scale_inversed=True,
        backend="cute-dsl",
    )
    torch.testing.assert_close(q_cute, q_cuda, rtol=0, atol=0)
    torch.testing.assert_close(sf_cute, sf_cuda, rtol=0, atol=0)

    # Also verify host-scalar global_scale with is_global_scale_inversed=True.
    from flashinfer.quantization.kernels.nvfp4_quantize import (
        SF_LAYOUT_8x4,
        SF_LAYOUT_128x4,
        SF_LAYOUT_LINEAR,
        nvfp4_quantize_cute_dsl,
    )

    sf_layout = (
        SF_LAYOUT_LINEAR
        if not is_swizzled
        else (SF_LAYOUT_8x4 if is_8x4 else SF_LAYOUT_128x4)
    )
    q_host, sf_host = nvfp4_quantize_cute_dsl(
        x,
        gs_val,
        sf_layout=sf_layout,
        is_global_scale_inversed=True,
    )
    torch.testing.assert_close(q_host, q_cuda, rtol=0, atol=0)
    torch.testing.assert_close(sf_host, sf_cuda, rtol=0, atol=0)


@pytest.mark.parametrize(
    "disable_fast_math", [False, True], ids=["fast-math", "strict"]
)
@torch.inference_mode()
def test_fp4_quantize_cute_dsl_inversed_global_scale_cuda_graph(
    disable_fast_math: bool,
    set_nvfp4_quant_env,
) -> None:
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    set_nvfp4_quant_env(disable_quant_fast_math=disable_fast_math)
    torch.manual_seed(42)
    x = torch.randn((128, 64), device=device, dtype=torch.bfloat16)
    gs_inv = torch.tensor([0.25], device=device, dtype=torch.float32)

    # Warm up CuTe-DSL JIT compilation before graph capture.
    fp4_quantize(
        x,
        gs_inv,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
        is_global_scale_inversed=True,
        backend="cute-dsl",
    )
    torch.cuda.synchronize()

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            q_graph, sf_graph = fp4_quantize(
                x,
                gs_inv,
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=True,
                is_global_scale_inversed=True,
                backend="cute-dsl",
            )
    torch.cuda.current_stream(device=device).wait_stream(stream)

    # Mutate inversed global scale in place and replay to prove on-device reciprocal.
    gs_inv.fill_(0.3)
    graph.replay()
    torch.cuda.synchronize()

    q_ref, sf_ref = fp4_quantize(
        x,
        gs_inv,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
        is_global_scale_inversed=True,
        backend="cuda",
    )
    torch.testing.assert_close(q_graph, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(sf_graph, sf_ref, rtol=0, atol=0)


@pytest.mark.parametrize("sf_use_ue8m0", [False, True])
@pytest.mark.parametrize(
    "is_swizzled,is_8x4",
    [(False, False), (True, False), (True, True)],
    ids=["linear", "128x4", "8x4"],
)
@torch.inference_mode()
def test_fp4_quantize_cute_dsl_column_major_matches_cuda(
    sf_use_ue8m0: bool,
    is_swizzled: bool,
    is_8x4: bool,
    set_nvfp4_quant_env,
) -> None:
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    if not sf_use_ue8m0:
        set_nvfp4_quant_env(disable_quant_fast_math=False)
    torch.manual_seed(42)
    sf_vec_size = 32 if sf_use_ue8m0 else 16
    gs = (
        None
        if sf_use_ue8m0
        else torch.tensor([2.0], device=device, dtype=torch.float32)
    )

    def _check_matches_cuda(inp: torch.Tensor, expected_q_shape: tuple[int, ...]):
        q_cuda, sf_cuda = fp4_quantize(
            inp,
            gs,
            sf_vec_size=sf_vec_size,
            sf_use_ue8m0=sf_use_ue8m0,
            is_sf_swizzled_layout=is_swizzled,
            is_sf_8x4_layout=is_8x4,
            backend="cuda",
        )
        q_cute, sf_cute = fp4_quantize(
            inp,
            gs,
            sf_vec_size=sf_vec_size,
            sf_use_ue8m0=sf_use_ue8m0,
            is_sf_swizzled_layout=is_swizzled,
            is_sf_8x4_layout=is_8x4,
            backend="cute-dsl",
        )
        assert tuple(q_cute.shape) == tuple(q_cuda.shape) == expected_q_shape
        assert tuple(sf_cute.shape) == tuple(sf_cuda.shape)
        torch.testing.assert_close(q_cute, q_cuda, rtol=0, atol=0)
        torch.testing.assert_close(sf_cute, sf_cuda, rtol=0, atol=0)

    # 2-D column-major (64, 100): dim -2 (64) is divisible by 16 and 32, dim -1 (100) is not.
    x_col = torch.randn((100, 64), device=device, dtype=torch.bfloat16).t()
    assert x_col.shape == (64, 100) and x_col.stride() == (1, 64)
    _check_matches_cuda(x_col, (32, 100))

    # 3-D column-major (3, 64, 40): dim -2 (64) is divisible by 16 and 32, dim -1 (40) is not.
    x_3d_col = torch.randn((3, 40, 64), device=device, dtype=torch.bfloat16).transpose(
        -2, -1
    )
    assert x_3d_col.shape == (3, 64, 40) and x_3d_col.stride() == (2560, 1, 64)
    _check_matches_cuda(x_3d_col, (3, 32, 40))

    # 3-D row-major (3, 40, 64): must preserve leading batch dimension in x_q.
    x_3d_row = torch.randn((3, 40, 64), device=device, dtype=torch.bfloat16)
    _check_matches_cuda(x_3d_row, (3, 40, 32))

    # Single-row (1, 64) with stride (1, 1) must stay row-major on both backends.
    x_row1 = torch.randn((64, 1), device=device, dtype=torch.bfloat16).t()
    assert x_row1.shape == (1, 64) and x_row1.stride() == (1, 1)
    _check_matches_cuda(x_row1, (1, 32))


@torch.inference_mode()
def test_fp4_quantize_cute_dsl_none_global_scale_raises_value_error() -> None:
    device = torch.device("cuda")
    if not _is_fp4_supported(device):
        pytest.skip("Nvfp4 Requires compute capability >= 10 and CUDA >= 12.8")
    if not _is_cute_dsl_available():
        pytest.skip("CuTe-DSL not available")
    x = torch.randn((128, 64), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="global_scale is required"):
        fp4_quantize(
            x,
            None,
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
            backend="cute-dsl",
        )
    # MXFP4 does not require global_scale.
    q_mx, sf_mx = fp4_quantize(
        x,
        None,
        sf_vec_size=32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=False,
        backend="cute-dsl",
    )
    assert q_mx.shape == (128, 32)
    assert sf_mx.shape == (128, 2)
