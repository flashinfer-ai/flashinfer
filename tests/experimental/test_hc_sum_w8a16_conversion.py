# SPDX-License-Identifier: Apache-2.0
"""HC W8A16 FP8 E4M3FN packing (CPU) and BF16 fragment conversion (SM100/SM103)."""

import functools
import hashlib
from pathlib import Path

from filelock import FileLock
import pytest
import torch

from flashinfer.experimental.hc_sum_sm100.weight_only_packing import quantize_pack_rows


def _sm100_or_sm103():
    if not torch.cuda.is_available():
        return False
    from flashinfer.utils import get_compute_capability

    return get_compute_capability(torch.device("cuda")) in ((10, 0), (10, 3))


requires_sm100 = pytest.mark.skipif(
    not _sm100_or_sm103(), reason="requires SM100 or SM103"
)


def _codes(packed, k):
    return packed[..., :k].view(torch.float8_e4m3fn).float()


def test_pack_rounding_scale_and_natural_order():
    weight = torch.tensor(
        [
            [448.0, -448.0, 1.0, 1.125, 1.0625, 1.1875, 0.0, -0.0, 2.0**-9],
            [0.0] * 9,
            [-0.0] * 9,
            [2.0**-149, -(2.0**-149)] + [0.0] * 7,
            [-3.0, 3.0, 1.0, -1.0, 0.01] + [0.0] * 4,
        ]
    )
    before = weight.clone()
    packed, scale = quantize_pack_rows(weight)
    assert packed.shape == (5, 128) and packed.dtype == torch.uint8
    expected_scale = torch.ones(5)
    expected_scale[4] = torch.tensor(3.0) / 448.0
    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
    assert packed[0, :9].tolist() == [126, 254, 56, 57, 56, 58, 0, 128, 1]
    assert torch.all(_codes(packed, 9)[1:4] == 0)
    assert torch.all(packed[:, 9:] == 0)
    assert torch.equal(weight, before)


@pytest.mark.parametrize(
    "default_device",
    [
        "meta",
        "cuda:0",
        pytest.param("cuda:1", marks=pytest.mark.gpu_resources(count=2)),
    ],
)
def test_pack_keeps_cpu_storage_with_non_cpu_default(default_device):
    device = torch.device(default_device)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.device_count() <= device.index
    ):
        pytest.skip(f"requires {default_device}")
    weight = torch.tensor([[0.0, -1.0, 2.0], [0.0, 0.0, 0.0]], device="cpu")
    expected = quantize_pack_rows(weight)
    with device:
        actual = quantize_pack_rows(weight)
    for result, reference in zip(actual, expected, strict=True):
        assert result.device == weight.device
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize(
    "k,pad_k_to,padded_k",
    [
        (70, 128, 128),
        (128, 128, 128),
        (129, 128, 256),
        (70, 1, 70),
        (70, 64, 128),
        (5, 3, 6),
    ],
)
def test_pack_padding_and_code_range(k, pad_k_to, padded_k):
    gen = torch.Generator().manual_seed(k * 1000 + pad_k_to)
    weight = (torch.randn(2, 3, k, generator=gen) * 0.05).bfloat16()
    weight[1, 2].zero_()
    packed, scale = quantize_pack_rows(weight, pad_k_to=pad_k_to)
    assert packed.shape == (2, 3, padded_k) and scale.shape == (2, 3)
    assert torch.all(packed[..., k:] == 0)
    q = _codes(packed, k)
    assert torch.isfinite(q).all()
    assert q.min() >= -448 and q.max() <= 448
    peak = q.abs().amax(-1)
    assert peak[1, 2] == 0 and scale[1, 2] == 1
    peak[1, 2] = 448
    assert torch.all(peak == 448)


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("layout", ["vector", "rows", "batched", "transposed"])
def test_pack_reconstruction_and_ownership(dtype, layout):
    gen = torch.Generator().manual_seed(7)
    shape = {
        "vector": (300,),
        "rows": (7, 300),
        "batched": (2, 3, 300),
        "transposed": (300, 7),
    }[layout]
    leaf = (torch.randn(shape, generator=gen) * 0.05).to(dtype).requires_grad_()
    weight = leaf.t() if layout == "transposed" else leaf
    assert weight.is_contiguous() == (layout != "transposed")
    before = weight.detach().clone()
    packed, scale = quantize_pack_rows(weight)
    assert torch.equal(weight.detach(), before)
    storage = weight.untyped_storage().data_ptr()
    for result in (packed, scale):
        assert result.device.type == "cpu" and result.is_contiguous()
        assert not result.requires_grad
        assert result.untyped_storage().data_ptr() != storage
    assert packed.dtype == torch.uint8 and scale.dtype == torch.float32
    assert packed.shape == (*weight.shape[:-1], 384)
    assert scale.shape == weight.shape[:-1]
    values = before.float()
    torch.testing.assert_close(scale, values.abs().amax(-1) / 448, rtol=0, atol=0)
    error = (_codes(packed, 300).float() * scale.unsqueeze(-1) - values).abs()
    assert torch.all(error <= 16.001 * scale.unsqueeze(-1))


@pytest.mark.parametrize(
    "weight,pad_k_to,match",
    [
        pytest.param([[1.0, 2.0]], 128, "torch.Tensor", id="list"),
        pytest.param(torch.ones(2, 4, dtype=torch.int8), 128, "floating", id="int8"),
        pytest.param(
            torch.ones(2, 4, dtype=torch.complex64), 128, "floating", id="complex"
        ),
        pytest.param(torch.ones(2, 4, device="meta"), 128, "CPU", id="meta"),
        pytest.param(torch.tensor(1.0), 128, "nonempty", id="scalar"),
        pytest.param(torch.ones(3, 0), 128, "nonempty", id="empty-k"),
        pytest.param(torch.tensor([[1.0, float("nan")]]), 128, "finite", id="nan"),
        pytest.param(torch.tensor([[1.0, float("-inf")]]), 128, "finite", id="inf"),
        pytest.param(
            torch.tensor([[1e39, 0.0]], dtype=torch.float64),
            128,
            "finite",
            id="fp32-overflow",
        ),
        pytest.param(torch.ones(2, 4), 0, "pad_k_to", id="pad-zero"),
        pytest.param(torch.ones(2, 4), -128, "pad_k_to", id="pad-negative"),
        pytest.param(torch.ones(2, 4), 128.0, "pad_k_to", id="pad-float"),
        pytest.param(torch.ones(2, 4), True, "pad_k_to", id="pad-bool"),
        pytest.param(torch.ones(2, 4), None, "pad_k_to", id="pad-none"),
    ],
)
def test_pack_rejects_invalid_inputs(weight, pad_k_to, match):
    with pytest.raises(ValueError, match=match):
        quantize_pack_rows(weight, pad_k_to=pad_k_to)


_WIDTHS = (4, 8, 16, 32)
_THREADS = 128
# A multiple of 256: every fragment position sees every code.
_LANES = 512


def _buffers(width):
    n = _LANES * width
    packed = torch.empty(n, dtype=torch.uint8, device="cuda")
    out = torch.full((n,), float("nan"), dtype=torch.bfloat16, device="cuda")
    return packed, out


@functools.cache
def _native_converter():
    from flashinfer.experimental.hc_sum_sm100 import weight_only
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    header = Path(weight_only.__file__).parent / "csrc" / "weight_only.cuh"
    code = r"""
#include "tvm_ffi_utils.h"
#include "weight_only.cuh"
__global__ void decode_fp8(const uint8_t* src, nv_bfloat16* dst, int64_t n) {
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  uint32_t word, lo, hi;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(src + i) : "memory");
  flashinfer::hc_sum::w8a16::detail::e4m3x4_to_bf16x4(word, lo, hi);
  *reinterpret_cast<uint2*>(dst + i) = make_uint2(lo, hi);
}
void convert(TensorView src, TensorView dst) {
  CHECK_INPUT(src); CHECK_INPUT(dst); CHECK_DEVICE(src, dst);
  CHECK_DIM(1, src); CHECK_DIM(1, dst);
  const DLDataType bytes{kDLUInt, 8, 1};
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(src.dtype()), encode_dlpack_dtype(bytes));
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(dst.dtype()), encode_dlpack_dtype(dl_bfloat16));
  const int64_t n = src.size(0);
  TVM_FFI_ICHECK_EQ(dst.size(0), n);
  TVM_FFI_ICHECK_EQ(n % 4, 0);
  TVM_FFI_ICHECK_LT(n, int64_t(1) << 31);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(src.data_ptr()) % 4, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(dst.data_ptr()) % 8, 0);
  if (!n) return;
  ffi::CUDADeviceGuard guard(src.device().device_id);
  decode_fp8<<<(n / 4 + 127) / 128, 128, 0, get_stream(src.device())>>>(
      static_cast<const uint8_t*>(src.data_ptr()),
      static_cast<nv_bfloat16*>(dst.data_ptr()), n);
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(convert, convert);
"""
    digest = hashlib.sha256(header.read_bytes() + code.encode()).hexdigest()[:16]
    name = "hc_fp8_native_decode_test_" + digest
    directory = Path(jit_env.FLASHINFER_GEN_SRC_DIR) / name
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "decode.cu"
    with FileLock(str(source) + ".lock"):
        if source.exists():
            assert source.read_text() == code
        else:
            source.write_text(code)
    flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10]
    )
    return (
        gen_jit_spec(
            name,
            [source],
            extra_cuda_cflags=flags,
            extra_include_paths=[header.parent],
            use_fast_math=False,
        )
        .build_and_load()
        .convert
    )


@functools.cache
def _converter(width, backend="cute"):
    """Each thread loads ``width`` FP8 bytes, converts the fragment and stores
    the BF16 values, all in the same order."""
    if backend == "native":
        return _native_converter()
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from flashinfer.gemm.kernels.cute_dsl.w8a16_fp8_gemm_sm100_utils import (
        convert_e4m3_fragment,
    )
    from flashinfer.utils import get_compute_capability

    @cute.kernel
    def kernel(packed: cute.Tensor, out: cute.Tensor, width: cutlass.Constexpr):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = bid * _THREADS + tid
        if lane < cute.size(packed) // width:
            source = cute.make_rmem_tensor((width,), cutlass.Uint8)
            result = cute.make_rmem_tensor((width,), cutlass.BFloat16)
            cute.autovec_copy(cute.local_tile(packed, (width,), (lane,)), source)
            result.store(convert_e4m3_fragment(source.load(), cutlass.BFloat16))
            cute.autovec_copy(result, cute.local_tile(out, (width,), (lane,)))

    @cute.jit
    def launch(packed, out, width: cutlass.Constexpr, stream):
        kernel(packed, out, width).launch(
            grid=((cute.size(packed) // width + _THREADS - 1) // _THREADS, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    packed, out = _buffers(width)
    major, minor = get_compute_capability(packed.device)
    return cute.compile(
        launch,
        from_dlpack(packed, assumed_align=16),
        from_dlpack(out, assumed_align=16),
        width,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--gpu-arch sm_{major}{minor}a --enable-tvm-ffi",
    )


def _check(out, packed, pattern="all codes"):
    # Compare bits, including signed zero and every finite subnormal.
    expected = packed.view(torch.float8_e4m3fn).to(torch.bfloat16)
    torch.testing.assert_close(
        out.view(torch.int16),
        expected.view(torch.int16),
        rtol=0,
        atol=0,
        msg=lambda message: f"{pattern}: {message}",
    )


@requires_sm100
@pytest.mark.parametrize("width", _WIDTHS)
@pytest.mark.parametrize("backend", ["cute", "native"])
def test_converter_all_codes_in_every_position(width, backend):
    compiled = _converter(width, backend)
    packed, out = _buffers(width)
    lanes = torch.arange(_LANES, device="cuda")[:, None]
    positions = torch.arange(width, device="cuda")
    # The odd stride gives each word four distinct codes, so a swapped or
    # interleaved byte selector changes the result.
    codes = ((lanes + 97 * positions) % 256).to(torch.uint8)
    codes = torch.where((codes & 0x7F) == 0x7F, 0, codes)
    for position in range(width):
        assert codes[:, position].unique().numel() == 254
    packed.copy_(codes.flatten())
    compiled(packed, out)
    torch.cuda.synchronize()
    _check(out, packed)
    assert out.float().min() == -448 and out.float().max() == 448


@requires_sm100
@pytest.mark.parametrize("width", _WIDTHS)
@pytest.mark.parametrize("backend", ["cute", "native"])
def test_converter_mixed_patterns_graph_replay(width, backend):
    compiled = _converter(width, backend)
    packed, out = _buffers(width)
    n = packed.numel()
    gen = torch.Generator().manual_seed(width)
    index = torch.arange(n)
    random = torch.randint(0, 256, (n,), generator=gen, dtype=torch.uint8)
    random = torch.where((random & 0x7F) == 0x7F, 0, random)
    ends = torch.tensor([0, 128, 1, 129, 126, 254, 56, 184], dtype=torch.uint8)
    # One live byte per word, rotating through the byte positions; the rest hold
    # the encoded zero, so leakage between bytes of a word shows.
    lone = torch.where(index % 4 == index // 4 % 4, random, 0)
    weight = (torch.randn(n // 128, 100, generator=gen) * 0.02).bfloat16()
    rows, scale = quantize_pack_rows(weight)
    patterns = {
        "random": random,
        "encoded zero": torch.zeros((n,), dtype=torch.uint8),
        "range ends": ends.repeat(n // ends.numel()),
        "one live byte per word": lone,
        "packed weights": rows.flatten(),
    }
    initial = torch.arange(n, dtype=torch.int64).remainder(256).to(torch.uint8)
    packed.copy_(torch.where((initial & 0x7F) == 0x7F, 0, initial))
    compiled(packed, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(packed, out)
    for name, codes in patterns.items():
        packed.copy_(codes)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check(out, packed, name)
    # The last replay decoded the packed weights: dequantize against the source.
    values = out.view(-1, 128)[:, :100].float().cpu() * scale[:, None]
    assert torch.all((values - weight.float()).abs() <= 16.001 * scale[:, None])
    assert torch.all(out.view(-1, 128)[:, 100:].view(torch.int16) == 0)


@requires_sm100
@pytest.mark.parametrize("rows", [32, 64])
def test_premma_up_all_finite_fp8_codes(rows):
    from flashinfer.experimental.hc_sum_sm100.weight_only_premma import launch_gemm

    codes = torch.arange(256, dtype=torch.int64, device="cuda")
    codes = codes[(codes & 0x7F) != 0x7F].to(torch.uint8)
    indices = (
        torch.arange(256, device="cuda")[:, None]
        + 97 * torch.arange(64, device="cuda")[None, :]
    ) % codes.numel()
    weight = codes[indices].contiguous()
    activation = torch.eye(64, device="cuda", dtype=torch.bfloat16)[:rows]
    scale = torch.ones(256, device="cuda", dtype=torch.float32)
    output = torch.full((rows, 256), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_gemm(
        activation,
        weight,
        scale,
        output,
        batches=1,
        logical_k=64,
        tile=(128, rows, 64),
    )
    expected = weight.view(torch.float8_e4m3fn).bfloat16().T[:rows]
    # GEMM accumulation need not preserve a negative zero's sign bit.
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
