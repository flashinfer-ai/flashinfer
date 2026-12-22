"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest
import torch
import torch.nn.functional as F

import flashinfer
from flashinfer.gemm import fp8_blockscale_gemm_sm90, gemm_base
from flashinfer.testing.utils import per_token_cast_to_fp8
from flashinfer.utils import (
    get_compute_capability,
    has_flashinfer_jit_cache,
    is_sm90a_supported,
)
from flashinfer.jit.gemm import gen_fp8_blockscale_gemm_sm90_module
from tests.infra.test_helpers.parametrize import (
    parametrize_product,
    pairwise_product_cases,
)


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    """Warm up JIT compilation for FP8 block-scale GEMM if not cached."""
    if is_sm90a_supported(torch.device("cuda:0")):
        jit_specs = [gen_fp8_blockscale_gemm_sm90_module()]
        flashinfer.jit.build_jit_specs(jit_specs, verbose=False)
    yield


@parametrize_product(
    {
        "m": [1, 16, 32, 64, 128],
        "n": [128, 256, 512, 1024, 4096],
        "k": [256, 512, 1024, 4096],
        "input_dtype": [torch.bfloat16],
        "weight_dtype": [torch.bfloat16],
        "enable_pdl": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_fp8_blockscale_gemm_sm90(m, n, k, input_dtype, weight_dtype, enable_pdl):
    """Test FP8 block-scale GEMM with swapAB optimization.

    This test focuses on the usage: BF16 inputs with internal quantization.
    The kernel automatically handles FP8 quantization with proper block-scale computation.
    """
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability[0] < 9:
        pytest.skip("FP8 block-scale GEMM requires SM90 (Hopper) or later")

    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("FP8 block-scale GEMM requires SM90a (Hopper) support")

    # K must be divisible by 128 (block size requirement)
    if k % 128 != 0:
        pytest.skip("K must be divisible by 128 for block-scale GEMM")

    device = "cuda"
    torch.manual_seed(42)

    # Create BF16 inputs
    input = torch.randn(m, k, device=device, dtype=input_dtype)
    weight = torch.randn(n, k, device=device, dtype=weight_dtype)

    # Compute reference result
    reference = torch.matmul(input, weight.T)

    # Run FP8 block-scale GEMM
    output = fp8_blockscale_gemm_sm90(input, weight, enable_pdl=enable_pdl)

    # Verify output shape
    assert output.shape == (m, n), f"Expected shape {(m, n)}, got {output.shape}"
    assert output.dtype == torch.bfloat16, f"Expected BF16 output, got {output.dtype}"

    # Check correctness
    cos_sim = F.cosine_similarity(
        reference.flatten().float(), output.flatten().float(), dim=0
    )
    assert cos_sim > 0.99, f"Cosine similarity {cos_sim} is too low (expected > 0.99)"


@pytest.mark.parametrize("m", [1, 32, 128])
@pytest.mark.parametrize("n", [1024, 4096])
@pytest.mark.parametrize("k", [512, 4096])
@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [
        (
            torch.bfloat16,
            torch.bfloat16,
        ),  # Both BF16 (for testing internal quantization)
        (torch.bfloat16, torch.float8_e4m3fn),  # BF16 input + FP8 weight
    ],
)
def test_fp8_blockscale_gemm_dtypes(m, n, k, input_dtype, weight_dtype):
    """Test the 2 recommended dtype combinations with proper FP8 quantization.

    Uses quantization from flashinfer.testing.utils:
    - per_token_cast_to_fp8: 1x128 block quantization (for both input and weight)

    Note: Both input and weight use per_token (1x128 blocks).
    The API expects scale shape (N, K//128), which per_token provides.

    These utilities return scales in the correct format (reciprocals) that
    match TRT-LLM's kernel expectations. For kernel reference,
    see csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/fp8_blockscale_gemm_kernel.cuh
    """
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability[0] < 9:
        pytest.skip("FP8 block-scale GEMM requires SM90 (Hopper) or later")

    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("FP8 block-scale GEMM requires SM90a (Hopper) support")

    if k % 128 != 0:
        pytest.skip("K must be divisible by 128 for block-scale GEMM")

    device = "cuda"
    torch.manual_seed(42)
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max = fp8_info.max

    # Create BF16 data for reference
    input_bf16 = (
        (torch.rand(m, k, dtype=torch.bfloat16, device=device) - 0.5) * 2 * fp8_max
    )
    weight_bf16 = (
        (torch.rand(n, k, dtype=torch.bfloat16, device=device) - 0.5) * 2 * fp8_max
    )

    # Quantize input
    if input_dtype == torch.float8_e4m3fn:
        input_tensor, input_scale = per_token_cast_to_fp8(input_bf16)
    else:
        input_tensor, input_scale = input_bf16, None

    # Quantize weight
    if weight_dtype == torch.float8_e4m3fn:
        weight_tensor, weight_scale = per_token_cast_to_fp8(weight_bf16)
    else:
        weight_tensor, weight_scale = weight_bf16, None

    # Compute reference
    reference = torch.matmul(input_bf16, weight_bf16.T)

    # Run FP8 block-scale GEMM
    output = fp8_blockscale_gemm_sm90(
        input_tensor, weight_tensor, input_scale, weight_scale
    )

    # Verify output properties
    assert output.shape == (m, n), f"Expected shape {(m, n)}, got {output.shape}"
    assert output.dtype == torch.bfloat16, f"Expected BF16 output, got {output.dtype}"

    # Check correctness
    cos_sim = F.cosine_similarity(
        reference.flatten().float(), output.flatten().float(), dim=0
    )

    threshold = 0.99

    assert cos_sim > threshold, (
        f"Cosine similarity {cos_sim:.4f} too low for "
        f"{input_dtype} + {weight_dtype} (expected > {threshold})"
    )


@pytest.mark.parametrize("n", [1024, 4096])
@pytest.mark.parametrize("k", [512, 4096])
def test_fp8_blockscale_gemm_weight_amax_covers_whole_block(n, k):
    """Internal 128x128 weight quantization must take its amax from every row of the block.

    The weight rows 0-3 of each 128-row block are tiny and the later rows carry values near the
    FP8 maximum. A reduction that stops after the first rows (scale_128x128_kernel used the row
    index to bound its column check) underestimates amax, the later rows saturate at 448 and the
    product drifts from the BF16 reference.
    """
    if get_compute_capability(torch.device("cuda"))[0] < 9 or not is_sm90a_supported(
        torch.device("cuda")
    ):
        pytest.skip("FP8 block-scale GEMM requires SM90a (Hopper) support")

    device = "cuda"
    torch.manual_seed(7)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    m = 64
    input_bf16 = (torch.rand(m, k, dtype=torch.bfloat16, device=device) - 0.5) * 2
    weight_bf16 = (
        (torch.rand(n, k, dtype=torch.bfloat16, device=device) - 0.5) * 2 * fp8_max
    )
    row_in_block = torch.arange(n, device=device) % 128
    weight_bf16[row_in_block < 4] *= 1.0 / 64

    reference = torch.matmul(input_bf16, weight_bf16.T)
    output = fp8_blockscale_gemm_sm90(input_bf16, weight_bf16, None, None)

    cos_sim = F.cosine_similarity(
        reference.flatten().float(), output.flatten().float(), dim=0
    )
    assert cos_sim > 0.99, (
        f"Cosine similarity {cos_sim:.4f}: the 128x128 weight scale is off"
    )


@pytest.mark.parametrize("m", [7, 32, 128])
@pytest.mark.parametrize("n", [1024, 4096])
@pytest.mark.parametrize("k", [512, 4096])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fp8_blockscale_gemm_w8a8(m, n, k, input_dtype):
    """Test W8A8 (FP8+FP8) GEMM with per-token scales for both input and weight.

    This test demonstrates full FP8 quantization for both activations and weights.
    """
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability[0] < 9:
        pytest.skip("FP8 block-scale GEMM requires SM90 (Hopper) or later")

    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("FP8 block-scale GEMM requires SM90a (Hopper) support")

    device = "cuda"
    # m, n, k = 64, 2048, 4096
    torch.manual_seed(42)
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max = fp8_info.max

    # Create BF16 inputs for reference (no normalization)
    # Raw randn values work well with FP8 quantization without causing numerical issues
    input_bf16 = (
        (torch.rand(m, k, dtype=torch.bfloat16, device=device) - 0.5) * 2 * fp8_max
    )
    weight_bf16 = (
        (torch.rand(n, k, dtype=torch.bfloat16, device=device) - 0.5) * 2 * fp8_max
    )

    # Quantize both input and weight to FP8 with per-token (1x128) scales
    input_fp8, input_scale = per_token_cast_to_fp8(input_bf16)
    weight_fp8, weight_scale = per_token_cast_to_fp8(weight_bf16)

    # Verify scale shapes
    assert input_scale.shape == (m, k // 128), (
        f"Expected input scale shape ({m}, {k // 128}), got {input_scale.shape}"
    )
    assert weight_scale.shape == (n, k // 128), (
        f"Expected weight scale shape ({n}, {k // 128}), got {weight_scale.shape}"
    )
    assert input_scale.min() > 0, "Input scale should be positive"
    assert weight_scale.min() > 0, "Weight scale should be positive"

    M_padded = ((m + 4 - 1) // 4) * 4  # Round M up to multiple of 4
    K_blocks = k // 128

    if input_dtype == torch.float8_e4m3fn:
        # Create padded tensor with the stride TRT-LLM expects
        input_scale_padded = torch.zeros(
            K_blocks, M_padded, dtype=torch.float32, device=device
        )
        input_scale_padded[:, :m] = input_scale.T
        input_scale_padded = input_scale_padded[:, :m]

        output = fp8_blockscale_gemm_sm90(
            input_fp8, weight_fp8, input_scale_padded, weight_scale
        )
        # Dequantize FP8 tensors to create reference (tests kernel correctness, not quantization)
        # Dequant: bf16 = fp8.to(bf16) * scale (applied per 128-element block)
        input_dequant = torch.zeros_like(input_bf16)
        for i in range(m):
            for k_tile in range(k // 128):
                start, end = k_tile * 128, (k_tile + 1) * 128
                input_dequant[i, start:end] = (
                    input_fp8[i, start:end].to(torch.bfloat16) * input_scale[i, k_tile]
                )
    else:
        output = fp8_blockscale_gemm_sm90(input_bf16, weight_fp8, None, weight_scale)
        input_dequant = input_bf16

    weight_dequant = torch.zeros_like(weight_bf16)
    for j in range(n):
        for k_tile in range(k // 128):
            start, end = k_tile * 128, (k_tile + 1) * 128
            weight_dequant[j, start:end] = (
                weight_fp8[j, start:end].to(torch.bfloat16) * weight_scale[j, k_tile]
            )

    reference = torch.matmul(input_dequant, weight_dequant.T)

    # Use cosine similarity (same metric as BF16+FP8 tests)
    cos_sim = F.cosine_similarity(
        reference.flatten().float(), output.flatten().float(), dim=0
    )

    assert cos_sim > 0.99, (
        f"W8A8 cosine similarity {cos_sim:.4f} too low (expected > 0.99)"
    )


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 4096, 4096),
        (8, 4096, 4096),
        (128, 4096, 4096),
        (16, 8192, 8192),
        (32, 2048, 4096),
    ],
)
def test_fp8_blockscale_gemm_shapes(m, n, k):
    """Test various common shapes used in LLM inference."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability[0] < 9:
        pytest.skip("FP8 block-scale GEMM requires SM90 (Hopper) or later")

    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("FP8 block-scale GEMM requires SM90a (Hopper) support")

    if k % 128 != 0:
        pytest.skip("K must be divisible by 128")

    device = "cuda"
    torch.manual_seed(42)

    input = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)

    reference = torch.matmul(input, weight.T)
    output = fp8_blockscale_gemm_sm90(input, weight)

    cos_sim = F.cosine_similarity(
        reference.flatten().float(), output.flatten().float(), dim=0
    )
    assert cos_sim > 0.99, f"Shape ({m}, {n}, {k}): cosine similarity {cos_sim} too low"


def test_fp8_blockscale_gemm_error_handling():
    """Test that proper errors are raised for invalid inputs."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability[0] < 9:
        pytest.skip("FP8 block-scale GEMM requires SM90 (Hopper) or later")

    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("FP8 block-scale GEMM requires SM90a (Hopper) support")

    device = "cuda"
    m, n, k = 16, 256, 256

    # Test: K not divisible by 128
    input = torch.randn(m, 127, device=device, dtype=torch.bfloat16)
    weight = torch.randn(n, 127, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by block size"):
        fp8_blockscale_gemm_sm90(input, weight)

    # Test: FP16 not supported
    input = torch.randn(m, k, device=device, dtype=torch.float16)
    weight = torch.randn(n, k, device=device, dtype=torch.float16)
    with pytest.raises(ValueError, match="FP8.*or BF16"):
        fp8_blockscale_gemm_sm90(input, weight)

    # Test: FP8 weight without scale (naive conversion)
    input_bf16 = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    weight_bf16 = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    weight_fp8_naive = weight_bf16.to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="weight_scale is required when weight is FP8"):
        fp8_blockscale_gemm_sm90(input_bf16, weight_fp8_naive, None, None)

    # Test: BF16 input with scale (should raise error)
    input = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    fake_scale = torch.ones(m, k // 128, device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="input_scale should not be provided for BF16"):
        fp8_blockscale_gemm_sm90(input, weight, input_scale=fake_scale)

    # Test: Wrong scale shape for FP8 input
    input_bf16 = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    input_fp8, _ = per_token_cast_to_fp8(input_bf16)
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    wrong_scale = torch.ones(m, k // 64, device=device, dtype=torch.float32)
    with pytest.raises(ValueError):
        fp8_blockscale_gemm_sm90(input_fp8, weight, input_scale=wrong_scale)

    # Test: FP8 input + BF16 weight is NOT supported
    input_bf16 = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    input_fp8, input_scale = per_token_cast_to_fp8(input_bf16)
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP8 input.*BF16 weight.*not supported"):
        fp8_blockscale_gemm_sm90(input_fp8, weight, input_scale, None)


def test_fp8_blockscale_gemm_output_buffer():
    """Test providing pre-allocated output buffer."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability[0] < 9:
        pytest.skip("FP8 block-scale GEMM requires SM90 (Hopper) or later")

    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("FP8 block-scale GEMM requires SM90a (Hopper) support")

    device = "cuda"
    m, n, k = 16, 256, 256
    torch.manual_seed(42)

    input = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)

    # Pre-allocate output
    output = torch.empty(m, n, device=device, dtype=torch.bfloat16)

    # Run GEMM with pre-allocated output
    result = fp8_blockscale_gemm_sm90(input, weight, out=output)

    # Verify result is the same buffer
    assert result is output

    # Verify correctness
    reference = torch.matmul(input, weight.T)
    cos_sim = F.cosine_similarity(
        reference.flatten().float(), output.flatten().float(), dim=0
    )
    assert cos_sim > 0.99


requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm90a_supported(torch.device("cuda")),
    reason="requires SM90a",
)


def _fp8_blockscale_ref(
    x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    groups = x.float().view(m, -1, 128)
    inv = 448.0 / groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    xq = (groups * inv).clamp(-448, 448).to(torch.float8_e4m3fn)
    xdq = (xq.float() / inv).view(m, k)
    wdq = w.float().view(n, -1, 128) * ws.repeat_interleave(128, dim=0)[:n].unsqueeze(
        -1
    )
    return xdq @ wdq.view(n, k).T


@requires_sm90
@pytest.mark.parametrize("backend", ["deepgemm", "specialized", "auto"])
@pytest.mark.parametrize("m", [1, 8, 16, 24, 32, 48, 63, 64])
def test_dense_fp8_dispatch_boundaries(m, backend):
    n = k = 2048
    torch.manual_seed(17 + m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    ws = torch.rand(n // 128, k // 128, device="cuda") + 0.25
    if backend == "specialized" and m > 24:
        with pytest.raises(NotImplementedError, match="m_band"):
            fp8_blockscale_gemm_sm90(x, w, None, ws, backend=backend)
        return

    try:
        out = fp8_blockscale_gemm_sm90(x, w, None, ws, backend=backend)
    except NotImplementedError as exc:
        if backend == "specialized" and "stream_cluster_capacity" in str(exc):
            pytest.skip(str(exc))
        raise
    ref = _fp8_blockscale_ref(x, w, ws)
    assert (out.float() - ref).norm() <= 0.03 * ref.norm()


@requires_sm90
def test_dense_fp8_workspace_by_dtype(monkeypatch):
    runner = gemm_base._get_fp8_blockscale_gemm_module_sm90().init()
    size = runner.get_workspace_size_for_dtypes
    n = k = 7168
    small = size(16, n, k, False, True)
    assert small == size(13, n, k, False, True) == 16 * (k + k // 128 * 4)
    assert size(16, n, k, True, True) == 0
    both = runner.get_workspace_size(16, n, k)
    assert both == size(16, n, k, False, False)
    assert both == small + n * k + (n // 128) * (k // 128) * 4
    assert size(4096, n, k, False, True) > small
    assert runner.get_workspace_size(4096, n, k) > both
    assert size(16, n, k, False, True) == small
    assert runner.get_workspace_size(16, n, k) == both
    # Exercise products above INT_MAX without allocating the operands.
    assert size(65536, n, 65536, False, True) == 65536 * (65536 + 512 * 4)
    assert size(16, 65536, 65536, False, False) > 2**32

    # Use a fresh runner so a previously configured pointer cannot mask a
    # workspace requirement on the fully prequantized path.
    monkeypatch.setattr(
        gemm_base, "get_fp8_blockscale_gemm_runner_sm90", lambda: runner
    )
    monkeypatch.setattr(
        gemm_base,
        "_get_fp8_blockscale_sm90_workspace",
        lambda *args: pytest.fail("FP8 × FP8 requested scratch"),
    )
    x = torch.ones(16, 256, device="cuda").to(torch.float8_e4m3fn)
    w = torch.ones(256, 256, device="cuda").to(torch.float8_e4m3fn)
    xs = torch.ones(2, 16, device="cuda")
    ws = torch.ones(2, 2, device="cuda")
    out = fp8_blockscale_gemm_sm90(x, w, xs, ws, backend="deepgemm")
    assert torch.equal(out, torch.full_like(out, 256))


@requires_sm90
@pytest.mark.parametrize("backend", ["deepgemm", "specialized", "auto"])
def test_dense_fp8_graph_replay_after_workspace_growth(backend):
    m, n, k = 13, 2048, 2048
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
        ws = torch.ones(n // 128, k // 128, device="cuda")
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

        def run():
            fp8_blockscale_gemm_sm90(x, w, None, ws, out=out, backend=backend)

        run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()

        # Replace the current scratch allocation on this same stream before
        # replaying the captured pointers with new inputs and scales.
        large = torch.ones(4096, k, device="cuda", dtype=x.dtype)
        fp8_blockscale_gemm_sm90(large, w, None, ws, backend="deepgemm")
        for value, scale in [(2, 0.25), (-1, 2)]:
            x.fill_(value)
            ws.fill_(scale)
            out.zero_()
            graph.replay()
            assert torch.equal(out, torch.full_like(out, k * value * scale))


@requires_sm90
def test_dense_fp8_concurrent_two_graph_replay():
    m, n, k = 128, 2048, 2048
    capture_stream = torch.cuda.Stream()
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()

    w = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
    x1 = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
    ws1 = torch.ones(n // 128, k // 128, device="cuda")
    out1 = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

    x2 = torch.full((m, k), -2.0, device="cuda", dtype=torch.bfloat16)
    ws2 = torch.full((n // 128, k // 128), 0.5, device="cuda")
    out2 = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        fp8_blockscale_gemm_sm90(x1, w, None, ws1, out=out1, backend="deepgemm")
    capture_stream.synchronize()
    gemm_base._get_fp8_blockscale_sm90_eager_ws().clear()

    graph1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph1, stream=capture_stream):
        fp8_blockscale_gemm_sm90(x1, w, None, ws1, out=out1, backend="deepgemm")

    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph2, stream=capture_stream):
        fp8_blockscale_gemm_sm90(x2, w, None, ws2, out=out2, backend="deepgemm")
    capture_stream.synchronize()
    assert len(gemm_base._get_fp8_blockscale_sm90_eager_ws()) == 0

    for step in range(8):
        v1, s1 = (1.0 if step % 2 == 0 else -1.0), 0.5
        v2, s2 = (-2.0 if step % 2 == 0 else 2.0), 0.25
        x1.fill_(v1)
        ws1.fill_(s1)
        out1.zero_()
        x2.fill_(v2)
        ws2.fill_(s2)
        out2.zero_()
        torch.cuda.synchronize()

        with torch.cuda.stream(stream_a):
            graph1.replay()
        with torch.cuda.stream(stream_b):
            graph2.replay()
        stream_a.synchronize()
        stream_b.synchronize()

        assert torch.equal(out1, torch.full_like(out1, k * v1 * s1))
        assert torch.equal(out2, torch.full_like(out2, k * v2 * s2))


@requires_sm90
def test_dense_fp8_eager_workspace_bounded_retention():
    n, k = 128, 7168
    stream = torch.cuda.Stream()
    w = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
    ws = torch.ones(n // 128, k // 128, device="cuda")

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x0 = torch.ones(64, k, device="cuda", dtype=torch.bfloat16)
        fp8_blockscale_gemm_sm90(x0, w, None, ws, backend="deepgemm")
        del x0
    stream.synchronize()
    gemm_base._get_fp8_blockscale_sm90_eager_ws().clear()
    torch.cuda.empty_cache()

    baseline_allocated = torch.cuda.memory_allocated()
    retired_before = len(flashinfer.utils._cache_buf_retired)
    max_m = 4096
    with torch.cuda.stream(stream):
        for m in range(64, max_m + 1, 64):
            x = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
            out = fp8_blockscale_gemm_sm90(x, w, None, ws, backend="deepgemm")
            del x, out
    stream.synchronize()

    runner = gemm_base.get_fp8_blockscale_gemm_runner_sm90()
    final_ws = runner.get_workspace_size_for_dtypes(max_m, n, k, False, True)
    retained = torch.cuda.memory_allocated() - baseline_allocated
    assert len(flashinfer.utils._cache_buf_retired) == retired_before
    assert retained <= final_ws + 4 * 1024 * 1024
    gemm_base._get_fp8_blockscale_sm90_eager_ws().clear()


@requires_sm90
@pytest.mark.parametrize(
    "m,k,offset,dtype",
    [
        (1, 7168, 0, torch.bfloat16),
        (7, 144, 0, torch.bfloat16),
        (15, 240, 0, torch.bfloat16),
        (16, 256, 0, torch.bfloat16),
        (17, 400, 0, torch.bfloat16),
        (1025, 1008, 0, torch.bfloat16),
        (19, 256, 1, torch.bfloat16),  # Misaligned contiguous views
        (5, 129, 0, torch.bfloat16),  # Last scalar in a partial vector
        (17, 256, 0, torch.float16),
    ],
)
def test_dense_fp8_quantize_1x128(m, k, offset, dtype):
    runner = gemm_base.get_fp8_blockscale_gemm_runner_sm90()
    torch.manual_seed(42)
    x = torch.empty(m * k + offset, device="cuda", dtype=dtype)[offset:]
    x = x.view(m, k).uniform_(-0.5, 0.5)
    # Place the maximum at the end of each group, including the last tail.
    x[:, 127::128] = -1
    x[:, -1] = 2
    x[0, :128] = 0
    if m > 1:
        x[1, :128] = 2.0**-20 if dtype == torch.float16 else 2.0**-42
        x[2::2] *= 4
    groups_x = (k + 127) // 128
    padded_m = (m + 3) // 4 * 4
    scales = torch.full((groups_x, padded_m), -1.0, device="cuda")
    storage = torch.full((m * k + offset + 16,), 123, device="cuda", dtype=torch.uint8)
    q = storage[offset:-16].view(torch.float8_e4m3fn).view(m, k)
    runner.fp8_quantize_1x128(x, q, scales, False)

    blocks = F.pad(x.float(), (0, -k % 128)).view(m, groups_x, 128)
    inv = 448.0 / blocks.abs().amax(dim=-1).clamp_min(1e-10)
    ref = (blocks * inv.unsqueeze(-1)).flatten(1)[:, :k].to(torch.float8_e4m3fn)
    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
    torch.testing.assert_close(scales[:, :m], inv.reciprocal().T, rtol=1e-6, atol=0)
    assert (scales[:, m:] == -1).all()
    assert (storage[:offset] == 123).all() and (storage[-16:] == 123).all()


@requires_sm90
def test_dense_fp8_quantize_1x128_nan_inf_and_4b_scales():
    runner = gemm_base.get_fp8_blockscale_gemm_runner_sm90()
    m, k = 4, 256
    base = torch.linspace(-1.0, 1.0, m * k, device="cuda", dtype=torch.bfloat16).view(
        m, k
    )
    base[0, 3] = float("nan")
    base[1, 5] = float("nan")
    base[1, 17] = float("inf")
    base[2, :128] = float("nan")

    q_vec = torch.empty(m, k, device="cuda", dtype=torch.float8_e4m3fn)
    s_buf = torch.full((2 * 4 + 1,), -1.0, device="cuda", dtype=torch.float32)
    s_vec = s_buf[1:].view(2, 4)
    runner.fp8_quantize_1x128(base, q_vec, s_vec, False)

    x_off = torch.empty(m * k + 1, device="cuda", dtype=torch.bfloat16)[1:].view(m, k)
    x_off.copy_(base)
    q_off = (
        torch.empty(m * k + 1, device="cuda", dtype=torch.uint8)[1:]
        .view(torch.float8_e4m3fn)
        .view(m, k)
    )
    scalar_scales = torch.full((2, 4), -1.0, device="cuda", dtype=torch.float32)
    runner.fp8_quantize_1x128(x_off, q_off, scalar_scales, False)

    torch.testing.assert_close(s_vec, scalar_scales, rtol=0, atol=0, equal_nan=True)
    finite_mask = torch.isfinite(base)
    assert torch.equal(
        q_vec.view(torch.uint8)[finite_mask], q_off.view(torch.uint8)[finite_mask]
    )


@requires_sm90
@pytest.mark.parametrize("n", [64, 128, 192])
@pytest.mark.parametrize("m", [1, 16, 32])
def test_dense_fp8_deepgemm_narrow_n_swapab(m, n):
    k = 256
    torch.manual_seed(n * 100 + m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.25
    w = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.25).to(
        torch.float8_e4m3fn
    )
    ws = (
        torch.rand((n + 127) // 128, k // 128, device="cuda", dtype=torch.float32)
        + 0.25
    )
    if ws.shape[0] > 1:
        ws[-1] *= 2.0
    out = fp8_blockscale_gemm_sm90(x, w, None, ws, backend="deepgemm")
    ref = _fp8_blockscale_ref(x, w, ws)
    assert (out.float() - ref).norm() <= 0.02 * ref.norm()
    assert (out[:, -64:].float() - ref[:, -64:]).norm() <= 0.02 * ref[:, -64:].norm()
    # Exact check that the trailing 128-row scale block (ws[-1]) is indexed cleanly.
    x_exact = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
    w_exact = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
    ws_exact = torch.ones((n + 127) // 128, k // 128, device="cuda")
    if ws_exact.shape[0] > 1:
        ws_exact[-1] = 2.0
    out_exact = fp8_blockscale_gemm_sm90(
        x_exact, w_exact, None, ws_exact, backend="deepgemm"
    )
    expected_cols = (ws_exact.repeat_interleave(128, dim=0)[:n].sum(dim=1) * 128).to(
        torch.bfloat16
    )
    assert torch.equal(out_exact, expected_cols.unsqueeze(0).expand(m, n))


@requires_sm90
def test_dense_fp8_zero_dimensions():
    runner = gemm_base.get_fp8_blockscale_gemm_runner_sm90()
    for dims in [(0, 128, 128), (16, 0, 128), (16, 128, 0)]:
        assert runner.get_workspace_size_for_dtypes(*dims, False, True) == 0
        assert runner.get_workspace_size_for_dtypes(*dims, False, False) == 0
        assert runner.get_workspace_size_for_dtypes(*dims, True, True) == 0

    # K == 0: zero output without clobbering padding columns on strided slices (BF16 and FP16).
    for out_dtype in (torch.bfloat16, torch.float16):
        backing = torch.full((4, 128), 7.0, device="cuda", dtype=out_dtype)
        out_strided = backing[:, :64]
        x = torch.randn(4, 0, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(64, 0, device="cuda", dtype=torch.float8_e4m3fn)
        ws = torch.empty(1, 0, device="cuda", dtype=torch.float32)
        fp8_blockscale_gemm_sm90(x, w, None, ws, out=out_strided, backend="deepgemm")
        assert torch.equal(out_strided, torch.zeros_like(out_strided))
        assert torch.equal(
            backing[:, 64:], torch.full((4, 64), 7.0, device="cuda", dtype=out_dtype)
        )

    out_n0 = fp8_blockscale_gemm_sm90(
        torch.randn(4, 128, device="cuda", dtype=torch.bfloat16),
        torch.empty(0, 128, device="cuda", dtype=torch.float8_e4m3fn),
        None,
        torch.empty(0, 1, device="cuda", dtype=torch.float32),
        backend="deepgemm",
    )
    assert out_n0.shape == (4, 0)

    out_m0 = fp8_blockscale_gemm_sm90(
        torch.empty(0, 128, device="cuda", dtype=torch.bfloat16),
        torch.empty(128, 128, device="cuda", dtype=torch.float8_e4m3fn),
        None,
        torch.ones(1, 1, device="cuda", dtype=torch.float32),
        backend="deepgemm",
    )
    assert out_m0.shape == (0, 128)


@requires_sm90
def test_dense_fp8_concurrent_same_stream_threads():
    """Concurrent host threads submitting to one CUDA stream keep isolated scratch."""
    import threading

    m, n, k = 32, 256, 512
    stream = torch.cuda.Stream()
    w = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
    ws = torch.ones(n // 128, k // 128, device="cuda")
    x_a = torch.full((m, k), 1.0, device="cuda", dtype=torch.bfloat16)
    x_b = torch.full((m, k), -2.0, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    # Warm up JIT module before spawning worker threads.
    fp8_blockscale_gemm_sm90(x_a, w, None, ws, backend="deepgemm")
    torch.cuda.synchronize()

    errors = []
    barrier = threading.Barrier(2)

    def worker(x, expected):
        try:
            barrier.wait()
            with torch.cuda.stream(stream):
                for _ in range(16):
                    out = fp8_blockscale_gemm_sm90(x, w, None, ws, backend="deepgemm")
                    stream.synchronize()
                    assert torch.equal(out, torch.full_like(out, expected))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(x_a, float(k))),
        threading.Thread(target=worker, args=(x_b, float(-2 * k))),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"concurrent thread failures: {errors}"


@requires_sm90
def test_dense_fp8_swap_ab_m_threshold():
    """Verify the shared C++ SwapAB M-threshold helper across SM counts."""
    from flashinfer.gemm.gemm_base import get_fp8_blockscale_gemm_runner_sm90

    runner = get_fp8_blockscale_gemm_runner_sm90()
    assert runner.get_swap_ab_m_threshold(78) == 64
    assert runner.get_swap_ab_m_threshold(114) == 32
    assert runner.get_swap_ab_m_threshold(132) == 32


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
