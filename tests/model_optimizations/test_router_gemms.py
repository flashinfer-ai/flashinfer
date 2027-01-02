import torch
import pytest
from flashinfer.gemm import (
    mm_M1_16_K6144_N256,
    mm_M1_16_K7168_N128,
    mm_M1_16_K7168_N256,
    mm_M1_16_K7168_N256_bf16,
    mm_M1_16_K7168_N384,
    mm_M1_16_K7168_N384_bf16,
    mm_M1_16_K7168_N896,
    mm_M1_16_K7168_N896_bf16,
)
from flashinfer.gemm.routergemm import get_dsv3_router_gemm_module
import torch.nn.functional as F
from flashinfer.utils import get_compute_capability


# Positive tests
@pytest.mark.parametrize("num_tokens", range(1, 17))
@pytest.mark.parametrize(
    "num_experts,output_dtype,hidden_dim,fn_to_test",
    (
        [256, torch.float32, 7168, mm_M1_16_K7168_N256],
        [128, torch.bfloat16, 7168, mm_M1_16_K7168_N128],
        [256, torch.float32, 6144, mm_M1_16_K6144_N256],
        [256, torch.bfloat16, 7168, mm_M1_16_K7168_N256_bf16],
        [384, torch.float32, 7168, mm_M1_16_K7168_N384],
        [384, torch.bfloat16, 7168, mm_M1_16_K7168_N384_bf16],
        [896, torch.float32, 7168, mm_M1_16_K7168_N896],
        [896, torch.bfloat16, 7168, mm_M1_16_K7168_N896_bf16],
    ),
)
@pytest.mark.parametrize("launch_with_pdl", [True, False])
def test_dsv3_router_gemm_op(
    num_tokens, num_experts, hidden_dim, launch_with_pdl, output_dtype, fn_to_test
):
    compute_capability = get_compute_capability(torch.device("cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if compute_capability_number not in [90, 100, 103, 107]:
        pytest.skip("Router GEMM is only supported on SM90, SM100, SM103, and SM107")

    mat_a = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
    mat_b = torch.randn(
        num_experts, hidden_dim, device="cuda", dtype=torch.bfloat16
    ).t()  # column major
    out = torch.empty(num_tokens, num_experts, device="cuda", dtype=output_dtype)
    result = fn_to_test(mat_a, mat_b, out, launch_with_pdl=launch_with_pdl)
    assert result is None
    ref = mat_a @ mat_b

    cos_sim = F.cosine_similarity(ref.reshape(-1), out.reshape(-1), dim=0)
    assert cos_sim > 0.99


# Negative tests - test values just outside valid ranges
@pytest.mark.parametrize(
    "fn_array,num_tokens,num_experts,hidden_dim,mat_a_dtype,mat_b_dtype,out_dtype,mat_b_transpose,expected_error",
    [
        # Invalid num_tokens (must be 1-16)
        pytest.param(
            [
                mm_M1_16_K7168_N128,
                mm_M1_16_K7168_N256,
                mm_M1_16_K6144_N256,
                mm_M1_16_K7168_N256_bf16,
                mm_M1_16_K7168_N384,
                mm_M1_16_K7168_N384_bf16,
                mm_M1_16_K7168_N896,
                mm_M1_16_K7168_N896_bf16,
            ],
            0,
            256,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_tokens",
            id="all-num_tokens_0",
        ),
        pytest.param(
            [
                mm_M1_16_K7168_N128,
                mm_M1_16_K7168_N256,
                mm_M1_16_K6144_N256,
                mm_M1_16_K7168_N256_bf16,
                mm_M1_16_K7168_N384,
                mm_M1_16_K7168_N384_bf16,
                mm_M1_16_K7168_N896,
                mm_M1_16_K7168_N896_bf16,
            ],
            17,
            256,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_tokens",
            id="all-num_tokens_17",
        ),
        # Invalid num_experts (must be 128 or 256, depending on the function)
        pytest.param(
            [mm_M1_16_K7168_N128],
            8,
            127,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="N128-num_experts_127",
        ),
        pytest.param(
            [mm_M1_16_K7168_N128],
            8,
            129,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="N128-num_experts_129",
        ),
        pytest.param(
            [mm_M1_16_K7168_N256],
            8,
            255,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="N256-num_experts_255",
        ),
        pytest.param(
            [mm_M1_16_K7168_N256],
            8,
            257,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="N256-num_experts_257",
        ),
        # Invalid hidden_dim (must be 7168)
        pytest.param(
            [mm_M1_16_K7168_N128, mm_M1_16_K7168_N256],
            8,
            256,
            7167,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "hidden_dim",
            id="all-hidden_dim_7167",
        ),
        pytest.param(
            [mm_M1_16_K7168_N128, mm_M1_16_K7168_N256],
            8,
            256,
            7169,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "hidden_dim",
            id="all-hidden_dim_7169",
        ),
        # Invalid dtypes
        pytest.param(
            [mm_M1_16_K7168_N128],
            8,
            128,
            7168,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            True,
            "bfloat16",
            id="N128-invalid_mat_a_dtype",
        ),
        pytest.param(
            [mm_M1_16_K7168_N128],
            8,
            128,
            7168,
            torch.bfloat16,
            torch.float32,
            torch.float32,
            True,
            "bfloat16",
            id="N128-invalid_mat_b_dtype",
        ),
        pytest.param(
            [mm_M1_16_K7168_N128],
            8,
            128,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "bfloat16",
            id="N128-invalid_out_dtype",
        ),
        pytest.param(
            [mm_M1_16_K7168_N256],
            8,
            256,
            7168,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            True,
            "bfloat16",
            id="N256-invalid_mat_a_dtype",
        ),
        pytest.param(
            [mm_M1_16_K7168_N256],
            8,
            256,
            7168,
            torch.bfloat16,
            torch.float32,
            torch.float32,
            True,
            "bfloat16",
            id="N256-invalid_mat_b_dtype",
        ),
        pytest.param(
            [mm_M1_16_K7168_N256],
            8,
            256,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            "float32",
            id="N256-invalid_out_dtype",
        ),
        # Invalid stride (mat_b not transposed = row-major instead of column-major)
        pytest.param(
            [
                mm_M1_16_K7168_N128,
                mm_M1_16_K7168_N256,
                mm_M1_16_K6144_N256,
                mm_M1_16_K7168_N256_bf16,
                mm_M1_16_K7168_N384,
                mm_M1_16_K7168_N384_bf16,
                mm_M1_16_K7168_N896,
                mm_M1_16_K7168_N896_bf16,
            ],
            8,
            256,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            False,
            "column-major",
            id="all-invalid_stride",
        ),
        # K6144_N256 specific: invalid num_experts (must be 256)
        pytest.param(
            [mm_M1_16_K6144_N256],
            8,
            255,
            6144,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="K6144_N256-num_experts_255",
        ),
        pytest.param(
            [mm_M1_16_K6144_N256],
            8,
            257,
            6144,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="K6144_N256-num_experts_257",
        ),
        # K6144_N256 specific: invalid hidden_dim (must be 6144)
        pytest.param(
            [mm_M1_16_K6144_N256],
            8,
            256,
            6143,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "hidden_dim",
            id="K6144_N256-hidden_dim_6143",
        ),
        pytest.param(
            [mm_M1_16_K6144_N256],
            8,
            256,
            6145,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "hidden_dim",
            id="K6144_N256-hidden_dim_6145",
        ),
        # K6144_N256 specific: invalid dtypes
        pytest.param(
            [mm_M1_16_K6144_N256],
            8,
            256,
            6144,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            True,
            "bfloat16",
            id="K6144_N256-invalid_mat_a_dtype",
        ),
        pytest.param(
            [mm_M1_16_K6144_N256],
            8,
            256,
            6144,
            torch.bfloat16,
            torch.float32,
            torch.float32,
            True,
            "bfloat16",
            id="K6144_N256-invalid_mat_b_dtype",
        ),
        pytest.param(
            [mm_M1_16_K6144_N256],
            8,
            256,
            6144,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            "float32",
            id="K6144_N256-invalid_out_dtype",
        ),
        # N256_bf16 specific: invalid num_experts (must be 256)
        pytest.param(
            [mm_M1_16_K7168_N256_bf16],
            8,
            255,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            "num_experts",
            id="N256_bf16-num_experts_255",
        ),
        # N256_bf16 specific: invalid out dtype (must be torch.bfloat16)
        pytest.param(
            [mm_M1_16_K7168_N256_bf16],
            8,
            256,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "bfloat16",
            id="N256_bf16-invalid_out_dtype",
        ),
        # N384 specific: invalid num_experts (must be 384)
        pytest.param(
            [mm_M1_16_K7168_N384],
            8,
            383,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="N384-num_experts_383",
        ),
        # N384 specific: invalid out dtype (must be torch.float32)
        pytest.param(
            [mm_M1_16_K7168_N384],
            8,
            384,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            "float32",
            id="N384-invalid_out_dtype",
        ),
        # N384_bf16 specific: invalid num_experts (must be 384)
        pytest.param(
            [mm_M1_16_K7168_N384_bf16],
            8,
            383,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            "num_experts",
            id="N384_bf16-num_experts_383",
        ),
        # N384_bf16 specific: invalid out dtype (must be torch.bfloat16)
        pytest.param(
            [mm_M1_16_K7168_N384_bf16],
            8,
            384,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "bfloat16",
            id="N384_bf16-invalid_out_dtype",
        ),
        # N896 specific: invalid num_experts (must be 896)
        pytest.param(
            [mm_M1_16_K7168_N896],
            8,
            895,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "num_experts",
            id="N896-num_experts_895",
        ),
        # N896 specific: invalid out dtype (must be torch.float32)
        pytest.param(
            [mm_M1_16_K7168_N896],
            8,
            896,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            "float32",
            id="N896-invalid_out_dtype",
        ),
        # N896_bf16 specific: invalid num_experts (must be 896)
        pytest.param(
            [mm_M1_16_K7168_N896_bf16],
            8,
            895,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            "num_experts",
            id="N896_bf16-num_experts_895",
        ),
        # N896_bf16 specific: invalid out dtype (must be torch.bfloat16)
        pytest.param(
            [mm_M1_16_K7168_N896_bf16],
            8,
            896,
            7168,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            "bfloat16",
            id="N896_bf16-invalid_out_dtype",
        ),
    ],
)
def test_dsv3_router_gemm_op_negative(
    fn_array,
    num_tokens,
    num_experts,
    hidden_dim,
    mat_a_dtype,
    mat_b_dtype,
    out_dtype,
    mat_b_transpose,
    expected_error,
):
    compute_capability = get_compute_capability(torch.device("cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if compute_capability_number not in [90, 100, 103, 107]:
        pytest.skip("Router GEMM is only supported on SM90, SM100, SM103, and SM107")

    mat_a = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=mat_a_dtype)
    mat_b = torch.randn(num_experts, hidden_dim, device="cuda", dtype=mat_b_dtype)
    if mat_b_transpose:
        mat_b = mat_b.t()  # column major
    out = torch.randn(num_tokens, num_experts, device="cuda", dtype=out_dtype)

    for fn in fn_array:
        with pytest.raises(ValueError, match=expected_error):
            fn(mat_a, mat_b, out, launch_with_pdl=False)


# The kernels address every operand densely (mat_a[m * K + k], mat_b[e * K + k],
# out[m * N + e]); a padded view has unit inner strides but a larger leading stride and
# must be rejected instead of silently producing wrong results.
@pytest.mark.parametrize("padded_operand", ["mat_a", "mat_b", "out"])
@pytest.mark.parametrize(
    "num_experts,hidden_dim,out_dtype,fn_to_test",
    (
        [128, 7168, torch.bfloat16, mm_M1_16_K7168_N128],
        [256, 7168, torch.float32, mm_M1_16_K7168_N256],
        [256, 6144, torch.float32, mm_M1_16_K6144_N256],
        [256, 7168, torch.bfloat16, mm_M1_16_K7168_N256_bf16],
        [384, 7168, torch.float32, mm_M1_16_K7168_N384],
        [384, 7168, torch.bfloat16, mm_M1_16_K7168_N384_bf16],
        [896, 7168, torch.float32, mm_M1_16_K7168_N896],
        [896, 7168, torch.bfloat16, mm_M1_16_K7168_N896_bf16],
    ),
)
def test_dsv3_router_gemm_op_rejects_padded_views(
    padded_operand, num_experts, hidden_dim, out_dtype, fn_to_test
):
    compute_capability = get_compute_capability(torch.device("cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if compute_capability_number not in [90, 100, 103, 107]:
        pytest.skip("Router GEMM is only supported on SM90, SM100, SM103, and SM107")

    num_tokens = 8
    pad = 64
    mat_a = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
    mat_b = torch.randn(
        num_experts, hidden_dim, device="cuda", dtype=torch.bfloat16
    ).t()
    out = torch.empty(num_tokens, num_experts, device="cuda", dtype=out_dtype)
    if padded_operand == "mat_a":
        mat_a = torch.randn(
            num_tokens, hidden_dim + pad, device="cuda", dtype=torch.bfloat16
        )[:, :hidden_dim]
        assert mat_a.stride() == (hidden_dim + pad, 1)
    elif padded_operand == "mat_b":
        mat_b = torch.randn(
            num_experts, hidden_dim + pad, device="cuda", dtype=torch.bfloat16
        )[:, :hidden_dim].t()
        assert mat_b.stride() == (1, hidden_dim + pad)
    else:
        out = torch.empty(
            num_tokens, num_experts + pad, device="cuda", dtype=out_dtype
        )[:, :num_experts]
        assert out.stride() == (num_experts + pad, 1)

    with pytest.raises(ValueError, match="dense"):
        fn_to_test(mat_a, mat_b, out, launch_with_pdl=False)


@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16])
@pytest.mark.parametrize(
    "num_experts,hidden_dim,output_dtype,fn_to_test",
    (
        [128, 7168, torch.bfloat16, mm_M1_16_K7168_N128],
        [256, 7168, torch.float32, mm_M1_16_K7168_N256],
        [256, 6144, torch.float32, mm_M1_16_K6144_N256],
        [256, 7168, torch.bfloat16, mm_M1_16_K7168_N256_bf16],
        [384, 7168, torch.float32, mm_M1_16_K7168_N384],
        [384, 7168, torch.bfloat16, mm_M1_16_K7168_N384_bf16],
        [896, 7168, torch.float32, mm_M1_16_K7168_N896],
        [896, 7168, torch.bfloat16, mm_M1_16_K7168_N896_bf16],
    ),
)
def test_dsv3_router_gemm_op_accuracy_and_cuda_graph(
    num_tokens, num_experts, hidden_dim, output_dtype, fn_to_test
):
    compute_capability = get_compute_capability(torch.device("cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if compute_capability_number not in [90, 100, 103, 107]:
        pytest.skip("Router GEMM is only supported on SM90, SM100, SM103, and SM107")

    torch.manual_seed(42)
    mat_a = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
    mat_b = torch.randn(
        num_experts, hidden_dim, device="cuda", dtype=torch.bfloat16
    ).t()
    ref_fp32 = torch.matmul(mat_a.float(), mat_b.float())
    ref_out = ref_fp32.to(output_dtype)

    # Fill with a sentinel so unwritten elements (e.g. odd-M tail rows) are caught.
    sentinel = -1234.0
    out = torch.full(
        (num_tokens, num_experts), sentinel, device="cuda", dtype=output_dtype
    )
    fn_to_test(mat_a, mat_b, out, launch_with_pdl=False)
    torch.cuda.synchronize()

    assert not torch.any(out == sentinel), "unwritten sentinel elements in output"
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)

    # Verify CUDA Graph capture and replay match eager execution.
    out_graph = torch.full_like(out, sentinel)
    # Warm up on a side stream before graph capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn_to_test(mat_a, mat_b, out_graph, launch_with_pdl=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    out_graph.fill_(sentinel)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn_to_test(mat_a, mat_b, out_graph, launch_with_pdl=True)
    graph.replay()
    torch.cuda.synchronize()

    assert not torch.any(out_graph == sentinel), (
        "unwritten sentinel elements in graph replay"
    )
    torch.testing.assert_close(out_graph.float(), ref_out.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16])
@pytest.mark.parametrize(
    "num_experts,hidden_dim,output_dtype,op_name",
    (
        [128, 7168, torch.bfloat16, "ml3_router_gemm_op"],
        [256, 7168, torch.float32, "dsv3_router_gemm_op"],
        [256, 7168, torch.bfloat16, "dsv3_bf16_router_gemm_op"],
        [384, 7168, torch.float32, "kimi_k2_router_gemm_op"],
    ),
)
def test_dsv3_router_gemm_direct_module_accuracy(
    num_tokens, num_experts, hidden_dim, output_dtype, op_name
):
    """Directly exercise get_dsv3_router_gemm_module() ops bypassed by Cake on SM100/SM103."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if compute_capability_number not in [90, 100, 103, 107]:
        pytest.skip("Router GEMM is only supported on SM90, SM100, SM103, and SM107")

    torch.manual_seed(42)
    mat_a = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
    mat_b = torch.randn(
        num_experts, hidden_dim, device="cuda", dtype=torch.bfloat16
    ).t()
    ref_out = torch.matmul(mat_a.float(), mat_b.float()).to(output_dtype)

    sentinel = -1234.0
    out = torch.full(
        (num_tokens, num_experts), sentinel, device="cuda", dtype=output_dtype
    )
    op = getattr(get_dsv3_router_gemm_module(), op_name)
    op(mat_a, mat_b, out, launch_with_pdl=False)
    torch.cuda.synchronize()

    assert not torch.any(out == sentinel), "unwritten sentinel elements in output"
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
