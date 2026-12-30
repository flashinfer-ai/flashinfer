from typing import Dict
from flashinfer.utils import get_compute_capability
import pytest
import torch
import torch.nn.functional as F

from flashinfer import autotune, mm_fp8
from flashinfer.gemm import gemm_base
from tests.utils_fp8 import to_float8
from flashinfer import prepare_low_latency_gemm_weights

_cache_permute_indices: Dict[torch.Size, torch.Tensor] = {}


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("n", [2560, 5120])
@pytest.mark.parametrize("k", [8192, 16384, 32768])
@pytest.mark.parametrize("input_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("mat2_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("res_dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "backend",
    [
        "trtllm_low_latency",
        "cutedsl_low_latency",
        "cublas",
        "cudnn",
        "cutlass",
        "auto",
        "auto_prepared",
    ],
)
def test_mm_fp8(
    m: int,
    n: int,
    k: int,
    input_dtype: torch.dtype,
    mat2_dtype: torch.dtype,
    res_dtype: torch.dtype,
    backend: str,
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [8, 10]:
        pytest.skip("mm_fp8 is only supported on Blackwell GPUs.")
    if backend == "cutedsl_low_latency":
        if compute_capability[0] == 10 and compute_capability[1] not in (0, 3, 7):
            pytest.skip("cutedsl_low_latency mm_fp8 requires SM100/SM103/SM107")
        if m > 8:
            pytest.skip("cutedsl_low_latency mm_fp8 requires M <= 8")

    torch.manual_seed(123)
    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    input_fp8, input_inv_s = to_float8(input, dtype=input_dtype)

    mat2 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    mat2_fp8, mat2_inv_s = to_float8(mat2, dtype=mat2_dtype)

    res = torch.zeros([m, n], device="cuda", dtype=res_dtype)
    global_scale = input_inv_s * mat2_inv_s

    weights = (
        prepare_low_latency_gemm_weights(mat2_fp8, _cache_permute_indices)
        if backend in ("trtllm_low_latency", "auto_prepared")
        else mat2_fp8
    )
    with autotune():
        mm_fp8(
            input_fp8,
            weights,
            global_scale,
            out=res,
            backend="auto" if backend == "auto_prepared" else backend,
        )

    reference = torch.mm(input, mat2.transpose(-2, -1))
    cos_sim = F.cosine_similarity(reference.reshape(-1), res.reshape(-1), dim=0)
    assert cos_sim > 0.99


@pytest.mark.parametrize(
    "m,n,k", [(1, 5120, 8192), (16, 5120, 16384), (128, 2560, 8192)]
)
@pytest.mark.parametrize("prepared", [False, True])
def test_mm_fp8_auto_routing(m: int, n: int, k: int, prepared: bool):
    """Untuned backend="auto" follows the weight layout; cuBLAS first on SM107."""
    major, minor = get_compute_capability(torch.device(device="cuda"))
    if major != 10:
        pytest.skip("mm_fp8 is only supported on Blackwell GPUs.")
    torch.manual_seed(123)
    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    input_fp8, input_inv_s = to_float8(input, dtype=torch.float8_e4m3fn)
    mat2 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    mat2_fp8, mat2_inv_s = to_float8(mat2, dtype=torch.float8_e4m3fn)
    weights = (
        prepare_low_latency_gemm_weights(mat2_fp8, _cache_permute_indices)
        if prepared
        else mat2_fp8
    )

    res = mm_fp8(input_fp8, weights, input_inv_s * mat2_inv_s, backend="auto")

    picked = mm_fp8.suitable_auto_backends
    if prepared:
        assert picked == ["trtllm_low_latency"]
    else:
        assert "trtllm_low_latency" not in picked
        assert picked[0] == ("cublas" if minor == 7 else "cutlass_sm10x")
    reference = torch.mm(input, mat2.transpose(-2, -1))
    cos_sim = F.cosine_similarity(reference.reshape(-1), res.reshape(-1), dim=0)
    assert cos_sim > 0.99


def test_mm_fp8_trtllm_low_latency_rejects_unprocessed_weight():
    major, _ = get_compute_capability(torch.device(device="cuda"))
    if major not in (8, 10):
        pytest.skip("mm_fp8 is only supported on Blackwell GPUs.")
    a = torch.zeros([4, 256], device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros([256, 256], device="cuda").to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="prepare_low_latency_gemm_weights"):
        mm_fp8(a, b, backend="trtllm_low_latency")


def _mm_fp8_cudnn_gate():
    major, minor = get_compute_capability(torch.device(device="cuda"))
    if not mm_fp8.is_backend_supported("cudnn", major * 10 + minor):
        pytest.skip("mm_fp8 cudnn backend requires SM89+.")


def test_mm_fp8_cudnn_refuses_strided_out_without_override_shape(monkeypatch):
    """The cuDNN requirement refuses a strided out when the override-shape path
    is unavailable, instead of writing it packed past the view (#10789)."""
    _mm_fp8_cudnn_gate()
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (10, 0))
    a = torch.zeros([16, 64], device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros([48, 64], device="cuda").to(torch.float8_e4m3fn)
    buf = torch.zeros([16, 112], device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a contiguous out"):
        gemm_base._cudnn_mm_fp8_requirement(a, b, out=buf[:, :48], backend="cudnn")


def test_mm_fp8_cudnn_requirement_returns_false_for_auto(monkeypatch):
    """backend="auto" drops cuDNN for a strided out instead of raising (#10789)."""
    _mm_fp8_cudnn_gate()
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (10, 0))
    a = torch.zeros([16, 64], device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros([48, 64], device="cuda").to(torch.float8_e4m3fn)
    buf = torch.zeros([16, 112], device="cuda", dtype=torch.bfloat16)
    assert not gemm_base._cudnn_mm_fp8_requirement(
        a, b, out=buf[:, :48], backend="auto"
    )


def test_mm_fp8_cudnn_requires_contiguous_out_in_fallback_without_override_shape(
    monkeypatch,
):
    """Without the override-shape path, the tactic-failure fallback's per-shape
    graph still refuses a strided out instead of writing it packed (#10789)."""
    _mm_fp8_cudnn_gate()
    pytest.importorskip("cudnn")
    factory = gemm_base._cudnn_gemm_fp8_runner
    factory.cache_clear()
    try:
        runner = factory()
        monkeypatch.setattr(runner, "_use_override_shape", False)
        a = torch.zeros([1, 16, 64], device="cuda").to(torch.float8_e4m3fn)
        b = torch.zeros([1, 64, 48], device="cuda").to(torch.float8_e4m3fn)
        buf = torch.zeros([16, 112], device="cuda", dtype=torch.bfloat16)
        scale = torch.ones(1, device="cuda", dtype=torch.float32)
        workspace = torch.zeros(1024, device="cuda", dtype=torch.uint8)
        inputs = [a, b, scale, scale, buf[:, :48].unsqueeze(0), workspace]
        with (
            pytest.warns(UserWarning, match="falling back to default tactic=-1"),
            pytest.raises(ValueError, match="requires a contiguous out"),
        ):
            runner.forward(inputs, tactic=0)
    finally:
        factory.cache_clear()


def test_mm_fp8_cudnn_fallback_retries_override_graph_for_strided_out(monkeypatch):
    """With the override-shape path, the tactic-failure fallback retries the
    override graph with tactic=-1, which writes a strided out in place (#10789)."""
    _mm_fp8_cudnn_gate()
    major, minor = get_compute_capability(torch.device(device="cuda"))
    if major * 10 + minor < 89:
        pytest.skip("native cuDNN FP8 GEMM requires SM89+.")
    pytest.importorskip("cudnn")
    if not gemm_base._is_cudnn_override_shape_available():
        pytest.skip("The cuDNN override-shape path requires cuDNN >= 9.23.1.")
    factory = gemm_base._cudnn_gemm_fp8_runner
    factory.cache_clear()
    try:
        runner = factory()
        get_override_graph = runner._get_override_graph

        def fail_tuned_tactic(a, b, out, tactic=-1, shared=False):
            if tactic != -1:
                raise RuntimeError("simulated tactic failure")
            return get_override_graph(a, b, out, tactic=tactic, shared=shared)

        monkeypatch.setattr(runner, "_get_override_graph", fail_tuned_tactic)
        a = torch.zeros([1, 16, 64], device="cuda").to(torch.float8_e4m3fn)
        bq = torch.zeros([1, 48, 64], device="cuda").to(torch.float8_e4m3fn)
        b = bq.transpose(1, 2)
        # Zero inputs give a zero product: a packed write would leave view rows
        # at the sentinel and zero cells past the view.
        buf = torch.full([16, 112], -123.0, device="cuda", dtype=torch.bfloat16)
        scale = torch.ones(1, device="cuda", dtype=torch.float32)
        workspace = torch.empty(
            gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8
        )
        inputs = [a, b, scale, scale, buf[:, :48].unsqueeze(0), workspace]
        with pytest.warns(
            UserWarning,
            match=r"falling back to default tactic=-1.*simulated tactic failure",
        ):
            runner.forward(inputs, tactic=0)
        assert torch.all(buf[:, :48] == 0)
        assert torch.all(buf[:, 48:] == -123.0)
    finally:
        factory.cache_clear()


def test_mm_fp8_cudnn_allows_contiguous_out_without_override_shape(monkeypatch):
    """A contiguous out stays eligible on the strideless cuDNN path (#10789)."""
    _mm_fp8_cudnn_gate()
    pytest.importorskip("cudnn")
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    a = torch.zeros([16, 64], device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros([48, 64], device="cuda").to(torch.float8_e4m3fn)
    out = torch.zeros([16, 48], device="cuda", dtype=torch.bfloat16)
    assert gemm_base._cudnn_mm_fp8_requirement(a, b, out=out, backend="cudnn")


def test_mm_fp8_cudnn_sm8x_emulation_allows_strided_out_without_override_shape(
    monkeypatch,
):
    """SM80/86/87 route mm_fp8 through stride-aware emulation, so a strided out
    stays eligible without the override-shape path; SM89 keeps native cuDNN (#10789)."""
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    a = torch.zeros([16, 64], device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros([48, 64], device="cuda").to(torch.float8_e4m3fn)
    buf = torch.zeros([16, 112], device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (8, 0))
    assert gemm_base._cudnn_mm_fp8_requirement(a, b, out=buf[:, :48], backend="cudnn")
    assert gemm_base._cudnn_mm_fp8_requirement(a, b, out=buf[:, :48], backend="auto")
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (8, 9))
    with pytest.raises(ValueError, match="requires a contiguous out"):
        gemm_base._cudnn_mm_fp8_requirement(a, b, out=buf[:, :48], backend="cudnn")
    assert not gemm_base._cudnn_mm_fp8_requirement(
        a, b, out=buf[:, :48], backend="auto"
    )


if __name__ == "__main__":
    pytest.main([__file__])
