# NOTE for future contributors (incl. AI agents): keep this file a SMALL curated
# smoke set. New coverage (shapes, dtypes, backends, randomized breadth) belongs in
# tests/gemm/test_unified_gemm_fuzz.py -- extend an adapter/axis there. Add cases
# here only as deliberate regression anchors or for paths the fuzzer cannot express.

import pytest
import torch
import torch.nn.functional as F

from flashinfer import autotune, bmm_fp8, mm_fp8
from flashinfer.gemm import gemm_base
from flashinfer.gemm.gemm_base import get_gemm_module
from flashinfer.utils import get_compute_capability, is_sm12x_supported
from tests.utils.test_helpers.pdl import late_store
from tests.utils_fp8 import to_float8


# Curated smoke set. Randomized breadth over {b,m,n,k} x {e4m3,e5m2} x backends
# (with a tight elementwise oracle, determinism and autotune-winner checks) lives in
# tests/gemm/test_unified_gemm_fuzz.py's bmm_fp8 adapter; this file keeps one
# deliberate case per backend / dtype-mix / autotune mode for fast bisection.
_SMOKE_CASES = [
    # b, m, n, k, input_dtype, mat2_dtype, res_dtype, backend, auto_tuning
    (
        16,
        48,
        80,
        256,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.bfloat16,
        "cudnn",
        True,
    ),
    (
        1,
        128,
        10304,
        2688,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float16,
        "cublas",
        False,
    ),
    (
        16,
        1,
        64,
        2688,
        torch.float8_e5m2,
        torch.float8_e4m3fn,
        torch.bfloat16,
        "cudnn",
        False,
    ),
    (
        1,
        48,
        80,
        64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float16,
        "cublas",
        True,
    ),
    (
        16,
        128,
        80,
        256,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.bfloat16,
        "cutlass",
        True,
    ),
    (
        1,
        1,
        10304,
        256,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.bfloat16,
        "auto",
        False,
    ),
    # cute-dsl (SM107 only).  Every entry in SM107_AUTOTUNE_CONFIGS is 2-CTA with
    # mma_tiler M=256, so the CTA tile is 256x128 and the problem must have
    # m >= 256 and n >= 128 to fill one; smaller shapes have no valid config.
    (
        1,
        256,
        10304,
        2688,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.bfloat16,
        "cute-dsl",
        False,
    ),
]


@pytest.mark.parametrize(
    "b,m,n,k,input_dtype,mat2_dtype,res_dtype,backend,auto_tuning", _SMOKE_CASES
)
def test_bmm_fp8(b, m, n, k, input_dtype, mat2_dtype, res_dtype, backend, auto_tuning):
    compute_capability = get_compute_capability(torch.device("cuda"))
    if backend == "cutlass" and compute_capability[0] not in [8, 10, 11, 12]:
        pytest.skip(
            "bmm_fp8 with cutlass backend is only supported on SM100, SM110, and SM120/121 GPUs."
        )
    if backend == "cute-dsl":
        if compute_capability != (10, 7) and compute_capability[0] != 8:
            pytest.skip(
                "bmm_fp8 with cute-dsl backend is only supported on SM107 GPUs."
            )
        # SM8x runs its own FP8 GEMM, needing only the DSL package; SM107 the
        # Rubin helpers.
        from flashinfer.cute_dsl import (
            is_cute_dsl_available,
            is_rubin_cute_dsl_available,
        )

        sm107 = compute_capability == (10, 7)
        if sm107 and not is_rubin_cute_dsl_available():
            pytest.skip(
                "bmm_fp8 with cute-dsl backend requires CuTe DSL >= 4.8 "
                "(cutlass.utils.rubin_helpers)."
            )
        if not sm107 and not is_cute_dsl_available():
            pytest.skip("bmm_fp8 with cute-dsl backend requires CuTe DSL.")
        if m % 16 != 0 or n % 16 != 0 or k % 16 != 0:
            pytest.skip(
                "bmm_fp8 with cute-dsl backend requires m, n, k to be multiples of 16."
            )
        if input_dtype != mat2_dtype:
            pytest.skip(
                "bmm_fp8 with cute-dsl backend requires A and B to have the same dtype."
            )
        if sm107 and (m < 256 or n < 128):
            pytest.skip(
                "bmm_fp8 with cute-dsl backend requires m >= 256 and n >= 128 "
                "(2-CTA tile); smaller problems have no valid SM107 config."
            )
    if input_dtype == torch.float8_e5m2 and mat2_dtype == torch.float8_e5m2:
        pytest.skip("Invalid combination: both input and mat2 are e5m2")
    if input_dtype == torch.float8_e5m2 or mat2_dtype == torch.float8_e5m2:
        if backend == "cutlass":
            pytest.skip("Invalid combination: cutlass does not support e5m2")
    if auto_tuning and backend not in ["cutlass", "cudnn", "cublas", "cute-dsl"]:
        pytest.skip(
            "Invalid combination: auto_tuning only supported for cutlass, cudnn, "
            "cublas, and cute-dsl"
        )
    if compute_capability[0] == 11 and (
        input_dtype == torch.float8_e5m2 or mat2_dtype == torch.float8_e5m2
    ):
        pytest.skip(
            "Invalid combination: only cutlass supports SM110 which does not support e5m2"
        )
    input = torch.randn([b, m, k], device="cuda", dtype=torch.bfloat16)
    input_fp8, input_inv_s = to_float8(input, dtype=input_dtype)

    # mat2 row  major -> column major
    mat2 = torch.randn([b, n, k], device="cuda", dtype=torch.bfloat16).transpose(-2, -1)
    mat2_fp8, mat2_inv_s = to_float8(mat2, dtype=mat2_dtype)
    reference = torch.bmm(input, mat2)

    res = torch.empty([b, m, n], device="cuda", dtype=res_dtype)

    with autotune(auto_tuning):
        bmm_fp8(
            input_fp8,
            mat2_fp8,
            input_inv_s,
            mat2_inv_s,
            res_dtype,
            res,
            backend=backend,
        )

    cos_sim = F.cosine_similarity(
        reference.reshape(-1).float(), res.reshape(-1).float(), dim=0
    )
    assert cos_sim > 0.99


def _bias_case(
    res_dtype: torch.dtype,
    b: int = 2,
    m: int = 48,
    mat2_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, ...]:
    major, minor = get_compute_capability(torch.device("cuda"))
    if not bmm_fp8.is_backend_supported("cublas", major * 10 + minor):
        pytest.skip("bmm_fp8 takes a bias only with the cublas backend (SM89+).")
    n, k = 80, 256
    input_fp8, input_inv_s = to_float8(
        torch.randn([b, m, k], device="cuda", dtype=torch.bfloat16)
    )
    # Scaled so the output is O(1) like the bias; column major as bmm_fp8 requires.
    mat2 = torch.randn([b, n, k], device="cuda", dtype=torch.bfloat16) / k**0.5
    mat2_fp8, mat2_inv_s = to_float8(mat2.transpose(-2, -1), dtype=mat2_dtype)
    bias = torch.randn(n, device="cuda", dtype=res_dtype)
    return input_fp8, mat2_fp8, input_inv_s, mat2_inv_s, bias


# The fuzzer has no bias axis, so the cuBLASLt bias epilogue is anchored here.
# Batch 1 has no batch stride, and M=1 is a decode step.
@pytest.mark.parametrize(("b", "m"), [(2, 48), (1, 1)])
@pytest.mark.parametrize("mat2_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("auto_tuning", [False, True])
@pytest.mark.parametrize("res_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["cublas", "auto"])
def test_bmm_fp8_bias(
    backend: str,
    res_dtype: torch.dtype,
    auto_tuning: bool,
    mat2_dtype: torch.dtype,
    b: int,
    m: int,
) -> None:
    input_fp8, mat2_fp8, input_inv_s, mat2_inv_s, bias = _bias_case(
        res_dtype, b, m, mat2_dtype
    )
    with autotune(auto_tuning):
        res = bmm_fp8(
            input_fp8,
            mat2_fp8,
            input_inv_s,
            mat2_inv_s,
            res_dtype,
            backend=backend,
            bias=bias,
        )
    no_bias = bmm_fp8(input_fp8, mat2_fp8, input_inv_s, mat2_inv_s, res_dtype)
    # Added once per output column of every batch.
    torch.testing.assert_close(
        res.float(), no_bias.float() + bias.float(), atol=0.1, rtol=0.02
    )


def test_bmm_fp8_bias_rejected() -> None:
    input_fp8, mat2_fp8, input_inv_s, mat2_inv_s, bias = _bias_case(torch.bfloat16)
    args = (input_fp8, mat2_fp8, input_inv_s, mat2_inv_s, torch.bfloat16)
    # A backend without the bias epilogue refuses the bias instead of dropping it,
    # also when skip_check=True skips the backend checks.
    for skip_check in (False, True):
        with pytest.raises(ValueError, match="cublas"):
            bmm_fp8(*args, backend="cudnn", bias=bias, skip_check=skip_check)
    # The batch-invariant class replaces the backends and takes no bias,
    # also when skip_check=True skips the problem-size check.
    for skip_check in (False, True):
        with pytest.raises(ValueError, match="batch_invariant"):
            bmm_fp8(
                *args,
                backend="auto",
                batch_invariant=True,
                bias=bias,
                skip_check=skip_check,
            )
    # One value per output column, in the output dtype.
    for wrong in (
        torch.randn(bias.numel() + 8, device="cuda").to(bias.dtype),
        bias.float(),
    ):
        with pytest.raises(ValueError, match="bias must have shape"):
            bmm_fp8(*args, bias=wrong)
    # A bias 2 bytes past an allocation has no cuBLASLt algo, so it is refused upfront.
    misaligned = torch.empty(bias.numel() + 1, device="cuda", dtype=bias.dtype)[1:]
    with pytest.raises(ValueError, match="aligned"):
        bmm_fp8(*args, bias=misaligned)
    # Under skip_check=True the binding refuses it. SM8x without FP8 MMA runs its
    # own GEMM, which adds any bias.
    major, minor = get_compute_capability(torch.device("cuda"))
    if major != 8 or minor == 9:
        with pytest.raises(RuntimeError, match="16-byte aligned"):
            bmm_fp8(*args, bias=misaligned, skip_check=True)


def test_bmm_fp8_bias_tuning_key() -> None:
    """Unbiased calls keep their tuning key; a biased one adds the bias alignment,
    which changes the cuBLASLt algorithms a tuned tactic can name."""
    input_fp8, mat2_fp8, input_inv_s, mat2_inv_s, bias = _bias_case(torch.bfloat16)
    runner = get_gemm_module().cublas_fp8_gemm_runner()
    out = torch.empty(
        input_fp8.shape[0],
        input_fp8.shape[1],
        bias.numel(),
        device="cuda",
        dtype=torch.bfloat16,
    )
    workspace = torch.empty(1024, device="cuda", dtype=torch.uint8)
    inputs = [input_fp8, mat2_fp8, input_inv_s, mat2_inv_s, out, workspace]
    assert runner.get_cache_key_extras(inputs) == (
        input_fp8.dtype,
        mat2_fp8.dtype,
        torch.bfloat16,
    )
    # 16 bytes past a fresh allocation: aligned to 16 bytes but not to 32.
    bias_16 = torch.empty(bias.numel() + 8, device="cuda", dtype=bias.dtype)[8:]
    assert runner.get_cache_key_extras(inputs + [bias]) != runner.get_cache_key_extras(
        inputs + [bias_16]
    )


@pytest.mark.parametrize(
    "m,n,k,dtype",
    [
        (1, 16, 128, torch.float16),
        (3, 528, 256, torch.bfloat16),
        (7, 24, 144, torch.float16),
        (1, 2688, 10304, torch.bfloat16),
        (8, 10304, 2688, torch.bfloat16),
    ],
)
def test_bmm_fp8_sm12x_decode_replay(m, n, k, dtype):
    """Force the warp tactic, including the single-stage drain and an odd M."""
    from flashinfer.gemm import gemm_base

    if not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("SM12x CUTLASS only")
    runner = gemm_base.get_gemm_sm120_module_cutlass_fp8().cutlass_fp8_gemm_runner()

    def fp8(rows):
        return torch.randint(-2, 3, (1, rows, k), device="cuda").to(torch.float8_e4m3fn)

    a, w = fp8(m), fp8(n)
    sa, sb = torch.ones(1, device="cuda"), torch.full((1,), 0.5, device="cuda")
    out = torch.empty((1, m, n), device="cuda", dtype=dtype)
    inputs = [a, w.mT, sa, sb, out, torch.empty(0, device="cuda")]
    assert runner.get_valid_tactics(inputs, None) == [-1, 0]

    def check():
        ref = torch.bmm(a.float(), w.mT.float()) * (sa * sb)
        torch.testing.assert_close(out, ref.to(dtype), rtol=0, atol=0)

    runner.forward(inputs, tactic=0)
    # Check scale visibility in stream order. The decode launch does not enable PDL.
    late_store(sa, 0.25)
    runner.forward(inputs, tactic=0)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner.forward(inputs, tactic=0)
    a.copy_(fp8(m))
    w.copy_(fp8(n))
    sb.fill_(0.25)
    out.fill_(torch.nan)
    graph.replay()
    check()


def test_bmm_fp8_sm12x_decode_revalidates_cached_tactic():
    from flashinfer.gemm import gemm_base

    if not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("SM12x CUTLASS only")
    runner = gemm_base.get_gemm_sm120_module_cutlass_fp8().cutlass_fp8_gemm_runner()
    a = torch.ones((1, 9, 128), device="cuda").to(torch.float8_e4m3fn)
    storage = torch.ones(16 * 128 + 1, device="cuda").to(a.dtype)
    w = storage[:-1].view(1, 16, 128)
    s = torch.ones(1, device="cuda")
    out = torch.empty((1, 9, 16), device="cuda", dtype=torch.bfloat16)
    work = torch.empty(
        gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8
    )
    for x, weight, dst in [
        (a, w, out),
        (a[:, :8], storage[1:].view_as(w), out[:, :8]),
    ]:
        inputs = [x, weight.mT, s, s, dst, work]
        assert runner.get_valid_tactics(inputs, None) == [-1]
        assert not runner.validate_tactic(inputs, 0)
        dst.fill_(torch.nan)
        runner.forward(inputs, tactic=0)
        assert (dst == 128).all()


# The fuzzer has no axis for a scale that the previous kernel is still writing, so
# that case is anchored here. mm_fp8 runs the same CUTLASS GEMM with alpha as its
# first scale.
@pytest.mark.parametrize("api", ["bmm_fp8", "mm_fp8"])
@pytest.mark.parametrize("m", [1, 128])
def test_bmm_fp8_cutlass_pdl_waits_for_scale(m: int, api: str) -> None:
    device = torch.device("cuda")
    major, minor = get_compute_capability(device)
    op = bmm_fp8 if api == "bmm_fp8" else mm_fp8
    if not op.is_backend_supported("cutlass", major * 10 + minor):
        pytest.skip(f"{api} has no cutlass backend on this GPU.")
    if major in (8, 12):
        # SM12x runs a different CUTLASS kernel, with copy kernels before it, and
        # SM8x runs its own dense GEMM; the helper kernel needs griddepcontrol.
        pytest.skip("Covers the SM100-family CUTLASS FP8 GEMM only.")
    torch.manual_seed(0)
    n = k = 4096
    input_fp8, input_inv_s = to_float8(
        torch.randn([1, m, k], device=device, dtype=torch.bfloat16)
    )
    mat2 = torch.randn([1, n, k], device=device, dtype=torch.bfloat16)
    if api == "bmm_fp8":
        mat2_fp8, mat2_inv_s = to_float8(mat2.transpose(-2, -1))
        first_scale = input_inv_s
        expected = torch.empty([1, m, n], device=device, dtype=torch.bfloat16)

        def gemm(scale: torch.Tensor, out: torch.Tensor) -> None:
            bmm_fp8(
                input_fp8,
                mat2_fp8,
                scale,
                mat2_inv_s,
                torch.bfloat16,
                out,
                backend="cutlass",
            )

    else:
        mat2_fp8, mat2_inv_s = to_float8(mat2[0])
        first_scale = input_inv_s * mat2_inv_s
        expected = torch.empty([m, n], device=device, dtype=torch.bfloat16)

        def gemm(scale: torch.Tensor, out: torch.Tensor) -> None:
            mm_fp8(
                input_fp8[0], mat2_fp8, scale, torch.bfloat16, out, backend="cutlass"
            )

    gemm(first_scale, expected)

    # The scale the previous kernel is still producing, as in a dynamic-scale pipeline.
    # No other kernel may run between that producer and the GEMM.
    scale_value = first_scale.item()
    scale = torch.full_like(first_scale, scale_value * 4)
    out = torch.empty_like(expected)
    late_store(scale, scale_value)
    gemm(scale, out)

    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _bmm_fp8_cudnn_gate():
    major, minor = get_compute_capability(torch.device("cuda"))
    if not bmm_fp8.is_backend_supported("cudnn", major * 10 + minor):
        pytest.skip("bmm_fp8 cudnn backend requires SM89+.")


# The fuzzer has no strided-out axis, so the cuDNN refusal is anchored here (#10789).
def test_bmm_fp8_cudnn_refuses_strided_out_without_override_shape(monkeypatch):
    """The cuDNN requirement refuses a strided out when the override-shape path
    is unavailable, instead of writing it packed past the view (#10789)."""
    _bmm_fp8_cudnn_gate()
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (10, 0))
    A = torch.zeros([2, 128, 256], device="cuda").to(torch.float8_e4m3fn)
    Bq = torch.zeros([2, 192, 256], device="cuda").to(torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    buf = torch.zeros([2, 128, 320], device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a contiguous out"):
        gemm_base._cudnn_bmm_fp8_requirement(
            A, B, scale, scale, torch.bfloat16, out=buf[..., :192], backend="cudnn"
        )


def test_bmm_fp8_cudnn_requirement_returns_false_for_auto(monkeypatch):
    """backend="auto" drops cuDNN for a strided out instead of raising (#10789)."""
    _bmm_fp8_cudnn_gate()
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (10, 0))
    A = torch.zeros([2, 128, 256], device="cuda").to(torch.float8_e4m3fn)
    Bq = torch.zeros([2, 192, 256], device="cuda").to(torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    buf = torch.zeros([2, 128, 320], device="cuda", dtype=torch.bfloat16)
    assert not gemm_base._cudnn_bmm_fp8_requirement(
        A, B, scale, scale, torch.bfloat16, out=buf[..., :192], backend="auto"
    )


def test_bmm_fp8_cudnn_requires_contiguous_out_in_fallback_without_override_shape(
    monkeypatch,
):
    """Without the override-shape path, the tactic-failure fallback's per-shape
    graph still refuses a strided out instead of writing it packed (#10789)."""
    _bmm_fp8_cudnn_gate()
    pytest.importorskip("cudnn")
    factory = gemm_base._cudnn_gemm_fp8_runner
    factory.cache_clear()
    try:
        runner = factory()
        monkeypatch.setattr(runner, "_use_override_shape", False)
        A = torch.zeros([2, 128, 256], device="cuda").to(torch.float8_e4m3fn)
        Bq = torch.zeros([2, 192, 256], device="cuda").to(torch.float8_e4m3fn)
        B = Bq.transpose(1, 2)
        scale = torch.ones(1, device="cuda", dtype=torch.float32)
        buf = torch.zeros([2, 128, 320], device="cuda", dtype=torch.bfloat16)
        workspace = torch.zeros(1024, device="cuda", dtype=torch.uint8)
        inputs = [A, B, scale, scale, buf[..., :192], workspace]
        with (
            pytest.warns(UserWarning, match="falling back to default tactic=-1"),
            pytest.raises(ValueError, match="requires a contiguous out"),
        ):
            runner.forward(inputs, tactic=0)
    finally:
        factory.cache_clear()


def test_bmm_fp8_cudnn_fallback_retries_override_graph_for_strided_out(monkeypatch):
    """With the override-shape path, the tactic-failure fallback retries the
    override graph with tactic=-1, which writes a strided out in place (#10789)."""
    _bmm_fp8_cudnn_gate()
    major, minor = get_compute_capability(torch.device("cuda"))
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
        A = torch.zeros([2, 128, 256], device="cuda").to(torch.float8_e4m3fn)
        Bq = torch.zeros([2, 192, 256], device="cuda").to(torch.float8_e4m3fn)
        B = Bq.transpose(1, 2)
        scale = torch.ones(1, device="cuda", dtype=torch.float32)
        # Zero inputs give a zero product: a packed write would leave view rows
        # at the sentinel and zero cells past the view.
        buf = torch.full([2, 128, 320], -123.0, device="cuda", dtype=torch.bfloat16)
        workspace = torch.empty(
            gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8
        )
        inputs = [A, B, scale, scale, buf[..., :192], workspace]
        with pytest.warns(
            UserWarning,
            match=r"falling back to default tactic=-1.*simulated tactic failure",
        ):
            runner.forward(inputs, tactic=0)
        assert torch.all(buf[..., :192] == 0)
        assert torch.all(buf[..., 192:] == -123.0)
    finally:
        factory.cache_clear()


def test_bmm_fp8_cudnn_allows_contiguous_out_without_override_shape(monkeypatch):
    """A contiguous out stays eligible on the strideless cuDNN path (#10789)."""
    _bmm_fp8_cudnn_gate()
    pytest.importorskip("cudnn")
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    A = torch.zeros([2, 128, 256], device="cuda").to(torch.float8_e4m3fn)
    Bq = torch.zeros([2, 192, 256], device="cuda").to(torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    out = torch.zeros([2, 128, 192], device="cuda", dtype=torch.bfloat16)
    assert gemm_base._cudnn_bmm_fp8_requirement(
        A, B, scale, scale, torch.bfloat16, out=out, backend="cudnn"
    )


def test_bmm_fp8_cudnn_sm8x_emulation_allows_strided_out_without_override_shape(
    monkeypatch,
):
    """SM80/86/87 route cuDNN FP8 through stride-aware emulation, so a strided
    out stays eligible without the override-shape path; SM89 runs native cuDNN
    and keeps the refusal (#10789)."""
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    cc = (8, 0)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: cc)
    A = torch.zeros([2, 128, 256], device="cuda").to(torch.float8_e4m3fn)
    Bq = torch.zeros([2, 192, 256], device="cuda").to(torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    buf = torch.zeros([2, 128, 320], device="cuda", dtype=torch.bfloat16)
    assert gemm_base._cudnn_bmm_fp8_requirement(
        A, B, scale, scale, torch.bfloat16, out=buf[..., :192], backend="cudnn"
    )
    assert gemm_base._cudnn_bmm_fp8_requirement(
        A, B, scale, scale, torch.bfloat16, out=buf[..., :192], backend="auto"
    )

    cc = (8, 9)
    with pytest.raises(ValueError, match="requires a contiguous out"):
        gemm_base._cudnn_bmm_fp8_requirement(
            A, B, scale, scale, torch.bfloat16, out=buf[..., :192], backend="cudnn"
        )
    assert not gemm_base._cudnn_bmm_fp8_requirement(
        A, B, scale, scale, torch.bfloat16, out=buf[..., :192], backend="auto"
    )


if __name__ == "__main__":
    pytest.main([__file__])
