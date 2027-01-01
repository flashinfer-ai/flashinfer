# NOTE for future contributors (incl. AI agents): keep this file a SMALL curated
# smoke set. New coverage (shapes, dtypes, backends, randomized breadth) belongs in
# tests/gemm/test_unified_gemm_fuzz.py -- extend an adapter/axis there. Add cases
# here only as deliberate regression anchors or for paths the fuzzer cannot express.

import pytest
import torch
import torch.nn.functional as F
from flashinfer import (
    SfLayout,
    autotune,
    mm_fp4,
    sm_budget,
    nvfp4_quantize,
    mxfp4_quantize,
)
from flashinfer.utils import (
    BackendSupportedError,
    get_compute_capability,
    is_sm12x_supported,
    version_at_least,
    LibraryError,
)
from packaging.version import Version

from flashinfer.cute_dsl import is_cute_dsl_arch_supported, is_cute_dsl_available
from flashinfer.jit.cpp_ext import get_cuda_version, is_cuda_version_at_least
from flashinfer.autotuner import AutoTuner
from flashinfer.autotuner.initializers import autotuner_initializer_empty
from flashinfer.gemm.gemm_base import (
    CUDNN_FP4_MXFP4_SM120_CUDNN_VERSION_ERROR,
    DEFAULT_WORKSPACE_SIZE,
    _MIN_B12X_CUDA_VERSION,
    _MM_FP4_TUNING_CONFIG_8x4,
    _MM_FP4_TUNING_CONFIG_128x4,
    _b12x_gemm_fp4_requirement,
    _cudnn_gemm_fp4_requirement,
    _cute_dsl_gemm_fp4_requirement,
    _cutedsl_low_latency_gemm_fp4_requirement,
    _cutlass_gemm_fp4_requirement,
    _fp4_scale_byte_order_problem,
    _fp4_short_scale_problem,
    _trtllm_gemm_fp4_requirement,
)
from tests.utils.test_helpers.pdl import late_store


def _test_mm_fp4(
    m, n, k, res_dtype, backend, use_128x4_sf_layout, auto_tuning, fp4_type
):
    """Compare a supported FP4 GEMM backend with a dequantized reference."""
    use_nvfp4 = fp4_type == "nvfp4"

    compute_capability = get_compute_capability(torch.device(device="cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if not mm_fp4.is_backend_supported(backend, compute_capability_number):
        pytest.skip(
            f"Skipping test for {backend} because it is not supported on compute capability {compute_capability_number}."
        )

    if backend == "trtllm":
        if res_dtype == torch.float16:
            pytest.skip("Skipping test for trtllm fp4 with float16")
        if compute_capability[0] in [11, 12]:
            pytest.skip("trtllm gemm does not support SM110/SM120/SM121 GPUs.")
    if backend in ("cute-dsl", "cutedsl_low_latency"):
        if not use_128x4_sf_layout:
            pytest.skip(f"{backend} backend only supports 128x4 SF layout")
        if compute_capability[0] not in [8, 10]:
            pytest.skip(f"{backend} backend only supports SM100/SM103 GPUs.")
    if backend == "b12x":
        if not use_128x4_sf_layout:
            pytest.skip("b12x backend only supports 128x4 SF layout")
        if compute_capability[0] != 12:
            pytest.skip("b12x backend only supports SM120/SM121 GPUs.")
        min_cuda_version = "12.9" if use_nvfp4 else "13.0"
        if not version_at_least(torch.version.cuda, min_cuda_version):
            pytest.skip(
                f"b12x {'NVFP4' if use_nvfp4 else 'MXFP4'} backend requires "
                f"CUDA {min_cuda_version}+."
            )
    if not use_128x4_sf_layout and backend != "trtllm":
        pytest.skip("Skipping test for non-trtllm fp4 with use_128x4_sf_layout=False")
    if not use_nvfp4 and backend not in [
        "cudnn",
        "auto",
        "cute-dsl",
        "cutedsl_low_latency",
        "b12x",
    ]:
        pytest.skip(
            "mx_fp4 is only supported for cudnn, cute-dsl, b12x, cutedsl_low_latency, and auto backends"
        )

    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    mat2 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    a_sf_layout = SfLayout.layout_128x4 if use_128x4_sf_layout else SfLayout.layout_8x4

    global_sf_input = (448 * 6) / input.float().abs().nan_to_num().max()
    global_sf_mat2 = (448 * 6) / mat2.float().abs().nan_to_num().max()

    # for trtllm, we need to shuffle mat2 because we swap A, B.
    do_shuffle_b = backend == "trtllm"

    block_size = 16 if use_nvfp4 else 32
    has_alpha = fp4_type == "mxfp4_alpha" or fp4_type == "nvfp4"

    if use_nvfp4:
        input_fp4, input_inv_s = nvfp4_quantize(
            input, global_sf_input, sfLayout=a_sf_layout, do_shuffle=False
        )
        mat2_fp4, mat2_inv_s = nvfp4_quantize(
            mat2,
            global_sf_mat2,
            sfLayout=SfLayout.layout_128x4,
            do_shuffle=do_shuffle_b,
        )
    else:
        input_fp4, input_inv_s = mxfp4_quantize(input)
        mat2_fp4, mat2_inv_s = mxfp4_quantize(mat2)

    alpha = 1.0 / (global_sf_input * global_sf_mat2) if has_alpha else None

    reference = torch.mm(input, mat2.T)

    res = torch.empty([m, n], device="cuda", dtype=res_dtype)

    try:
        with autotune(auto_tuning):
            mm_fp4(
                input_fp4,
                mat2_fp4.T,
                input_inv_s,
                mat2_inv_s.T,
                alpha,
                res_dtype,
                res,
                block_size=block_size,
                use_8x4_sf_layout=not use_128x4_sf_layout,
                backend=backend,
                use_nvfp4=use_nvfp4,
                skip_check=False,
            )

        cos_sim = F.cosine_similarity(
            reference.float().reshape(-1), res.float().reshape(-1), dim=0
        )
        assert cos_sim > 0.97
    except LibraryError as e:
        # TODO: Remove this check once cuDNN backend version is updated to 9.14.0
        if str(e) == CUDNN_FP4_MXFP4_SM120_CUDNN_VERSION_ERROR:
            pytest.xfail(str(e))
        else:
            pytest.fail(str(e))


# Curated smoke set. Randomized breadth over m x {n,k} x fp4-type x backend (nvfp4 +
# mxfp4, 128x4 layout, tight elementwise oracle, determinism, autotune-winner
# validation) lives in tests/gemm/test_unified_gemm_fuzz.py's mm_nvfp4/mm_mxfp4
# adapters. This file keeps, per backend: one odd-M + one large-M case, the 8x4
# scale-factor layout (NOT fuzzed yet -- fuzzer TODO C1/#2861), the trtllm
# weight-shuffle path, and each fp4_type at least once.
_SMOKE_CASES = [
    # m, n, k, res_dtype, backend, use_128x4_sf_layout, auto_tuning, fp4_type
    # (every case must actually run on its target arch: trtllm is the only 8x4-layout
    #  backend and is bf16-out only; b12x is nvfp4+128x4 only; mxfp4 runs on
    #  cudnn/cute-dsl/auto only -- see the skip matrix in _test_mm_fp4)
    (7, 128, 256, torch.bfloat16, "trtllm", True, False, "nvfp4"),
    (512, 512, 512, torch.bfloat16, "trtllm", False, True, "nvfp4"),
    (48, 256, 512, torch.bfloat16, "trtllm", False, False, "nvfp4"),
    (13, 256, 128, torch.bfloat16, "cudnn", True, True, "nvfp4"),
    (256, 512, 256, torch.float16, "cudnn", True, False, "mxfp4"),
    (9, 512, 256, torch.bfloat16, "cudnn", True, True, "mxfp4_alpha"),
    (1, 128, 512, torch.bfloat16, "cutlass", True, False, "nvfp4"),
    (31, 256, 256, torch.float16, "cutlass", True, True, "nvfp4"),
    (48, 512, 128, torch.float16, "cute-dsl", True, True, "nvfp4"),
    (3, 256, 512, torch.bfloat16, "cute-dsl", True, False, "mxfp4"),
    (17, 128, 128, torch.bfloat16, "b12x", True, False, "nvfp4"),
    (128, 512, 512, torch.bfloat16, "b12x", True, True, "nvfp4"),
]


_CUTEDSL_LOW_LATENCY_MODEL_CASES = [
    # GPT-OSS-120B
    (1, 1280, 2880, torch.bfloat16, "cutedsl_low_latency", True, False, "nvfp4"),
    (8, 1280, 2944, torch.bfloat16, "cutedsl_low_latency", True, False, "mxfp4"),
    (1, 2880, 1024, torch.float16, "cutedsl_low_latency", True, False, "nvfp4"),
    (8, 2880, 1024, torch.bfloat16, "cutedsl_low_latency", True, False, "mxfp4_alpha"),
    # DeepSeek-V3
    (4, 7168, 2048, torch.bfloat16, "cutedsl_low_latency", True, False, "nvfp4"),
    (8, 7168, 2048, torch.float16, "cutedsl_low_latency", True, False, "mxfp4"),
    (1, 3072, 1536, torch.bfloat16, "cutedsl_low_latency", True, False, "nvfp4"),
    (7, 3072, 1536, torch.bfloat16, "cutedsl_low_latency", True, False, "mxfp4"),
    (3, 129, 320, torch.bfloat16, "cutedsl_low_latency", True, False, "nvfp4"),
    (7, 127, 384, torch.float16, "cutedsl_low_latency", True, False, "mxfp4"),
]


@pytest.mark.parametrize(
    "m,n,k,res_dtype,backend,use_128x4_sf_layout,auto_tuning,fp4_type",
    _SMOKE_CASES + _CUTEDSL_LOW_LATENCY_MODEL_CASES,
)
def test_mm_fp4(
    m, n, k, res_dtype, backend, use_128x4_sf_layout, auto_tuning, fp4_type
):
    """Check explicit FP4 backends across the curated smoke and model shapes."""
    # Non-auto backends
    _test_mm_fp4(
        m, n, k, res_dtype, backend, use_128x4_sf_layout, auto_tuning, fp4_type
    )


@pytest.mark.parametrize("use_8x4_sf_layout", [False, True])
def test_mm_fp4_autotune_profile_initializers(use_8x4_sf_layout):
    """Verify FP4 autotune profiles use uninitialized output and workspace buffers."""
    config = (
        _MM_FP4_TUNING_CONFIG_8x4 if use_8x4_sf_layout else _MM_FP4_TUNING_CONFIG_128x4
    )
    inputs = [
        torch.empty((1, 64), dtype=torch.uint8),
        torch.empty((128, 64), dtype=torch.uint8).T,
        torch.empty((128, 8), dtype=torch.uint8),
        torch.empty((128, 8), dtype=torch.uint8).T,
        torch.ones(()),
        torch.bfloat16,
        torch.empty((1, 128), dtype=torch.bfloat16),
        16,
        True,
        torch.empty(1, dtype=torch.uint8),
    ]
    profile = AutoTuner.get()._generate_optimization_profiles(config, inputs)[0]
    assert profile.tensor_initializers[6] is autotuner_initializer_empty
    assert profile.tensor_initializers[9] is autotuner_initializer_empty


@pytest.mark.parametrize("use_8x4_sf_layout", [False, True])
def test_mm_fp4_autotune_profile_memory(use_8x4_sf_layout):
    """Reject large FP32 temporaries when preparing FP4 output and workspace."""
    config = (
        _MM_FP4_TUNING_CONFIG_8x4 if use_8x4_sf_layout else _MM_FP4_TUNING_CONFIG_128x4
    )
    inputs = [
        torch.empty((1, 64), dtype=torch.uint8, device="cuda"),
        torch.empty((128, 64), dtype=torch.uint8, device="cuda").T,
        torch.empty((128, 8), dtype=torch.uint8, device="cuda"),
        torch.empty((128, 8), dtype=torch.uint8, device="cuda").T,
        torch.ones((), device="cuda"),
        torch.bfloat16,
        torch.empty((1, 128), dtype=torch.bfloat16, device="cuda"),
        16,
        True,
        torch.empty(DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda"),
    ]
    tuner = AutoTuner.get()
    profile = tuner._generate_optimization_profiles(config, inputs)[0]
    assert profile.tensor_initializers[6] is autotuner_initializer_empty
    assert profile.tensor_initializers[9] is autotuner_initializer_empty
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    prepared = tuner._prepare_input_tensors(profile, inputs)
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - before
    assert prepared[6].shape == inputs[6].shape
    assert prepared[9].shape == inputs[9].shape
    # A one-token profile needs one scratch buffer and tiny activations,
    # without large FP32 intermediates for its output or workspace.
    assert peak_extra < 2 * DEFAULT_WORKSPACE_SIZE


# Auto backend: one case per fp4_type, autotune on/off and boundary M covered.
_AUTO_SMOKE_CASES = [
    # m, n, k, res_dtype, auto_tuning, fp4_type
    (1, 256, 512, torch.bfloat16, False, "nvfp4"),
    (512, 512, 256, torch.float16, True, "nvfp4"),
    (48, 512, 512, torch.bfloat16, True, "mxfp4"),
    (256, 256, 256, torch.bfloat16, False, "mxfp4_alpha"),
]


@pytest.mark.parametrize("m,n,k,res_dtype,auto_tuning,fp4_type", _AUTO_SMOKE_CASES)
def test_mm_fp4_backend_auto(m, n, k, res_dtype, auto_tuning, fp4_type):
    # Some test cases for auto backend.
    _test_mm_fp4(m, n, k, res_dtype, "auto", True, auto_tuning, fp4_type)


@pytest.mark.cpu_only
def test_mm_fp4_sm121_auto_order(monkeypatch):
    from types import SimpleNamespace

    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _: (12, 1))
    monkeypatch.setattr(
        gemm_base, "get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(
        gemm_base,
        "cudnn",
        SimpleNamespace(backend_version=lambda: 92000),
        raising=False,
    )
    x = torch.empty(0)

    def order(backends, nvfp4=True):
        return gemm_base._heuristic_func_mm_fp4(backends, x, x, x, x, use_nvfp4=nvfp4)

    assert order(["cudnn", "cutlass", "b12x"]) == ["b12x", "cudnn", "cutlass"]
    assert order(["cudnn", "cutlass"]) == ["cudnn", "cutlass"]
    assert order(["cudnn", "b12x"], nvfp4=False) == ["cudnn"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("operand", ["a", "b", "a_descale", "b_descale", "out"])
@pytest.mark.parametrize("misaligned", [False, True])
def test_mm_fp4_b12x_rejects_invalid_views(monkeypatch, operand, misaligned):
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(
        gemm_base, "get_cuda_version", lambda: gemm_base.Version("13.0")
    )
    monkeypatch.setattr(gemm_base, "_check_cute_dsl_availability", lambda: None)
    a = torch.empty((128, 64), dtype=torch.uint8)
    sf = torch.empty((128, 8), dtype=torch.float8_e4m3fn)
    args = dict(
        a=a,
        b=a.T,
        a_descale=sf,
        b_descale=sf.T,
        out=torch.empty(128, 128, dtype=torch.bfloat16),
    )
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (12, 1))
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _: (12, 1))
    monkeypatch.setattr(
        gemm_base, "_cudnn_available_or_raise_for_backend", lambda _: False
    )

    # Read the decorator's selection before the CPU test allocates a CUDA workspace.
    class Candidates(Exception):
        pass

    def capture(*_):
        raise Candidates(mm_fp4.suitable_auto_backends)

    monkeypatch.setattr(gemm_base, "_get_stream_cache_buf", capture)

    def eligible():
        try:
            mm_fp4(**args, backend="auto")
        except BackendSupportedError as exc:
            assert "No suitable auto backends" in str(exc)
            return []
        except Candidates as exc:
            return exc.args[0]
        pytest.fail("Expected backend selection to stop before launch")

    assert "b12x" in eligible()

    x = args[operand]
    if misaligned:
        # A and B can be 16-byte aligned but miss the compiled 32-byte contract.
        offset = 16 if operand in ("a", "b") else 1
        args[operand] = x.new_empty(x.numel() + offset).as_strided(
            x.shape, x.stride(), offset
        )
    elif operand in ("b", "b_descale"):
        args[operand] = x.new_empty((128, 2 * x.size(0)))[:, : x.size(0)].T
    else:
        args[operand] = x.new_empty((128, 2 * x.size(1)))[:, : x.size(1)]
    candidates = eligible()
    assert "b12x" not in candidates
    if not misaligned and operand in ("a_descale", "b_descale"):
        assert "cutlass" not in candidates
        with pytest.raises(ValueError, match="packed scale"):
            mm_fp4(**args, backend="cutlass")
        with pytest.raises(ValueError, match="packed scale"):
            mm_fp4(**args, backend="b12x")
    else:
        with pytest.raises(ValueError, match="align" if misaligned else "contiguous"):
            mm_fp4(**args, backend="b12x")


def test_mm_fp4_b12x_native_operands():
    if not hasattr(torch, "float4_e2m1fn_x2") or not (
        is_sm12x_supported(torch.device("cuda"))
        and version_at_least(torch.version.cuda, "12.9")
    ):
        pytest.skip("Requires native FP4, SM120/SM121 and CUDA 12.9+.")

    # Each packed byte holds two E2M1 values: 0x22 gives ones, 0x44 gives twos.
    a = torch.full((128, 64), 0x22, device="cuda", dtype=torch.uint8)
    b = torch.full_like(a, 0x44)
    sf = torch.ones((128, 8), device="cuda").to(torch.float8_e4m3fn)
    out = mm_fp4(
        a.view(torch.float4_e2m1fn_x2),
        b.view(torch.float4_e2m1fn_x2).T,
        sf,
        sf.T,
        torch.ones(1, device="cuda"),
        backend="b12x",
    )
    assert torch.all(out == 256)


# Regression (#3560): b12x must accept ragged K (real floor K%32==0, not tile_k=128).
# K=192 (packed_k=96) is the shape #3560 broke; both auto_tuning values hit distinct paths.
@pytest.mark.parametrize("k", [96, 192])
@pytest.mark.parametrize("auto_tuning", [False, True])
def test_mm_fp4_b12x_ragged_k(k, auto_tuning):
    _test_mm_fp4(
        m=64,
        n=512,
        k=k,
        res_dtype=torch.bfloat16,
        backend="b12x",
        use_128x4_sf_layout=True,
        auto_tuning=auto_tuning,
        fp4_type="nvfp4",
    )


# K % 32 != 0 violates TMA 16-byte alignment; explicit b12x must reject cleanly.
def test_mm_fp4_b12x_misaligned_k_raises():
    device = torch.device("cuda")
    if not (
        is_sm12x_supported(device) and version_at_least(torch.version.cuda, "12.9")
    ):
        pytest.skip("b12x backend requires SM120/SM121 + CUDA 12.9+.")
    m, n, k = 64, 512, 112  # k % 32 == 16
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    res = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="multiple of 32"):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            alpha,
            torch.bfloat16,
            res,
            block_size=16,
            use_8x4_sf_layout=False,
            backend="b12x",
            use_nvfp4=True,
            skip_check=False,
        )


def _nvfp4_operands(m, n, k):
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    g_in = (448 * 6) / a.float().abs().nan_to_num().max()
    g_w = (448 * 6) / b.float().abs().nan_to_num().max()
    a_fp4, a_s = nvfp4_quantize(
        a, g_in, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    b_fp4, b_s = nvfp4_quantize(
        b, g_w, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    return a, b, a_fp4, a_s, b_fp4, b_s, 1.0 / (g_in * g_w)


def _nvfp4_operands_wide_range(m, n, k, seed):
    # Log-normal magnitudes, seeded so a run is repeatable. With plain randn operands,
    # every SM120 tactic returned the same bits at this test's shapes, stream-K
    # included (RTX 5090 and RTX 5060 Ti). A test built on them could not tell a
    # data-parallel tactic from a stream-K one. With the magnitudes spread over
    # several powers of two (sigma 2.5), the stream-K tactics return different bits
    # on most seeds. Narrower and wider spreads were measured to be worse.
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn([m, k], device="cuda", dtype=torch.float32, generator=gen)
    b = torch.randn([n, k], device="cuda", dtype=torch.float32, generator=gen)
    a = (a * torch.exp(2.5 * torch.randn(a.shape, device="cuda", generator=gen))).to(
        torch.bfloat16
    )
    b = (b * torch.exp(2.5 * torch.randn(b.shape, device="cuda", generator=gen))).to(
        torch.bfloat16
    )
    g_in = (448 * 6) / a.float().abs().nan_to_num().max()
    g_w = (448 * 6) / b.float().abs().nan_to_num().max()
    a_fp4, a_s = nvfp4_quantize(
        a, g_in, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    b_fp4, b_s = nvfp4_quantize(
        b, g_w, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    return a_fp4, a_s, b_fp4, b_s, 1.0 / (g_in * g_w)


def _exact_b12x_fp4_operands(m, n, k, use_nvfp4):
    # Every block has max=6*scale, with power-of-two scales and E2M1 values.
    # Quantization is lossless, so the original inputs give an independent oracle.
    block_size = 16 if use_nvfp4 else 32

    def operand(rows, global_scale):
        x = torch.randint(-2, 3, (rows, k), device="cuda").to(torch.bfloat16)
        x[:, ::block_size] = 6
        exponents = (
            torch.arange(rows, device="cuda")[:, None]
            + torch.arange(k // block_size, device="cuda")[None, :]
        ) % 3 - 1
        x *= (2.0**exponents).repeat_interleave(block_size, dim=1)
        if use_nvfp4:
            q, sf = nvfp4_quantize(
                x,
                torch.tensor(global_scale, device="cuda"),
                sfLayout=SfLayout.layout_128x4,
                do_shuffle=False,
                nvfp4_4over6=None,
            )
        else:
            q, sf = mxfp4_quantize(x)
        return x, q, sf

    a, a_fp4, a_s = operand(m, 2.0)
    b, b_fp4, b_s = operand(n, 4.0)
    alpha = torch.tensor(1.0 / 8, device="cuda") if use_nvfp4 else None
    reference = a.float() @ b.float().T
    return a_fp4, a_s, b_fp4, b_s, alpha, reference


@pytest.mark.parametrize(
    "m,n,out_dtype,backend,use_nvfp4,auto_tuning",
    [
        (1, 129, torch.bfloat16, "b12x", True, False),
        (17, 1023, torch.float16, "b12x", True, False),
        (129, 8193, torch.bfloat16, "auto", True, False),
        (17, 129, torch.bfloat16, "b12x", False, False),
        (129, 1023, torch.float16, "auto", False, True),
        (1, 8193, torch.float16, "b12x", True, True),
    ],
)
def test_mm_fp4_b12x_output_row_alignment(
    m, n, out_dtype, backend, use_nvfp4, auto_tuning
):
    """Unaligned output rows must not use TMA, including cached FP4 tactics."""
    min_cuda = "12.9" if use_nvfp4 else "13.0"
    if not (
        is_sm12x_supported(torch.device("cuda")) and is_cuda_version_at_least(min_cuda)
    ):
        pytest.skip(f"b12x FP4 requires SM120/SM121 + CUDA {min_cuda}+.")

    from flashinfer.gemm.gemm_base import _b12x_gemm_fp4_runner

    sm_major, sm_minor = get_compute_capability(torch.device("cuda"))
    runner = _b12x_gemm_fp4_runner(sm_major, sm_minor, True, out_dtype, use_nvfp4)
    torch.manual_seed(0)
    k = 256
    # These bounded, lossless inputs accumulate exactly in FP32 at K=256,
    # including whichever backend "auto" selects; only the output cast rounds.
    # Alternate store modes in one process: the compiled-kernel cache must
    # distinguish the aligned TMA path from the predicated global-store path.
    aligned_n = (n + 7) // 8 * 8
    for cols in (aligned_n, n, aligned_n):
        a_fp4, a_s, b_fp4, b_s, alpha, reference = _exact_b12x_fp4_operands(
            m, cols, k, use_nvfp4
        )
        reference = reference.to(out_dtype)
        guard = 128
        storage = torch.full(
            (guard + m * cols + m * 128 + guard,),
            42,
            device="cuda",
            dtype=out_dtype,
        )
        out = storage[guard : guard + m * cols].view(m, cols)
        out.fill_(float("nan"))

        def run():
            mm_fp4(
                a_fp4,
                b_fp4.T,
                a_s,
                b_s.T,
                alpha,
                out_dtype,
                out,
                block_size=16 if use_nvfp4 else 32,
                backend=backend,
                use_nvfp4=use_nvfp4,
                skip_check=False,
            )

        tuning_buckets = (m,) if auto_tuning else None
        # Profile this regression shape without allocating unrelated M buckets.
        with autotune(auto_tuning, tuning_buckets=tuning_buckets):
            run()

        def check_output():
            torch.cuda.synchronize()
            assert torch.all(storage[:guard] == 42)
            assert torch.all(storage[guard + m * cols :] == 42)
            torch.testing.assert_close(out, reference, rtol=0, atol=0)

        check_output()

        if cols == n:
            # Profiling only times candidates. Verify every advertised tactic,
            # including candidates that do not win autotuning, on the tail-N path.
            inputs = [
                a_fp4,
                b_fp4.T,
                a_s,
                b_s.T,
                alpha,
                out_dtype,
                out,
                16 if use_nvfp4 else 32,
                use_nvfp4,
                None,
            ]
            tactics = runner.get_valid_tactics(inputs, None)
            assert tactics, "b12x must advertise tactics for this supported shape"
            for tactic in tactics:
                out.fill_(float("nan"))
                runner.forward(inputs, tactic=tactic)
                check_output()

            graph = torch.cuda.CUDAGraph()
            # Keep the same bucket scope as warmup so AutoTuner lookup and cuDNN
            # override-shape cache_m reuse the warmed plan during capture.
            with (
                autotune(False, tuning_buckets=tuning_buckets),
                torch.cuda.graph(graph),
            ):
                run()
            for _ in range(2):
                out.fill_(float("nan"))
                graph.replay()
                check_output()


@pytest.mark.parametrize("tile_m", [64, 128])
def test_mm_fp4_b12x_sm12x_prefill_raster_cache(monkeypatch, tile_m):
    # The compiled kernel has dynamic M, but a grouped raster cannot be
    # reused for a tail. Exercise both orders with identical prefix rows.
    device = torch.device("cuda")
    cc = get_compute_capability(device)
    if cc not in ((12, 0), (12, 1)) or not version_at_least(torch.version.cuda, "13.0"):
        pytest.skip("Requires SM120 or SM121 and CUDA 13+")

    from flashinfer.gemm import gemm_base

    cache = {}
    monkeypatch.setattr(gemm_base, "_B12X_MM_FP4_KERNEL_CACHE", cache)
    runner = gemm_base._b12x_gemm_fp4_runner(*cc, True, torch.bfloat16, True)
    # Only the two validated L2 capacities should compile a second variant.
    l2_bytes = getattr(gemm_base.get_device_properties(device), "L2_cache_size", 0)
    # Both operands must be large relative to L2 to select grouping.
    m, n = (20480, 18432) if l2_bytes == 128 * 1024**2 else (4096, 4096)
    k = 12288
    expected_entries = 2 if l2_bytes in (24 * 1024**2, 128 * 1024**2) else 1
    _, _, a, sa, b, sb, alpha = _nvfp4_operands(m + 1, n, k)
    tactic = ((tile_m, 128), (1, 1), False, False, "sm120", None)

    def run(rows):
        out = torch.full((rows, n), torch.nan, dtype=torch.bfloat16, device="cuda")
        inputs = [a[:rows], b.T, sa, sb.T, alpha, None, out, None, None, None]
        runner.forward(inputs, tactic=tactic)
        assert torch.isfinite(out).all()
        return out

    aligned = run(m)
    tail = run(m + 1)
    assert len(cache) == expected_entries
    assert torch.equal(aligned, tail[:m])
    assert torch.equal(run(m), aligned)
    assert len(cache) == expected_entries


def test_mm_fp4_b12x_short_k_multi_wave():
    # One K tile and more work tiles than SMs stress the epilogue smem
    # handoff between a persistent CTA's work tiles, a regime the
    # parametrized shapes never reach. Repeats, since a bad handoff shows
    # up as a timing-dependent mismatch.
    device = torch.device("cuda")
    if not (
        is_sm12x_supported(device) and version_at_least(torch.version.cuda, "13.0")
    ):
        pytest.skip("b12x backend requires SM120/SM121 + CUDA 13+.")
    m, n, k = 1024, 4096, 128
    for _ in range(3):
        a, b, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
        res = mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            alpha,
            torch.bfloat16,
            None,
            block_size=16,
            use_8x4_sf_layout=False,
            backend="b12x",
            use_nvfp4=True,
        )
        reference = torch.mm(a, b.T)
        cos_sim = F.cosine_similarity(
            reference.reshape(-1).float(), res.reshape(-1).float(), dim=0
        ).item()
        assert cos_sim > 0.97


def _skip_unless_nvfp4_cute_dsl_backend(backend):
    """Skip where mm_fp4 does not offer *backend* for NVFP4 with 128x4 scales."""
    cc = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported(backend, cc[0] * 10 + cc[1]):
        pytest.skip(f"{backend} is not supported on SM{cc[0]}{cc[1]}")
    # SM12x cute-dsl needs CUDA 13, read from torch.version.cuda as its runner
    # does (and as test_mm_fp4_sm12x_cute.py skips).
    if (
        backend == "cute-dsl"
        and cc[0] == 12
        and (
            torch.version.cuda is None
            or not version_at_least(torch.version.cuda, "13.0")
        )
    ):
        pytest.skip("SM12x cute-dsl requires CUDA 13 or newer")
    if backend == "b12x" and not is_cuda_version_at_least(str(_MIN_B12X_CUDA_VERSION)):
        pytest.skip(f"b12x NVFP4 backend requires CUDA {_MIN_B12X_CUDA_VERSION}+.")
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_arch_supported,
        is_cute_dsl_available,
    )

    if not is_cute_dsl_available():
        pytest.skip(f"the {backend} backend requires nvidia-cutlass-dsl")
    if not is_cute_dsl_arch_supported(*cc):
        pytest.skip(f"the installed CuTe DSL cannot target SM{cc[0]}{cc[1]}")


@pytest.mark.parametrize("backend", ["cute-dsl", "b12x"])
def test_mm_fp4_cute_dsl_without_alpha_in_cuda_graph(backend, monkeypatch):
    # alpha=None under CUDA graphs, captured before the cached 1.0 exists. Replayed in reverse order, each
    # graph must match the eager reference, so neither reads a 1.0 that only
    # the other fills.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl

    _skip_unless_nvfp4_cute_dsl_backend(backend)
    m, n, k = 128, 512, 512
    _, _, a_fp4, a_s, b_fp4, b_s, _ = _nvfp4_operands(m, n, k)

    def run(out):
        mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, None, torch.bfloat16, out, backend=backend)

    # Running the reference eagerly also compiles the kernel, which cannot
    # happen during capture. It passes alpha=None, like the captured calls, so
    # the autotuner picks the same tactic for both.
    ref = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    run(ref)
    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    outs, graphs = [], []
    for _ in range(2):
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(out)
        outs.append(out)
        graphs.append(graph)
    graphs[1].replay()
    graphs[0].replay()
    torch.cuda.synchronize()
    assert torch.equal(outs[1], ref) and torch.equal(outs[0], ref)


def test_mm_fp4_cute_dsl_misaligned_n_raises():
    device = torch.device("cuda")
    if get_compute_capability(device)[0] not in [8, 10]:
        pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.")
    m, n, k = 16, 130, 128  # n % 8 == 2
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    g_in = (448 * 6) / a.float().abs().nan_to_num().max()
    g_w = (448 * 6) / b.float().abs().nan_to_num().max()
    a_fp4, a_s = nvfp4_quantize(
        a, g_in, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    b_fp4, b_s = nvfp4_quantize(
        b, g_w, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    res = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="N % 8 == 0"):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            1.0 / (g_in * g_w),
            torch.bfloat16,
            res,
            block_size=16,
            use_8x4_sf_layout=False,
            backend="cute-dsl",
            use_nvfp4=True,
            skip_check=False,
        )


def _run_cute_dsl_fp4_tactic(m, n, k, fp4_type, tactic):
    """Launch one forced tactic through the cute-dsl FP4 runner; check output."""
    from flashinfer.gemm import gemm_base

    major, minor = get_compute_capability(torch.device("cuda"))
    if major != 10:
        pytest.skip("cute-dsl FP4 GEMM needs SM100/SM103.")
    use_nvfp4 = fp4_type == "nvfp4"
    if use_nvfp4:
        a, b, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    else:
        a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
        b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
        a_fp4, a_s = mxfp4_quantize(a)
        b_fp4, b_s = mxfp4_quantize(b)
        alpha = None
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(1, device="cuda", dtype=torch.uint8)
    runner = gemm_base._cute_dsl_gemm_fp4_runner(  # pyright: ignore[reportPrivateUsage]
        major, minor, True, torch.bfloat16, use_nvfp4
    )
    runner(
        inputs=[
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            alpha,
            torch.bfloat16,
            out,
            16 if use_nvfp4 else 32,
            use_nvfp4,
            workspace,
        ],
        tactic=tactic,
    )
    torch.cuda.synchronize()
    cos_sim = F.cosine_similarity(
        torch.mm(a, b.T).float().reshape(-1), out.float().reshape(-1), dim=0
    )
    assert cos_sim > 0.97


@pytest.mark.parametrize("fp4_type", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("m", [40, 64])
@pytest.mark.parametrize("tile_n", [8, 16, 32])
def test_mm_fp4_cute_dsl_stale_narrow_tile_tactic_falls_back(fp4_type, m, tile_n):
    """A narrow swap-AB tactic tuned for M<=32 must not be replayed at M>32.

    Narrow (< 64) N tiles cover at most 32 kernel-N columns; the runner falls
    back to the untuned selector instead of faulting with
    cudaErrorMisalignedAddress.
    """
    _run_cute_dsl_fp4_tactic(
        m, 256, 2048, fp4_type, ((128, tile_n), (1, 1), True, False, "sm100", None)
    )


@pytest.mark.parametrize("m", [40, 64])
@pytest.mark.parametrize("tile_n", [8, 32])
def test_mm_fp4_cute_dsl_stale_split_k_tactic_falls_back(m, tile_n):
    """A split-K tactic tuned for M<=32 falls back at M>32 instead of raising."""
    _run_cute_dsl_fp4_tactic(
        m, 256, 2048, "nvfp4", ((128, tile_n), (1, 1), True, False, "sm100sk", 2)
    )


@pytest.mark.parametrize("backend", ["cute-dsl", "auto"])
def test_mm_fp4_empty_batch_returns_empty_output(backend):
    """m = 0 returns the empty (0, n) output; the CuTe-DSL kernel used to kill
    the process with SIGFPE."""
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.")
    n, k = 512, 256
    _, _, _, _, b_fp4, b_s, alpha = _nvfp4_operands(1, n, k)
    a_fp4 = torch.empty((0, k // 2), dtype=b_fp4.dtype, device="cuda")
    a_s = torch.empty((0, k // 16), dtype=b_s.dtype, device="cuda")
    res = mm_fp4(
        a_fp4,
        b_fp4.T,
        a_s,
        b_s.T,
        alpha,
        torch.bfloat16,
        None,
        block_size=16,
        backend=backend,
    )
    torch.cuda.synchronize()
    assert res.shape == (0, n) and res.dtype == torch.bfloat16


def _row_window(x):
    """x as the leading columns of a wider buffer (row stride x.shape[1] + 16)."""
    buf = torch.zeros((x.shape[0], x.shape[1] + 16), dtype=torch.uint8, device=x.device)
    buf[:, : x.shape[1]] = x.view(torch.uint8)
    return buf[:, : x.shape[1]].view(x.dtype)


@pytest.mark.parametrize("strided", ["a", "b"])
def test_mm_fp4_cute_dsl_rejects_strided_inputs(strided):
    """A row window of a, or b as the column-major view of a K-window, is
    refused under backend="cute-dsl" and backend="cutlass", which read both as
    compact matrices; backend="auto" serves it with a backend that takes the
    view, or raises when none is available."""
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.")
    m, n, k = 24, 512, 256
    a, b, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    if strided == "a":
        a_fp4 = _row_window(a_fp4)
    else:
        b_fp4 = _row_window(b_fp4)
    args = (a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, None)
    with pytest.raises(ValueError, match=r"contiguous \(M, K\) tensor"):
        mm_fp4(*args, block_size=16, backend="cute-dsl")
    with pytest.raises(ValueError, match=r"contiguous \(M, K\) tensor"):
        mm_fp4(*args, block_size=16, backend="cutlass")
    try:
        res = mm_fp4(*args, block_size=16, backend="auto")
    except BackendSupportedError:
        return  # no backend of this build takes the view (no cuDNN FP4 here)
    cos_sim = F.cosine_similarity(
        torch.mm(a, b.T).reshape(-1).float(), res.reshape(-1).float(), dim=0
    ).item()
    assert cos_sim > 0.97


@pytest.mark.parametrize("strided", ["a", "b"])
def test_mm_fp4_auto_per_token_alpha_rejects_strided_inputs(strided):
    """Only cute-dsl serves a per-token alpha, so backend="auto" has no
    backend for a strided a or b and raises instead of misreading it."""
    _skip_unless_per_token_alpha_gpu()
    m, n, k = 24, 512, 256
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    if strided == "a":
        a_fp4 = _row_window(a_fp4)
    else:
        b_fp4 = _row_window(b_fp4)
    per_token_alpha = alpha.float().reshape(1).repeat(m)
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            per_token_alpha,
            torch.bfloat16,
            None,
            block_size=16,
            backend="auto",
        )


def _skip_unless_per_token_alpha_gpu():
    major, minor = get_compute_capability(torch.device("cuda"))
    if major != 8 and (major, minor) not in [(10, 0), (10, 3)]:
        pytest.skip("per-token alpha needs the cute-dsl FP4 GEMM (SM100/SM103).")


# m is swept in full because the per-row indexing is what varies with it; n and
# k only change the tile schedule, so they are kept to the minimum that still
# exercises both a single- and a multi-tile N.
@pytest.mark.parametrize("m", [4, 17, 48, 128, 257])
@pytest.mark.parametrize("n", [256, 512])
@pytest.mark.parametrize("k", [256])
@pytest.mark.parametrize("res_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["cute-dsl", "auto"])
@pytest.mark.parametrize("auto_tuning", [False, True])
def test_mm_fp4_per_token_alpha(m, n, k, res_dtype, backend, auto_tuning):
    """A per-token alpha must scale each output row by its own dequant scale."""
    _skip_unless_per_token_alpha_gpu()

    torch.manual_seed(0)
    a, b, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    # alpha = 1 / (g_in * g_w) undoes both NVFP4 global encode scales
    # ((448 * 6) / absmax) in a @ b.T; it is what a scalar-alpha call uses.
    scalar_alpha = alpha.float().reshape(1)

    # In production the per-token alpha is the dynamic per-row scale that
    # nvfp4_quantize(..., per_token_activation=True) returns, times the weight
    # scale. Here it is the scalar alpha times a synthetic per-row factor in
    # [0.25, 1.25) that differs on every row, so an epilogue that reads alpha
    # at the wrong coordinate cannot pass.
    row = 0.25 + torch.arange(m, device="cuda", dtype=torch.float32) / m
    per_token_alpha = (scalar_alpha * row).contiguous()

    out = torch.empty([m, n], device="cuda", dtype=res_dtype)
    out_scalar = torch.empty([m, n], device="cuda", dtype=res_dtype)
    with autotune(auto_tuning):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            per_token_alpha,
            res_dtype,
            out,
            block_size=16,
            backend=backend,
            use_nvfp4=True,
            skip_check=False,
        )
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            scalar_alpha,
            res_dtype,
            out_scalar,
            block_size=16,
            backend=backend,
            use_nvfp4=True,
            skip_check=False,
        )

    reference = torch.mm(a, b.T).float() * row[:, None]
    cos_sim = F.cosine_similarity(reference.reshape(-1), out.float().reshape(-1), dim=0)
    assert cos_sim > 0.97

    # Both calls accumulate the same products, so the per-token result must be
    # the scalar-alpha result scaled row by row. Cosine similarity stays high
    # even when the epilogue reads alpha at the wrong coordinate; this does not.
    torch.testing.assert_close(
        out.float(),
        out_scalar.float() * row[:, None],
        rtol=2e-2,
        atol=2e-2 * out_scalar.float().abs().max().item(),
    )


@pytest.mark.parametrize(
    "backend", ["cutlass", "cudnn", "trtllm", "b12x", "cutedsl_low_latency"]
)
def test_mm_fp4_per_token_alpha_rejected_by_other_backends(backend):
    """A backend without a per-row epilogue would apply alpha[0] to every row;
    the implementation must refuse the call instead of running it."""
    if get_compute_capability(torch.device("cuda"))[0] not in [8, 10, 11, 12]:
        pytest.skip("nvfp4_quantize needs SM100+.")
    m, n, k = 16, 256, 256
    torch.manual_seed(0)
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    per_token_alpha = alpha.float().reshape(1).expand(m).contiguous()
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    with pytest.raises(
        (ValueError, BackendSupportedError),
        match="per-token alpha|does not support backend",
    ):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            per_token_alpha,
            torch.bfloat16,
            out,
            block_size=16,
            backend=backend,
            use_nvfp4=True,
            skip_check=False,
        )


def test_mm_fp4_per_token_alpha_auto_misaligned_n_raises():
    """backend="auto" with a per-token alpha must go through the cute-dsl
    requirement function like any other backend: n % 8 != 0 is refused before
    the runner is built (it used to reach the runner and crash with a
    TypeError once no tactic was valid)."""
    if get_compute_capability(torch.device("cuda"))[0] not in [8, 10]:
        pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.")
    m, n, k = 16, 130, 128  # n % 8 == 2
    torch.manual_seed(0)
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    per_token_alpha = alpha.float().reshape(1).expand(m).contiguous()
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            per_token_alpha,
            torch.bfloat16,
            out,
            block_size=16,
            backend="auto",
            use_nvfp4=True,
            skip_check=False,
        )


# The untuned low-M selector routes these shapes through the cluster split-K
# kernel (<= 20 weight tiles with an 8/16-wide token tile -> 4 K slices; long K
# -> 2 slices). Its epilogue applies the per-token alpha after the FP32
# cluster reduction, so the row scaling must be exact here too, and the
# result must still track the unquantised product.
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 1536, 4096),
        (8, 2048, 8192),
        (16, 1024, 4096),
        (17, 7168, 16384),
        (32, 4096, 16384),
        # 17 <= M <= 32 with few weight tiles: 8-wide token tile over several
        # N tiles (SFB sub-tile addressing), two K slices.
        (17, 1536, 7168),
        (32, 2112, 7168),
        (24, 2048, 4096),
    ],
)
@pytest.mark.parametrize("res_dtype", [torch.bfloat16, torch.float16])
def test_mm_fp4_per_token_alpha_splitk(m, n, k, res_dtype):
    _skip_unless_per_token_alpha_gpu()
    if get_compute_capability(torch.device("cuda"))[0] == 8:
        pytest.skip("The cluster split-K kernel is SM100/SM103 only.")
    from flashinfer.gemm.gemm_base import _select_sm100_mm_fp4_splitk_tactic
    from flashinfer.utils import get_device_sm_count

    sm_count = get_device_sm_count(torch.device("cuda"))
    tactic = _select_sm100_mm_fp4_splitk_tactic(m, n, k, sm_count, True)
    assert tactic is not None, "shape must exercise the split-K kernel"

    torch.manual_seed(0)
    a, b, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    scalar_alpha = alpha.float().reshape(1)
    row = 0.25 + torch.arange(m, device="cuda", dtype=torch.float32) / m
    per_token_alpha = (scalar_alpha * row).contiguous()

    out = torch.empty([m, n], device="cuda", dtype=res_dtype)
    out_scalar = torch.empty([m, n], device="cuda", dtype=res_dtype)
    for alpha_arg, dst in ((per_token_alpha, out), (scalar_alpha, out_scalar)):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            alpha_arg,
            res_dtype,
            dst,
            block_size=16,
            backend="cute-dsl",
            use_nvfp4=True,
            skip_check=False,
        )

    reference = torch.mm(a, b.T).float() * row[:, None]
    cos_sim = F.cosine_similarity(reference.reshape(-1), out.float().reshape(-1), dim=0)
    assert cos_sim > 0.97
    torch.testing.assert_close(
        out.float(),
        out_scalar.float() * row[:, None],
        rtol=2e-2,
        atol=2e-2 * out_scalar.float().abs().max().item(),
    )

    # The split-K sum must match the single-CTA persistent kernel (cutlass
    # backend as an independent reference) within the FP4 GEMM tolerance.
    out_ref = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    mm_fp4(
        a_fp4,
        b_fp4.T,
        a_s,
        b_s.T,
        scalar_alpha,
        torch.bfloat16,
        out_ref,
        block_size=16,
        backend="cutlass",
        use_nvfp4=True,
        skip_check=False,
    )
    torch.testing.assert_close(
        out_scalar.float(), out_ref.float(), rtol=1e-2, atol=1e-2
    )


# Narrow token tiles over a weight grid of about a wave or more (>= 128
# tiles) take the K tile 512 persistent variant (8 MMA K instructions per stage); same accumulation
# order, so the per-token result must match the scalar path row by row and the
# cutlass backend within the FP4 tolerance.
@pytest.mark.parametrize(
    "m,n,k",
    [
        (8, 18432, 7168),
        (17, 28672, 8192),
        (32, 18432, 7168),
    ],
)
@pytest.mark.parametrize("res_dtype", [torch.bfloat16, torch.float16])
def test_mm_fp4_per_token_alpha_deep_k(m, n, k, res_dtype):
    _skip_unless_per_token_alpha_gpu()
    from flashinfer.gemm.gemm_base import (
        _SM100_DEEP_K_INST,
        _select_sm100_mm_fp4_splitk_tactic,
    )
    from flashinfer.utils import get_device_sm_count

    sm_count = get_device_sm_count(torch.device("cuda"))
    tactic = _select_sm100_mm_fp4_splitk_tactic(m, n, k, sm_count, True)
    assert tactic is not None and tactic[4] == "sm100", tactic
    assert tactic[5] == _SM100_DEEP_K_INST and tactic[0][1] <= 32, tactic

    _check_per_token_alpha_untuned(m, n, k, res_dtype)


def _check_per_token_alpha_untuned(m, n, k, res_dtype):
    """Per-token alpha through the untuned selector: per-token == scalar x row,
    scalar == cutlass backend within the FP4 GEMM tolerance."""
    torch.manual_seed(0)
    a, b, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    scalar_alpha = alpha.float().reshape(1)
    row = 0.25 + torch.arange(m, device="cuda", dtype=torch.float32) / m
    per_token_alpha = (scalar_alpha * row).contiguous()

    out = torch.empty([m, n], device="cuda", dtype=res_dtype)
    out_scalar = torch.empty([m, n], device="cuda", dtype=res_dtype)
    for alpha_arg, dst in ((per_token_alpha, out), (scalar_alpha, out_scalar)):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            alpha_arg,
            res_dtype,
            dst,
            block_size=16,
            backend="cute-dsl",
            use_nvfp4=True,
            skip_check=False,
        )
    torch.testing.assert_close(
        out.float(),
        out_scalar.float() * row[:, None],
        rtol=2e-2,
        atol=2e-2 * out_scalar.float().abs().max().item(),
    )

    out_ref = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    mm_fp4(
        a_fp4,
        b_fp4.T,
        a_s,
        b_s.T,
        scalar_alpha,
        torch.bfloat16,
        out_ref,
        block_size=16,
        backend="cutlass",
        use_nvfp4=True,
        skip_check=False,
    )
    torch.testing.assert_close(
        out_scalar.float(), out_ref.float(), rtol=1e-2, atol=1e-2
    )


# SM103-only low-M rule (8192 <= K < 16384, <= sm_count/2 weight tiles): TMA
# prefetch for 17 <= M <= 32. On other SMs (and for M <= 16) the same shapes
# take the default persistent tactic; either way the result is checked.
@pytest.mark.parametrize(
    "m,n,k",
    [
        (8, 8192, 8192),
        (17, 8192, 8192),
        (32, 8192, 8192),
    ],
)
@pytest.mark.parametrize("res_dtype", [torch.bfloat16, torch.float16])
def test_mm_fp4_per_token_alpha_low_m_untuned(m, n, k, res_dtype):
    _skip_unless_per_token_alpha_gpu()
    _check_per_token_alpha_untuned(m, n, k, res_dtype)


def _quantized_fp4_operands(m, n, k, use_nvfp4):
    major, minor = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported("cudnn", major * 10 + minor):
        pytest.skip(f"cudnn fp4 backend unsupported on SM{major}{minor}")
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    if use_nvfp4:
        one = torch.tensor(1.0, device="cuda")
        a_fp4, a_sf = nvfp4_quantize(a, one, sfLayout=SfLayout.layout_128x4)
        b_fp4, b_sf = nvfp4_quantize(b, one, sfLayout=SfLayout.layout_128x4)
    else:
        a_fp4, a_sf = mxfp4_quantize(a)
        b_fp4, b_sf = mxfp4_quantize(b)
    return a_fp4, a_sf, b_fp4, b_sf


def _expect_cudnn_scale_error(
    m, n, k, use_nvfp4, make_b_scale, match, make_a_scale=lambda a_sf: a_sf
):
    a_fp4, a_sf, b_fp4, b_sf = _quantized_fp4_operands(m, n, k, use_nvfp4)
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)

    def run(a_descale, b_descale):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_descale,
            b_descale,
            None,
            torch.bfloat16,
            out,
            block_size=16 if use_nvfp4 else 32,
            backend="cudnn",
            use_nvfp4=use_nvfp4,
        )

    # The documented scales first, so the skips below fire only when cuDNN FP4
    # cannot run here, never on the error under test.
    try:
        run(a_sf, b_sf.T)
    except (BackendSupportedError, LibraryError) as e:
        pytest.skip(f"cudnn fp4 backend unavailable here: {e}")
    except RuntimeError as e:
        # _check_cudnn_fp4_availability raises RuntimeError when cuDNN or its FP4
        # support is missing; any other RuntimeError is a real failure.
        if "FP4 requires" in str(e) or "cuDNN is not available" in str(e):
            pytest.skip(f"cudnn fp4 backend unavailable here: {e}")
        raise
    with pytest.raises(ValueError, match=match):
        run(make_a_scale(a_sf), make_b_scale(b_sf))


# Regression anchors: the cuDNN path derives its block-scale descriptors from the
# scale tensors' shapes and reads their bytes in the order fp4 quantization writes.
# A B scale tensor in the quantizer's (n, k // block_size) orientation (not
# transposed) used to reach cuDNN unchecked: silently wrong results for n != m (as at
# the first test's shape), and an illegal-instruction fault for MXFP4 at
# m = n = 128, k = 64. A contiguous copy of the transpose has the right shape but
# the wrong byte order and gave wrong results (NaN at 128 x 256 x 512 for MXFP4).
@pytest.mark.parametrize("use_nvfp4", [False, True])
def test_mm_fp4_cudnn_rejects_untransposed_b_descale(use_nvfp4):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    _expect_cudnn_scale_error(
        128, 256, 64, use_nvfp4, lambda b_sf: b_sf, "pass its transpose"
    )


@pytest.mark.parametrize("use_nvfp4", [False, True])
def test_mm_fp4_cudnn_rejects_contiguous_copy_of_b_descale_transpose(use_nvfp4):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    _expect_cudnn_scale_error(
        128,
        256,
        512,
        use_nvfp4,
        lambda b_sf: b_sf.T.contiguous(),
        "transposed view of those scales",
    )


@pytest.mark.parametrize("use_nvfp4", [False, True])
def test_mm_fp4_cudnn_rejects_untransposed_b_descale_square(use_nvfp4):
    # k // block_size and n both pad to 128, so the shapes of the two orientations
    # agree and only the stride tells them apart.
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    block_size = 16 if use_nvfp4 else 32
    _expect_cudnn_scale_error(
        128,
        128,
        128 * block_size,
        use_nvfp4,
        lambda b_sf: b_sf,
        "transposed view of those scales",
    )


@pytest.mark.parametrize("use_nvfp4", [False, True])
def test_mm_fp4_cudnn_rejects_relaid_out_a_descale(use_nvfp4):
    # Right shape, storage re-ordered: a copy of the transpose viewed back.
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    _expect_cudnn_scale_error(
        128,
        256,
        512,
        use_nvfp4,
        lambda b_sf: b_sf.T,
        "not a re-laid-out copy",
        make_a_scale=lambda a_sf: a_sf.T.contiguous().T,
    )


@pytest.mark.parametrize(
    "make_a_scale, make_b_scale",
    [
        (lambda a_sf: a_sf, lambda b_sf: b_sf.T.contiguous().unsqueeze(0)),
        (lambda a_sf: a_sf.T.contiguous().T.unsqueeze(0), lambda b_sf: b_sf.T),
    ],
    ids=["b_copy", "a_copy"],
)
@pytest.mark.parametrize("use_nvfp4", [False, True])
def test_mm_fp4_cudnn_rejects_batch_of_one_scale_copy(
    use_nvfp4, make_a_scale, make_b_scale
):
    """A 3-D scale tensor with a batch of one is checked as its 2-D matrix."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    _expect_cudnn_scale_error(
        128,
        256,
        512,
        use_nvfp4,
        make_b_scale=make_b_scale,
        match="byte order",
        make_a_scale=make_a_scale,
    )


@pytest.mark.parametrize(
    "make_a_scale, make_b_scale",
    [
        (lambda a_sf: a_sf.unsqueeze(0), lambda b_sf: b_sf.T),
        (lambda a_sf: a_sf, lambda b_sf: b_sf.T.unsqueeze(0)),
    ],
    ids=["a_batch_of_one", "b_batch_of_one"],
)
@pytest.mark.parametrize("use_nvfp4", [False, True])
def test_mm_fp4_cudnn_keeps_batch_of_one_scale_views(
    use_nvfp4, make_a_scale, make_b_scale
):
    """A batch-of-one view of the quantizer's scales passes the cuDNN check as
    its 2-D matrix, and cuDNN gives the documented result for it."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    m, n, k = 128, 256, 512
    a_fp4, a_sf, b_fp4, b_sf = _quantized_fp4_operands(m, n, k, use_nvfp4)

    def run(a_descale, b_descale):
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_descale,
            b_descale,
            None,
            torch.bfloat16,
            out,
            block_size=16 if use_nvfp4 else 32,
            backend="cudnn",
            use_nvfp4=use_nvfp4,
        )
        return out

    # Skip only where cuDNN FP4 cannot run (the GPU and cuDNN version checks of
    # _test_mm_fp4), so any other failure of the documented call fails the test.
    capability = get_compute_capability(torch.device(device="cuda"))
    if not mm_fp4.is_backend_supported("cudnn", capability[0] * 10 + capability[1]):
        pytest.skip("cudnn fp4 backend is not supported on this GPU")
    try:
        reference = run(a_sf, b_sf.T)
    except LibraryError as e:
        if str(e) == CUDNN_FP4_MXFP4_SM120_CUDNN_VERSION_ERROR:
            pytest.skip(str(e))
        raise
    except RuntimeError as e:
        if "FP4 requires" in str(e) or "cuDNN is not available" in str(e):
            pytest.skip(f"cudnn fp4 backend unavailable here: {e}")
        raise
    assert torch.equal(run(make_a_scale(a_sf), make_b_scale(b_sf)), reference)


@pytest.mark.parametrize("use_nvfp4", [False, True])
def test_mm_fp4_cudnn_auto_declines_untransposed_b_descale(use_nvfp4):
    # With backend="auto" the cuDNN requirement returns False for a scale tensor
    # the check rejects, so auto dispatch moves on to another backend instead of
    # raising. backend="cudnn" first tells cuDNN FP4 unavailability (a library
    # error, skipped) apart from a rejected layout, so the documented scales must
    # then be accepted.
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    m, n, k = 128, 256, 64
    a_fp4, a_sf, b_fp4, b_sf = _quantized_fp4_operands(m, n, k, use_nvfp4)
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)

    def accepted(b_scale, backend="auto"):
        return _cudnn_gemm_fp4_requirement(
            a_fp4,
            b_fp4.T,
            a_sf,
            b_scale,
            None,
            torch.bfloat16,
            out,
            block_size=16 if use_nvfp4 else 32,
            backend=backend,
            use_nvfp4=use_nvfp4,
        )

    try:
        accepted(b_sf.T, backend="cudnn")
    except (BackendSupportedError, LibraryError) as e:
        pytest.skip(f"cudnn fp4 backend unavailable here: {e}")
    except RuntimeError as e:
        if "FP4 requires" in str(e) or "cuDNN is not available" in str(e):
            pytest.skip(f"cudnn fp4 backend unavailable here: {e}")
        raise
    assert accepted(b_sf.T) is True
    assert accepted(b_sf) is False


def test_mm_fp4_auto_rejects_untransposed_b_descale_sm100_sm103():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100 or SM103 CUTLASS FP4 GEMM")

    torch.manual_seed(42)
    a_fp4, a_sf, b_fp4, b_sf = _quantized_fp4_operands(128, 256, 512, use_nvfp4=True)
    alpha = torch.ones(1, device="cuda", dtype=torch.float32)

    def run(backend, b_descale):
        return mm_fp4(a_fp4, b_fp4.T, a_sf, b_descale, alpha=alpha, backend=backend)

    reference = run("cutlass", b_sf.T)
    torch.testing.assert_close(run("auto", b_sf.T), reference, atol=0.02, rtol=0.02)
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        run("auto", b_sf)
    with pytest.raises(
        ValueError, match=r"requires contiguous a_descale and b_descale\.T"
    ):
        run("cutlass", b_sf)


# The CUTLASS, b12x and TRT-LLM backends, and CuTe DSL on SM100, read the block-scale
# bytes as given (the SM12x CuTe DSL path checks shape and stride itself). A
# transposed copy of the A or B scales holds the same values in a different byte order
# and used to give wrong results silently on some architecture; it now raises
# ValueError. Views over the quantizer's bytes, and reshapes to shapes a copy cannot
# have, keep their behaviour.
_BYTE_ORDER_BACKENDS = [
    ("cutlass", "nvfp4"),
    ("b12x", "nvfp4"),
    ("b12x", "mxfp4"),
    ("trtllm", "nvfp4"),
    ("cute-dsl", "nvfp4"),
    ("cute-dsl", "mxfp4"),
    ("cutedsl_low_latency", "nvfp4"),
    ("cutedsl_low_latency", "mxfp4"),
]

# (a_descale, b_descale) built from the quantizer outputs a_sf and b_sf
_BLOCK_SCALE_VIEWS = {
    "untransposed_b": lambda a_sf, b_sf: (a_sf, b_sf),
    "a_transposed_view": lambda a_sf, b_sf: (a_sf.T, b_sf.T),
    "a_reshaped_to_one_row": lambda a_sf, b_sf: (a_sf.reshape(1, -1), b_sf.T),
    "b_reshaped_to_one_row": lambda a_sf, b_sf: (a_sf, b_sf.reshape(1, -1)),
    "a_batch_of_one": lambda a_sf, b_sf: (a_sf.unsqueeze(0), b_sf.T),
    "b_batch_of_one": lambda a_sf, b_sf: (a_sf, b_sf.T.unsqueeze(0)),
    "a_middle_size_one": lambda a_sf, b_sf: (a_sf.unsqueeze(1), b_sf.T),
    "b_middle_size_one": lambda a_sf, b_sf: (a_sf, b_sf.T.unsqueeze(1)),
}
_BLOCK_SCALE_TRANSPOSED_COPIES = {
    "b_contiguous_transpose": lambda a_sf, b_sf: (a_sf, b_sf.T.contiguous()),
    "b_contiguous_transpose_transposed_back": lambda a_sf, b_sf: (
        a_sf,
        b_sf.T.contiguous().T,
    ),
    "a_contiguous_transpose_transposed_back": lambda a_sf, b_sf: (
        a_sf.T.contiguous().T,
        b_sf.T,
    ),
    "a_contiguous_transpose": lambda a_sf, b_sf: (a_sf.T.contiguous(), b_sf.T),
    # a batch of one is checked as its matrix
    "a_contiguous_transpose_batch_of_one": lambda a_sf, b_sf: (
        a_sf.T.contiguous().unsqueeze(0),
        b_sf.T,
    ),
    "b_contiguous_transpose_batch_of_one": lambda a_sf, b_sf: (
        a_sf,
        b_sf.T.contiguous().unsqueeze(0),
    ),
    "b_contiguous_transpose_transposed_back_batch_of_one": lambda a_sf, b_sf: (
        a_sf,
        b_sf.T.contiguous().T.unsqueeze(0),
    ),
    # and so is a size-1 dimension elsewhere
    "a_contiguous_transpose_middle_size_one": lambda a_sf, b_sf: (
        a_sf.T.contiguous().unsqueeze(1),
        b_sf.T,
    ),
    "b_contiguous_transpose_middle_size_one": lambda a_sf, b_sf: (
        a_sf,
        b_sf.T.contiguous().unsqueeze(1),
    ),
    # B is checked even when A's scales are passed flattened
    "b_contiguous_transpose_with_flat_a": lambda a_sf, b_sf: (
        a_sf.reshape(-1),
        b_sf.T.contiguous(),
    ),
}


def _byte_order_case(backend, fp4_type):
    """Skip where the backend cannot run; else quantize A and B and return the inputs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    cc = get_compute_capability(torch.device("cuda"))
    sm12x = cc[0] == 12
    if not mm_fp4.is_backend_supported(backend, cc[0] * 10 + cc[1]):
        pytest.skip(f"{backend} FP4 GEMM is not supported on this GPU.")
    if backend == "cute-dsl" and sm12x and fp4_type == "mxfp4":
        pytest.skip("The SM12x CuTe DSL path takes NVFP4 only.")
    if (
        backend == "cute-dsl"
        and sm12x
        and not version_at_least(torch.version.cuda, "13.0")
    ):
        pytest.skip("The SM12x CuTe DSL path requires CUDA 13+.")
    # b12x runs on CuTe DSL too
    if (
        backend in ("cute-dsl", "cutedsl_low_latency", "b12x")
        and not is_cute_dsl_available()
    ):
        pytest.skip("Please `pip install nvidia-cutlass-dsl`")
    if backend in (
        "cute-dsl",
        "cutedsl_low_latency",
        "b12x",
    ) and not is_cute_dsl_arch_supported(*cc):
        pytest.skip(f"the installed CuTe DSL cannot target SM{cc[0]}{cc[1]}")
    min_cuda = "12.9" if fp4_type == "nvfp4" else "13.0"
    if backend == "b12x" and get_cuda_version() < Version(min_cuda):
        pytest.skip(f"b12x {fp4_type} FP4 GEMM requires CUDA {min_cuda}+.")
    m, n, k = (8 if backend == "cutedsl_low_latency" else 128), 256, 512
    use_nvfp4 = fp4_type == "nvfp4"
    torch.manual_seed(0)
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    if use_nvfp4:
        ga = (448 * 6) / a.float().abs().nan_to_num().max()
        gb = (448 * 6) / b.float().abs().nan_to_num().max()
        a_fp4, a_sf = nvfp4_quantize(a, ga)
        # the TRT-LLM backend takes B shuffled, as in _test_mm_fp4
        b_fp4, b_sf = nvfp4_quantize(b, gb, do_shuffle=backend == "trtllm")
        alpha = 1.0 / (ga * gb)
    else:
        (a_fp4, a_sf), (b_fp4, b_sf), alpha = mxfp4_quantize(a), mxfp4_quantize(b), None
    return dict(
        a_fp4=a_fp4,
        b_fp4=b_fp4,
        a_sf=a_sf,
        b_sf=b_sf,
        alpha=alpha,
        m=m,
        n=n,
        block_size=16 if use_nvfp4 else 32,
        use_nvfp4=use_nvfp4,
        sm12x=sm12x,
    )


def _run_byte_order_case(case, backend, a_descale, b_descale):
    out = torch.empty([case["m"], case["n"]], device="cuda", dtype=torch.bfloat16)
    mm_fp4(
        case["a_fp4"],
        case["b_fp4"].T,
        a_descale,
        b_descale,
        case["alpha"],
        torch.bfloat16,
        out,
        block_size=case["block_size"],
        backend=backend,
        use_nvfp4=case["use_nvfp4"],
        skip_check=False,
    )
    return out


@pytest.mark.parametrize("form", list(_BLOCK_SCALE_VIEWS))
@pytest.mark.parametrize("backend, fp4_type", _BYTE_ORDER_BACKENDS)
def test_mm_fp4_keeps_block_scale_views(backend, fp4_type, form):
    """A view over the quantizer's bytes gives the documented result, or the
    backend's own error where it already refused it (the SM10x/SM11x CUTLASS
    contiguity check or the SM12x CuTe DSL check), never the transposed-copy or
    storage error."""
    case = _byte_order_case(backend, fp4_type)
    reference = _run_byte_order_case(case, backend, case["a_sf"], case["b_sf"].T)
    a_descale, b_descale = _BLOCK_SCALE_VIEWS[form](case["a_sf"], case["b_sf"])
    try:
        out = _run_byte_order_case(case, backend, a_descale, b_descale)
    except (RuntimeError, ValueError) as err:
        assert "the layout a transposed copy of the scales has" not in str(err)
        # a view of the full quantizer storage must never trip the storage check
        assert "would read past the tensor's end" not in str(err)
    else:
        assert torch.equal(out, reference)


@pytest.mark.parametrize("form", list(_BLOCK_SCALE_TRANSPOSED_COPIES))
@pytest.mark.parametrize("backend, fp4_type", _BYTE_ORDER_BACKENDS)
def test_mm_fp4_rejects_transposed_block_scale_copy(backend, fp4_type, form):
    case = _byte_order_case(backend, fp4_type)
    a_descale, b_descale = _BLOCK_SCALE_TRANSPOSED_COPIES[form](
        case["a_sf"], case["b_sf"]
    )
    # the SM12x CuTe DSL path refuses them with its own check first
    own_check = backend == "cute-dsl" and case["sm12x"]
    with pytest.raises(
        ValueError,
        match=None if own_check else "the layout a transposed copy of the scales has",
    ):
        _run_byte_order_case(case, backend, a_descale, b_descale)


@pytest.mark.parametrize("backend, fp4_type", _BYTE_ORDER_BACKENDS)
def test_mm_fp4_auto_declines_transposed_block_scale_copy(backend, fp4_type):
    """With backend="auto" the requirement check returns False instead of raising,
    so a transposed copy takes the backend out of the candidates."""
    case = _byte_order_case(backend, fp4_type)
    if backend == "cute-dsl" and case["sm12x"]:
        pytest.skip("The SM12x CuTe DSL path is never selected by auto.")
    requirement = {
        "cutlass": _cutlass_gemm_fp4_requirement,
        "b12x": _b12x_gemm_fp4_requirement,
        "trtllm": _trtllm_gemm_fp4_requirement,
        "cute-dsl": _cute_dsl_gemm_fp4_requirement,
        "cutedsl_low_latency": _cutedsl_low_latency_gemm_fp4_requirement,
    }[backend]

    def accepts(b_descale):
        return requirement(
            case["a_fp4"],
            case["b_fp4"].T,
            case["a_sf"],
            b_descale,
            case["alpha"],
            block_size=case["block_size"],
            backend="auto",
            use_nvfp4=case["use_nvfp4"],
        )

    # the same call with the documented B scales is accepted, so the False
    # below comes from the copy alone
    assert accepts(case["b_sf"].T) is True
    assert accepts(case["b_sf"].T.contiguous()) is False


_SHORT_BLOCK_SCALES = {
    # a copy of the quantizer output without its last row. It is one row short of
    # what the layout reads. clone() is needed because a view of the full output
    # would pass the storage check.
    "a_one_row_short": lambda a_sf, b_sf: (a_sf[:-1].clone(), b_sf.T),
    "b_one_row_short": lambda a_sf, b_sf: (a_sf, b_sf[:-1].clone().T),
}


def test_mm_fp4_helper_rejects_scales_shorter_than_the_layout():
    """The test covers short A scales at m = 8 and k = 512. A linear A scale tensor
    is a plain row-major (8, 32) array of 8 x 32 = 256 bytes. An 8x4-layout A
    tensor is also 256 bytes. The 128x4 layout reads 128 x 32 = 4096 bytes, so a
    128x4 backend would read past the end of either 256-byte tensor. TRT-LLM's
    8x4 A layout reads 8 x 32 = 256 bytes, so the same bytes are enough there.
    The test also covers short B scales, the 8x4 row padding at m = 9, and a
    short 3-D tensor."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    m, n, k = 8, 256, 512
    a = torch.empty([m, k // 2], dtype=torch.uint8, device="cuda")
    b = torch.empty([k // 2, n], dtype=torch.uint8, device="cuda")
    linear_a = torch.empty([m, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    full_b = torch.empty([n, k // 16], dtype=torch.float8_e4m3fn, device="cuda").T
    problem = _fp4_scale_byte_order_problem(a, b, linear_a, full_b, 16)
    assert problem is not None and "a_descale has 256 bytes" in problem
    assert "reads 4096 (128 padded rows of 32 scales" in problem
    assert (
        _fp4_scale_byte_order_problem(a, b, linear_a, full_b, 16, a_is_128x4=False)
        is None
    )
    full_a = torch.empty([128, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    assert _fp4_scale_byte_order_problem(a, b, full_a, full_b, 16) is None
    # B: linear scales at n = 256 already have the padded 128x4 size and pass the
    # storage check.
    # At n = 8 they hold 8 x 32 = 256 bytes. The layout reads 4096 bytes.
    linear_b = torch.empty([n, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    assert _fp4_scale_byte_order_problem(a, b, full_a, linear_b.T, 16) is None
    b_short = torch.empty([k // 2, 8], dtype=torch.uint8, device="cuda")
    linear_b_short = torch.empty([8, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    problem = _fp4_scale_byte_order_problem(a, b_short, full_a, linear_b_short.T, 16)
    assert problem is not None and "b_descale has 256 bytes" in problem
    assert (
        "reads 4096 (128 padded rows of 32 scales" in problem
        and "linear (8, 32) array" in problem
    )
    # 8x4 pads rows to a multiple of 8. At m = 9 a (9, 32) tensor is 9 x 32 = 288
    # bytes. The layout reads 16 x 32 = 512 bytes. A (16, 32) tensor is enough.
    a9 = torch.empty([9, k // 2], dtype=torch.uint8, device="cuda")
    scales_9 = torch.empty([9, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    problem = _fp4_scale_byte_order_problem(
        a9, b, scales_9, full_b, 16, a_is_128x4=False
    )
    assert problem is not None and "a_descale has 288 bytes" in problem
    assert "8x4 block-scale layout for this call reads 512 (16 padded rows" in problem
    assert "is_sf_8x4_layout=True" in problem
    scales_16 = torch.empty([16, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    assert (
        _fp4_scale_byte_order_problem(a9, b, scales_16, full_b, 16, a_is_128x4=False)
        is None
    )
    # the storage check does not look at the rank: a short 3-D tensor is rejected too
    a128 = torch.empty([128, k // 2], dtype=torch.uint8, device="cuda")
    short_3d = torch.empty([1, 8, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    problem = _fp4_scale_byte_order_problem(a128, b, short_3d, full_b, 16)
    assert problem is not None and "a_descale has 256 bytes" in problem
    # A slice that drops the first row moves the pointer 32 bytes on, leaving
    # 4096 - 32 = 4064 bytes, and fails the byte count.
    problem = _fp4_short_scale_problem(a, b, full_a[1:], full_b, 16)
    assert problem is not None and "a_descale has 4064 bytes" in problem
    b_rows = torch.empty([n, k // 16], dtype=torch.float8_e4m3fn, device="cuda")
    problem = _fp4_short_scale_problem(a, b, full_a, b_rows[1:].T, 16)
    assert problem is not None and "b_descale has 8160 bytes" in problem
    # Only the byte count is checked. A slice that drops the last row keeps all
    # the bytes behind the data pointer. A linear (120, 32) array on a buffer of
    # 128 rows has all 128 x 32 = 4096 bytes too. All three below pass the byte
    # check of _fp4_short_scale_problem.
    assert _fp4_short_scale_problem(a, b, full_a[:-1], full_b, 16) is None
    assert _fp4_short_scale_problem(a, b, full_a, b_rows[:-1].T, 16) is None
    a120 = torch.empty([120, k // 2], dtype=torch.uint8, device="cuda")
    linear_120 = torch.empty([128, k // 16], dtype=torch.float8_e4m3fn, device="cuda")[
        :120
    ]
    assert _fp4_short_scale_problem(a120, b, linear_120, full_b, 16) is None
    # An empty view counts as no bytes, whatever storage is behind it.
    problem = _fp4_short_scale_problem(a, b, full_a[:0], full_b, 16)
    assert problem is not None and "a_descale has 0 bytes" in problem


@pytest.mark.parametrize("form", list(_SHORT_BLOCK_SCALES))
@pytest.mark.parametrize("backend, fp4_type", _BYTE_ORDER_BACKENDS)
def test_mm_fp4_rejects_short_block_scales(backend, fp4_type, form):
    case = _byte_order_case(backend, fp4_type)
    a_descale, b_descale = _SHORT_BLOCK_SCALES[form](case["a_sf"], case["b_sf"])
    own_check = backend == "cute-dsl" and case["sm12x"]
    with pytest.raises(
        ValueError, match=None if own_check else "would read past the tensor's end"
    ):
        _run_byte_order_case(case, backend, a_descale, b_descale)
    requirement = {
        "cutlass": _cutlass_gemm_fp4_requirement,
        "b12x": _b12x_gemm_fp4_requirement,
        "trtllm": _trtllm_gemm_fp4_requirement,
        "cute-dsl": _cute_dsl_gemm_fp4_requirement,
        "cutedsl_low_latency": _cutedsl_low_latency_gemm_fp4_requirement,
    }[backend]
    if not own_check:

        def accepts(a_scales, b_scales):
            return requirement(
                case["a_fp4"],
                case["b_fp4"].T,
                a_scales,
                b_scales,
                case["alpha"],
                block_size=case["block_size"],
                backend="auto",
                use_nvfp4=case["use_nvfp4"],
            )

        # the documented scales are accepted, so the False comes from the short tensor
        assert accepts(case["a_sf"], case["b_sf"].T) is True
        assert accepts(a_descale, b_descale) is False


def test_mm_fp4_cudnn_rejects_short_3d_block_scales():
    """cuDNN reads a short 3-D scale tensor past its end and returns wrong values
    with no error. _fp4_short_scale_problem, the storage check, rejects the tensor
    first."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    _expect_cudnn_scale_error(
        128,
        256,
        512,
        True,
        make_b_scale=lambda b_sf: b_sf.T,
        match="would read past the tensor's end",
        make_a_scale=lambda a_sf: a_sf[:8].clone().reshape(1, 8, a_sf.shape[1]),
    )


def test_mm_fp4_cudnn_rejects_short_2d_block_scales():
    """The cuDNN path end to end with a 2-D A scale tensor one row short of the
    128x4 layout: the storage check rejects it before the shape check."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    _expect_cudnn_scale_error(
        128,
        256,
        512,
        True,
        make_b_scale=lambda b_sf: b_sf.T,
        match="would read past the tensor's end",
        make_a_scale=lambda a_sf: a_sf[:-1].clone(),
    )


def test_mm_fp4_auto_declines_short_3d_block_scales():
    """In auto mode every requirement check declines the short 3-D tensor, cuDNN's
    included. The call raises instead of running a backend past the tensor's end."""
    case = _byte_order_case("cutlass", "nvfp4")
    # auto finds a backend for the documented scales
    _run_byte_order_case(case, "auto", case["a_sf"], case["b_sf"].T)
    a_short_3d = case["a_sf"][:8].clone().reshape(1, 8, case["a_sf"].shape[1])
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        _run_byte_order_case(case, "auto", a_short_3d, case["b_sf"].T)


def test_mm_fp4_auto_raises_on_short_block_scales():
    """The 2-D tensor one row short, in auto mode, end to end: no backend accepts
    it and the call raises."""
    case = _byte_order_case("cutlass", "nvfp4")
    # auto finds a backend for the documented scales
    _run_byte_order_case(case, "auto", case["a_sf"], case["b_sf"].T)
    a_short = case["a_sf"][:-1].clone()
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        _run_byte_order_case(case, "auto", a_short, case["b_sf"].T)


def test_mm_fp4_auto_raises_on_linear_scales():
    """Auto mode raises on nvfp4_quantize's A scales in the linear layout
    (SfLayout.layout_linear) at m = 120. No wrong result is returned, because no
    backend accepts these scales."""
    # The same skips as the other auto-mode tests: CUDA, and a GPU and library
    # where the quantizer and an FP4 backend run.
    _byte_order_case("cutlass", "nvfp4")
    m, n, k = 120, 256, 512
    one = torch.tensor(1.0, device="cuda")
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    a_fp4, a_sf = nvfp4_quantize(a, one, sfLayout=SfLayout.layout_128x4)
    b_fp4, b_sf = nvfp4_quantize(b, one, sfLayout=SfLayout.layout_128x4)
    _, a_linear = nvfp4_quantize(a, one, sfLayout=SfLayout.layout_linear)
    assert tuple(a_linear.shape) == (120, 32)
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)

    def run(a_descale):
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_descale,
            b_sf.T,
            one,
            torch.bfloat16,
            out,
            block_size=16,
            backend="auto",
            use_nvfp4=True,
        )

    # auto finds a backend for the 128x4 scales of the same A
    run(a_sf)
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        run(a_linear)


@pytest.mark.parametrize("backend, fp4_type", _BYTE_ORDER_BACKENDS)
def test_mm_fp4_keeps_block_scales_at_a_storage_offset(backend, fp4_type):
    """The storage check _fp4_short_scale_problem counts bytes from the data
    pointer to the end of the storage. The quantizer's bytes placed after a
    256-element (256-byte) prefix in a larger buffer therefore pass the check.
    The result matches the unmodified scales."""
    case = _byte_order_case(backend, fp4_type)
    reference = _run_byte_order_case(case, backend, case["a_sf"], case["b_sf"].T)
    a_sf = case["a_sf"]
    buffer = torch.empty(a_sf.numel() + 256, dtype=a_sf.dtype, device=a_sf.device)
    buffer[256:].copy_(a_sf.reshape(-1))
    a_descale = buffer[256:].view(a_sf.shape)
    assert a_descale.storage_offset() == 256
    out = _run_byte_order_case(case, backend, a_descale, case["b_sf"].T)
    assert torch.equal(out, reference)


def test_mm_fp4_trtllm_8x4_rejects_transposed_b_scale_copy():
    """With A's scales in the 8x4 layout, B's are still 128x4 and read raw, so a
    transposed copy of them raises ValueError too."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    cc = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported("trtllm", cc[0] * 10 + cc[1]):
        pytest.skip("trtllm FP4 GEMM is not supported on this GPU.")
    m, n, k = 128, 256, 512
    torch.manual_seed(0)
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    ga = (448 * 6) / a.float().abs().nan_to_num().max()
    gb = (448 * 6) / b.float().abs().nan_to_num().max()
    a_fp4, a_sf = nvfp4_quantize(a, ga, sfLayout=SfLayout.layout_8x4, do_shuffle=False)
    b_fp4, b_sf = nvfp4_quantize(b, gb, sfLayout=SfLayout.layout_128x4, do_shuffle=True)

    def run(b_descale):
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        mm_fp4(
            a_fp4,
            b_fp4.T,
            a_sf,
            b_descale,
            1.0 / (ga * gb),
            torch.bfloat16,
            out,
            block_size=16,
            use_8x4_sf_layout=True,
            backend="trtllm",
            skip_check=False,
        )
        return out

    run(b_sf.T)
    for b_descale in (b_sf.T.contiguous(), b_sf.T.contiguous().T):
        with pytest.raises(
            ValueError, match="the layout a transposed copy of the scales has"
        ):
            run(b_descale)


@pytest.mark.parametrize("m", [1, 16, 128])
def test_mm_fp4_cutlass_sm120_disable_stream_k(m, monkeypatch):
    # With FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1 the SM120 CUTLASS runner offers the
    # autotuner only data-parallel tactics. On wide-dynamic-range operands they all
    # return the same bits, and the stream-K tactics do not. So the test checks both
    # halves: the offered set agrees, and the excluded set would not have. The second
    # half is checked from m = 16 up. At m = 1 the stream-K tactics differed on only
    # 2 of 24 seeds on an RTX 5090 and 1 of 24 on a 36-SM RTX 5060 Ti, so a control
    # there would be flaky.
    from flashinfer.gemm import gemm_base

    if not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The SM120 CUTLASS FP4 GEMM needs SM12x.")
    n, k = 4096, 4096
    workspace = torch.empty(
        gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8
    )
    runner = gemm_base.get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()

    def run(operands, tactic):
        a_fp4, a_s, b_fp4, b_s, alpha = operands
        alpha = torch.tensor([alpha], device="cuda", dtype=torch.float32)
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        inputs = [a_fp4, b_fp4.T, a_s, b_s.T, alpha, None, out, None, None, workspace]
        runner(inputs=inputs, tactic=tactic)
        torch.cuda.synchronize()
        return out

    monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", raising=False)
    all_tactics = runner.get_valid_tactics([], None)
    for value in ("0", "", "false", "true"):
        monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", value)
        assert runner.get_valid_tactics([], None) == all_tactics
    monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")
    tactics = runner.get_valid_tactics([], None)
    # Two of the four configs of each tile shape are data-parallel.
    assert len(tactics) == len(all_tactics) // 2 and set(tactics) < set(all_tactics)
    # a stream-K tactic loaded from a saved autotune cache is rejected too
    excluded = sorted(set(all_tactics) - set(tactics))
    assert not any(runner.validate_tactic([], t) for t in excluded)
    assert all(runner.validate_tactic([], t) for t in tactics + [-1])
    # an index past the end of the config list is rejected, not passed to C++
    assert not runner.validate_tactic([], len(all_tactics))

    # Several seeds: whether a stream-K tactic rounds differently depends on the
    # operands. At m = 16, 2 of 24 seeds showed no difference on an RTX 5090 and 7 of
    # 24 on a 36-SM RTX 5060 Ti; at m = 128, 1 of 24 on both. So the equality half is
    # checked on every seed tried. The negative control draws seeds until one shows a
    # stream-K difference: four seeds always, then up to eight more while none has
    # differed. A part where the first four happen to agree then does not fail a
    # healthy test.
    stream_k_differs = False
    first_seed, min_seeds, max_seeds = 20261029, 4, 12
    for i in range(max_seeds):
        if i >= min_seeds and (m < 16 or stream_k_differs):
            break
        seed = first_seed + i
        operands = _nvfp4_operands_wide_range(m, n, k, seed)
        ref = run(operands, tactics[0])
        for t in tactics[1:]:
            assert torch.equal(run(operands, t), ref), (
                f"tactic {t} differs from tactic {tactics[0]} (seed {seed})"
            )
        if m >= 16:
            stream_k_differs |= any(
                not torch.equal(run(operands, t), ref) for t in excluded
            )
    # Negative control: the same equality over the excluded stream-K tactics must fail
    # on some seed, or the operands could not have told a stream-K tactic apart from a
    # data-parallel one and the assertion above would be empty.
    if m >= 16:
        assert stream_k_differs, (
            f"every stream-K tactic matched the data-parallel output on all {max_seeds} "
            "seeds; the operands do not expose the summation order, so the equality check "
            "above could not fail"
        )


if __name__ == "__main__":
    pytest.main([__file__])


def test_mm_fp4_l2_policy_rule():
    """Weights load evict_first while they are streamed at most twice (<= 2
    token tiles); with more token tiles both operands of the no-swap kernel
    are pinned with evict_last; other kernels keep the default."""
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import mm_fp4_l2_policy

    # swap_ab: tokens are the kernel's N extent, weights the A operand
    assert mm_fp4_l2_policy(1, (128, 8), True, "sm100") == "a_ef"
    assert mm_fp4_l2_policy(32, (128, 32), True, "sm100") == "a_ef"
    assert mm_fp4_l2_policy(64, (128, 32), True, "sm100") == "a_ef"
    assert mm_fp4_l2_policy(65, (128, 32), True, "sm100") is None
    # no swap: tokens are the M extent, weights the B operand
    assert mm_fp4_l2_policy(130, (256, 128), False, "sm100") == "b_ef"
    assert mm_fp4_l2_policy(512, (256, 256), False, "sm100") == "b_ef"
    assert mm_fp4_l2_policy(513, (256, 256), False, "sm100") == "ab_el"
    assert mm_fp4_l2_policy(8192, (256, 256), False, "sm100") == "ab_el"
    # other kernels are untouched
    assert mm_fp4_l2_policy(8, (128, 8), True, "sm100sk") is None
    assert mm_fp4_l2_policy(8, (128, 8), True, "sm103") is None


@pytest.mark.parametrize(
    "backend,m,n,k,tactic",
    [
        ("cute-dsl", 128, 512, 512, None),
        ("cute-dsl", 8, 2048, 4096, ((128, 8), (1, 1), True, False, "sm100sk", 4)),
        ("cutedsl_low_latency", 8, 1280, 2944, None),
        ("b12x", 128, 512, 512, None),
    ],
)
def test_mm_fp4_pdl_waits_for_alpha(backend, m, n, k, tactic):
    from flashinfer.gemm import gemm_base

    cc = get_compute_capability(torch.device("cuda"))
    if tactic is not None and cc not in ((10, 0), (10, 3)):
        pytest.skip("The split-K FP4 kernel requires SM100/SM103.")
    if cc[0] < 9 or not mm_fp4.is_backend_supported(backend, cc[0] * 10 + cc[1]):
        pytest.skip(f"{backend} is not supported on SM{cc[0]}{cc[1]}")
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    a_global_sf = (448 * 6) / a.float().abs().max()
    b_global_sf = (448 * 6) / b.float().abs().max()
    a_fp4, a_sf = nvfp4_quantize(a, a_global_sf, do_shuffle=False)
    b_fp4, b_sf = nvfp4_quantize(b, b_global_sf, do_shuffle=False)
    alpha_value = (1.0 / (a_global_sf * b_global_sf)).item()
    alpha = torch.tensor(alpha_value, device="cuda")
    operands = [a_fp4, b_fp4.T, a_sf, b_sf.T, alpha, torch.bfloat16]

    def run():
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        if tactic is None:
            mm_fp4(*operands, out, backend=backend, enable_pdl=True)
        else:
            workspace = torch.empty(1, device="cuda", dtype=torch.uint8)
            runner = gemm_base._cute_dsl_gemm_fp4_runner(  # pyright: ignore[reportPrivateUsage]
                *cc, True, torch.bfloat16, True
            )
            runner(inputs=[*operands, out, 16, True, workspace], tactic=tactic)
        return out

    expected = run()

    # alpha is what the previous kernel is still producing.
    # No other kernel may run between that producer and the GEMM.
    alpha.fill_(alpha_value * 4)
    late_store(alpha, alpha_value)
    out = run()

    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("res_dtype", [torch.bfloat16, torch.float16])
def test_mm_fp4_sm8x_split_k_tactics(res_dtype):
    """SM8x: (row tile, split) tactics and both accumulators agree with the unsplit
    FP32-accumulate tactic; a rerun on the same scratch resets its arrival counters."""
    if get_compute_capability(torch.device("cuda"))[0] != 8:
        pytest.skip("The SM8x dense GEMM runs on SM8x only.")
    from flashinfer.gemm.fp4_dense_sm8x import Sm8xMmFp4Runner

    m, n, k = 40, 256, 2048
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    scratch = torch.full((40 << 20,), 0xFF, dtype=torch.uint8, device="cuda")

    def run(tactic, f16_acc=False):
        out = torch.empty([m, n], device="cuda", dtype=res_dtype)
        inputs = [a_fp4, b_fp4.T, a_s, b_s.T, alpha, res_dtype, out, 16, True, scratch]
        return Sm8xMmFp4Runner(False, False, f16_acc)(inputs, tactic=tactic)

    ref = run(64).float()
    for f16_acc in [False, True] if res_dtype == torch.float16 else [False]:
        for tactic in [16, (8, 2), (16, 4), (64, 16)]:
            out = run(tactic, f16_acc).float()
            torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-1)
    # the stale counters of the last split run are reset by the prep
    torch.testing.assert_close(run((64, 16)), run((64, 16)), rtol=0, atol=0)


def _gemm_ow_launches(fn) -> int:
    """The SM8x dense GEMM's kernel launches in one call of ``fn``."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(
        "gemm_ow" in e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    )


def test_mm_fp4_sm8x_n_sliced_launches():
    """SM8x: weights past half the L2 run R 64 as one launch a slice of N, each slice
    resident across the row tiles; the result agrees with the row tile 16 tactic (not sliced)."""
    device = torch.device("cuda")
    if get_compute_capability(device)[0] != 8:
        pytest.skip("The SM8x dense GEMM runs on SM8x only.")
    from flashinfer.gemm.fp4_dense_sm8x import Sm8xMmFp4Runner

    l2 = torch.cuda.get_device_properties(device).L2_cache_size
    m, k = 1024, 2048  # 16 row tiles of 64, where the slices apply
    scratch = torch.full((40 << 20,), 0xFF, dtype=torch.uint8, device=device)
    sliced = False
    # the weights' bytes (0.5625 a weight) over the L2
    for weight_l2 in (1.2, 2.0, 2.8):
        n = -(-int(weight_l2 * l2 / (0.5625 * k)) // 128) * 128
        _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)

        def run(tactic):
            out = torch.empty([m, n], device=device, dtype=torch.bfloat16)
            inputs = [a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, out, 16]
            Sm8xMmFp4Runner(False, False)(inputs + [True, scratch], tactic=tactic)
            return out

        out = run(64)
        launches = _gemm_ow_launches(lambda: run(64))
        # no match at all is a kernel renamed or a profiler trace lost, not an unsliced launch
        assert launches >= 1, "the profiler saw no gemm_ow launch"
        sliced |= launches > 1
        torch.testing.assert_close(out.float(), run(16).float(), rtol=2e-2, atol=5e-1)
    if not sliced:
        pytest.skip("No N slice applies on this device's L2 and SM count.")


@pytest.mark.parametrize("split", [-2, -3])
def test_mm_fp4_sm8x_grouped_split_k(split):
    """SM8x: the grouped split-K tactics (-2: the last wave's tiles, -3: all tiles one group),
    where their window applies, agree with the row tile 16 tactic."""
    device = torch.device("cuda")
    if get_compute_capability(device)[0] != 8:
        pytest.skip("The SM8x dense GEMM runs on SM8x only.")
    from flashinfer.gemm.fp4_dense_sm8x import Sm8xMmFp4Runner, _grouped_split

    k = 2048
    shape = next(
        (
            (m, n)
            for n in range(1024, 8193, 128)
            for m in range(256, 4097, 64)
            if _grouped_split(device, m, n, k, split) == split
        ),
        None,
    )
    if shape is None:
        pytest.skip("No shape in the window of this split on this device.")
    m, n = shape
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    scratch = torch.full((256 << 20,), 0xFF, dtype=torch.uint8, device=device)

    def run(tactic):
        out = torch.empty([m, n], device=device, dtype=torch.bfloat16)
        inputs = [a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, out, 16]
        Sm8xMmFp4Runner(False, False)(inputs + [True, scratch], tactic=tactic)
        return out

    out = run((64, split))
    torch.testing.assert_close(out.float(), run(16).float(), rtol=2e-2, atol=5e-1)
    # a rerun on the same scratch: the arrival counts the last run left are reset
    torch.testing.assert_close(run((64, split)), out, rtol=0, atol=0)


@pytest.mark.parametrize("res_dtype", [torch.bfloat16, torch.float16])
def test_sm8x_mm_fp4_quantize_a_matches_mm_fp4(res_dtype):
    """SM8x: quantizing ``a`` in the dense prep matches nvfp4_quantize then mm_fp4."""
    if get_compute_capability(torch.device("cuda"))[0] != 8:
        pytest.skip("sm8x_mm_fp4_quantize_a runs on SM8x only.")
    from flashinfer.gemm.fp4_dense_sm8x import sm8x_mm_fp4_quantize_a

    m, n, k = 40, 256, 2048
    _, _, _, _, b_fp4, b_s, _ = _nvfp4_operands(m, n, k)
    a = torch.randn([m, k], device="cuda", dtype=res_dtype)
    g = ((448 * 6) / a.float().abs().max()).reshape(1)
    alpha = (1.0 / g).reshape(1)
    a_fp4, a_s = nvfp4_quantize(
        a, g, sfLayout=SfLayout.layout_128x4, do_shuffle=False, nvfp4_4over6=None
    )
    expected = mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, res_dtype)
    out = sm8x_mm_fp4_quantize_a(a, g, b_fp4.T, b_s, alpha, nvfp4_4over6=None)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["cute-dsl", "b12x"])
def test_mm_fp4_sm_budget_shrinks_grid(backend):
    from flashinfer.autotuner import AutoTuner
    from flashinfer.gemm import gemm_base

    device = torch.device("cuda")
    if backend == "cute-dsl" and get_compute_capability(device)[0] != 10:
        pytest.skip("cute-dsl FP4 GEMM needs SM100/SM103.")
    if backend == "b12x" and not (
        is_sm12x_supported(device) and version_at_least(torch.version.cuda, "13.0")
    ):
        pytest.skip("b12x backend requires SM120/SM121 + CUDA 13+.")
    m, n, k, budget = 4096, 3072, 3072, 8
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    caches = (
        gemm_base._CUTE_DSL_MM_FP4_KERNEL_CACHE,
        gemm_base._B12X_MM_FP4_KERNEL_CACHE,
    )

    def run(tune=False):
        AutoTuner.get().clear_cache()
        with autotune(tune):
            return mm_fp4(
                a_fp4,
                b_fp4.T,
                a_s,
                b_s.T,
                alpha,
                torch.bfloat16,
                None,
                block_size=16,
                use_8x4_sf_layout=False,
                backend=backend,
                use_nvfp4=True,
            )

    # Same (untuned) tactic, so only the grid differs: outputs match exactly.
    full = run()
    with sm_budget(budget):
        budgeted = run()
        # Tuning compiles through the precompile pool as well as in-process;
        # both must build budgeted kernels.
        run(tune=True)
    # SMs a kernel can occupy: clusters x blocks per cluster (key[1][2]).
    budget_entries = [
        mac * key[1][2][0] * key[1][2][1]
        for cache in caches
        for key, (_, mac) in cache.items()
        if len(key) == 3 and key[2] == budget
    ]
    assert budget_entries and all(sms <= budget for sms in budget_entries)
    assert (
        max(
            mac * key[1][2][0] * key[1][2][1]
            for cache in caches
            for key, (_, mac) in cache.items()
        )
        > budget
    )
    torch.testing.assert_close(budgeted, full, rtol=0, atol=0)


def test_mm_fp4_sm_budget_skips_oversized_split_k():
    """Untuned, this decode shape takes four-way cluster split-K (9 weight tiles
    x 4 = 36 blocks). Split-K launches one cluster per tile, so under a smaller
    budget the persistent kernel must run instead."""
    from flashinfer.autotuner import AutoTuner
    from flashinfer.gemm import gemm_base

    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
        pytest.skip("cute-dsl FP4 split-K runs on SM100/SM103.")
    m, n, k, budget = 1, 1152, 16384, 16
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    cache = gemm_base._CUTE_DSL_MM_FP4_KERNEL_CACHE

    def run():
        AutoTuner.get().clear_cache()
        return mm_fp4(
            a_fp4,
            b_fp4.T,
            a_s,
            b_s.T,
            alpha,
            torch.bfloat16,
            None,
            block_size=16,
            use_8x4_sf_layout=False,
            backend="cute-dsl",
            use_nvfp4=True,
        )

    def kernel_types(budgeted):
        # key[1] is the mm_fp4 cache key; [5] its kernel_type
        return {
            key[1][5]
            for key in cache
            if (len(key) == 3 and key[2] == budget) == budgeted
        }

    full = run()
    assert gemm_base._SM100_SPLITK_KERNEL_TYPE in kernel_types(False)
    with sm_budget(budget):
        budgeted = run()
    assert kernel_types(True) and (
        gemm_base._SM100_SPLITK_KERNEL_TYPE not in kernel_types(True)
    )
    # A different kernel sums K in another order, so compare by direction.
    cos = torch.nn.functional.cosine_similarity(
        budgeted.float().flatten(), full.float().flatten(), dim=0
    )
    assert cos > 0.999, cos
