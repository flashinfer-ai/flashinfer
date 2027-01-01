import os
from unittest import mock
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from packaging.version import Version

from flashinfer import (
    autotune,
    mm_mxfp8,
    SfLayout,
    shuffle_matrix_a,
    shuffle_matrix_sf_a,
)
from flashinfer import sm_budget, utils
from flashinfer.autotuner import AutoTuner, TunableRunner
from flashinfer.fp8_quantization import mxfp8_quantize
from flashinfer.gemm import gemm_base, gemm_mm_fp4_cute_dsl, gemm_mm_mxfp8_cute_dsl
from flashinfer.gemm.gemm_mm_mxfp8_cute_dsl import _b12x_mxfp8_dsl_supported
from flashinfer.utils import get_compute_capability


_MIN_COS_SIM = 0.98


def test_mm_mxfp8_auto_retunes_when_cudnn_becomes_eligible(monkeypatch):
    # Exercise the real SM120 backend filters with CPU tensors and fake runners.
    # Operand residency is tested separately; this test isolates autotuner caching.
    monkeypatch.setattr(gemm_base, "_check_mm_mxfp8_tensor_devices", lambda *args: None)

    def capability(device):
        return 12, 0

    monkeypatch.setattr(utils, "get_compute_capability", capability)
    monkeypatch.setattr(gemm_base, "get_compute_capability", capability)
    monkeypatch.setattr(torch.version, "cuda", "13.4")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(gemm_base, "_check_cute_dsl_arch", lambda device: None)
    monkeypatch.setattr(
        gemm_mm_mxfp8_cute_dsl, "get_cuda_version", lambda: Version("13.4")
    )
    monkeypatch.setattr(
        gemm_mm_mxfp8_cute_dsl, "_b12x_mxfp8_dsl_supported", lambda: True
    )
    monkeypatch.setattr(
        gemm_base, "_get_stream_cache_buf", lambda *args: torch.empty(0)
    )
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)

    profiled, dispatched = [], []

    class Runner(TunableRunner):
        def __init__(self, backend):
            self.backend = backend

        def get_cache_key_extras(self, inputs):
            return (self.backend,)

        def get_valid_tactics(self, inputs, profile):
            return [0]

        def forward(self, inputs, tactic=-1):
            dispatched.append(self.backend)

    def profile(runner, inputs, tactic, config, **kwargs):
        profiled.append(runner.backend)
        return {"cutlass": 3.0, "b12x": 2.0, "cudnn": 1.0}[runner.backend]

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    monkeypatch.setattr(
        gemm_base,
        "get_cutlass_mxfp8_gemm_module",
        lambda major: SimpleNamespace(
            cutlass_mxfp8_gemm_runner=lambda: Runner("cutlass")
        ),
    )
    monkeypatch.setattr(
        gemm_base, "_b12x_gemm_mxfp8_runner", lambda *args: Runner("b12x")
    )
    monkeypatch.setattr(gemm_base, "_cudnn_mm_mxfp8_runner", lambda: Runner("cudnn"))

    a = torch.zeros(128, 128, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(512, dtype=torch.uint8)
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", False)
    with autotune(tuning_buckets=(128,)):
        mm_mxfp8(a, a.t(), scale, scale, backend="cutlass", use_8x4_sf_layout=False)
        assert profiled == ["cutlass"]
        profiled.clear()
        mm_mxfp8(a, a.t(), scale, scale, use_8x4_sf_layout=False)
        assert profiled == ["b12x", "cutlass"]
        assert dispatched[-1] == "b12x"
        profiled.clear()

        monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
        mm_mxfp8(a, a.t(), scale, scale, use_8x4_sf_layout=False)
        assert profiled == ["b12x", "cutlass", "cudnn"]
        assert dispatched[-1] == "cudnn"

    profiled.clear()
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", False)
    mm_mxfp8(a, a.t(), scale, scale, use_8x4_sf_layout=False)
    assert dispatched[-1] == "b12x"
    assert profiled == []


def test_mm_mxfp8_cute_dsl_low_m_runner_has_distinct_cache_extras():
    pytest.importorskip("cutlass")
    dtype = torch.bfloat16
    regular = gemm_base._cute_dsl_gemm_mxfp8_runner(10, 7, True, dtype)
    low_m = gemm_base._cute_dsl_gemm_mxfp8_runner(10, 7, True, dtype, low_m_only=True)
    inputs = [None, None, None, None, dtype, torch.empty(0, dtype=dtype), None]

    assert regular.get_cache_key_extras(inputs) == (str(dtype), True)
    assert low_m.get_cache_key_extras(inputs) != regular.get_cache_key_extras(inputs)


def _assert_cosine_similarity(
    reference: torch.Tensor,
    result: torch.Tensor,
    *,
    use_float: bool = False,
    context: str = "",
) -> float:
    if use_float:
        reference = reference.float()
        result = result.float()

    # Check cosine similarity between reference and result
    cos_sim = F.cosine_similarity(
        reference.reshape(-1), result.reshape(-1), dim=0
    ).item()

    prefix = f"{context} " if context else ""
    assert cos_sim > _MIN_COS_SIM, (
        f"{prefix}Cosine similarity {cos_sim:.4f} is too low "
        f"(expected > {_MIN_COS_SIM})."
    )
    return cos_sim


def _skip_if_unsupported(backend: str = "cutlass"):
    if backend == "auto":
        backend = "cutlass"
    compute_capability = get_compute_capability(torch.device("cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if not mm_mxfp8.is_backend_supported(backend, compute_capability_number):
        pytest.skip(
            "Skipping test because mm_mxfp8 backend is not supported on compute "
            f"capability {compute_capability_number}."
        )
    if backend == "b12x":
        if torch.version.cuda is None or int(torch.version.cuda.split(".")[0]) < 13:
            pytest.skip("b12x mm_mxfp8 requires CUDA 13+")
        # Not a hasattr(MmaMXF8Op) probe: the op exists on versions the gate rejects.
        if not _b12x_mxfp8_dsl_supported():
            pytest.skip("b12x mm_mxfp8 requires nvidia-cutlass-dsl >= 4.6.0")


def _run_mm_mxfp8(
    m,
    n,
    k,
    input_dtype,
    out_dtype,
    backend,
    auto_tuning,
    provide_out,
    use_8x4_sf_layout_for_a=False,
):
    _skip_if_unsupported(backend)

    if backend == "trtllm":
        if k % 256 != 0:
            pytest.skip("trtllm does not support non-multiple of 256")
        if out_dtype != torch.bfloat16:
            pytest.skip("trtllm does not support non-bfloat16 output")
    if backend == "b12x" and k % 128 != 0:
        pytest.skip("b12x requires K % 128 == 0")
    if backend == "cutlass" and use_8x4_sf_layout_for_a:
        pytest.skip("cutlass doesn't support 8x4 swizzle layout")

    input = torch.randn([m, k], device="cuda", dtype=input_dtype)
    mat2 = torch.randn([n, k], device="cuda", dtype=input_dtype)

    sflayout_a = (
        SfLayout.layout_8x4 if use_8x4_sf_layout_for_a else SfLayout.layout_128x4
    )
    sflayout_b = SfLayout.layout_128x4

    input_mxfp8, mat2_mxfp8, input_descale, mat2_descale = _prepare_mxfp8_tensors(
        input,
        mat2,
        sflayout_a,
        sflayout_b,
        backend,
    )

    reference = torch.mm(input, mat2.T)

    res = torch.empty([m, n], device="cuda", dtype=out_dtype) if provide_out else None

    with autotune(auto_tuning):
        res = mm_mxfp8(
            input_mxfp8,
            mat2_mxfp8.T,  # mm_mxfp8 expects mat2.T (transposed)
            input_descale,
            mat2_descale,
            out=res,
            out_dtype=out_dtype,
            backend=backend,
            use_8x4_sf_layout=use_8x4_sf_layout_for_a,
        )

    assert res.shape == (m, n)
    assert res.dtype == out_dtype
    assert res.device.type == "cuda"
    assert torch.isfinite(res).all(), "Output contains NaN/Inf values"

    _assert_cosine_similarity(reference, res)


def _prepare_mxfp8_tensors(
    input_bf16,
    weight_bf16,
    sf_layout_input: SfLayout,
    sf_layout_weight: SfLayout,
    backend="cutlass",
):
    m, k = input_bf16.shape
    n = weight_bf16.shape[0]
    input_mxfp8, input_scale = mxfp8_quantize(
        input_bf16, sf_swizzle_layout=sf_layout_input
    )
    weight_mxfp8, weight_scale = mxfp8_quantize(
        weight_bf16,
        sf_swizzle_layout=SfLayout.layout_linear
        if backend == "trtllm"
        else sf_layout_weight,
    )
    if backend == "trtllm":
        assert sf_layout_weight == SfLayout.layout_128x4, (
            "shuffle_matrix_sf_a only supports 128x4 swizzling now"
        )
        # the shuffle_matrix_sf_a expects linear layout and will swizzle the scales to 128x4 afterwards
        weight_mxfp8 = shuffle_matrix_a(weight_mxfp8, 128).reshape(n, k)
        weight_scale = shuffle_matrix_sf_a(
            weight_scale.reshape(n, k // 32), 128, num_elts_per_sf=32
        ).reshape(-1)
    return input_mxfp8, weight_mxfp8, input_scale, weight_scale


def _mxfp8_cute_dsl_tactics(m, n, k=128):
    """Tactics the cute-dsl runner offers for (m, n, k); compiles no kernel."""
    device = torch.device("cuda")
    a = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    b = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device).T
    a_sf = torch.empty((max(m, 128) * k // 32,), dtype=torch.uint8, device=device)
    b_sf = torch.empty((max(n, 128) * k // 32,), dtype=torch.uint8, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    major, minor = get_compute_capability(device)
    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(major, minor, True, torch.bfloat16)
    # The full pool, not the default autotune shortlist.
    with mock.patch.dict(os.environ, {"FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS": "0"}):
        return runner.get_valid_tactics(
            [a, b, a_sf, b_sf, torch.bfloat16, out, None], None
        )


def test_mm_mxfp8_cute_dsl_narrow_tiles_only_within_32_tokens():
    """Narrow N tiles (< 64) address the 128-wide SFB tile through a shifted
    TMEM column; an odd shift faults in tcgen05.mma, so the runner must only
    offer them while the kernel-N extent (n, or m when A and B are swapped)
    is at most 32."""
    _skip_if_unsupported("cute-dsl")
    for m, n in ((128, 128), (128, 64), (64, 128)):
        narrow = [t for t in _mxfp8_cute_dsl_tactics(m, n) if t[0][1] < 64]
        assert narrow == [], (m, n, narrow)
    # kernel-N = n = 32: narrow tiles only without the A/B swap
    narrow = [t for t in _mxfp8_cute_dsl_tactics(128, 32) if t[0][1] < 64]
    assert narrow and all(not t[2] for t in narrow), narrow
    # kernel-N = m = 32: narrow tiles only with the A/B swap
    narrow = [t for t in _mxfp8_cute_dsl_tactics(32, 128) if t[0][1] < 64]
    assert narrow and all(t[2] for t in narrow), narrow


@pytest.mark.parametrize("m", [128, 256, 512, 1024])
@pytest.mark.parametrize("n", [128, 256, 512, 1024])
@pytest.mark.parametrize("k", [128, 256, 512, 1024, 2048, 2560, 3200])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["cutlass", "cute-dsl", "trtllm", "b12x"])
@pytest.mark.parametrize("auto_tuning", [True, False])
def test_mm_mxfp8(m, n, k, input_dtype, out_dtype, backend, auto_tuning):
    _run_mm_mxfp8(
        m,
        n,
        k,
        input_dtype,
        out_dtype,
        backend,
        auto_tuning,
        provide_out=True,
        use_8x4_sf_layout_for_a=backend == "trtllm",
    )


@pytest.mark.parametrize("m", [128, 256, 1024, 2048, 4096])
@pytest.mark.parametrize("n", [2688, 5376, 8192, 12288, 16384])
@pytest.mark.parametrize("k", [4096, 8192])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16])
@pytest.mark.parametrize("backend", ["cutlass", "cute-dsl", "trtllm", "b12x", "auto"])
def test_mm_mxfp8_large_dimensions(m, n, k, input_dtype, out_dtype, backend):
    _run_mm_mxfp8(
        m,
        n,
        k,
        input_dtype,
        out_dtype,
        backend,
        auto_tuning=False,
        provide_out=True,
        use_8x4_sf_layout_for_a=backend == "trtllm",
    )


@pytest.mark.parametrize(
    "m,n,k,backend",
    [
        (4, 6144, 4096, "cutlass"),
        (8, 6144, 4096, "cutlass"),
        (16, 6144, 4096, "cutlass"),
        (32, 2688, 1856, "cutlass"),
        (32, 1856, 2688, "cutlass"),
        (32, 2688, 4096, "cutlass"),
        (32, 5376, 4096, "cutlass"),
        # GPT-OSS-120B (K padded to 128)
        (1, 1280, 2944, "cutedsl_low_latency"),
        (8, 1280, 2944, "cutedsl_low_latency"),
        (1, 2880, 1024, "cutedsl_low_latency"),
        (8, 2880, 1024, "cutedsl_low_latency"),
        # DeepSeek-V3
        (1, 7168, 2048, "cutedsl_low_latency"),
        (8, 7168, 2048, "cutedsl_low_latency"),
        (1, 3072, 1536, "cutedsl_low_latency"),
        (7, 3072, 1536, "cutedsl_low_latency"),
        (3, 129, 384, "cutedsl_low_latency"),
    ],
)
def test_mm_mxfp8_small_m(m, n, k, backend):
    _run_mm_mxfp8(
        m,
        n,
        k,
        torch.bfloat16,
        torch.bfloat16,
        backend,
        auto_tuning=False,
        provide_out=True,
    )


def test_mm_mxfp8_sm8x_8x4_a_takes_128x4_b():
    # On SM8x the 8x4 layout is A's only: B's swizzled scales stay 128x4,
    # whose length differs from an 8x4 one once N is not a multiple of 128.
    if get_compute_capability(torch.device("cuda"))[0] != 8:
        pytest.skip("SM8x reads B's scales as 128x4 under an 8x4 A")
    _run_mm_mxfp8(
        4,
        136,
        256,
        torch.bfloat16,
        torch.bfloat16,
        "cute-dsl",
        auto_tuning=False,
        provide_out=True,
        use_8x4_sf_layout_for_a=True,
    )


@pytest.mark.parametrize(
    "m,k",
    [
        (1, 768),
        (16, 1536),
        (32, 2048),
    ],
)
def test_mm_mxfp8_b12x_low_m(m, k):
    _run_mm_mxfp8(
        m,
        256,
        k,
        torch.bfloat16,
        torch.bfloat16,
        "b12x",
        auto_tuning=False,
        provide_out=True,
    )


@pytest.mark.parametrize("m,n,k", [(2048, 1024, 128), (2048, 1024, 256)])
def test_mm_mxfp8_b12x_short_k_multi_wave(m, n, k):
    # One K tile and more work tiles than SMs stress the epilogue smem
    # handoff between a persistent CTA's work tiles. m=2048 keeps the
    # launch multi-wave on the largest SM120 parts and misses the
    # autotuner cache the parametrized suite fills. Repeats, since a bad
    # handoff shows up as a timing-dependent mismatch.
    for _ in range(3):
        _run_mm_mxfp8(
            m,
            n,
            k,
            torch.bfloat16,
            torch.bfloat16,
            "b12x",
            auto_tuning=False,
            provide_out=True,
        )


@pytest.mark.parametrize("backend", ["cute-dsl", "b12x"])
def test_mm_mxfp8_in_cuda_graph_with_empty_alpha_cache(backend, monkeypatch):
    # These runners always pass alpha=None to _prepare_alpha_for_launch in
    # gemm_mm_fp4_cute_dsl.
    # Captured before the cached 1.0 exists, both graphs must match the eager reference when replayed in
    # reverse order.
    _skip_if_unsupported(backend)
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_arch_supported,
        is_cute_dsl_available,
    )

    # Both backends compile CuTe DSL kernels.
    if not is_cute_dsl_available():
        pytest.skip(f"the {backend} backend requires nvidia-cutlass-dsl")
    cc = get_compute_capability(torch.device("cuda"))
    if not is_cute_dsl_arch_supported(*cc):
        pytest.skip(f"the installed CuTe DSL cannot target SM{cc[0]}{cc[1]}")
    m, n, k = 128, 256, 256
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    a_q, b_q, a_s, b_s = _prepare_mxfp8_tensors(
        a, b, SfLayout.layout_128x4, SfLayout.layout_128x4, backend
    )

    def run(out):
        mm_mxfp8(
            a_q, b_q.T, a_s, b_s, out=out, out_dtype=torch.bfloat16, backend=backend
        )

    # Running the reference eagerly also compiles the kernel, which cannot
    # happen during capture.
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


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 64])
@pytest.mark.parametrize("n,k", [(6144, 4096), (2688, 4096)])
def test_mm_mxfp8_b12x_decode_m(m, n, k):
    _run_mm_mxfp8(
        m,
        n,
        k,
        torch.bfloat16,
        torch.bfloat16,
        "b12x",
        auto_tuning=False,
        provide_out=True,
    )


@pytest.mark.parametrize("auto_tuning", [False, True])
@pytest.mark.parametrize(
    "m,k",
    [
        (1, 768),
        (8, 4096),
        (16, 1536),
        (32, 2048),
    ],
)
def test_mm_mxfp8_cute_dsl_low_m(m, k, auto_tuning):
    if not auto_tuning:
        # A cached winner would replace the untuned default runner and tactic.
        AutoTuner.get().clear_cache()
    _run_mm_mxfp8(
        m,
        256,
        k,
        torch.bfloat16,
        torch.bfloat16,
        "cute-dsl",
        auto_tuning=auto_tuning,
        provide_out=True,
    )


@pytest.mark.parametrize(
    "a_scale,b_scale,expected",
    [
        # E8M0 0x00 is 2**-127 (subnormal in FP32), not zero.
        (0x00, 0xFE, 256.0),
        # E8M0 0xFF is NaN.
        (0x7F, 0xFF, float("nan")),
    ],
)
def test_mm_mxfp8_cute_dsl_special_scale_encodings(a_scale, b_scale, expected):
    _skip_if_unsupported("cute-dsl")
    m, n, k = 1, 128, 256
    # Only the tensor shapes come from the quantizer; data and scales are set below.
    input_mxfp8, weight_mxfp8, input_scale, weight_scale = _prepare_mxfp8_tensors(
        torch.ones([m, k], device="cuda", dtype=torch.bfloat16),
        torch.ones([n, k], device="cuda", dtype=torch.bfloat16),
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        "cute-dsl",
    )
    input_mxfp8.view(torch.uint8).fill_(0x38)  # E4M3 1.0
    weight_mxfp8.view(torch.uint8).fill_(0x38)
    input_scale.fill_(a_scale)
    weight_scale.fill_(b_scale)
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    # The untuned default for this shape is the warp split-K runner.
    AutoTuner.get().clear_cache()
    mm_mxfp8(
        input_mxfp8,
        weight_mxfp8.T,
        input_scale,
        weight_scale,
        out=out,
        backend="cute-dsl",
    )
    torch.testing.assert_close(
        out.float(), torch.full_like(out, expected, dtype=torch.float32), equal_nan=True
    )


# Triggers the dependent launch first, spins, and only then writes the weight and
# its scales, so a dependent GEMM that reads them before griddepcontrol.wait sees
# the NaN bytes left in the buffers.
_PDL_PRODUCER_CUDA = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>

__global__ void trigger_then_write_kernel(uint8_t* w_out, const uint8_t* w_in, int64_t w_n,
                                          uint8_t* s_out, const uint8_t* s_in, int64_t s_n,
                                          int64_t spin_cycles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;");
#endif
  int64_t start = clock64();
  while (clock64() - start < spin_cycles) {
  }
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < w_n;
       i += stride) {
    w_out[i] = w_in[i];
  }
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < s_n;
       i += stride) {
    s_out[i] = s_in[i];
  }
}

void pdl_delayed_producer(at::Tensor w_out, at::Tensor w_in, at::Tensor s_out,
                          at::Tensor s_in, int64_t spin_cycles) {
  TORCH_CHECK(w_out.numel() * w_out.element_size() == w_in.numel() * w_in.element_size());
  TORCH_CHECK(s_out.numel() * s_out.element_size() == s_in.numel() * s_in.element_size());
  trigger_then_write_kernel<<<64, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<uint8_t*>(w_out.data_ptr()), static_cast<const uint8_t*>(w_in.data_ptr()),
      w_out.numel() * w_out.element_size(), static_cast<uint8_t*>(s_out.data_ptr()),
      static_cast<const uint8_t*>(s_in.data_ptr()), s_out.numel() * s_out.element_size(),
      spin_cycles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@pytest.mark.parametrize("auto_tuning", [False, True])
@pytest.mark.parametrize("m,n,k", [(1, 1152, 1536), (16, 2304, 2048), (32, 256, 2048)])
def test_mm_mxfp8_cute_dsl_waits_for_pdl_producer(m, n, k, auto_tuning):
    """The cute-dsl GEMM launches with PDL; it must not read the weight or its
    scales before the kernel that writes them has finished."""
    _skip_if_unsupported("cute-dsl")
    major, minor = get_compute_capability(torch.device("cuda"))
    if major == 8:
        pytest.skip("SM8x runs no CuTe-DSL kernel")
    from torch.utils.cpp_extension import load_inline

    producer = load_inline(
        name="test_mm_mxfp8_pdl_producer",
        cpp_sources=[
            "void pdl_delayed_producer(at::Tensor w_out, at::Tensor w_in, "
            "at::Tensor s_out, at::Tensor s_in, int64_t spin_cycles);"
        ],
        cuda_sources=[_PDL_PRODUCER_CUDA],
        extra_cuda_cflags=[
            f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
        ],
        functions=["pdl_delayed_producer"],
        verbose=False,
    )

    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    weight = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    input_mxfp8, weight_mxfp8, input_scale, weight_scale = _prepare_mxfp8_tensors(
        input, weight, SfLayout.layout_128x4, SfLayout.layout_128x4, "cute-dsl"
    )
    reference = torch.mm(input, weight.T)
    # NaN in E4M3 (0x7F) and in E8M0 (0xFF): a stale read poisons the output.
    stale_weight = torch.empty_like(weight_mxfp8)
    stale_scale = torch.empty_like(weight_scale)
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)

    if not auto_tuning:
        AutoTuner.get().clear_cache()
    else:
        with autotune(True):
            mm_mxfp8(
                input_mxfp8,
                weight_mxfp8.T,
                input_scale,
                weight_scale,
                out=out,
                backend="cute-dsl",
            )
    for _ in range(5):
        stale_weight.view(torch.uint8).fill_(0x7F)
        stale_scale.view(torch.uint8).fill_(0xFF)
        torch.cuda.synchronize()
        producer.pdl_delayed_producer(
            stale_weight, weight_mxfp8, stale_scale, weight_scale, 4_000_000
        )
        mm_mxfp8(
            input_mxfp8,
            stale_weight.T,
            input_scale,
            stale_scale,
            out=out,
            backend="cute-dsl",
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), (
            "the GEMM read the weight before it was written"
        )
        _assert_cosine_similarity(reference, out)


@pytest.mark.arch_rubin
@pytest.mark.parametrize("auto_tuning", [False, True])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 1536, 1024),  # M <= 16: a small-M runner is the untuned default
        (24, 6144, 4096),  # M > 16: the SM107 kernel is the untuned default
        (100, 4096, 1024),  # M % 8 != 0
        (256, 1536, 6144),
        (4096, 6144, 1536),
        (256, 1536, 544),  # K % 128 != 0: the last 128-wide K tile is partial
        (129, 4096, 2080),
    ],
)
def test_mm_mxfp8_cute_dsl_sm107(m, n, k, auto_tuning, monkeypatch):
    """On SM107, mm_mxfp8(backend="cute-dsl") picks the SM107 kernel above M=16, a small-M runner below, and is correct."""
    _skip_if_unsupported("cute-dsl")
    from flashinfer.cute_dsl.utils import is_rubin_cute_dsl_available

    if not is_rubin_cute_dsl_available():
        pytest.skip(
            "The SM107 cute-dsl mm_mxfp8 path requires CuTe DSL >= 4.8 "
            "(cutlass.utils.rubin_helpers)."
        )

    # Record the tactics the SM107 runner launches; it only builds the SM107 kernel.
    sm107_tactics_run = []
    make_sm107_runner = gemm_base._cute_dsl_gemm_mxfp8_sm107_runner  # pyright: ignore[reportPrivateUsage]

    def recording_sm107_runner(*args, **kwargs):
        runner = make_sm107_runner(*args, **kwargs)
        forward = runner.forward

        def recording_forward(inputs, tactic=None, **forward_kwargs):
            sm107_tactics_run.append(tactic)
            return forward(inputs, tactic=tactic, **forward_kwargs)

        runner.forward = recording_forward
        return runner

    monkeypatch.setattr(
        gemm_base, "_cute_dsl_gemm_mxfp8_sm107_runner", recording_sm107_runner
    )
    if not auto_tuning:
        # A cached winner (autotuning covers every M bucket) would replace the untuned default.
        AutoTuner.get().clear_cache()
    _run_mm_mxfp8(
        m,
        n,
        k,
        torch.bfloat16,
        torch.bfloat16,
        "cute-dsl",
        auto_tuning=auto_tuning,
        provide_out=True,
    )

    if auto_tuning:
        # Autotuning profiles the SM107 kernel at every M; the last launch is a tuned tactic.
        assert sm107_tactics_run, "mm_mxfp8 did not profile the SM107 kernel"
        assert isinstance(sm107_tactics_run[-1], tuple), sm107_tactics_run[-1]
        return
    if m <= 16:
        # A small-M runner is the untuned default; the SM107 kernel does not launch.
        assert sm107_tactics_run == [], sm107_tactics_run
    else:
        assert sm107_tactics_run == [-1], sm107_tactics_run

    # Autotuning launches every tactic but only checks the one it picks, so also
    # run every SM107 tactic for this shape against the reference.
    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    weight = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    input_mxfp8, weight_mxfp8, input_scale, weight_scale = _prepare_mxfp8_tensors(
        input, weight, SfLayout.layout_128x4, SfLayout.layout_128x4, "cute-dsl"
    )
    reference = torch.mm(input, weight.T)
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(1, device="cuda", dtype=torch.uint8)
    inputs = [
        input_mxfp8,
        weight_mxfp8.T,
        input_scale,
        weight_scale,
        torch.bfloat16,
        out,
        workspace,
    ]
    runner = make_sm107_runner(torch.bfloat16)
    # Every tactic, not the default autotune shortlist.
    with mock.patch.dict(os.environ, {"FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS": "0"}):
        tactics = runner.get_valid_tactics(inputs, None)
    assert tactics
    for tactic in tactics:
        out.zero_()
        runner(inputs, tactic=tactic)
        _assert_cosine_similarity(reference, out)


@pytest.mark.parametrize(
    "m,n,k",
    [(4, 6144, 1024), (129, 256, 4096), (2048, 256, 4096), (8192, 4096, 1024)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mm_mxfp8_cute_dsl_quantize_pdl_cuda_graph(m, n, k, dtype):
    """A PDL GEMM must consume this replay's quantized values and scales."""
    _skip_if_unsupported("cute-dsl")

    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=dtype, generator=generator)
    weight = torch.randn((n, k), device="cuda", dtype=dtype, generator=generator)
    out = torch.empty((m, n), device="cuda", dtype=dtype)
    reference = torch.empty_like(out)
    torch.cuda.synchronize()
    weight_q, weight_sf = mxfp8_quantize(
        weight,
        backend="cute-dsl",
        enable_pdl=False,
        sf_swizzle_layout=SfLayout.layout_128x4,
    )
    torch.cuda.synchronize()

    def quantize(enable_pdl):
        return mxfp8_quantize(
            x,
            backend="cute-dsl",
            enable_pdl=enable_pdl,
            sf_swizzle_layout=SfLayout.layout_128x4,
        )

    def gemm(x_q, x_sf, destination):
        return mm_mxfp8(
            x_q,
            weight_q.T,
            x_sf,
            weight_sf,
            out=destination,
            out_dtype=dtype,
            backend="cute-dsl",
        )

    # Use the same tactic for both paths, independent of earlier autotuning.
    with autotune(False, skip_ops={"mxfp8_gemm"}):
        warmup_q, warmup_sf = quantize(enable_pdl=True)
        gemm(warmup_q, warmup_sf, out)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_q, graph_sf = quantize(enable_pdl=True)
            gemm(graph_q, graph_sf, out)

        for magnitude in (0.125, 1.0, 8.0, 0.5) * 2:
            x.normal_(generator=generator).mul_(magnitude)
            # Isolate the quantizer-to-GEMM dependency from input preparation.
            torch.cuda.synchronize()
            reference_q, reference_sf = quantize(enable_pdl=False)
            torch.cuda.synchronize()
            gemm(reference_q, reference_sf, reference)
            torch.cuda.synchronize()

            # Unwritten buffers must not retain a valid result from a prior replay.
            graph_q.view(torch.uint8).zero_()
            graph_sf.zero_()
            out.fill_(float("nan"))
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()

            assert torch.isfinite(out).all(), "Output contains NaN/Inf values"
            for actual, expected in (
                (graph_q, reference_q),
                (graph_sf, reference_sf),
                (out, reference),
            ):
                torch.testing.assert_close(
                    actual.view(torch.uint8),
                    expected.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )


def test_mm_mxfp8_cute_dsl_stale_split_k_tactic_falls_back():
    """A low-M cached tactic must not fail when reused for a larger M."""
    _skip_if_unsupported("cute-dsl")
    if get_compute_capability(torch.device("cuda"))[0] == 8:
        pytest.skip("SM8x runs no CuTe-DSL kernel")

    m, n, k = 64, 256, 2048
    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    weight = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    input_mxfp8, weight_mxfp8, input_scale, weight_scale = _prepare_mxfp8_tensors(
        input,
        weight,
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        "cute-dsl",
    )
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(1, device="cuda", dtype=torch.uint8)

    major, minor = get_compute_capability(torch.device("cuda"))
    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(  # pyright: ignore[reportPrivateUsage]
        major, minor, True, torch.bfloat16
    )
    runner(
        [
            input_mxfp8,
            weight_mxfp8.T,
            input_scale,
            weight_scale,
            torch.bfloat16,
            out,
            workspace,
        ],
        # Valid for M=32, but not for the runtime M=64 above.
        tactic=((128, 32), (1, 1), True, False, 2),
    )

    _assert_cosine_similarity(torch.mm(input, weight.T), out)


@pytest.mark.parametrize("m", [40, 64])
@pytest.mark.parametrize("tile_n", [8, 16, 32])
def test_mm_mxfp8_cute_dsl_stale_narrow_tile_tactic_falls_back(m, tile_n):
    """A narrow swap-AB tactic tuned for M<=32 must not be replayed at M>32.

    Narrow (< 64) N tiles cover at most 32 kernel-N columns; replaying one at
    a larger runtime M used to fault with cudaErrorMisalignedAddress.
    """
    _skip_if_unsupported("cute-dsl")
    if get_compute_capability(torch.device("cuda"))[0] == 8:
        pytest.skip("SM8x runs no CuTe-DSL kernel")

    n, k = 256, 2048
    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    weight = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    input_mxfp8, weight_mxfp8, input_scale, weight_scale = _prepare_mxfp8_tensors(
        input,
        weight,
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        "cute-dsl",
    )
    out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(1, device="cuda", dtype=torch.uint8)

    major, minor = get_compute_capability(torch.device("cuda"))
    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(  # pyright: ignore[reportPrivateUsage]
        major, minor, True, torch.bfloat16
    )
    runner(
        [
            input_mxfp8,
            weight_mxfp8.T,
            input_scale,
            weight_scale,
            torch.bfloat16,
            out,
            workspace,
        ],
        tactic=((128, tile_n), (1, 1), True, False, 1),
    )
    torch.cuda.synchronize()

    _assert_cosine_similarity(torch.mm(input, weight.T), out)


@pytest.mark.parametrize(
    "ab_dtype_name,sf_dtype_name,sf_vec_size",
    [
        ("Float4E2M1FN", "Float8E4M3FN", 16),  # NVFP4
        ("Float4E2M1FN", "Float8E8M0FNU", 32),  # MXFP4
        ("Float8E4M3FN", "Float8E8M0FNU", 32),  # MXFP8
    ],
)
@pytest.mark.parametrize("tile_n", [8, 16, 32])
def test_narrow_tile_can_implement_boundary(
    ab_dtype_name, sf_dtype_name, sf_vec_size, tile_n
):
    """CPU-only: a narrow N tile is accepted at kernel N = 32, rejected at 33."""
    cutlass = pytest.importorskip("cutlass")
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    def can_implement(tile_n, kernel_n):
        # swap_ab orientation: kernel M = weight N, kernel N = tokens.
        return Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
            getattr(cutlass, ab_dtype_name),
            getattr(cutlass, sf_dtype_name),
            sf_vec_size,
            cutlass.BFloat16,
            (128, tile_n),
            (1, 1),
            256,
            kernel_n,
            2048,
            1,
            "k",
            "k",
            "m",
        )

    assert can_implement(tile_n, 32)
    assert not can_implement(tile_n, 33)
    # Control: a 64-wide tile at N = 33 is accepted, so the rejection above
    # comes from the narrow-tile bound, not from a dtype or alignment check.
    assert can_implement(64, 33)


def test_mm_mxfp8_invalid_input_dtype():
    _skip_if_unsupported()
    m, n, k = 128, 128, 128
    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([k, n], device="cuda", dtype=torch.bfloat16)
    a_scale = torch.empty([m * (k // 32)], device="cuda", dtype=torch.uint8)
    b_scale = torch.empty([n * (k // 32)], device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        mm_mxfp8(a, b, a_scale, b_scale, out_dtype=torch.bfloat16, backend="cutlass")


def test_mm_mxfp8_invalid_ndim():
    _skip_if_unsupported()
    m, n, k = 128, 128, 128
    a = torch.randn([1, m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([k, n], device="cuda", dtype=torch.bfloat16)
    a_scale = torch.empty([m * (k // 32)], device="cuda", dtype=torch.uint8)
    b_scale = torch.empty([n * (k // 32)], device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="accepts 2d tensors"):
        mm_mxfp8(a, b, a_scale, b_scale, out_dtype=torch.bfloat16, backend="cutlass")

    a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    b = torch.randn([k, n], device="cuda", dtype=torch.bfloat16)
    a_mx, a_scale = mxfp8_quantize(a, is_sf_swizzled_layout=True)
    b_mx, b_scale = mxfp8_quantize(b.T.contiguous(), is_sf_swizzled_layout=True)
    a_descale = a_scale.view(1, -1, 1)
    b_descale = b_scale.view(1, -1, 1)
    with pytest.raises(
        ValueError,
        match=r"a_descale must be 1D \(swizzled\) or 2D \(non-swizzled\)",
    ):
        mm_mxfp8(
            a_mx,
            b_mx,
            a_descale,
            b_descale,
            out_dtype=torch.bfloat16,
            backend="cutlass",
        )


def test_mm_mxfp8_find_minimum_cosine_similarity():
    """Sweep value scales and enforce a minimum cosine similarity."""
    _skip_if_unsupported()

    m, n, k = 256, 4096, 4096

    value_scales = [0.001, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0]

    results = []
    for value_scale in value_scales:
        input_data = (
            torch.randn([m, k], device="cuda", dtype=torch.bfloat16) * value_scale
        )
        mat2 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16) * value_scale

        input_mxfp8, mat2_mxfp8, input_descale, mat2_descale = _prepare_mxfp8_tensors(
            input_data,
            mat2,
            SfLayout.layout_128x4,
            SfLayout.layout_128x4,
            backend="cutlass",
        )

        reference = torch.mm(input_data, mat2.T)

        result = mm_mxfp8(
            input_mxfp8,
            mat2_mxfp8.T,
            input_descale,
            mat2_descale,
            out_dtype=torch.bfloat16,
            backend="cutlass",
        )

        cos_sim = F.cosine_similarity(
            reference.reshape(-1).float(), result.reshape(-1).float(), dim=0
        ).item()

        results.append((value_scale, cos_sim))

    print("\n" + "=" * 60)
    print("MXFP8 Cosine Similarity vs Value Scale Summary")
    print("=" * 60)

    fail_test: bool = False
    for scale, sim in results:
        fail = sim < _MIN_COS_SIM

        status = "[OK]" if not fail else "[FAIL]"
        print(f"  {status} Scale={scale:8.3f}: cos_sim={sim:.4f}")
        fail_test |= fail

    print("=" * 60)

    # Assert minimum acceptable similarity
    assert not fail_test, "One or more cosine similarities are too low"


@pytest.mark.parametrize("m", [256, 512, 1024])  # Skip M=128 (edge case issues)
@pytest.mark.parametrize("n", [4096, 14336])
@pytest.mark.parametrize("k", [4096])  # Focus on common hidden_size
@pytest.mark.parametrize(
    "input_std,weight_std",
    [
        (0.1, 0.02),  # Typical trained model statistics
        (0.5, 0.1),  # Larger activations
        (1.0, 1.0),  # Random normal (baseline)
    ],
)
def test_mm_mxfp8_realistic_model_statistics(m, n, k, input_std, weight_std):
    """Test accuracy for typical activation/weight statistics."""
    _skip_if_unsupported()

    torch.manual_seed(42)  # Reproducibility

    input_data = torch.randn([m, k], device="cuda", dtype=torch.bfloat16) * input_std
    mat2 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16) * weight_std

    reference = torch.mm(input_data, mat2.T)

    input_mxfp8, mat2_mxfp8, input_descale, mat2_descale = _prepare_mxfp8_tensors(
        input_data,
        mat2,
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        backend="cutlass",
    )

    result = mm_mxfp8(
        input_mxfp8,
        mat2_mxfp8.T,
        input_descale,
        mat2_descale,
        out_dtype=torch.bfloat16,
        backend="cutlass",
    )

    # Check for NaN/Inf
    if not torch.isfinite(result).all():
        pytest.fail(
            f"Output contains NaN/Inf for M={m}, N={n}, K={k}, "
            f"input_std={input_std}, weight_std={weight_std}"
        )

    cos_sim = F.cosine_similarity(
        reference.reshape(-1).float(), result.reshape(-1).float(), dim=0
    ).item()

    # Should maintain high accuracy across all realistic value ranges
    assert cos_sim > 0.95, (
        f"Accuracy too low for M={m}, N={n}, K={k}, "
        f"input_std={input_std}, weight_std={weight_std}: cos_sim={cos_sim:.4f}"
    )


def test_mm_mxfp8_llm_full_layer_simulation():
    """Simulate a transformer layer forward pass with multiple MM calls."""
    _skip_if_unsupported()

    torch.manual_seed(42)
    m = 256  # Batch size
    hidden_size = 4096
    intermediate_size = 14336
    qkv_size = 6144
    gate_up_size = 28672  # gate + up combined

    hidden_states = (
        torch.randn([m, hidden_size], device="cuda", dtype=torch.bfloat16) * 0.1
    )

    weights = {
        "qkv": torch.randn([qkv_size, hidden_size], device="cuda", dtype=torch.bfloat16)
        * 0.02,
        "o_proj": torch.randn(
            [hidden_size, hidden_size], device="cuda", dtype=torch.bfloat16
        )
        * 0.02,
        "gate_up": torch.randn(
            [gate_up_size, hidden_size], device="cuda", dtype=torch.bfloat16
        )
        * 0.02,
        "down": torch.randn(
            [hidden_size, intermediate_size], device="cuda", dtype=torch.bfloat16
        )
        * 0.02,
    }

    results = {}

    for name, weight in weights.items():
        n, k = weight.shape

        if name == "down":
            layer_input = (
                torch.randn([m, intermediate_size], device="cuda", dtype=torch.bfloat16)
                * 0.1
            )
        else:
            layer_input = hidden_states

        reference = torch.mm(layer_input, weight.T)

        input_mxfp8, weight_mxfp8, input_descale, weight_descale = (
            _prepare_mxfp8_tensors(
                layer_input,
                weight,
                SfLayout.layout_128x4,
                SfLayout.layout_128x4,
                backend="cutlass",
            )
        )

        result = mm_mxfp8(
            input_mxfp8,
            weight_mxfp8.T,
            input_descale,
            weight_descale,
            out_dtype=torch.bfloat16,
            backend="cutlass",
        )

        cos_sim = F.cosine_similarity(
            reference.reshape(-1).float(), result.reshape(-1).float(), dim=0
        ).item()

        results[name] = cos_sim
        print(
            f"  {name}: input=[{m}, {layer_input.shape[1]}] @ weight=[{n}, {k}].T -> cos_sim={cos_sim:.6f}"
        )

    for name, cos_sim in results.items():
        assert cos_sim > 0.98, f"Layer {name} has low accuracy: cos_sim={cos_sim:.4f}"

    print(
        f"\n  All layers passed with average cos_sim={sum(results.values()) / len(results):.6f}"
    )


@pytest.mark.parametrize("m", [128, 256, 512, 1024, 2048, 4096, 8192, 16384])
def test_mm_mxfp8_scale_1d_tensor_interpretation(m):
    """Check that 1D swizzled scales have the expected size."""
    _skip_if_unsupported()

    n, k = 4096, 4096

    input_bf16 = torch.randn([m, k], device="cuda", dtype=torch.bfloat16) * 0.1
    weight_bf16 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16) * 0.02

    input_fp8, weight_fp8, input_descale, weight_descale = _prepare_mxfp8_tensors(
        input_bf16,
        weight_bf16,
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        backend="cutlass",
    )

    input_scale = input_descale
    # Verify scale tensor properties
    assert input_scale.ndim == 1, (
        f"Swizzled scale should be 1D, got {input_scale.ndim}D"
    )
    assert input_scale.is_contiguous(), "Swizzled scale must be contiguous"

    padded_m = ((m + 127) // 128) * 128
    k_scale_cols = k // 32
    padded_k_scale = ((k_scale_cols + 3) // 4) * 4
    expected_input_scale_size = padded_m * padded_k_scale

    assert input_scale.numel() == expected_input_scale_size, (
        f"Input scale size mismatch: got {input_scale.numel()}, "
        f"expected {expected_input_scale_size} for M={m}, K={k} "
        f"(padded_m={padded_m}, padded_k_scale={padded_k_scale})"
    )

    output = mm_mxfp8(
        input_fp8,
        weight_fp8.T,
        input_descale,
        weight_descale,
        out_dtype=torch.bfloat16,
        backend="cutlass",
    )

    assert output.shape == (m, n)
    assert torch.isfinite(output).all()


def test_trtllm_raises_for_linear_b_descale():
    a = torch.empty((1, 256), dtype=torch.float8_e4m3fn)
    b = torch.empty((256, 128), dtype=torch.float8_e4m3fn)
    a_descale = torch.empty((1024,), dtype=torch.uint8)
    b_descale = torch.empty((8, 128), dtype=torch.uint8)

    with pytest.raises(ValueError, match="2D linear scales are not supported"):
        gemm_base._trtllm_gemm_mxfp8_requirement(  # pyright: ignore[reportPrivateUsage]
            a,
            b,
            a_descale,
            b_descale,
        )


@pytest.mark.parametrize(
    "cc, suitable, expected",
    [
        ((10, 7), ["cudnn", "cute-dsl", "cutlass"], ["cutlass", "cute-dsl", "cudnn"]),
        ((10, 7), ["cutlass", "cute-dsl"], ["cutlass", "cute-dsl"]),
        ((10, 7), ["cutlass", "cudnn"], ["cutlass", "cudnn"]),
        ((10, 0), ["cutlass", "cute-dsl", "cudnn"], ["cutlass"]),
        ((10, 3), ["cutlass", "cute-dsl", "cudnn"], ["cutlass"]),
    ],
)
def test_mm_mxfp8_auto_ranks_cute_dsl_and_cudnn_after_cutlass_on_sm107(
    monkeypatch, cc, suitable, expected
):
    """Untuned ``backend="auto"`` calls keep CUTLASS first; on SM107 the autotuner also ranks the suitable CuTe-DSL and cuDNN backends."""
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.zeros(4, 128).to(torch.float8_e4m3fn)
    b = torch.zeros(128, 128).to(torch.float8_e4m3fn).t()
    sf = torch.zeros(512, dtype=torch.uint8)
    assert gemm_base._heuristic_func_mm_mxfp8(suitable, a, b, sf, sf) == expected


@pytest.mark.parametrize("override_shape", [True, False])
def test_mm_mxfp8_cudnn_runner_declined_graph_has_no_tactics(
    monkeypatch, override_shape
):
    """A cuDNN graph the backend declines yields no tactics, so ``auto`` tuning keeps the other candidates."""
    cudnn = pytest.importorskip("cudnn")
    runner = gemm_base._cudnn_mm_mxfp8_runner()
    monkeypatch.setattr(runner, "_use_override_shape", override_shape)

    def decline(*args, **kwargs):
        raise cudnn.cudnnGraphNotSupportedError("declined")

    monkeypatch.setattr(runner, "_get_override_graph", decline)
    monkeypatch.setattr(gemm_base, "build_cudnn_gemm_mxfp8_graph", decline)
    a = torch.zeros(128, 128).to(torch.float8_e4m3fn)
    b = torch.zeros(128, 128).to(torch.float8_e4m3fn).t()
    out = torch.empty(128, 128, dtype=torch.bfloat16)
    inputs = [a, b, None, None, torch.bfloat16, out, None]
    assert runner.get_valid_tactics(inputs, None) == []


def test_mm_mxfp8_cute_dsl_clc_scheduler_from_ten_waves():
    pytest.importorskip("cutlass")
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _mm_mxfp8_use_clc_scheduler

    def use_clc(tile, cluster, kernel_m, kernel_n, split_k=1):
        max_active_clusters = 148 // (cluster[0] * cluster[1])
        return _mm_mxfp8_use_clc_scheduler(
            tile, cluster, kernel_m, kernel_n, split_k, max_active_clusters
        )

    assert not use_clc((128, 128), (1, 1), 128, 3072)
    assert not use_clc((128, 128), (1, 1), 4096, 3072)
    assert use_clc((128, 128), (1, 1), 16384, 1536)
    assert not use_clc((128, 128), (1, 1), 16384, 1536, split_k=2)
    assert not use_clc((256, 128), (2, 1), 128, 128 * 739)
    assert use_clc((256, 128), (2, 1), 128, 128 * 740)
    assert use_clc((128, 128), (1, 1), 128, 128 * 65535)
    assert not use_clc((128, 128), (1, 1), 128, 128 * 65536)
    # CLC's grid cannot be capped, so a budget always selects static scheduling.
    with sm_budget(148):
        assert not use_clc((128, 128), (1, 1), 16384, 1536)


@pytest.mark.parametrize("m", [8192, 8, 32])
def test_mm_mxfp8_cute_dsl_clc_scheduler_matches_static(monkeypatch, m):
    """Compare both schedulers for every valid persistent tactic: all tile and
    cluster shapes on a multi-wave GEMM, and the narrow swap-AB tiles at small M."""
    _skip_if_unsupported("cute-dsl")
    cc = get_compute_capability(torch.device("cuda"))
    if cc not in ((10, 0), (10, 3)):
        pytest.skip("the CLC scheduler is part of the SM100/SM103 runner")
    # 0 = full tactic search; unset means the default shortlist.
    monkeypatch.setenv("FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS", "0")
    monkeypatch.setattr(gemm_base, "_CUTE_DSL_MM_MXFP8_KERNEL_CACHE", {})
    n, k = 3072, 1024
    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    mat2 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    input_mxfp8, mat2_mxfp8, input_descale, mat2_descale = _prepare_mxfp8_tensors(
        input,
        mat2,
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        "cute-dsl",
    )
    reference = torch.mm(input, mat2.T)
    static = torch.empty_like(reference)
    clc = torch.empty_like(reference)
    inputs = [input_mxfp8, mat2_mxfp8.T, input_descale, mat2_descale, torch.bfloat16]
    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(
        *cc, enable_pdl=False, out_dtype=torch.bfloat16
    )
    tactics = [
        t for t in runner.get_valid_tactics([*inputs, static, None], None) if t[-1] == 1
    ]
    if m > 32:
        assert any(t[1] != (1, 1) for t in tactics)
        assert any(t[0][0] == 256 for t in tactics)
    else:
        # The warp split-K runner's untuned fallback: persistent, N tile = M.
        tactics.append(((128, m), (1, 1), True, False, 1))
    for tactic in tactics:
        for out, use_clc in ((static, False), (clc, True)):
            out.fill_(float("nan"))
            monkeypatch.setattr(
                gemm_base,
                "_mm_mxfp8_use_clc_scheduler",
                lambda *args, use_clc=use_clc: use_clc,
            )
            runner([*inputs, out, None], tactic=tactic)
        _assert_cosine_similarity(reference, static, context=str(tactic))
        assert torch.equal(static.view(torch.int16), clc.view(torch.int16)), tactic
    assert len(gemm_base._CUTE_DSL_MM_MXFP8_KERNEL_CACHE) == 2 * len(set(tactics))


@pytest.mark.parametrize("backend", ["cute-dsl", "b12x"])
def test_mm_mxfp8_sm_budget_shrinks_grid(backend):
    _skip_if_unsupported(backend)
    if get_compute_capability(torch.device("cuda"))[0] == 8:
        pytest.skip("SM8x runs no CuTe-DSL kernel")
    m, n, k, budget = 4096, 3072, 3072, 8
    a, b, a_scale, b_scale = _prepare_mxfp8_tensors(
        torch.randn([m, k], device="cuda", dtype=torch.bfloat16),
        torch.randn([n, k], device="cuda", dtype=torch.bfloat16),
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        backend,
    )
    # Each cache with the number of blocks (CTAs) in one cluster of a key.
    caches = (
        (
            gemm_base._CUTE_DSL_MM_MXFP8_KERNEL_CACHE,
            lambda key: key[2][0] * key[2][1] * key[7],  # x split-K slices
        ),
        (
            gemm_base._CUTE_DSL_MM_MXFP8_SM107_KERNEL_CACHE,
            lambda key: key[1][0] * key[1][1],
        ),
        (
            gemm_mm_mxfp8_cute_dsl._B12X_MM_MXFP8_KERNEL_CACHE,
            lambda key: key[2][0] * key[2][1],
        ),
    )

    def run():
        AutoTuner.get().clear_cache()
        return mm_mxfp8(a, b.T, a_scale, b_scale, backend=backend)

    full = run()
    with sm_budget(budget):
        budgeted = run()
    _check_budgeted_kernels(caches, budget)
    torch.testing.assert_close(budgeted, full, rtol=0, atol=0)


def test_mm_mxfp8_sm_budget_keeps_static_scheduler(monkeypatch):
    """A GEMM past ten waves runs CLC, whose grid ignores the budget, so under
    a budget the same tactic must compile and run the static scheduler."""
    _skip_if_unsupported("cute-dsl")
    cc = get_compute_capability(torch.device("cuda"))
    if cc not in ((10, 0), (10, 3)):
        pytest.skip("the CLC scheduler is part of the SM100/SM103 runner")
    monkeypatch.setattr(gemm_base, "_CUTE_DSL_MM_MXFP8_KERNEL_CACHE", {})
    m, n, k, budget = 16384, 1536, 256, 8
    a, b, a_scale, b_scale = _prepare_mxfp8_tensors(
        torch.randn([m, k], device="cuda", dtype=torch.bfloat16),
        torch.randn([n, k], device="cuda", dtype=torch.bfloat16),
        SfLayout.layout_128x4,
        SfLayout.layout_128x4,
        "cute-dsl",
    )
    inputs = [a, b.T, a_scale, b_scale, torch.bfloat16]
    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(
        *cc, enable_pdl=False, out_dtype=torch.bfloat16
    )
    tactic = ((128, 128), (1, 1), False, False, 1)
    full = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    budgeted = torch.empty_like(full)
    runner([*inputs, full, None], tactic=tactic)
    with sm_budget(budget):
        runner([*inputs, budgeted, None], tactic=tactic)
    # Kernel cache keys: (device, key) unbudgeted, (device, key, budget) under
    # it; the last key field is the CLC choice.
    clc_by_budget = {
        key[2] if len(key) == 3 else None: key[1][-1]
        for key in gemm_base._CUTE_DSL_MM_MXFP8_KERNEL_CACHE
    }
    assert clc_by_budget == {None: True, budget: False}
    assert torch.equal(budgeted.view(torch.int16), full.view(torch.int16))


def _check_budgeted_kernels(caches, budget):
    # Kernels compiled under the budget carry it as a third key element and
    # launch at most `budget` SMs' worth of blocks (clusters x cluster size);
    # the unbudgeted ones launch more.
    budget_entries = [
        mac * ctas(key[1])
        for cache, ctas in caches
        for key, (_, mac) in cache.items()
        if len(key) == 3 and key[2] == budget
    ]
    assert budget_entries and all(sms <= budget for sms in budget_entries)
    assert (
        max(
            mac * ctas(key[1])
            for cache, ctas in caches
            for key, (_, mac) in cache.items()
        )
        > budget
    )


def test_mm_mxfp8_sm_budget_drops_oversized_split_k():
    """Split-K launches one cluster per output tile, so its grid cannot shrink:
    under a budget the runner offers only split-K tactics that fit, and the
    warp split-K runner (one block per output tile) is left out."""
    _skip_if_unsupported("cute-dsl")
    major, minor = get_compute_capability(torch.device("cuda"))
    if major != 10 or minor == 7:
        pytest.skip("SM100/SM103 split-K tactics only.")
    m, n, k, budget = 1, 8192, 8192, 100

    def split_k_blocks(tactics):
        # swapped: kernel M = n, kernel N = m; 128-row tiles
        return [-(-n // t[0][0]) * -(-m // t[0][1]) * t[4] for t in tactics if t[4] > 1]

    full = split_k_blocks(_mxfp8_cute_dsl_tactics(m, n, k))
    assert any(blocks > budget for blocks in full)
    with sm_budget(budget):
        assert all(
            blocks <= budget
            for blocks in split_k_blocks(_mxfp8_cute_dsl_tactics(m, n, k))
        )
        device = torch.device("cuda")
        inputs = [
            torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device).T,
            None,
            None,
            torch.bfloat16,
            torch.empty((m, n), dtype=torch.bfloat16, device=device),
            None,
        ]
        runners = gemm_base._cute_dsl_mxfp8_runners(
            major, minor, True, torch.bfloat16, inputs
        )
        assert len(runners) == 1


def test_mm_mxfp8_cudnn_refuses_strided_out_without_override_shape(monkeypatch):
    """The cuDNN requirement refuses a strided out when the override-shape path
    is unavailable, instead of writing it packed past the view (#10789)."""
    _skip_if_unsupported("cudnn")
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (10, 0))
    a = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn).t()
    # E8M0 127 is 1.0; the length is the 128x4 swizzled length for 128 rows, k=128.
    sf = torch.full((512,), 127, dtype=torch.uint8, device="cuda")
    buf = torch.zeros(128, 192, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="requires a contiguous out"):
        gemm_base._cudnn_mm_mxfp8_requirement(
            a, b, sf, sf, out=buf[:, :128], use_8x4_sf_layout=False, backend="cudnn"
        )


def test_mm_mxfp8_cudnn_requirement_returns_false_for_auto(monkeypatch):
    """backend="auto" drops cuDNN for a strided out instead of raising (#10789)."""
    _skip_if_unsupported("cudnn")
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: (10, 0))
    a = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn).t()
    sf = torch.full((512,), 127, dtype=torch.uint8, device="cuda")
    buf = torch.zeros(128, 192, dtype=torch.bfloat16, device="cuda")
    assert not gemm_base._cudnn_mm_mxfp8_requirement(
        a, b, sf, sf, out=buf[:, :128], use_8x4_sf_layout=False, backend="auto"
    )


def test_mm_mxfp8_cudnn_requires_contiguous_out_in_fallback_without_override_shape(
    monkeypatch,
):
    """Without the override-shape path, the tactic-failure fallback's per-shape
    graph still refuses a strided out instead of writing it packed (#10789)."""
    _skip_if_unsupported("cudnn")
    pytest.importorskip("cudnn")
    factory = gemm_base._cudnn_mm_mxfp8_runner
    factory.cache_clear()
    try:
        runner = factory()
        monkeypatch.setattr(runner, "_use_override_shape", False)
        a = torch.zeros(128, 128).to(torch.float8_e4m3fn)
        b = torch.zeros(128, 128).to(torch.float8_e4m3fn).t()
        sf = torch.full((512,), 127, dtype=torch.uint8)
        buf = torch.zeros(128, 192, dtype=torch.bfloat16)
        workspace = torch.zeros(1024, dtype=torch.uint8)
        inputs = [a, b, sf, sf, torch.bfloat16, buf[:, :128], workspace]
        with (
            pytest.warns(UserWarning, match="falling back to default tactic=-1"),
            pytest.raises(ValueError, match="requires a contiguous out"),
        ):
            runner.forward(inputs, tactic=0)
    finally:
        factory.cache_clear()


def test_mm_mxfp8_cudnn_fallback_retries_override_graph_for_strided_out(monkeypatch):
    """With the override-shape path, the tactic-failure fallback retries the
    override graph with tactic=-1, which writes a strided out in place (#10789)."""
    _skip_if_unsupported("cudnn")
    if get_compute_capability(torch.device("cuda"))[0] == 8:
        pytest.skip("SM8x runs no cuDNN MXFP8 kernel")
    pytest.importorskip("cudnn")
    if not gemm_base._is_cudnn_override_shape_available():
        pytest.skip("The cuDNN override-shape path requires cuDNN >= 9.23.1.")
    factory = gemm_base._cudnn_mm_mxfp8_runner
    factory.cache_clear()
    try:
        runner = factory()
        get_override_graph = runner._get_override_graph

        def fail_tuned_tactic(a, b, out, tactic=-1, shared=False):
            if tactic != -1:
                raise RuntimeError("simulated tactic failure")
            return get_override_graph(a, b, out, tactic=tactic, shared=shared)

        monkeypatch.setattr(runner, "_get_override_graph", fail_tuned_tactic)
        a = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn)
        b = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn).t()
        sf = torch.full((512,), 127, dtype=torch.uint8, device="cuda")
        # Zero inputs give a zero product: a packed write would leave view rows
        # at the sentinel and zero cells past the view.
        buf = torch.full((128, 192), -123.0, dtype=torch.bfloat16, device="cuda")
        workspace = torch.empty(
            gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda"
        )
        inputs = [a, b, sf, sf, torch.bfloat16, buf[:, :128], workspace]
        with pytest.warns(
            UserWarning,
            match=r"falling back to default tactic=-1.*simulated tactic failure",
        ):
            runner.forward(inputs, tactic=0)
        assert torch.all(buf[:, :128] == 0)
        assert torch.all(buf[:, 128:] == -123.0)
    finally:
        factory.cache_clear()


def test_mm_mxfp8_cudnn_allows_contiguous_out_without_override_shape(monkeypatch):
    """A contiguous out stays eligible on the strideless cuDNN path (#10789)."""
    _skip_if_unsupported("cudnn")
    pytest.importorskip("cudnn")
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    a = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn).t()
    sf = torch.full((512,), 127, dtype=torch.uint8, device="cuda")
    out = torch.empty(128, 128, dtype=torch.bfloat16, device="cuda")
    assert gemm_base._cudnn_mm_mxfp8_requirement(
        a, b, sf, sf, out=out, use_8x4_sf_layout=False, backend="cudnn"
    )


@pytest.mark.parametrize("cc", [(8, 0), (8, 9)])
def test_mm_mxfp8_cudnn_sm8x_emulation_allows_strided_out_without_override_shape(
    monkeypatch, cc
):
    """SM8x dispatches mm_mxfp8 to sm8x_mxfp8_runner for every backend, so a
    strided out stays eligible without the cuDNN override-shape path (#10789)."""
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: cc)
    a = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn)
    b = torch.zeros(128, 128, device="cuda").to(torch.float8_e4m3fn).t()
    # E8M0 127 is 1.0; the length is the 128x4 swizzled length for 128 rows, k=128.
    sf = torch.full((512,), 127, dtype=torch.uint8, device="cuda")
    buf = torch.zeros(128, 192, device="cuda", dtype=torch.bfloat16)
    assert gemm_base._cudnn_mm_mxfp8_requirement(
        a, b, sf, sf, out=buf[:, :128], use_8x4_sf_layout=False, backend="cudnn"
    )
    assert gemm_base._cudnn_mm_mxfp8_requirement(
        a, b, sf, sf, out=buf[:, :128], use_8x4_sf_layout=False, backend="auto"
    )
