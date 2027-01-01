# NOTE for future contributors (incl. AI agents): keep this file a SMALL curated
# smoke set. New coverage (shapes, dtypes, backends, randomized breadth) belongs in
# tests/gemm/test_unified_gemm_fuzz.py -- extend an adapter/axis there. Add cases
# here only as deliberate regression anchors or for paths the fuzzer cannot express.

import functools
import inspect
import math
import typing

import pytest
import torch
import torch.nn.functional as F

from flashinfer import autotune, mm_bf16
from flashinfer.autotuner import AutoTuner
from flashinfer.cute_dsl.availability import is_cute_dsl_available
from flashinfer.gemm.gemm_base import CUDNN_AVAILABLE
from flashinfer.gemm import is_cuda_tile_available
from flashinfer.utils import (
    LibraryError,
    get_compute_capability,
    is_sm100a_supported,
    is_sm120a_supported,
)
from tests.utils.test_helpers import pdl as pdl_helper
from tests.utils.test_helpers.pdl import late_store


# Curated smoke set. Randomized breadth over {m,n,k} x out-dtype x backend (tight
# elementwise oracle, determinism, autotune-winner validation) lives in
# tests/gemm/test_unified_gemm_fuzz.py's mm_bf16 adapter. The bias and pdl epilogue
# axes are NOT fuzzed -- each supported backend keeps a bias=True and pdl=True case
# here; plus one plain case per backend / out dtype / autotune mode.
_SMOKE_CASES = [
    # m, n, k, res_dtype, enable_bias, pdl, backend, auto_tuning
    (1, 1024, 2048, torch.bfloat16, True, False, "cudnn", False),
    (16, 4096, 1024, torch.float16, False, True, "cudnn", True),
    (64, 2048, 3072, torch.float32, True, True, "cudnn", False),
    (8, 1024, 1024, torch.bfloat16, False, False, "cutlass", True),
    (32, 4096, 3072, torch.float32, False, False, "cutlass", False),
    (1, 2048, 1024, torch.bfloat16, True, True, "tgv", False),
    (64, 1024, 2048, torch.bfloat16, False, True, "tgv", True),
    (16, 2048, 1024, torch.float32, True, True, "tgv", False),
    (16, 2048, 2048, torch.bfloat16, False, False, "cublaslt", True),
    (16, 2048, 2048, torch.bfloat16, True, False, "cublaslt", True),
    (8, 4096, 3072, torch.float16, False, False, "cublaslt", False),
    (1, 1024, 3072, torch.bfloat16, True, False, "tinygemm", False),
    (32, 1024, 1024, torch.bfloat16, False, False, "cutile", False),
    (25, 2048, 1024, torch.bfloat16, False, False, "cute-dsl", False),
    # Warp Split-K: tuned low-M with bias and PDL; M > 16 (32-token tile, tail rows)
    # on the default tactic; K above its tile bound (served by the other runners).
    (8, 768, 7168, torch.bfloat16, True, True, "cute-dsl", True),
    (17, 2304, 1536, torch.bfloat16, False, False, "cute-dsl", False),
    (8, 768, 8320, torch.bfloat16, False, False, "cute-dsl", False),
    (64, 4096, 2048, torch.bfloat16, False, False, "auto", True),
    (16, 2048, 2048, torch.bfloat16, False, True, "auto", True),
    (1, 2048, 3072, torch.float16, False, False, "auto", False),
]


@pytest.mark.parametrize(
    "m,n,k,res_dtype,enable_bias,pdl,backend,auto_tuning", _SMOKE_CASES
)
def test_mm_bf16(
    m: int,
    n: int,
    k: int,
    res_dtype: torch.dtype,
    enable_bias: bool,
    pdl: bool,
    backend: str,
    auto_tuning: bool,
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    compute_capability_number = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_compute_capability_supported(compute_capability_number):
        pytest.skip(
            f"mm_bf16 not supported on current compute capability."
            f"Detected sm{compute_capability_number}."
        )
    if backend != "auto":
        if not mm_bf16.is_backend_supported(backend, compute_capability_number):
            pytest.skip(
                f"{backend} backend not supported on current compute capability."
            )

    if backend == "cudnn" and not CUDNN_AVAILABLE:
        pytest.skip("cuDNN is not available on this system.")

    if backend == "cutile":
        if not is_cuda_tile_available():
            pytest.skip(
                "cuda-tile / tileiras compiler not available in this environment."
            )

    if backend == "cute-dsl":
        device = torch.device("cuda")
        if not (is_sm100a_supported(device) or is_sm120a_supported(device)):
            pytest.skip(
                "CuTeDSL low-M backend requires SM100/SM103/SM107 or SM120 with "
                "CUDA 12.8+."
            )

        if not is_cute_dsl_available():
            pytest.skip("nvidia-cutlass-dsl is not available.")
        if res_dtype != torch.bfloat16:
            pytest.skip("CuTeDSL low-M backend requires BF16 output.")

    if backend == "cutlass" and enable_bias:
        pytest.skip("mm_bf16 with CUTLASS backend does not support bias arguments.")
    if backend == "cutile" and (enable_bias or pdl):
        pytest.skip(
            "mm_bf16 with cuTile backend does not support bias or pdl arguments."
        )
    if res_dtype == torch.float16 and backend == "tgv":
        pytest.skip("mm_bf16 with TGV backend does not support float16 output.")
    if res_dtype != torch.bfloat16 and backend == "tinygemm":
        pytest.skip(
            "mm_bf16 with TinyGEMM backend does not support specifying non-bfloat16 result dtypes."
        )
    # cuDNN on SM103 does not support bf16 input -> fp16 output
    if (
        backend == "cudnn"
        and compute_capability_number == 103
        and res_dtype == torch.float16
    ):
        pytest.skip("cuDNN bf16 GEMM with fp16 output not supported on SM103.")

    torch.manual_seed(42)
    input = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    mat2 = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)

    if enable_bias:
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        reference = F.linear(input, mat2, bias)
    else:
        bias = None
        reference = torch.mm(input, mat2.T)

    out = torch.empty([m, n], device="cuda", dtype=res_dtype)
    if (
        backend == "cute-dsl"
        and is_sm120a_supported(torch.device("cuda"))
        and k % 256
        and k // 128 > 64
    ):
        # SM120 has no cluster Split-K, and this K is neither within the warp
        # Split-K tile bound nor a direct K tiling.
        with pytest.raises(ValueError, match="on SM120"):
            mm_bf16(input, mat2.T, bias, pdl, out, res_dtype, backend)
        return
    with autotune(auto_tuning):
        mm_bf16(input, mat2.T, bias, pdl, out, res_dtype, backend)

    cos_sim = F.cosine_similarity(reference.reshape(-1), out.reshape(-1), dim=0)
    assert cos_sim > 0.99
    if backend == "cute-dsl":
        fp32_reference = F.linear(
            input.float(), mat2.float(), bias.float() if bias is not None else None
        ).to(res_dtype)
        torch.testing.assert_close(out, fp32_reference, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("backend", ["cudnn", "cublaslt", "auto"])
@pytest.mark.parametrize("operand", ["out", "bias"])
def test_mm_bf16_rejects_strided_out_and_bias(backend, operand):
    if backend != "auto":
        _skip_unless_supported(backend)
    a = torch.empty((3, 512), device="cuda", dtype=torch.bfloat16)
    b = torch.empty((256, 512), device=a.device, dtype=a.dtype).T
    shape = (3, 512) if operand == "out" else (512,)
    strided = torch.empty(shape, device=a.device, dtype=a.dtype)[..., ::2]

    with pytest.raises(ValueError, match=f"requires contiguous {operand}"):
        mm_bf16(a, b, backend=backend, **{operand: strided})


@pytest.mark.parametrize("backend", ["cudnn", "cutlass", "cublaslt"])
def test_mm_bf16_rejects_row_padded_out(backend):
    _skip_unless_supported(backend)
    a = torch.empty((3, 512), device="cuda", dtype=torch.bfloat16)
    b = torch.empty((256, 512), device=a.device, dtype=a.dtype).T
    # Each row starts at an aligned address, but the row stride exceeds n.
    out = torch.empty((3, 264), device=a.device, dtype=a.dtype)[:, :256]
    with pytest.raises(ValueError, match="requires contiguous out"):
        mm_bf16(a, b, out=out, backend=backend)


@pytest.mark.parametrize("backend", ["cudnn", "cublaslt", "auto"])
@pytest.mark.parametrize("operand", ["a", "b", "out", "bias"])
def test_mm_bf16_rejects_misaligned_addresses(backend, operand):
    if backend != "auto":
        _skip_unless_supported(backend)
    shapes = {"a": (3, 512), "b": (256, 512), "out": (3, 256), "bias": (256,)}
    tensors = {}
    for name, shape in shapes.items():
        offset = int(name == operand)
        storage = torch.empty(
            math.prod(shape) + offset, device="cuda", dtype=torch.bfloat16
        )
        tensors[name] = storage[offset:].view(shape)
    tensors["b"] = tensors["b"].T

    with pytest.raises(ValueError, match=f"requires 16-byte aligned {operand}"):
        mm_bf16(backend=backend, **tensors)


@pytest.mark.parametrize("backend", ["auto", "cudnn"])
@pytest.mark.parametrize("padded", [False, True])
def test_mm_bf16_autotune_weight_layouts(monkeypatch, backend, padded):
    """Autotuning stages dense and padded weights in the cold-chain arena."""
    if not is_sm100a_supported(torch.device("cuda")):
        pytest.skip("The cold-chain BF16 tuning config is used on SM100-family.")
    if backend == "cudnn" and not CUDNN_AVAILABLE:
        pytest.skip("cuDNN is not available on this system.")

    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    torch.manual_seed(0)
    a = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(256, 640 if padded else 512, device="cuda", dtype=torch.bfloat16)
    b = w[:, :512].T
    with autotune(True, tuning_buckets=[16]):
        out = mm_bf16(a, b, backend=backend)
    torch.testing.assert_close(out, a @ b, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("n,k", [(1, 2560), (12, 5120)])
def test_mm_bf16_autotune_unaligned_n(monkeypatch, n, k):
    """Tuning auto must skip CUTLASS, not abort, when N breaks its 16-byte rows.

    N=1 is an MoE shared_expert_gate, N=12 a linear-attention in_proj_ba at TP8.
    """
    if not is_sm100a_supported(torch.device("cuda")):
        pytest.skip("The CUTLASS BF16 backend is used on SM100-family.")

    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())

    # Correctness alone does not pin this down: the tuner already caught
    # CUTLASS's host-side can_implement rejection and moved on, so the result
    # was right either way. Assert the shape never reaches CUTLASS at all.
    profiled = set()
    profile_single_kernel = AutoTuner._profile_single_kernel

    def record_runner(self, runner, *args, **kwargs):
        profiled.add(type(runner).__name__)
        return profile_single_kernel(self, runner, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", record_runner)

    torch.manual_seed(0)
    a = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    with autotune(True, tuning_buckets=[1, 32, 64]):
        mm_bf16(a, w.T, backend="auto")

    assert profiled, "autotuning profiled nothing, so the assertion below is vacuous"
    assert "CutlassBf16GemmRunner" not in profiled, profiled

    for m in (1, 32, 64):
        out = mm_bf16(a[:m], w.T, backend="auto")
        reference = (a[:m].float() @ w.float().T).to(torch.bfloat16)
        torch.testing.assert_close(out, reference, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize(
    "backend,runner", [("tgv", "TGVRunner"), ("tinygemm", "TinyGemmBf16GemmRunner")]
)
@pytest.mark.parametrize("k", [2049, 2052])
def test_mm_bf16_tma_unaligned_k(monkeypatch, backend, runner, k):
    """TGV/TinyGEMM need K % 8 == 0 (TMA strides): reject them, keep them out of auto."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    cc_num = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_backend_supported(backend, cc_num):
        pytest.skip(f"{backend} backend not supported on current compute capability.")

    torch.manual_seed(0)
    a = torch.randn(16, k, device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn(128, k, device="cuda", dtype=torch.bfloat16) * 0.1
    with pytest.raises(ValueError, match="requires K divisible by 8"):
        mm_bf16(a, w.T, backend=backend)

    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    profiled = set()
    profile_single_kernel = AutoTuner._profile_single_kernel

    def record_runner(self, runner, *args, **kwargs):
        profiled.add(type(runner).__name__)
        return profile_single_kernel(self, runner, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", record_runner)

    with autotune(True, tuning_buckets=[1, 16]):
        mm_bf16(a, w.T, backend="auto")
    assert profiled, "autotuning profiled nothing, so the assertion below is vacuous"
    assert runner not in profiled, profiled

    for m in (1, 16):
        out = mm_bf16(a[:m], w.T, backend="auto")
        reference = (a[:m].float() @ w.float().T).to(torch.bfloat16)
        torch.testing.assert_close(out, reference, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("pdl", [False, True])
def test_mm_bf16_tgv_single_element_output(pdl):
    """M = N = 1: the 1x1 output's batch dim also has stride 1."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    cc_num = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_backend_supported("tgv", cc_num):
        pytest.skip("TGV backend not supported on current compute capability.")

    torch.manual_seed(0)
    a = torch.randn(1, 2560, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1, 2560, device="cuda", dtype=torch.bfloat16)
    out = mm_bf16(a, w.T, pdl=pdl, backend="tgv")
    reference = (a.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, reference, rtol=2e-2, atol=5e-2)


# 1-CTA and 2-CTA tiles of each cta_m, then SM107-only ids.
_TGV_TACTICS = [0, 1, 12, 15, 18, 24, 28, 29, 39, 46]


@pytest.mark.parametrize("tactic", _TGV_TACTICS)
@pytest.mark.parametrize("enable_bias", [False, True])
def test_mm_bf16_tgv_tactic(monkeypatch, tactic, enable_bias):
    """tactic= runs that TGV tile, skips the autotuner, and the FP32 output
    rounds to the BF16 output bit for bit."""
    _skip_unless_runnable("tgv")
    from flashinfer.gemm.kernels import tgv_gemm_cute_ext

    if tactic not in tgv_gemm_cute_ext.get_tgv_cute_ext_valid_tactics(
        torch.device("cuda")
    ):
        pytest.skip(f"TGV tactic {tactic} is SM107-only.")

    m, n, k = 40, 1056, 2048
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if enable_bias else None

    run = tgv_gemm_cute_ext.run_tgv_cute_ext
    tactics = []

    def record(*args):
        tactics.append(args[-1])
        return run(*args)

    monkeypatch.setattr(tgv_gemm_cute_ext, "run_tgv_cute_ext", record)
    with autotune(True):
        out_bf16 = mm_bf16(a, w.T, bias, True, backend="tgv", tactic=tactic)
        out_fp32 = mm_bf16(
            a, w.T, bias, True, out_dtype=torch.float32, backend="tgv", tactic=tactic
        )
    assert tactics == [tactic, tactic]

    reference = F.linear(a.float(), w.float(), None if bias is None else bias.float())
    torch.testing.assert_close(out_fp32, reference, rtol=1e-4, atol=1e-3)
    assert torch.equal(out_fp32.to(torch.bfloat16), out_bf16)


def test_mm_bf16_tgv_tactic_rejects():
    _skip_unless_runnable("tgv")
    from flashinfer.gemm.kernels import tgv_gemm_cute_ext

    a = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16).T
    with pytest.raises(ValueError, match="backend='tgv' or backend='cute-dsl'"):
        mm_bf16(a, b, backend="cudnn", tactic=1)
    with pytest.raises(ValueError, match="backend='tgv' or backend='cute-dsl'"):
        mm_bf16(a, b, backend="auto", tactic=1)
    num_tactics = tgv_gemm_cute_ext.get_tgv_cute_ext_tactic_num()
    with pytest.raises(ValueError, match="not valid"):
        mm_bf16(a, b, backend="tgv", tactic=num_tactics)
    with pytest.raises(ValueError, match="not valid"):
        mm_bf16(a, b, backend="tgv", tactic=-1)
    # skip_check=True skips the requirement checks; the tactic path still guards.
    with pytest.raises(ValueError, match="backend='tgv'"):
        mm_bf16(a, b, backend="cudnn", tactic=1, skip_check=True)
    with pytest.raises(ValueError, match="backend='tgv'"):
        mm_bf16(a, b, backend="tgv", tactic=-1, skip_check=True)
    with pytest.raises(ValueError):
        mm_bf16(a[:, :1020], b[:1020], backend="tgv", tactic=1, skip_check=True)
    valid = tgv_gemm_cute_ext.get_tgv_cute_ext_valid_tactics(torch.device("cuda"))
    if 29 not in valid:  # SM100/SM103: an SM107-only id is rejected
        with pytest.raises(ValueError):
            mm_bf16(a, b, backend="tgv", tactic=29)
    with pytest.raises(ValueError, match="batch_invariant"):
        mm_bf16(a, b, backend="auto", batch_invariant=True, tactic=1)
    with pytest.raises(ValueError, match="TGV backend supports bfloat16"):
        mm_bf16(a, b, out_dtype=torch.float16, backend="tgv")


def test_tgv_runner_validates_cached_tactics(monkeypatch):
    """validate_tactic accepts exactly the ids get_valid_tactics offers on the arch."""
    _skip_unless_runnable("tgv")
    from flashinfer.gemm.gemm_base import _tgv_gemm_runner
    from flashinfer.gemm.kernels import tgv_gemm_cute_ext

    runner = _tgv_gemm_runner(torch.bfloat16, True)
    a = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16).T
    out = torch.empty(8, 256, device="cuda", dtype=torch.bfloat16)
    inputs = [a, b, None, False, out]
    first_sm107 = tgv_gemm_cute_ext._TGV_CUTE_EXT_FIRST_SM107_TACTIC
    num_tactics = tgv_gemm_cute_ext.get_tgv_cute_ext_tactic_num()
    assert first_sm107 < num_tactics

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 0))
    assert runner.validate_tactic(inputs, -1)
    assert runner.validate_tactic(inputs, 0)
    assert runner.validate_tactic(inputs, first_sm107 - 1)
    assert not runner.validate_tactic(inputs, first_sm107)  # SM107 only
    assert not runner.validate_tactic(inputs, num_tactics)
    assert not runner.validate_tactic(inputs, [0, 1])
    assert not runner.validate_tactic(inputs, True)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 7))
    assert runner.validate_tactic(inputs, first_sm107)
    assert runner.validate_tactic(inputs, num_tactics - 1)
    assert not runner.validate_tactic(inputs, num_tactics)


def test_mm_bf16_tgv_cached_tactic_is_revalidated(monkeypatch, tmp_path):
    """A cache entry whose key matches but whose TGV tactic does not exist on
    this GPU is a cache miss (fallback tactic), not a ValueError at run time."""
    _skip_unless_runnable("tgv")
    import json
    from unittest.mock import patch

    from flashinfer.autotuner import autotuner as autotuner_module
    from flashinfer.gemm.kernels import tgv_gemm_cute_ext

    torch.manual_seed(0)
    a = torch.randn(16, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16)
    tuner = AutoTuner.get()
    tuner.clear_cache()

    # The cache key of this call, as the autotuner builds it.
    seen: dict = {}
    choose_one = AutoTuner.choose_one

    def spy(self, custom_op, runners, tuning_config, inputs, **kwargs):
        seen.update(op=custom_op, runner=runners[0], config=tuning_config)
        seen["inputs"] = inputs
        return choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", spy)
    with autotune(False):
        mm_bf16(a, w.T, None, True, backend="tgv")
    runner, inputs = seen["runner"], seen["inputs"]
    assert type(runner).__name__ == "TGVRunner"
    key = AutoTuner._get_cache_key(
        seen["op"],
        runner,
        tuner._get_input_sizes(inputs),
        seen["config"],
        runner.get_cache_key_extras(inputs),
    ).file_key

    run = tgv_gemm_cute_ext.run_tgv_cute_ext
    ran: list = []

    def record(*args):
        ran.append(args[-1])
        return run(*args)

    monkeypatch.setattr(tgv_gemm_cute_ext, "run_tgv_cute_ext", record)

    def run_with_cached_tactic(tactic):
        path = tmp_path / f"tactic_{tactic}.json"
        path.write_text(json.dumps({key: ["TGVRunner", tactic]}))
        tuner.clear_cache()
        tuner._logged_invalid_tactic.clear()
        ran.clear()
        with (
            patch.object(autotuner_module.logger, "warning") as warn,
            autotune(False, cache=str(path)),
        ):
            mm_bf16(a, w.T, None, True, backend="tgv")
        warnings = [str(c.args[0]) for c in warn.call_args_list]
        return ran[:], any("failed revalidation" in m for m in warnings)

    valid = tgv_gemm_cute_ext.get_tgv_cute_ext_valid_tactics(a.device)
    default = tgv_gemm_cute_ext.get_tgv_cute_ext_default_tactic()
    hit = next(t for t in valid if t != default)
    assert run_with_cached_tactic(hit) == ([hit], False)

    num_tactics = tgv_gemm_cute_ext.get_tgv_cute_ext_tactic_num()
    assert run_with_cached_tactic(num_tactics) == ([default], True)
    first_sm107 = tgv_gemm_cute_ext._TGV_CUTE_EXT_FIRST_SM107_TACTIC
    if first_sm107 not in valid:  # SM107-only id on another arch
        assert run_with_cached_tactic(first_sm107) == ([default], True)
    tuner.clear_cache()


def test_tgv_cute_ext_kernel_name():
    """Profiles name the TGV kernel after its config, through ``__repr__``."""
    _skip_unless_runnable("tgv")
    import cutlass

    from flashinfer.gemm.kernels.tgv_gemm_cute_ext import TgvGemmCuteExtKernel

    kernel = TgvGemmCuteExtKernel(
        cta_m=64, cta_n=16, use_2cta=True, use_pdl=True, out_dtype=cutlass.Float32
    )
    assert (
        repr(kernel) == "TgvGemmCuteExtKernel_cta64x16x128_2cta1_pdl1_bias0_outfloat32"
    )


def test_mm_bf16_tinygemm_pdl_waits_for_bias(monkeypatch):
    """tinygemm consumes a bias produced by the preceding PDL kernel."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    cc_num = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_backend_supported("tinygemm", cc_num):
        pytest.skip("tinygemm backend not supported on current compute capability.")

    # Keep the producer alive through the first launch of the PDL instantiation.
    monkeypatch.setattr(pdl_helper, "_LATE_STORE_SPIN_CYCLES", 1_000_000_000)
    torch.cuda.init()
    torch.cuda.synchronize()
    # The middle shape routes to a generated tcgen05 PDL program; the other two
    # stay on tinygemm2_sm100.
    for m, n, k in ((8, 768, 7168), (28, 2048, 3072), (1, 4096, 4096)):
        torch.manual_seed(42)
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        # Warm the JIT module before launching a producer that stays alive while
        # the dependent kernel is launched.  This launch must not request PDL
        # because there is no preceding programmatic-launch producer.
        expected = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        mm_bf16(a, weight.T, bias, pdl=False, out=expected, backend="tinygemm")
        out = torch.empty_like(expected)

        from flashinfer.gemm import routergemm

        if cc_num == 90:
            program = routergemm._tinygemm2_wgmma_program(a, weight, True, True)
            # No wgmma window admits (8, 768, 7168); that shape keeps the reference.
            if (m, n, k) == (8, 768, 7168):
                assert program is None
            else:
                assert program is not None
        elif cc_num in (100, 103, 107):
            program = routergemm._tinygemm2_tcgen05_program(a, weight, out, True, True)
            if (m, n, k) == (28, 2048, 3072):
                assert program == "PACKED_PDL"
            else:
                assert program is None
                assert routergemm._use_tinygemm2_sm100(a.device)
        else:
            assert cc_num in (110, 120, 121)
            assert (
                routergemm._tinygemm2_tcgen05_program(a, weight, out, True, True)
                is None
            )
            assert not routergemm._use_tinygemm2_sm100(a.device)
        torch.cuda.synchronize()

        # late_store takes an int32 destination.  The alias updates the first two
        # bf16 bias entries as one raw word after triggering the dependent launch.
        words = bias.view(torch.int32)
        expected_word = words[0].item()

        # Warm the PDL specialization with a producer that writes the current
        # value.  The actual late store below must not overlap first-use loading.
        pdl_helper.late_store(words[:1], expected_word)
        mm_bf16(a, weight.T, bias, pdl=True, out=out, backend="tinygemm")
        torch.cuda.synchronize()

        words[0] = 0
        pdl_helper.late_store(words[:1], expected_word)

        mm_bf16(a, weight.T, bias, pdl=True, out=out, backend="tinygemm")
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "n,k,out_dtype,supported",
    [
        (12, 2560, torch.bfloat16, False),
        (16, 2564, torch.bfloat16, False),
        (12, 2560, torch.float32, True),
    ],
)
def test_mm_bf16_cutlass_alignment(n, k, out_dtype, supported):
    """CUTLASS needs K % 8 == 0 and 16-byte output rows; reject others up front."""
    compute_capability = get_compute_capability(torch.device("cuda"))
    cc_num = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_backend_supported("cutlass", cc_num):
        pytest.skip("cutlass backend not supported on current compute capability.")

    torch.manual_seed(0)
    a = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    if not supported:
        with pytest.raises(ValueError, match="CUTLASS backend requires K divisible"):
            mm_bf16(a, w.T, out_dtype=out_dtype, backend="cutlass")
        return
    out = mm_bf16(a, w.T, out_dtype=out_dtype, backend="cutlass")
    torch.testing.assert_close(out, a.float() @ w.float().T, rtol=2e-2, atol=5e-2)


def test_mm_bf16_cutile_rejects_bias_and_pdl():
    """The v1 cuTile path is alpha=1/beta=0 and ignores bias / pdl — must raise.

    Output dtype, on the other hand, supports bf16 / fp16 / fp32 via the
    polymorphic store epilogue, so it is exercised in the main parametrized
    matrix above rather than rejected here.
    """
    compute_capability = get_compute_capability(torch.device("cuda"))
    cc_num = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_backend_supported("cutile", cc_num):
        pytest.skip("cuTile backend not supported on current compute capability.")
    if not is_cuda_tile_available():
        pytest.skip("cuda-tile / tileiras compiler not available in this environment.")

    # a is (m, k) = (64, 1024); b is (n, k) = (2048, 1024); b.T is (k, n) = (1024, 2048)
    a = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(64, 2048, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ignores `bias`"):
        mm_bf16(a, b.T, bias, False, out, torch.bfloat16, backend="cutile")
    with pytest.raises(ValueError, match="ignores `pdl`"):
        mm_bf16(a, b.T, None, True, out, torch.bfloat16, backend="cutile")


def test_mm_bf16_cutile_repeat_uses_tune_cache():
    """Second call on the same shape must reuse the cached autotune result.

    Cache hits reproduce the first call's output bit-for-bit (no kernel
    re-tune, no autotune RNG state to diverge). We use ``assert_close`` with
    rtol=atol=0 — a strict-inequality threshold like ``cos_sim > 0.999`` is
    unsafe in bf16 because the rhs rounds to 1.0 and ``1.0 > 1.0`` is False
    even when the kernel is correct.
    """
    compute_capability = get_compute_capability(torch.device("cuda"))
    cc_num = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_backend_supported("cutile", cc_num):
        pytest.skip("cuTile backend not supported on current compute capability.")
    if not is_cuda_tile_available():
        pytest.skip("cuda-tile / tileiras compiler not available in this environment.")

    # Shape (m, n, k) = (64, 2048, 1024). mm_bf16(a, b.T) → (m, n).
    a = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(64, 2048, device="cuda", dtype=torch.bfloat16)

    # First call: warms tune cache.
    mm_bf16(a, b.T, None, False, out, torch.bfloat16, backend="cutile")
    out_first = out.clone()
    # Second call: must produce the same result and not raise.
    mm_bf16(a, b.T, None, False, out, torch.bfloat16, backend="cutile")
    torch.testing.assert_close(
        out_first,
        out,
        rtol=0,
        atol=0,
        msg="tune-cache reuse produced divergent output",
    )


def test_cublaslt_bf16_runner_zero_algos(monkeypatch):
    """No candidate algorithms means nothing to profile; the default still runs."""
    from flashinfer.gemm.gemm_base import get_mm_bf16_cublaslt_module
    from flashinfer.utils import get_compute_capability

    compute_capability = get_compute_capability(torch.device("cuda"))
    cc_num = compute_capability[0] * 10 + compute_capability[1]
    if not mm_bf16.is_backend_supported("cublaslt", cc_num):
        pytest.skip("cublaslt backend not supported on this GPU")

    runner = get_mm_bf16_cublaslt_module().cublaslt_bf16_gemm_runner()

    m, n, k = 16, 1024, 1024
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).transpose(-2, -1)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    inputs = [a, b, None, None, out, workspace]

    # The runner is memoized; monkeypatch so the stub does not outlive the test.
    monkeypatch.setattr(runner, "_get_algos", lambda _inputs: [], raising=False)
    assert runner.get_valid_tactics(inputs, None) == []
    runner.forward(inputs)
    cos_sim = F.cosine_similarity((a @ b).reshape(-1), out.reshape(-1), dim=0)
    assert cos_sim > 0.99


@pytest.mark.parametrize("pdl", [False, True])
def test_mm_bf16_cute_dsl_direct_fallback(pdl: bool):
    """The no-autotune fallback uses direct in its measured crossover band."""
    if get_compute_capability(torch.device("cuda")) not in (
        (10, 0),
        (10, 3),
        (10, 7),
        (12, 0),
    ):
        pytest.skip("CuTeDSL low-M backend requires SM100/SM103/SM107/SM120.")

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    m, n, k = 1, 256, 8192
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    out = mm_bf16(a, b.T, pdl=pdl, backend="cute-dsl")
    reference = a @ b.T
    cos_sim = F.cosine_similarity(reference.reshape(-1), out.reshape(-1), dim=0)
    assert cos_sim > 0.99


@pytest.mark.parametrize("enable_bias", [False, True])
def test_mm_bf16_cute_dsl_one_stage_splitk(enable_bias: bool):
    """K=128 exercises the shallow one-stage tensor-core pipeline."""
    if get_compute_capability(torch.device("cuda")) not in (
        (10, 0),
        (10, 3),
        (10, 7),
        (12, 0),
    ):
        pytest.skip("CuTeDSL low-M backend requires SM100/SM103/SM107/SM120.")

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    m, n, k = 1, 1024, 128
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    bias = (
        torch.randn((n,), device="cuda", dtype=torch.bfloat16) if enable_bias else None
    )
    out = mm_bf16(a, b.T, bias=bias, pdl=True, backend="cute-dsl")
    reference = F.linear(a, b, bias)
    cos_sim = F.cosine_similarity(reference.reshape(-1), out.reshape(-1), dim=0)
    assert cos_sim > 0.99


def test_mm_bf16_cute_dsl_warp_splitk_pdl_waits_for_bias():
    if get_compute_capability(torch.device("cuda")) not in (
        (10, 0),
        (10, 3),
        (10, 7),
        (12, 0),
    ):
        pytest.skip("CuTeDSL low-M backend requires SM100/SM103/SM107/SM120.")

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
        default_tactic,
        run_warp_splitk_dense,
    )

    m, n, k = 8, 768, 7168
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)
    bias[:2] = 8.0
    tactic = default_tactic(m, n, k)

    def run():
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        return run_warp_splitk_dense(a, b.T, out, True, tactic, bias)

    expected = run()

    words = bias.view(torch.int32)[:1]
    value = words.item()
    words.fill_(0)
    stale_bias_out = run()
    # BF16 rounding must not hide a premature read of the zeroed bias word.
    assert not torch.equal(stale_bias_out[:, :2], expected[:, :2])

    # The first two bias elements are what the previous kernel is still producing.
    # No other kernel may run between that producer and the GEMM.
    late_store(words, value)
    out = run()

    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("enable_bias", [False, True])
@pytest.mark.parametrize(
    "m, n, tactic",
    [
        (1, 6016, None),
        (8, 6016, None),
        (32, 6016, None),
        (8, 752, None),
        (16, 752, None),
        (8, 6016, (32, 8, 256, 11, 2)),
        (16, 6016, (32, 16, 256, 9, 2)),
        (32, 6016, (32, 32, 256, 6, 2)),
    ],
)
def test_warp_splitk_fp32_output(m, n, tactic, enable_bias):
    """FP32 output matches an FP32 reference, and rounds to the BF16 output bit for bit."""
    if get_compute_capability(torch.device("cuda")) not in (
        (10, 0),
        (10, 3),
        (10, 7),
        (12, 0),
    ):
        pytest.skip("CuTeDSL low-M backend requires SM100/SM103/SM107/SM120.")
    if tactic is not None and is_sm120a_supported(torch.device("cuda")):
        pytest.skip("The pinned tactics need more SMEM than SM120 has per CTA.")

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
        WarpSplitKTactic,
        default_tactic,
        run_warp_splitk_dense,
    )

    k = 7168
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / k**0.5
    bias = (
        torch.randn((n,), device="cuda", dtype=torch.bfloat16) if enable_bias else None
    )
    tactic = default_tactic(m, n, k) if tactic is None else WarpSplitKTactic(*tactic)

    out_bf16 = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out_fp32 = torch.empty((m, n), device="cuda", dtype=torch.float32)
    run_warp_splitk_dense(a, b.T, out_bf16, True, tactic, bias)
    run_warp_splitk_dense(a, b.T, out_fp32, True, tactic, bias)

    reference = F.linear(a.float(), b.float(), None if bias is None else bias.float())
    torch.testing.assert_close(out_fp32, reference, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_fp32.to(torch.bfloat16), out_bf16, rtol=0, atol=0)


@pytest.mark.parametrize("pdl", [False, True])
def test_mm_bf16_cute_dsl_low_m_only(monkeypatch, pdl):
    """backend="cute-dsl" serves M <= 32 only, except on SM107, where a
    persistent kernel serves larger M. Under "auto", a larger M still lists the
    low-M runners (one large-M warm-up tunes the M <= 32 buckets), cuBLASLt
    only once, as its own backend, and not the SM107 persistent runner."""
    if get_compute_capability(torch.device("cuda")) not in (
        (10, 0),
        (10, 3),
        (10, 7),
        (12, 0),
    ):
        pytest.skip("CuTeDSL low-M backend requires SM100/SM103/SM107/SM120.")

    from flashinfer.gemm import gemm_base

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    a = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16).T
    from flashinfer.cute_dsl.availability import is_rubin_cute_dsl_available

    if get_compute_capability(a.device) == (10, 7) and is_rubin_cute_dsl_available():
        if pdl:
            with pytest.raises(ValueError, match="PDL"):
                mm_bf16(a, b, pdl=pdl, backend="cute-dsl")
        else:
            out = mm_bf16(a, b, pdl=pdl, backend="cute-dsl")
            torch.testing.assert_close(out, a @ b, rtol=2e-2, atol=5e-2)
    else:
        with pytest.raises((ValueError, LibraryError), match="SM107"):
            mm_bf16(a, b, pdl=pdl, backend="cute-dsl")

    choose_one = AutoTuner.choose_one
    runner_lists = []

    def record(self, custom_op, runners, *args, **kwargs):
        if custom_op.startswith("bf16_gemm"):
            runner_lists.append(runners)
        return choose_one(self, custom_op, runners, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", record)
    out = mm_bf16(a, b, pdl=pdl, backend="auto")
    (runners,) = runner_lists
    names = [type(runner).__name__ for runner in runners]
    assert sum("Cublaslt" in name for name in names) == 1, names
    cute_runners = [r for r in runners if isinstance(r, gemm_base._CuteDSLBf16Runner)]
    assert cute_runners, names
    assert "CuteDSLSm107PersistentBf16Runner" not in names, names
    # Under backend="auto" at M = 64, only cluster split-K offers pruned tactics
    # (<= 8); direct and warp split-K remain capped at M <= 32, and cluster
    # split-K offers none above M = 256.
    auto_inputs = [a, b, None, pdl, torch.empty_like(out)]
    a257 = torch.empty(257, a.shape[1], device=a.device, dtype=a.dtype)
    inputs_257 = [
        a257,
        b,
        None,
        pdl,
        torch.empty(257, b.shape[1], device=a.device, dtype=a.dtype),
    ]
    for runner in cute_runners:
        tactics = runner.get_valid_tactics(auto_inputs, None)
        if type(runner).__name__ == "CuteDSLSplitKBf16Runner":
            assert 1 <= len(tactics) <= 8, tactics
            assert runner.get_valid_tactics(inputs_257, None) == []
        else:
            assert tactics == [], type(runner).__name__
    torch.testing.assert_close(out, a @ b, rtol=2e-2, atol=5e-2)


def test_mm_bf16_cute_dsl_explicit_tactic(monkeypatch):
    """mm_bf16(..., backend="cute-dsl", tactic=...) runs cluster split-K, warp
    split-K, or direct directly and bypasses AutoTuner (even inside autotune())."""
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("CuTeDSL backend requires SM100/SM103/SM107.")

    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    from flashinfer.gemm import SplitKTactic

    def fail_choose_one(*args, **kwargs):
        raise AssertionError("explicit cute-dsl tactic must bypass AutoTuner")

    monkeypatch.setattr(AutoTuner, "choose_one", fail_choose_one)

    w = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16) / (2048**0.5)
    bias = torch.randn(1024, device="cuda", dtype=torch.bfloat16)

    for m, tactic, use_bias in (
        (64, (64, 64, 2, 4), False),
        (128, SplitKTactic(128, 128, 2, 2), True),
    ):
        a = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        b_vec = bias if use_bias else None
        with autotune(True):
            out = mm_bf16(a, w.T, b_vec, True, backend="cute-dsl", tactic=tactic)
        ref = a.float() @ w.float().T + (b_vec.float() if use_bias else 0.0)
        torch.testing.assert_close(out, ref.bfloat16(), rtol=2e-2, atol=2e-2)

    a16 = torch.randn(16, 2048, device="cuda", dtype=torch.bfloat16)
    with autotune(True):
        out16 = mm_bf16(
            a16, w.T, bias, True, backend="cute-dsl", tactic=(16, 16, 256, 4, 2)
        )
    ref16 = (a16.float() @ w.float().T + bias.float()).bfloat16()
    torch.testing.assert_close(out16, ref16, rtol=2e-2, atol=2e-2)
    a33 = torch.randn(33, 2048, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"M must be in \[1, 32\]"):
        mm_bf16(a33, w.T, bias, True, backend="cute-dsl", tactic=(16, 16, 256, 4, 2))
    a257 = torch.randn(257, 2048, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="M <= 256"):
        mm_bf16(a257, w.T, None, False, backend="cute-dsl", tactic=(64, 64, 2, 4))

    # Direct (3-tuple) at M = 8, no bias.
    a8 = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
    with autotune(True):
        out8 = mm_bf16(a8, w.T, None, True, backend="cute-dsl", tactic=(64, 4, 8))
    ref8 = (a8.float() @ w.float().T).bfloat16()
    torch.testing.assert_close(out8, ref8, rtol=2e-2, atol=2e-2)

    # Invalid tactics and wrong backends raise ValueError.
    with pytest.raises(ValueError):
        mm_bf16(a8, w.T, bias, False, backend="cute-dsl", tactic=(64, 4, 8))
    with pytest.raises(ValueError):
        mm_bf16(a8, w.T, None, False, backend="cute-dsl", tactic=(64, 32))
    with pytest.raises(ValueError):
        mm_bf16(a8, w.T, None, False, backend="cute-dsl", tactic=1)
    with pytest.raises(ValueError):
        mm_bf16(
            a8, w.T, None, False, backend="cute-dsl", tactic=(64, 32), skip_check=True
        )


def test_is_mm_bf16_tactic_supported(monkeypatch):
    """is_mm_bf16_tactic_supported matches explicit-tactic validation for tgv and cute-dsl."""
    import sys

    from flashinfer.gemm import gemm_base, is_mm_bf16_tactic_supported

    assert not is_mm_bf16_tactic_supported("cudnn", 0, 8, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("auto", 0, 8, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("tgv", 0, 0, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("tgv", 0, 8, 1024, 2048, device="cpu")

    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("TGV and CuTeDSL BF16 backends require SM100/SM103/SM107.")

    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    from flashinfer.gemm import DirectTactic, SplitKTactic, WarpSplitKTactic
    from flashinfer.gemm.kernels import tgv_gemm_cute_ext

    # TGV tactics.
    valid_tgv = tgv_gemm_cute_ext.get_tgv_cute_ext_valid_tactics(torch.device("cuda"))
    assert is_mm_bf16_tactic_supported("tgv", valid_tgv[0], 8, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("tgv", max(valid_tgv) + 1, 8, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("tgv", True, 8, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("tgv", valid_tgv[0], 8, 1024, 2044)

    # CuTe-DSL cluster split-K (M <= 256), warp split-K (M <= 32), and direct (M <= 32).
    assert is_mm_bf16_tactic_supported("cute-dsl", (64, 64, 2, 4), 64, 1024, 2048)
    assert is_mm_bf16_tactic_supported(
        "cute-dsl", SplitKTactic(128, 128, 2, 2), 128, 1024, 2048, has_bias=True
    )
    assert not is_mm_bf16_tactic_supported(
        "cute-dsl", SplitKTactic(64, 64, 2, None), 64, 1024, 2048
    )
    assert is_mm_bf16_tactic_supported("cute-dsl", (64, 64, 2, 4), 256, 1024, 2048)
    assert is_mm_bf16_tactic_supported(
        "cute-dsl", WarpSplitKTactic(16, 16, 256, 4, 2), 16, 1024, 2048, has_bias=True
    )
    assert not is_mm_bf16_tactic_supported(
        "cute-dsl", (16, 16, 256, 4, 2), 33, 1024, 2048, has_bias=True
    )
    assert is_mm_bf16_tactic_supported("cute-dsl", (64, 4, 8), 8, 1024, 2048)
    assert not is_mm_bf16_tactic_supported(
        "cute-dsl", DirectTactic(64, 4, None), 8, 1024, 2048
    )
    assert not is_mm_bf16_tactic_supported(
        "cute-dsl", (64, 4, 8), 8, 1024, 2048, has_bias=True
    )
    assert not is_mm_bf16_tactic_supported("cute-dsl", (64, 64, 2, 4), 257, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("cute-dsl", (64, 64, 2, 4), 64, 1024, 2000)
    assert not is_mm_bf16_tactic_supported("cute-dsl", (64, 32), 8, 1024, 2048)
    assert not is_mm_bf16_tactic_supported("cute-dsl", 1, 8, 1024, 2048)

    # Device family gating: on SM120 (which lacks tcgen05), the shared helper
    # exposes only direct and warp_splitk; both is_mm_bf16_tactic_supported and
    # explicit-tactic parsing accept direct/warp and reject cluster split-K.
    with monkeypatch.context() as m:
        m.setattr(gemm_base, "get_compute_capability", lambda _dev: (12, 0))
        m.setattr("flashinfer.utils.get_compute_capability", lambda _dev: (12, 0))
        m.setattr(gemm_base, "is_sm100a_supported", lambda _dev: False)
        m.setattr(gemm_base, "is_sm120a_supported", lambda _dev: True)
        m.setattr(
            mm_bf16,
            "is_backend_supported",
            lambda backend, cc: backend == "cute-dsl" and cc == 120,
        )
        m.setattr(
            "flashinfer.cute_dsl.availability.is_cute_dsl_arch_supported",
            lambda major, minor, native_only=False: (major, minor) == (12, 0),
        )
        dev0 = torch.device("cuda", 0)
        assert gemm_base._cute_dsl_bf16_tactic_families(dev0) == frozenset(
            {"direct", "warp_splitk"}
        )
        assert not is_mm_bf16_tactic_supported(
            "cute-dsl", (64, 64, 2, 4), 64, 1024, 2048
        )
        assert is_mm_bf16_tactic_supported(
            "cute-dsl", (16, 16, 256, 4, 2), 16, 1024, 2048, has_bias=True
        )
        assert is_mm_bf16_tactic_supported("cute-dsl", (64, 4, 8), 8, 1024, 2048)
        with pytest.raises(ValueError, match="not supported"):
            gemm_base._parse_cute_dsl_bf16_tactic((64, 64, 2, 4), dev0)

    # Missing transitive TGV dependency returns False rather than raising ImportError.
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "flashinfer.gemm.kernels.tgv_gemm_cute_ext", None)
        assert not is_mm_bf16_tactic_supported("tgv", 0, 8, 1024, 2048)


# What pdl=True does with a backend the caller names explicitly: "pdl" launches
# with PDL, "no-pdl" runs without it (cuDNN has no PDL launch), "raises" rejects
# it. Every backend runs with pdl=False.
_EXPLICIT_PDL_TRUE = {
    "cudnn": "no-pdl",
    "cutlass": "raises",
    "tgv": "pdl",
    "cublaslt": "raises",
    "tinygemm": "pdl",
    "cutile": "raises",
    "cute-dsl": "pdl",
}
# A backend that serves only a few shapes and is no tuning candidate of
# backend="auto": what it does with pdl=True is tested with its shapes in its
# own file (cake: raises NotImplementedError, tests/gemm/test_cake_bf16_lm_head_gemm.py).
_SHAPE_SPECIFIC_PDL_TRUE = {"cake": "raises"}
# backend="auto" lists every backend except cuTile, and CUTLASS only without
# bias (no bias epilogue).
_AUTO_PDL_CASES = [
    pytest.param(winner, bias, id=f"{winner}-bias" if bias else winner)
    for winner in _EXPLICIT_PDL_TRUE
    if winner != "cutile"
    for bias in (False, True)
    if not (bias and winner == "cutlass")
]


def test_mm_bf16_pdl_matrix_covers_every_backend():
    """A new mm_bf16 backend must state above what it does with pdl=True."""
    backend_hint = inspect.signature(mm_bf16).parameters["backend"].annotation
    assert set(typing.get_args(backend_hint)) == {
        *_EXPLICIT_PDL_TRUE,
        *_SHAPE_SPECIFIC_PDL_TRUE,
        "auto",
    }


def _skip_unless_supported(backend: str) -> None:
    major, minor = get_compute_capability(torch.device("cuda"))
    if not mm_bf16.is_backend_supported(backend, major * 10 + minor):
        pytest.skip(f"{backend} backend not supported on SM{major}{minor}.")


def _skip_unless_runnable(backend: str) -> None:
    _skip_unless_supported(backend)
    if backend == "cudnn" and not CUDNN_AVAILABLE:
        pytest.skip("cuDNN is not available on this system.")
    if backend == "cutile" and not is_cuda_tile_available():
        pytest.skip("cuda-tile / tileiras compiler not available in this environment.")
    if backend in ("tgv", "cute-dsl"):
        if not is_cute_dsl_available():
            pytest.skip("nvidia-cutlass-dsl is not available.")
    device = torch.device("cuda")
    if backend == "cute-dsl" and not (
        is_sm100a_supported(device) or is_sm120a_supported(device)
    ):
        pytest.skip(
            "CuTeDSL low-M backend requires SM100/SM103/SM107 or SM120 with CUDA 12.8+."
        )


def test_mm_bf16_cute_dsl_sm120_rejects_unserved_shape():
    """On SM120 a shape beyond the warp Split-K K bound and outside the direct
    M x N region fails the requirement instead of reaching dispatch."""
    _skip_unless_runnable("cute-dsl")
    if not is_sm120a_supported(torch.device("cuda")):
        pytest.skip("SM120 has its own cute-dsl shape check.")
    # K = 32768 is 256 K tiles (warp Split-K takes at most 64); M * N > 4096.
    a = torch.randn(32, 32768, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 32768, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="on SM120"):
        mm_bf16(a, b.T, backend="cute-dsl")


def _record_pdl_launches(monkeypatch, backend: str) -> list:
    """Record the pdl flag of every kernel launch of a backend with PDL."""
    from flashinfer.gemm import gemm_base

    launches = []

    def record(module, name, pdl_index):
        launch = getattr(module, name)

        def recorded(*args, **kwargs):
            launches.append(args[pdl_index])
            return launch(*args, **kwargs)

        monkeypatch.setattr(module, name, recorded)

    if backend == "tgv":
        from flashinfer.gemm.kernels import tgv_gemm_cute_ext

        record(tgv_gemm_cute_ext, "run_tgv_cute_ext", 4)
    elif backend == "tinygemm":
        tinygemm = gemm_base.get_tinygemm2_module()
        record(tinygemm, "tinygemm2_nobias_op", 3)
        record(tinygemm, "tinygemm2_op", 4)
    elif backend == "cute-dsl":
        from flashinfer.cute_dsl.availability import (
            is_cute_dsl_experimental_available,
        )
        from flashinfer.gemm.kernels import (
            dense_bf16_gemm_direct,
            dense_bf16_gemm_sm100_splitk,
        )

        record(dense_bf16_gemm_direct, "run_direct_dense", 3)
        record(dense_bf16_gemm_sm100_splitk, "run_splitk_dense", 4)
        if is_cute_dsl_experimental_available():
            from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk

            record(dense_bf16_gemm_warp_splitk, "run_warp_splitk_dense", 3)
        # The runners bind their launchers when built: build fresh ones for
        # this test and keep the cached ones for the others.
        for name in (
            "_cute_dsl_direct_bf16_gemm_runner",
            "_cute_dsl_warp_splitk_bf16_gemm_runner",
            "_cute_dsl_splitk_bf16_gemm_runner",
        ):
            factory = getattr(gemm_base, name).__wrapped__
            monkeypatch.setattr(gemm_base, name, functools.cache(factory))
    return launches


def _runner_backend(runner) -> str:
    from flashinfer.gemm import gemm_base

    if isinstance(runner, gemm_base._CuteDSLBf16Runner):
        return "cute-dsl"
    name = type(runner).__name__
    for prefix, backend in (
        ("Cudnn", "cudnn"),
        ("Cublaslt", "cublaslt"),
        ("Cutlass", "cutlass"),
        ("TGV", "tgv"),
        ("TinyGemm", "tinygemm"),
    ):
        if name.startswith(prefix):
            return backend
    raise AssertionError(f"Unknown mm_bf16 runner {name}.")


def _pdl_problem(bias: bool = False):
    # Every backend serves this shape: M <= 32 (CuTeDSL), N % 16 == 0 (TinyGEMM).
    torch.manual_seed(0)
    a = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16).T
    c = torch.randn(2048, device="cuda", dtype=torch.bfloat16) if bias else None
    reference = a.float() @ b.float()
    if c is not None:
        reference += c.float()
    return a, b, c, reference.to(torch.bfloat16)


# None (accepted since #8032, shipped in 0.7.4rc1) must behave as False.
_PDL_VALUES = [False, True, None]


@pytest.mark.parametrize("pdl", _PDL_VALUES)
@pytest.mark.parametrize("backend", list(_EXPLICIT_PDL_TRUE))
def test_mm_bf16_explicit_backend_pdl(monkeypatch, backend, pdl):
    """A backend named explicitly launches with PDL exactly when it has a PDL
    launch and pdl=True. CUTLASS, cuBLASLt and cuTile reject pdl=True instead
    of silently running without PDL; cuDNN runs without it. pdl=None behaves
    as pdl=False on every backend."""
    _skip_unless_supported(backend)
    a, b, _, reference = _pdl_problem()
    if pdl and _EXPLICIT_PDL_TRUE[backend] == "raises":
        with pytest.raises(ValueError, match="(?i)pdl"):
            mm_bf16(a, b, pdl=True, backend=backend)
        return

    _skip_unless_runnable(backend)
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    launches = _record_pdl_launches(monkeypatch, backend)
    out = mm_bf16(a, b, pdl=pdl, backend=backend)
    if _EXPLICIT_PDL_TRUE[backend] == "pdl":
        assert launches == [bool(pdl)]
    torch.testing.assert_close(out, reference, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("pdl", _PDL_VALUES)
@pytest.mark.parametrize("winner,bias", _AUTO_PDL_CASES)
def test_mm_bf16_auto_pdl(monkeypatch, winner, bias, pdl):
    """pdl=True does not narrow backend="auto", with or without bias: every
    backend is a candidate once, also CUTLASS and cuBLASLt, which reject an
    explicit pdl=True. The call tunes under its own op, so a pdl=False winner
    (whose cuDNN / cuBLASLt / CUTLASS key does not record pdl) is never reused
    for it. Whichever candidate wins, TGV, TinyGEMM and CuTeDSL launch with
    PDL, the others without it."""
    _skip_unless_runnable(winner)
    # Full search lists every backend; the default auto list on SM100/SM103
    # leaves out CUTLASS and TinyGEMM.
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", "0")
    launches = _record_pdl_launches(monkeypatch, winner)
    choose_one = AutoTuner.choose_one
    selections = []

    def select(self, custom_op, runners, tuning_config, inputs, **kwargs):
        if not custom_op.startswith("bf16_gemm"):
            return choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs)
        selections.append((custom_op, inputs[3], runners))
        backends = [_runner_backend(runner) for runner in runners]
        assert winner in backends, backends
        # Run the winner's first runner with its default tactic, as a tuned
        # entry for it would.
        return runners[backends.index(winner)], -1

    monkeypatch.setattr(AutoTuner, "choose_one", select)
    a, b, c, reference = _pdl_problem(bias)
    out = mm_bf16(a, b, bias=c, pdl=pdl, backend="auto")
    ((custom_op, runner_pdl, runners),) = selections
    assert custom_op == ("bf16_gemm_pdl" if pdl else "bf16_gemm")
    assert runner_pdl is bool(pdl)
    names = [type(runner).__name__ for runner in runners]
    assert len(names) == len(set(names)), names
    if _EXPLICIT_PDL_TRUE[winner] == "pdl":
        assert launches == [bool(pdl)]
    torch.testing.assert_close(out, reference, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("full_search", [False, True])
def test_mm_bf16_auto_candidates_sm100(monkeypatch, full_search):
    """On SM100/SM103 auto tuning skips CUTLASS and TinyGEMM and profiles the
    TGV auto shortlist; full search profiles every backend and TGV tactic."""
    _skip_unless_runnable("tgv")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
        pytest.skip("auto shortlist is SM100/SM103 only")
    from flashinfer.gemm.kernels import tgv_gemm_cute_ext as tgv

    monkeypatch.setenv(
        "FLASHINFER_AUTOTUNE_MAX_CANDIDATES", "0" if full_search else "16"
    )
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    profiled = []

    def fake_profile(self, runner, inputs, tactic, *args, **kwargs):
        profiled.append((_runner_backend(runner), tactic))
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    a, b, _, reference = _pdl_problem()
    with autotune(True):
        out = mm_bf16(a, b, backend="auto")
    torch.testing.assert_close(out, reference, rtol=2e-2, atol=5e-2)

    backends = {backend for backend, _ in profiled}
    tgv_tactics = {t for backend, t in profiled if backend == "tgv" and t != -1}
    dev = torch.device("cuda")
    if full_search:
        assert {"cutlass", "tinygemm"} <= backends, backends
        assert tgv_tactics == set(tgv.get_tgv_cute_ext_valid_tactics(dev))
    else:
        assert not backends & {"cutlass", "tinygemm"}, backends
        assert tgv_tactics == set(tgv.get_tgv_cute_ext_auto_tactics(dev))


def test_mm_bf16_pdl_tunes_under_its_own_op(monkeypatch):
    """pdl=True tunes under "bf16_gemm_pdl" on the real autotuner: a pdl=False
    winner is not reused for it, it profiles again when tuned, and
    skip_ops={"bf16_gemm"} still skips it."""
    _skip_unless_runnable("tgv")
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())

    # Fake timings make TGV win, so a winner differs from the untuned
    # runners[0] (cuDNN or cuBLASLt).
    profiled = []

    def fake_profile(self, runner, inputs, tactic, *args, **kwargs):
        profiled.append(inputs[3])
        return 1.0 if _runner_backend(runner) == "tgv" else 2.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    choose_one = AutoTuner.choose_one
    selections = []

    def record_selection(self, custom_op, runners, tuning_config, inputs, **kwargs):
        runner, tactic = choose_one(
            self, custom_op, runners, tuning_config, inputs, **kwargs
        )
        if custom_op.startswith("bf16_gemm"):
            selections.append((custom_op, _runner_backend(runner), tactic, runners))
        return runner, tactic

    monkeypatch.setattr(AutoTuner, "choose_one", record_selection)
    a, b, _, reference = _pdl_problem()

    def call(pdl):
        profiled.clear()
        selections.clear()
        out = mm_bf16(a, b, pdl=pdl, backend="auto")
        torch.testing.assert_close(out, reference, rtol=2e-2, atol=5e-2)
        ((custom_op, backend, tactic, runners),) = selections
        return custom_op, backend, tactic, _runner_backend(runners[0])

    bucket = [a.shape[0]]
    with autotune(True, tuning_buckets=bucket):
        call(pdl=False)
    assert profiled and not any(profiled), profiled
    custom_op, backend, _, first = call(pdl=False)
    assert (custom_op, backend) == ("bf16_gemm", "tgv")
    assert first != "tgv", "TGV is runners[0], so a reused winner is undetectable"

    # Untuned pdl=True must not reuse the pdl=False winner.
    custom_op, backend, tactic, first = call(pdl=True)
    assert (custom_op, backend, tactic) == ("bf16_gemm_pdl", first, -1)
    assert not profiled

    # Skipping "bf16_gemm" also skips pdl=True calls.
    with autotune(True, tuning_buckets=bucket, skip_ops={"bf16_gemm"}):
        custom_op, backend, tactic, first = call(pdl=True)
    assert not profiled, profiled
    assert (custom_op, backend, tactic) == ("bf16_gemm", first, -1)

    # Tuning pdl=True profiles again, with PDL, and its winner is then used.
    with autotune(True, tuning_buckets=bucket):
        call(pdl=True)
    assert profiled and all(profiled), profiled
    custom_op, backend, _, _ = call(pdl=True)
    assert (custom_op, backend) == ("bf16_gemm_pdl", "tgv")


if __name__ == "__main__":
    pytest.main([__file__])
