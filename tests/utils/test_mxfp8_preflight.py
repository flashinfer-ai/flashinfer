"""CPU checks for the MXFP8 preflight API and its benchmark consumer."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from flashinfer import mxfp8_quantize, utils
from flashinfer.quantization import fp8_quantization as fp8
from flashinfer.tllm_enums import SfLayout

pytestmark = pytest.mark.cpu_only


def _fake_cuda(shape=(2, 32), dtype=torch.bfloat16, step=1):
    """Create CUDA shape/stride metadata without allocating GPU storage."""
    with FakeTensorMode():
        if step == 1:
            return torch.empty(shape, dtype=dtype, device="cuda:1")
        return torch.empty_strided(
            (shape[0], shape[1] // step),
            (shape[1], step),
            dtype=dtype,
            device="cuda:1",
        )


def test_preflight_accepts_call_arguments_without_execution(monkeypatch):
    assert (
        inspect.signature(mxfp8_quantize).parameters
        == inspect.signature(mxfp8_quantize.validate_call).parameters
    )
    x = torch.empty((2, 32), dtype=torch.float32)
    unexpected = Mock(side_effect=AssertionError("preflight must not execute"))
    monkeypatch.setattr(fp8, "get_mxfp8_quantization_sm100_module", unexpected)
    monkeypatch.setattr(fp8, "device_support_pdl", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    monkeypatch.setattr(torch, "zeros", unexpected)

    # The host route ignores alignment and PDL, including an explicit layout
    # overriding the legacy layout flag.
    assert (
        mxfp8_quantize.validate_call(x, True, 0, None, "auto", SfLayout.layout_linear)
        is None
    )
    unexpected.assert_not_called()


@pytest.mark.parametrize("kwargs", [{}, {"backend": "cuda"}])
def test_native_dtype_preflight_precedes_jit(monkeypatch, kwargs):
    """Full dtype admission belongs to explicit validation, not duplicate eager checks."""
    x = torch.empty((2, 32), dtype=torch.float16)
    loader = Mock(side_effect=AssertionError("invalid input reached JIT"))
    monkeypatch.setattr(fp8, "get_mxfp8_quantization_sm100_module", loader)
    with pytest.raises(ValueError, match="2-D float32"):
        mxfp8_quantize.validate_call(x, **kwargs)
    loader.assert_not_called()


def test_explicit_host_layout_overrides_legacy_flag():
    x = torch.empty((2, 32), dtype=torch.float32)
    with pytest.raises(ValueError, match="not supported.*CPU"):
        mxfp8_quantize.validate_call(x, False, sf_swizzle_layout=SfLayout.layout_8x4)


@pytest.mark.parametrize("backend", ["auto", "cuda"])
def test_native_preflight_rejects_integer_scale_layout_before_jit(monkeypatch, backend):
    """IntEnum-equal integers must not reach the native consumer's .value read."""
    x = torch.empty((2, 32), dtype=torch.float32)
    unexpected = Mock(
        side_effect=AssertionError("invalid layout reached runtime setup")
    )
    monkeypatch.setattr(fp8, "get_mxfp8_quantization_sm100_module", unexpected)
    monkeypatch.setattr(fp8, "device_support_pdl", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    monkeypatch.setattr(torch, "zeros", unexpected)
    with pytest.raises(ValueError, match="Invalid sf_swizzle_layout"):
        mxfp8_quantize.validate_call(x, backend=backend, sf_swizzle_layout=0)
    unexpected.assert_not_called()


@pytest.mark.parametrize("backend", ["auto", "cuda"])
def test_native_cuda_checks_both_entry_points_on_the_input_device(monkeypatch, backend):
    x = _fake_cuda()
    cc = Mock(return_value=(9, 0))
    monkeypatch.setattr(fp8, "get_compute_capability", cc)
    unexpected = Mock(
        side_effect=AssertionError("unsupported device reached execution")
    )
    monkeypatch.setattr(fp8, "get_mxfp8_quantization_sm100_module", unexpected)
    monkeypatch.setattr(fp8, "device_support_pdl", unexpected)
    for call in (mxfp8_quantize.validate_call, mxfp8_quantize):
        with pytest.raises(RuntimeError, match="requires SM8x or SM100 or newer"):
            call(x, backend=backend)
    assert cc.call_count == 2
    assert all(call.args == (x.device,) for call in cc.call_args_list)
    unexpected.assert_not_called()
    for capability in ((8, 0), (10, 0)):
        cc.return_value = capability
        assert mxfp8_quantize.validate_call(x, backend=backend) is None
    assert mxfp8_quantize.is_backend_supported("cuda", 80) is True
    assert mxfp8_quantize.is_backend_supported("cuda", 90) is False
    assert mxfp8_quantize.is_backend_supported("cuda", 100) is True
    assert mxfp8_quantize.is_backend_supported("cute-dsl", 90) is True
    assert mxfp8_quantize.is_backend_supported("cute-dsl", 100) is True
    assert mxfp8_quantize.is_backend_supported("cuda", 120) is True
    assert mxfp8_quantize.is_backend_supported("cute-dsl", 120) is True
    assert mxfp8_quantize.is_backend_supported("cute-dsl", 80) is True
    assert mxfp8_quantize.is_backend_supported("cute-dsl", 75) is False


@pytest.mark.parametrize("sf_layout", list(SfLayout))
def test_cute_preflight_preserves_copyable_inputs(monkeypatch, sf_layout):
    """CuTe can prepare noncontiguous FP32 input on SM100."""
    from flashinfer import cute_dsl

    x = _fake_cuda((2, 64), torch.float32, step=2)
    assert not x.is_contiguous()
    unexpected = Mock(side_effect=AssertionError("unexpected runtime detection"))
    monkeypatch.setattr(utils, "get_compute_capability", unexpected)
    monkeypatch.setattr(fp8, "device_support_pdl", unexpected)
    monkeypatch.setattr(fp8, "get_compute_capability", lambda device: (10, 0))
    assert (
        mxfp8_quantize.validate_call(x, backend="cute-dsl", sf_swizzle_layout=sf_layout)
        is None
    )
    dependency_probe = Mock(side_effect=RuntimeError("reached CuTe dependency probe"))
    monkeypatch.setattr(cute_dsl, "is_cute_dsl_available", dependency_probe)
    with pytest.raises(RuntimeError, match="reached CuTe dependency probe"):
        mxfp8_quantize(x, backend="cute-dsl", sf_swizzle_layout=sf_layout)
    dependency_probe.assert_called_once_with()
    unexpected.assert_not_called()


def test_cute_preflight_checks_input_architecture_and_dtype(monkeypatch):
    cc = Mock(return_value=(9, 0))
    monkeypatch.setattr(fp8, "get_compute_capability", cc)

    for dtype in (torch.float16, torch.bfloat16):
        assert (
            mxfp8_quantize.validate_call(_fake_cuda(dtype=dtype), backend="cute-dsl")
            is None
        )

    x = _fake_cuda(dtype=torch.float32)
    with pytest.raises(
        RuntimeError, match="requires SM8x or SM100 or newer for float32"
    ):
        mxfp8_quantize.validate_call(x, backend="cute-dsl")
    cc.return_value = (8, 0)
    assert mxfp8_quantize.validate_call(x, backend="cute-dsl") is None
    cc.return_value = (7, 5)
    with pytest.raises(RuntimeError, match="requires SM80 or newer"):
        mxfp8_quantize.validate_call(_fake_cuda(), backend="cute-dsl")
    assert all(call.args == (x.device,) for call in cc.call_args_list)


@pytest.mark.parametrize(
    "shape,layout,message",
    [
        ((2, 32), torch.sparse_coo, "strided layout"),
        ((2, 0), torch.strided, "nonempty last dimension"),
        ((2, 3, 0), torch.strided, "nonempty last dimension"),
    ],
)
def test_cute_preflight_rejects_inputs_before_setup(
    monkeypatch, shape, layout, message
):
    """Explicit CuTe validation needs no DSL import or tensor preparation."""
    from flashinfer import cute_dsl

    with FakeTensorMode():
        x = torch.empty(shape, dtype=torch.bfloat16, device="cuda:1", layout=layout)
    unexpected = Mock(side_effect=AssertionError("invalid input reached runtime setup"))
    monkeypatch.setattr(cute_dsl, "is_cute_dsl_available", unexpected)
    monkeypatch.setattr(utils, "device_support_pdl", unexpected)
    monkeypatch.setattr(fp8, "get_mxfp8_quantization_sm100_module", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    monkeypatch.setattr(torch, "zeros", unexpected)
    with pytest.raises(ValueError, match=message):
        mxfp8_quantize.validate_call(x, backend="cute-dsl")
    unexpected.assert_not_called()


def test_cute_execution_keeps_existing_checks_without_repeating_preflight(monkeypatch):
    """Explicit preflight adds no checker/import to the CuTe eager path."""
    pytest.importorskip("cutlass")
    from flashinfer import cute_dsl
    from flashinfer.quantization.kernels import mxfp8_quantize as cute_kernel

    x = _fake_cuda()
    checker = Mock(side_effect=AssertionError("eager repeated preflight"))
    monkeypatch.setattr(fp8, "_check_mxfp8_cute_dsl_inputs", checker)
    monkeypatch.setattr(cute_dsl, "is_cute_dsl_available", lambda: True)
    stop = Mock(side_effect=RuntimeError("stopped before CuTe preparation"))
    monkeypatch.setattr(utils, "device_support_pdl", stop)
    with pytest.raises(RuntimeError, match="stopped before CuTe preparation"):
        mxfp8_quantize(x, backend="cute-dsl")
    checker.assert_not_called()
    stop.assert_called_once_with(x.device)
    assert callable(cute_kernel.mxfp8_quantize_cute_dsl)


@pytest.mark.parametrize(
    "device,shape,alignment",
    [("cpu", (2, 32), 32), ("cpu", (2, 0), 0), ("cuda", (2, 32), 32)],
)
def test_native_eager_does_not_repeat_full_preflight(
    monkeypatch, device, shape, alignment
):
    """Native FFI owns its checks; eager preserves host empty-K/alignment semantics."""
    x = (
        _fake_cuda(shape)
        if device == "cuda"
        else torch.empty(shape, dtype=torch.float32)
    )
    unexpected = Mock(side_effect=AssertionError("eager repeated full preflight"))
    monkeypatch.setattr(fp8, "_check_mxfp8_native_inputs", unexpected)
    monkeypatch.setattr(fp8, "get_compute_capability", lambda device: (10, 0))
    result = (object(), object())
    native = Mock(return_value=result)
    monkeypatch.setattr(
        fp8,
        "get_mxfp8_quantization_sm100_module",
        lambda: SimpleNamespace(mxfp8_quantize_sm100=native),
    )
    assert mxfp8_quantize(x, alignment=alignment, enable_pdl=False) == result
    native.assert_called_once()
    unexpected.assert_not_called()


@pytest.mark.parametrize("case", ["host-strides", "cuda-alignment", "cuda-empty-k"])
def test_native_preflight_rejects_invalid_inputs_before_preparation(monkeypatch, case):
    """Full admission is explicit; ordinary execution keeps the native contract."""
    if case == "host-strides":
        x = torch.empty((2, 64), dtype=torch.float32)[:, ::2]
        alignment, message = 32, "contiguous input"
    elif case == "cuda-alignment":
        x = _fake_cuda()
        alignment, message = 0, "positive multiple"
    else:
        x = _fake_cuda((2, 0))
        alignment, message = 32, "nonempty last dimension"
    unexpected = Mock(side_effect=AssertionError("invalid input reached execution"))
    monkeypatch.setattr(fp8, "get_mxfp8_quantization_sm100_module", unexpected)
    monkeypatch.setattr(fp8, "device_support_pdl", unexpected)
    with pytest.raises(ValueError, match=message):
        mxfp8_quantize.validate_call(x, alignment=alignment)
    unexpected.assert_not_called()


def test_native_cuda_rejects_inputs_that_require_a_copy():
    x = _fake_cuda((2, 64), step=2)
    with pytest.raises(ValueError, match="contiguous"):
        mxfp8_quantize.validate_call(x, backend="cuda")


@pytest.mark.parametrize("sf_layout", [0, 999])
def test_cute_preflight_rejects_invalid_scale_layout_before_runtime_setup(
    monkeypatch, sf_layout
):
    """Bare integers must not silently select a CuTe scale layout."""
    from flashinfer import cute_dsl

    x = _fake_cuda()
    unexpected = Mock(side_effect=AssertionError("invalid scale layout reached setup"))
    monkeypatch.setattr(cute_dsl, "is_cute_dsl_available", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    with pytest.raises(ValueError, match="Invalid sf_swizzle_layout"):
        mxfp8_quantize.validate_call(x, backend="cute-dsl", sf_swizzle_layout=sf_layout)
    unexpected.assert_not_called()


def test_batch_invariant_rejects_sparse_input_before_preparation(monkeypatch):
    """Sparse metadata must fail with the batch-invariant unsupported-input error."""
    from flashinfer.batch_invariant import support
    from flashinfer.batch_invariant.quantization import mx_api
    from flashinfer.cute_dsl import availability

    with FakeTensorMode():
        x = torch.empty(
            (2, 32), dtype=torch.bfloat16, device="cuda:1", layout=torch.sparse_coo
        )
    monkeypatch.setattr(utils, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(availability, "is_cute_dsl_available", lambda: True)
    monkeypatch.setattr(availability, "is_cute_dsl_arch_supported", lambda *cc: True)
    unexpected = Mock(side_effect=AssertionError("sparse input reached preparation"))
    monkeypatch.setattr(mx_api, "_rows", unexpected)
    monkeypatch.setattr(utils, "device_support_pdl", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    monkeypatch.setattr(torch, "zeros", unexpected)
    for call in (mxfp8_quantize.validate_call, mxfp8_quantize):
        with pytest.raises(support.BatchInvariantUnsupportedError, match="strided"):
            call(x, batch_invariant=True)
    unexpected.assert_not_called()


def test_batch_invariant_reuses_its_runtime_validation(monkeypatch):
    """Share row-size rejection while retaining the supported one-dimensional input."""
    from flashinfer.batch_invariant import support
    from flashinfer.batch_invariant.quantization import mx_api
    from flashinfer.cute_dsl import availability

    x = _fake_cuda((2, 65568))
    valid = _fake_cuda((32,), torch.float32)
    monkeypatch.setattr(utils, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(availability, "is_cute_dsl_available", lambda: True)
    monkeypatch.setattr(availability, "is_cute_dsl_arch_supported", lambda *cc: True)
    unexpected = Mock(side_effect=AssertionError("input preparation must not run"))
    monkeypatch.setattr(mx_api, "_rows", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    assert mxfp8_quantize.validate_call(valid, batch_invariant=True) is None
    for call in (mxfp8_quantize.validate_call, mxfp8_quantize):
        with pytest.raises(
            support.BatchInvariantUnsupportedError, match="rows of at most"
        ):
            call(x, batch_invariant=True)
    unexpected.assert_not_called()


def test_batch_invariant_masked_rows_reach_native_kernel(monkeypatch):
    """Keep the mainline internal valid-row mask through the shared validator."""
    from flashinfer.batch_invariant.quantization import mx_api

    x = _fake_cuda((2, 32), dtype=torch.bfloat16)
    valid = _fake_cuda((2,), dtype=torch.int32)
    codes = _fake_cuda((2, 32), dtype=torch.uint8)
    scales = _fake_cuda((16,), dtype=torch.uint8)
    quantize = Mock(return_value=(codes, scales))
    monkeypatch.setattr(mx_api, "check_device", Mock())
    monkeypatch.setattr(mx_api, "mx_quantize", quantize)
    monkeypatch.setattr(utils, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(utils, "get_compute_capability", lambda device: (10, 0))
    from flashinfer.cute_dsl import availability

    monkeypatch.setattr(availability, "is_cute_dsl_available", lambda: True)
    monkeypatch.setattr(availability, "is_cute_dsl_arch_supported", lambda *cc: True)

    mx_api.mxfp8_quantize_batch_invariant(x, sf_swizzle_layout="128x4", valid=valid)
    assert quantize.call_args.kwargs["valid"] is valid
    with pytest.raises(TypeError):
        mxfp8_quantize(x, batch_invariant=True, valid=valid)


@pytest.mark.parametrize("major, expected", [(9, []), (10, ["cute-dsl"])])
def test_benchmark_uses_public_checks_and_keeps_backend_order(
    monkeypatch, capsys, major, expected
):
    from benchmarks.routines.quantization import _filter_mxfp8_backends

    x = _fake_cuda(dtype=torch.float32)
    backends = ["cuda", "cute-dsl", "auto"]
    # Only CuTe's FP32 preflight should query the input device.
    cc = Mock(return_value=(major, 0))
    monkeypatch.setattr(fp8, "get_compute_capability", cc)
    assert (
        _filter_mxfp8_backends(
            x,
            backends,
            is_sf_swizzled_layout=True,
            alignment=32,
            enable_pdl=None,
            sf_layout=SfLayout.layout_128x4,
        )
        == expected
    )
    assert backends == ["cuda", "cute-dsl", "auto"]
    assert "requires float16 or bfloat16" in capsys.readouterr().out
    cc.assert_called_once_with(x.device)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_benchmark_batch_invariant_preflight_matches_execution(monkeypatch, dtype):
    """The benchmark pseudo-backend maps to auto plus its mode and layout."""
    from benchmarks.routines import quantization as benchmark

    x = _fake_cuda(dtype=dtype)
    validate = Mock()
    monkeypatch.setattr(benchmark.flashinfer.mxfp8_quantize, "validate_call", validate)
    for layout in (SfLayout.layout_128x4, SfLayout.layout_8x4):
        assert benchmark._filter_mxfp8_backends(
            x,
            ["batch_invariant"],
            is_sf_swizzled_layout=True,
            alignment=32,
            enable_pdl=None,
            sf_layout=layout,
        ) == ["batch_invariant"]
        validate.assert_called_once_with(
            x,
            is_sf_swizzled_layout=True,
            alignment=32,
            enable_pdl=None,
            backend="auto",
            batch_invariant=True,
            sf_swizzle_layout=layout,
        )
        validate.reset_mock()


@pytest.mark.parametrize("layout", ["128x4", "8x4"])
def test_benchmark_batch_invariant_fp32_reaches_execution(monkeypatch, layout):
    """FP32 and the selected layout must survive the complete benchmark path."""
    from benchmarks.routines import quantization as benchmark
    from flashinfer.batch_invariant.quantization import mx_api
    from flashinfer.cute_dsl import availability

    args = SimpleNamespace(
        verbose=0,
        generate_repro_command=False,
        backends=["batch_invariant"],
        routine="mxfp8_quantize",
        m=2,
        k=32,
        is_sf_swizzled_layout=True,
        sf_layout=layout,
        alignment=32,
        enable_pdl=None,
        no_cuda_graph=False,
        refcheck=True,
        input_dtype="float32",
        output_path=None,
        dry_run_iters=0,
        num_iters=1,
        use_cupti=False,
        case_tag="batch-invariant-fp32",
    )
    input_tensor = torch.arange(64, dtype=torch.float32).reshape(2, 32)
    codes = torch.arange(64, dtype=torch.uint8).reshape(2, 32)
    sf_layout_value = getattr(SfLayout, f"layout_{layout}")
    scales = torch.arange(2, dtype=torch.uint8).reshape(2, 1)

    def execute(input, sf_swizzle_layout, alignment, enable_pdl):
        from flashinfer.batch_invariant.quantization.layout import layout_of, swizzle_sf

        assert sf_swizzle_layout == sf_layout_value
        return codes, swizzle_sf(scales, 2, 32, 32, layout_of(sf_swizzle_layout))

    monkeypatch.setattr(
        mx_api,
        "mxfp8_quantize_batch_invariant",
        execute,
    )
    monkeypatch.setattr(benchmark, "get_device", lambda args: input_tensor.device)
    monkeypatch.setattr(
        benchmark,
        "filter_backends_by_compute_capability",
        lambda backends, *args: backends,
    )
    monkeypatch.setattr(utils, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(availability, "is_cute_dsl_available", lambda: True)
    monkeypatch.setattr(availability, "is_cute_dsl_arch_supported", lambda *cc: True)
    monkeypatch.setattr(utils, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(benchmark, "bench_gpu_time", lambda **kwargs: [1.0])
    monkeypatch.setattr(
        benchmark.flashinfer,
        "mxfp8_dequantize_host",
        lambda x_q, sf, **kwargs: input_tensor.float(),
    )

    assert benchmark.testMxfp8Quantize(args) == []


def test_benchmark_rejects_dtype_before_allocating_input(monkeypatch):
    from benchmarks.routines import quantization as benchmark

    args = SimpleNamespace(
        verbose=0,
        generate_repro_command=False,
        backends=["cuda"],
        routine="mxfp8_quantize",
        m=10**9,
        k=4096,
        is_sf_swizzled_layout=True,
        # main's --sf_layout option (default 128x4) is read before the dtype check
        sf_layout="128x4",
        alignment=32,
        enable_pdl=None,
        no_cuda_graph=False,
        refcheck=False,
        input_dtype="float32",
    )
    monkeypatch.setattr(benchmark, "get_device", lambda args: torch.device("cuda:1"))
    monkeypatch.setattr(
        benchmark,
        "filter_backends_by_compute_capability",
        lambda backends, *args: backends,
    )
    allocate = Mock(side_effect=AssertionError("rejected case must not allocate input"))
    monkeypatch.setattr(torch, "randn", allocate)
    assert benchmark.testMxfp8Quantize(args) == []
    allocate.assert_not_called()
    assert args.backends == ["cuda"]
