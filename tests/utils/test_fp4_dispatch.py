import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer import utils
from flashinfer.quantization import fp4_quantization as fp4


_CASES = [
    ("fp4_quantize", {}),
    ("fp4_quantize", {"sf_vec_size": 32, "sf_use_ue8m0": True}),
    ("nvfp4_quantize", {}),
    ("nvfp4_quantize", {"per_token_activation": True}),
    ("mxfp4_quantize", {}),
]


def _quantize(name, x, backend, kwargs):
    if name == "nvfp4_quantize":
        kwargs = {"a_global_sf": torch.ones(1), **kwargs}
    return getattr(fp4, name)(x, backend=backend, **kwargs)


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_nvfp4_per_token_sf_vec_size_rejected_before_unsupported_arch(
    monkeypatch, backend
):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    capability_query = Mock(return_value=(9, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)

    x = SimpleNamespace()
    with pytest.raises(
        ValueError,
        match="Per-token NVFP4 quantization only supports sf_vec_size=16",
    ):
        _quantize(
            "nvfp4_quantize",
            x,
            backend,
            {"per_token_activation": True, "sf_vec_size": 32},
        )

    capability_query.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_fp4_explicit_recipe_rejected_before_unsupported_arch(monkeypatch, backend):
    capability_query = Mock(return_value=(9, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    scale_to = Mock(side_effect=AssertionError("global_scale.to must not run"))
    x = SimpleNamespace(device=torch.device("cuda:3"))

    with pytest.raises(ValueError, match="nvfp4_4over6 applies to NVFP4 only"):
        fp4.fp4_quantize(
            x,
            global_scale=SimpleNamespace(to=scale_to),
            sf_vec_size=32,
            sf_use_ue8m0=True,
            nvfp4_4over6=fp4.NVFP44Over6Config(),
            backend=backend,
        )

    capability_query.assert_not_called()
    scale_to.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "name,backend,kwargs,error",
    [
        pytest.param(
            "fp4_quantize",
            "cute-dsl",
            {"sf_vec_size": 32},
            "CuTe-DSL backend does not support sf_vec_size=32",
            id="direct-cute-parameter-pair",
        ),
        pytest.param(
            "nvfp4_quantize",
            "cute-dsl",
            {"sf_vec_size": 32},
            "CuTe-DSL backend only supports sf_vec_size=16, got 32",
            id="nvfp4-cute-global-sf-vec-size",
        ),
        pytest.param(
            "nvfp4_quantize",
            "cute-dsl",
            {"per_token_activation": True, "expanded_idx_to_permuted_idx": object()},
            "CuTe-DSL per-token NVFP4 quantization does not support expanded_idx_to_permuted_idx",
            id="nvfp4-cute-per-token-expanded-idx",
        ),
        pytest.param(
            "nvfp4_quantize",
            "cuda",
            {"expanded_idx_to_permuted_idx": object()},
            "expanded_idx_to_permuted_idx is only supported with per_token_activation=True",
            id="nvfp4-cuda-global-expanded-idx",
        ),
        pytest.param(
            "nvfp4_quantize",
            "cuda",
            {"sf_vec_size": 32, "nvfp4_4over6": fp4.NVFP44Over6Config()},
            "nvfp4_4over6 applies to NVFP4 only",
            id="nvfp4-cuda-global-explicit-mxfp4-recipe",
        ),
    ],
)
def test_pure_quantizer_parameters_rejected_before_unsupported_arch(
    monkeypatch, name, backend, kwargs, error
):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    capability_query = Mock(return_value=(9, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    copy = Mock(side_effect=AssertionError("CUDA copy must not run"))
    scale_to = Mock(side_effect=AssertionError("global_scale.to must not run"))
    x = SimpleNamespace(device=torch.device("cuda:3"), dtype=torch.bfloat16, cuda=copy)
    if name == "fp4_quantize":
        kwargs = {"global_scale": SimpleNamespace(to=scale_to), **kwargs}

    with pytest.raises(ValueError, match=error):
        _quantize(name, x, backend, kwargs)

    capability_query.assert_not_called()
    copy.assert_not_called()
    scale_to.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "name,backend,from_env",
    [
        pytest.param("fp4_quantize", "cute-dsl", True, id="direct-cute-environment"),
        pytest.param("nvfp4_quantize", "cute-dsl", True, id="nvfp4-cute-environment"),
        pytest.param("nvfp4_quantize", "cuda", False, id="nvfp4-cuda-explicit"),
        pytest.param(
            "nvfp4_quantize", "cuda", True, id="nvfp4-cuda-environment-control"
        ),
    ],
)
def test_fp8_recipe_validation_before_unsupported_arch(
    monkeypatch, name, backend, from_env
):
    monkeypatch.setenv("FLASHINFER_NVFP4_4OVER6", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    capability_query = Mock(return_value=(9, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    copy = Mock(side_effect=AssertionError("CUDA copy must not run"))
    x = SimpleNamespace(
        device=torch.device("cuda:3"), dtype=torch.float8_e4m3fn, cuda=copy
    )
    kwargs = {} if from_env else {"nvfp4_4over6": fp4.NVFP44Over6Config()}
    legacy_cuda_env = backend == "cuda" and from_env
    exception = RuntimeError if legacy_cuda_env else ValueError
    error = (
        "nvfp4_quantize requires SM8x or SM100 or newer; got SM90"
        if legacy_cuda_env
        else "requires fp16 or bf16 input"
    )

    with pytest.raises(exception, match=error):
        _quantize(name, x, backend, kwargs)

    if legacy_cuda_env:
        capability_query.assert_called_once_with(x.device)
    else:
        capability_query.assert_not_called()
    copy.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "backend,recipe", [("cuda", None), ("cute-dsl", fp4.NVFP44Over6Config())]
)
def test_per_token_host_scale_rejected_before_unsupported_arch(
    monkeypatch, backend, recipe
):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    capability_query = Mock(return_value=(9, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)

    with pytest.raises(ValueError, match="does not match the requested NVFP4"):
        fp4.nvfp4_quantize(
            SimpleNamespace(),
            1.0,
            per_token_activation=True,
            backend=backend,
            nvfp4_4over6=recipe,
        )

    capability_query.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(7, 5), (9, 0)])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
@pytest.mark.parametrize("name,kwargs", _CASES)
def test_unsupported_quantizer_arch_rejected_before_backend(
    monkeypatch, capability, backend, name, kwargs
):
    device = torch.device("cuda:3")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    x = SimpleNamespace(device=device, shape=(2, 32), is_cuda=True)
    capability_query = Mock(
        side_effect=lambda queried: capability if queried == device else (10, 0)
    )
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    fp4_factory = Mock(side_effect=AssertionError("FP4 JIT must not run"))
    monkeypatch.setattr(fp4, "get_fp4_quantization_module", fp4_factory)
    cute_backend = Mock(side_effect=AssertionError("CuTe-DSL backend must not run"))
    monkeypatch.setattr(fp4, "_fp4_quantize_cute_dsl", cute_backend)
    scale_to = Mock(side_effect=AssertionError("global_scale.to must not run"))
    if name == "fp4_quantize":
        kwargs = {"global_scale": SimpleNamespace(to=scale_to), **kwargs}

    major, minor = capability
    with pytest.raises(
        RuntimeError,
        match=f"{name} requires SM8x or SM100 or newer; got SM{major}{minor}",
    ):
        _quantize(name, x, backend, kwargs)

    capability_query.assert_called_once_with(device)
    fp4_factory.assert_not_called()
    cute_backend.assert_not_called()
    scale_to.assert_not_called()


class _BackendReached(Exception):
    pass


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(8, 0), (10, 0), (10, 3), (12, 0)])
def test_supported_quantizer_arch_reaches_existing_dispatch(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    x = SimpleNamespace(
        device=torch.device("cuda:3"),
        shape=(2, 32),
        dtype=torch.bfloat16,
        stride=lambda dim: 32 if dim == -2 else 1,
    )
    capability_query = Mock(
        side_effect=lambda device: capability if device == x.device else (9, 0)
    )
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    monkeypatch.setattr(fp4, "get_compute_capability", capability_query)
    factory = Mock(side_effect=_BackendReached)
    monkeypatch.setattr(fp4, "get_fp4_quantization_module", factory)
    with pytest.raises(_BackendReached):
        fp4.fp4_quantize(x, backend="cuda", enable_pdl=False)
    factory.assert_called_once()
    assert capability_query.call_count > 0
    assert all(call.args[0] == x.device for call in capability_query.call_args_list)


@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
@pytest.mark.parametrize("name,kwargs", _CASES)
def test_quantizer_rejects_real_unsupported_gpu(backend, name, kwargs):
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA GPU below SM80 or SM90")
    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = utils.get_compute_capability(device)
    if major == 8 or major >= 10:
        pytest.skip("Requires a CUDA GPU below SM80 or SM90")
    x = torch.ones(2, 32, dtype=torch.bfloat16, device=device)
    with pytest.raises(
        RuntimeError, match=f"requires SM8x or SM100 or newer; got SM{major}{minor}"
    ):
        _quantize(name, x, backend, kwargs)


@pytest.mark.cpu_only
@pytest.mark.parametrize("name", ["nvfp4_quantize", "mxfp4_quantize"])
def test_cpu_input_quantizer_checks_selected_cuda_device(monkeypatch, name):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    capability_query = Mock(return_value=(9, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    with pytest.raises(
        RuntimeError, match=f"{name} requires SM8x or SM100 or newer; got SM90"
    ):
        _quantize(name, torch.ones(2, 32), "cuda", {})
    capability_query.assert_called_once_with(torch.device("cuda:3"))


_WRAPPER_CASES = [
    ("nvfp4_quantize", "cuda", {}),
    ("nvfp4_quantize", "cuda", {"per_token_activation": True}),
    ("nvfp4_quantize", "cute-dsl", {}),
    ("nvfp4_quantize", "cute-dsl", {"per_token_activation": True}),
    ("mxfp4_quantize", "cuda", {}),
    ("mxfp4_quantize", "cute-dsl", {}),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize("name,backend,kwargs", _WRAPPER_CASES)
def test_wrapper_rejects_unsupported_launch_device(monkeypatch, name, backend, kwargs):
    target = torch.device("cuda:3")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    capability_query = Mock(
        side_effect=lambda device: (9, 0) if device == target else (10, 0)
    )
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    item_read = Mock(side_effect=AssertionError("Tensor.item must not run"))
    monkeypatch.setattr(torch.Tensor, "item", item_read)
    if name == "nvfp4_quantize" and kwargs.get("per_token_activation"):
        kwargs = {"nvfp4_4over6": None, **kwargs}
    x = SimpleNamespace(device=target, is_cuda=True)
    with pytest.raises(
        RuntimeError, match=f"{name} requires SM8x or SM100 or newer; got SM90"
    ):
        _quantize(name, x, backend, kwargs)
    capability_query.assert_called_once_with(target)
    item_read.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("name,backend,kwargs", _WRAPPER_CASES)
def test_wrapper_preserves_supported_launch_device(monkeypatch, name, backend, kwargs):
    target = torch.device("cuda:3")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    capability_query = Mock(
        side_effect=lambda device: (10, 0) if device == target else (9, 0)
    )
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    monkeypatch.setattr(fp4, "get_compute_capability", capability_query)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    x = SimpleNamespace(device=torch.device("cuda:3"), is_cuda=True)
    x.cuda = Mock(side_effect=AssertionError("CUDA input must not be copied"))
    backend_call = Mock(side_effect=_BackendReached)
    monkeypatch.setattr(fp4, "fp4_quantize", backend_call)
    monkeypatch.setattr(fp4, "get_fp4_quantization_module", backend_call)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.cute_dsl",
        SimpleNamespace(is_cute_dsl_available=lambda: True),
    )
    kernels = SimpleNamespace(
        SF_LAYOUT_128x4=0,
        SF_LAYOUT_8x4=1,
        SF_LAYOUT_LINEAR=2,
        nvfp4_quantize_cute_dsl=backend_call,
        nvfp4_quantize_per_token_cute_dsl=backend_call,
        mxfp4_quantize_cute_dsl=backend_call,
    )
    for module in ("nvfp4_quantize", "mxfp4_quantize"):
        monkeypatch.setitem(
            sys.modules, f"flashinfer.quantization.kernels.{module}", kernels
        )
    with pytest.raises(_BackendReached):
        _quantize(name, x, backend, kwargs)
    backend_call.assert_called_once()
    assert capability_query.call_count > 0
    assert all(call.args[0] == target for call in capability_query.call_args_list)


@pytest.mark.cpu_only
def test_fp4_quantize_unknown_backend_rejected_before_arch_and_scale_copy(monkeypatch):
    capability_query = Mock(return_value=(9, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    scale_to = Mock(side_effect=AssertionError("global_scale.to must not run"))
    x = SimpleNamespace(device=torch.device("cuda:3"), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="Unknown backend: cudnn"):
        fp4.fp4_quantize(
            x,
            global_scale=SimpleNamespace(to=scale_to),
            backend="cudnn",
        )

    capability_query.assert_not_called()
    scale_to.assert_not_called()


@pytest.mark.cpu_only
def test_fp4_quantize_cute_dsl_dispatch_inversed_scale_and_column_major(monkeypatch):
    captured = {}

    def fake_cute_dsl(
        inp,
        global_scale,
        sf_vec_size,
        sf_use_ue8m0,
        is_sf_swizzled_layout,
        is_sf_8x4_layout,
        is_global_scale_inversed,
        enable_pdl,
        nvfp4_4over6,
    ):
        captured["shape"] = tuple(inp.shape)
        captured["stride"] = tuple(inp.stride())
        captured["inversed"] = is_global_scale_inversed
        return (
            torch.empty((100, 32), dtype=torch.uint8),
            torch.empty((100, 4), dtype=torch.uint8),
        )

    monkeypatch.setattr(fp4, "_fp4_quantize_cute_dsl", fake_cute_dsl)
    x_col = torch.empty((100, 64), dtype=torch.bfloat16).t()
    gs = torch.tensor([0.25], dtype=torch.float32)

    x_q, sf = fp4.fp4_quantize(
        x_col,
        gs,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=False,
        is_global_scale_inversed=True,
        backend="cute-dsl",
    )

    assert captured == {"shape": (100, 64), "stride": (64, 1), "inversed": True}
    assert tuple(x_q.shape) == (32, 100)
    assert tuple(sf.shape) == (4, 100)


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_global_scale_inversed", [False, True])
def test_fp4_quantize_cute_dsl_forwards_inversed_flag_without_scale_div(
    monkeypatch, is_global_scale_inversed
):
    """Verify _fp4_quantize_cute_dsl forwards the scale tensor untouched (no 1.0/scale)."""
    captured = {}

    def fake_nvfp4_cute_dsl(
        inp,
        global_scale,
        *,
        sf_layout,
        enable_pdl,
        nvfp4_4over6,
        is_global_scale_inversed,
    ):
        captured["global_scale"] = global_scale
        captured["sf_layout"] = sf_layout
        captured["is_global_scale_inversed"] = is_global_scale_inversed
        return (
            torch.empty(
                (inp.numel() // inp.shape[-1], inp.shape[-1] // 2), dtype=torch.uint8
            ),
            torch.empty(
                (inp.numel() // inp.shape[-1], inp.shape[-1] // 16), dtype=torch.uint8
            ),
        )

    import flashinfer
    import flashinfer.quantization.kernels as quant_kernels

    fake_cute_dsl_mod = SimpleNamespace(is_cute_dsl_available=lambda: True)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl", fake_cute_dsl_mod)
    monkeypatch.setattr(flashinfer, "cute_dsl", fake_cute_dsl_mod, raising=False)
    kernels = SimpleNamespace(
        SF_LAYOUT_128x4=0,
        SF_LAYOUT_8x4=1,
        SF_LAYOUT_LINEAR=2,
        nvfp4_quantize_cute_dsl=fake_nvfp4_cute_dsl,
    )
    monkeypatch.setitem(
        sys.modules, "flashinfer.quantization.kernels.nvfp4_quantize", kernels
    )
    monkeypatch.setattr(quant_kernels, "nvfp4_quantize", kernels, raising=False)

    x = torch.empty((16, 64), dtype=torch.bfloat16)
    gs = torch.tensor([0.25], dtype=torch.float32)

    fp4._fp4_quantize_cute_dsl(
        x,
        gs,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=False,
        is_sf_8x4_layout=False,
        is_global_scale_inversed=is_global_scale_inversed,
        enable_pdl=False,
        nvfp4_4over6=None,
    )

    assert captured["global_scale"] is gs
    assert captured["is_global_scale_inversed"] is is_global_scale_inversed


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_swizzled,is_8x4,expected_sf_rows",
    [(False, False, 120), (True, False, 128), (True, True, 120)],
    ids=["linear", "128x4", "8x4"],
)
def test_fp4_quantize_cute_dsl_3d_column_and_row_major_reshape(
    monkeypatch, is_swizzled, is_8x4, expected_sf_rows
):
    """CuTe-DSL kernels return flattened 2-D x_q; fp4_quantize must restore 3-D shapes."""
    captured_shapes = []

    def fake_cute_dsl(
        inp,
        global_scale,
        sf_vec_size,
        sf_use_ue8m0,
        is_sf_swizzled_layout,
        is_sf_8x4_layout,
        is_global_scale_inversed,
        enable_pdl,
        nvfp4_4over6,
    ):
        captured_shapes.append(tuple(inp.shape))
        m = inp.numel() // inp.shape[-1]
        k = inp.shape[-1]
        sf_cols = k // sf_vec_size
        return (
            torch.empty((m, k // 2), dtype=torch.uint8),
            torch.empty((expected_sf_rows, sf_cols), dtype=torch.uint8),
        )

    monkeypatch.setattr(fp4, "_fp4_quantize_cute_dsl", fake_cute_dsl)
    gs = torch.tensor([1.0], dtype=torch.float32)

    # 3-D column-major (3, 64, 40) with stride (2560, 1, 64).
    x_3d_col = torch.empty((3, 40, 64), dtype=torch.bfloat16).transpose(-2, -1)
    assert tuple(x_3d_col.shape) == (3, 64, 40)
    assert tuple(x_3d_col.stride()) == (2560, 1, 64)
    q_col, sf_col = fp4.fp4_quantize(
        x_3d_col,
        gs,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=is_swizzled,
        is_sf_8x4_layout=is_8x4,
        backend="cute-dsl",
    )
    assert tuple(q_col.shape) == (3, 32, 40)
    assert tuple(sf_col.shape) == (4, expected_sf_rows)

    # 3-D row-major (3, 40, 64) with stride (2560, 64, 1).
    x_3d_row = torch.empty((3, 40, 64), dtype=torch.bfloat16)
    q_row, sf_row = fp4.fp4_quantize(
        x_3d_row,
        gs,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=is_swizzled,
        is_sf_8x4_layout=is_8x4,
        backend="cute-dsl",
    )
    assert tuple(q_row.shape) == (3, 40, 32)
    assert tuple(sf_row.shape) == (expected_sf_rows, 4)
    assert captured_shapes == [(3, 40, 64), (3, 40, 64)]


@pytest.mark.cpu_only
def test_fp4_quantize_cute_dsl_none_global_scale_rejected_on_cpu(monkeypatch):
    capability_query = Mock(return_value=(10, 0))
    monkeypatch.setattr(utils, "get_compute_capability", capability_query)
    cute_backend = Mock(side_effect=AssertionError("CuTe-DSL backend must not run"))
    monkeypatch.setattr(fp4, "_fp4_quantize_cute_dsl", cute_backend)
    x = SimpleNamespace(
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
        shape=(16, 64),
        stride=lambda dim: 64 if dim == -2 else 1,
    )

    with pytest.raises(ValueError, match="global_scale is required"):
        fp4.fp4_quantize(
            x, None, sf_vec_size=16, sf_use_ue8m0=False, backend="cute-dsl"
        )

    cute_backend.assert_not_called()


@pytest.mark.cpu_only
def test_fp4_quantize_fake_matches_column_major_predicate():
    # (1, 64) with stride (1, 1) must be treated as row-major, not column-major.
    x_row1 = torch.empty((64, 1), dtype=torch.bfloat16).t()
    assert x_row1.shape == (1, 64) and x_row1.stride() == (1, 1)
    q_swz, sf_swz = fp4._fp4_quantize_fake(x_row1, is_sf_swizzled_layout=True)
    assert tuple(q_swz.shape) == (1, 32)
    assert tuple(sf_swz.shape) == (128, 4)
    q_lin, sf_lin = fp4._fp4_quantize_fake(x_row1, is_sf_swizzled_layout=False)
    assert tuple(q_lin.shape) == (1, 32)
    assert tuple(sf_lin.shape) == (1, 4)

    # True column-major (64, 100) with stride (1, 64).
    x_col = torch.empty((100, 64), dtype=torch.bfloat16).t()
    q_c128, sf_c128 = fp4._fp4_quantize_fake(
        x_col, is_sf_swizzled_layout=True, is_sf_8x4_layout=False
    )
    assert tuple(q_c128.shape) == (32, 100)
    assert tuple(sf_c128.shape) == (4, 128)
    q_c8, sf_c8 = fp4._fp4_quantize_fake(
        x_col, is_sf_swizzled_layout=True, is_sf_8x4_layout=True
    )
    assert tuple(q_c8.shape) == (32, 100)
    assert tuple(sf_c8.shape) == (4, 104)

    # 3-D column-major (3, 64, 40): flattened M = 3 * 40 = 120, K = 64.
    x_3d_col = torch.empty((3, 40, 64), dtype=torch.bfloat16).transpose(-2, -1)
    q_3c_lin, sf_3c_lin = fp4._fp4_quantize_fake(x_3d_col, is_sf_swizzled_layout=False)
    assert tuple(q_3c_lin.shape) == (3, 32, 40)
    assert tuple(sf_3c_lin.shape) == (4, 120)
    q_3c_128, sf_3c_128 = fp4._fp4_quantize_fake(
        x_3d_col, is_sf_swizzled_layout=True, is_sf_8x4_layout=False
    )
    assert tuple(q_3c_128.shape) == (3, 32, 40)
    assert tuple(sf_3c_128.shape) == (4, 128)
    q_3c_8, sf_3c_8 = fp4._fp4_quantize_fake(
        x_3d_col, is_sf_swizzled_layout=True, is_sf_8x4_layout=True
    )
    assert tuple(q_3c_8.shape) == (3, 32, 40)
    assert tuple(sf_3c_8.shape) == (4, 120)

    # 3-D row-major (3, 40, 64): flattened M = 120, K = 64.
    x_3d_row = torch.empty((3, 40, 64), dtype=torch.bfloat16)
    q_3r_128, sf_3r_128 = fp4._fp4_quantize_fake(
        x_3d_row, is_sf_swizzled_layout=True, is_sf_8x4_layout=False
    )
    assert tuple(q_3r_128.shape) == (3, 40, 32)
    assert tuple(sf_3r_128.shape) == (128, 4)

    # Contiguous (64, 1) with stride (1, 1) is no longer treated as column-major.
    x_m1 = torch.empty((64, 1), dtype=torch.bfloat16)
    assert x_m1.stride() == (1, 1)
    with pytest.raises(AssertionError):
        fp4.fp4_quantize(x_m1, backend="cuda", enable_pdl=False)
