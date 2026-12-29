"""CPU checks for cached blockscaled MoE TVM-FFI launches."""

import importlib
import inspect
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from flashinfer.tllm_enums import ActivationType

gather = importlib.import_module(
    "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion"
)
finalize = importlib.import_module(
    "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion"
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("module", [gather, finalize], ids=["gather", "finalize"])
def test_no_deprecated_cute_address_space(module):
    assert "cute.AddressSpace" not in inspect.getsource(module)


class FakeTensor:
    def __init__(self, address, shape, dtype=torch.uint8, device=None):
        self.address = address
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device("cuda:0") if device is None else device
        self.ndim = len(shape)

    def data_ptr(self):
        return self.address

    def numel(self):
        return math.prod(self.shape)

    def is_contiguous(self):
        return True

    def element_size(self):
        return 2 if self.dtype == torch.bfloat16 else 1


class HitCache(dict):
    def __init__(self, compiled):
        super().__init__()
        self.compiled = compiled
        self.key = None

    def get(self, key, default=None):
        self.key = key
        return self.compiled


@pytest.fixture
def launch_env(monkeypatch):
    for module, kernel in (
        (gather, gather.BlockScaledContiguousGatherGroupedGemmKernel),
        (finalize, finalize.Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel),
    ):
        monkeypatch.setattr(module, "get_compute_capability", lambda device: (10, 3))
        monkeypatch.setattr(module, "get_num_sm", lambda device: 132)
        monkeypatch.setattr(
            module, "get_max_active_clusters", lambda cluster, device=None: 8
        )
        monkeypatch.setattr(kernel, "can_implement", lambda *args, **kwargs: True)
    return SimpleNamespace(cuda_stream=0xABCDE0)


def _gather_inputs(stream, mode="default"):
    kwargs = {
        "a": FakeTensor(0x1000, (4, 128)),
        "b": FakeTensor(0x2000, (2, 256, 128)),
        "a_scale": FakeTensor(0x3000, (1,)),
        "b_scale": FakeTensor(0x4000, (1,)),
        "out": FakeTensor(0x5000, (128, 128), torch.bfloat16),
        "alpha": FakeTensor(0x7000, (2,), torch.float32),
        "tile_idx_to_expert_idx": FakeTensor(0x8000, (1,), torch.int32),
        "tile_idx_to_mn_limit": FakeTensor(0x9000, (1,), torch.int32),
        "token_id_mapping": FakeTensor(0xA000, (128,), torch.int32),
        "num_non_exiting_tiles": FakeTensor(0xB000, (1,), torch.int32),
        "topk": 2,
        "mma_tiler_mn": (128, 128),
        "cluster_shape_mn": (1, 1),
        "_main_stream": stream,
    }
    if mode == "per_token":
        kwargs["a_per_token_scale"] = FakeTensor(0xD000, (4,), torch.float32)
    if mode == "routing":
        kwargs.update(
            c_dtype="float4_e2m1fn",
            quantize_output=True,
            out=FakeTensor(0x5000, (128, 128)),
            out_scale=FakeTensor(0x6000, (1,)),
            global_scale=FakeTensor(0xC000, (2,), torch.float32),
            clamped_relu2_limit=FakeTensor(0xE000, (1,), torch.float32),
            routing_weights=FakeTensor(0xF000, (8,), torch.float32),
            activation_type=ActivationType.ClampedRelu2,
            gated=False,
        )
    if mode == "clamped_relu2":
        kwargs.update(
            out=FakeTensor(0x5000, (128, 256), torch.bfloat16),
            clamped_relu2_limit=FakeTensor(0xE000, (1,), torch.float32),
            activation_type=ActivationType.ClampedRelu2,
            gated=False,
        )
    if mode in ("fp8_unscaled", "fp8_scaled"):
        kwargs.update(
            c_dtype="float8_e4m3fn",
            quantize_output=True,
            out=FakeTensor(0x5000, (128, 128), torch.float8_e4m3fn),
            out_scale=FakeTensor(0x6000, (1,)),
        )
        if mode == "fp8_scaled":
            kwargs["global_scale"] = FakeTensor(0xC000, (1,), torch.float32)
    return kwargs


def _gather_expected(kwargs):
    def address(name):
        return kwargs[name].data_ptr() if kwargs.get(name) is not None else None

    return (
        address("a"),
        address("b"),
        address("a_scale"),
        address("b_scale"),
        address("out"),
        address("out_scale"),
        address("alpha"),
        address("tile_idx_to_expert_idx"),
        address("tile_idx_to_mn_limit"),
        address("token_id_mapping"),
        address("num_non_exiting_tiles"),
        address("global_scale"),
        address("a_per_token_scale"),
        address("clamped_relu2_limit"),
        address("routing_weights"),
        4,
        128,
        256,
        256,
        2,
        kwargs["_main_stream"].cuda_stream,
    )


def _finalize_inputs(stream, per_token=False):
    kwargs = {
        "a": FakeTensor(0x1000, (128, 128)),
        "b": FakeTensor(0x2000, (2, 256, 128)),
        "a_scale": FakeTensor(0x3000, (1,)),
        "b_scale": FakeTensor(0x4000, (1,)),
        "out": FakeTensor(0x5000, (4, 256), torch.bfloat16),
        "alpha": FakeTensor(0x6000, (2,), torch.float32),
        "tile_idx_to_expert_idx": FakeTensor(0x7000, (1,), torch.int32),
        "tile_idx_to_mn_limit": FakeTensor(0x8000, (1,), torch.int32),
        "permuted_idx_to_expanded_idx": FakeTensor(0x9000, (128,), torch.int32),
        "num_non_exiting_tiles": FakeTensor(0xA000, (1,), torch.int32),
        "token_final_scales": FakeTensor(0xB000, (4, 2), torch.float32),
        "a_dtype": "float4_e2m1fn",
        "b_dtype": "float4_e2m1fn",
        "mma_tiler_mn": (128, 128),
        "cluster_shape_mn": (1, 1),
        "_main_stream": stream,
    }
    if per_token:
        kwargs["a_per_token_scale"] = FakeTensor(0xC000, (128,), torch.float32)
    return kwargs


def _finalize_expected(kwargs):
    def address(name):
        return kwargs[name].data_ptr() if kwargs.get(name) is not None else None

    return (
        address("a"),
        address("b"),
        address("a_scale"),
        address("b_scale"),
        address("out"),
        address("alpha"),
        address("tile_idx_to_expert_idx"),
        address("tile_idx_to_mn_limit"),
        address("permuted_idx_to_expanded_idx"),
        address("num_non_exiting_tiles"),
        address("token_final_scales"),
        address("a_per_token_scale"),
        128,
        256,
        256,
        2,
        4,
        2,
        kwargs["_main_stream"].cuda_stream,
    )


def _forbid_slow_path(monkeypatch, module, getter):
    monkeypatch.setattr(
        module, "make_ptr", Mock(side_effect=AssertionError("make_ptr"))
    )
    monkeypatch.setattr(
        module.cuda, "CUstream", Mock(side_effect=AssertionError("CUstream"))
    )
    monkeypatch.setattr(
        module, getter, Mock(side_effect=AssertionError("compile getter"))
    )
    monkeypatch.setattr(cutlass, "Int64", Mock(side_effect=AssertionError("Int64")))


@pytest.mark.parametrize("mode", ["default", "per_token", "routing"])
def test_gather_cache_hit_skips_pointer_and_stream_construction(
    monkeypatch, launch_env, mode
):
    compiled = Mock()
    cache = HitCache(compiled)
    monkeypatch.setattr(gather, "_gather_kernel_cache", cache)
    _forbid_slow_path(monkeypatch, gather, "_get_compiled_gather_kernel")
    kwargs = _gather_inputs(launch_env, mode)
    out, out_scale = gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(
        **kwargs
    )
    assert out is kwargs["out"]
    assert out_scale is kwargs.get("out_scale")
    compiled.assert_called_once_with(*_gather_expected(kwargs))
    assert len(compiled.call_args.args) == 21


@pytest.mark.parametrize(
    "mode,name,delta,alignment",
    [
        ("default", "a", 16, 32),
        ("default", "b", 16, 32),
        ("default", "out", 16, 32),
        ("default", "a_scale", 8, 16),
        ("default", "b_scale", 8, 16),
        ("routing", "out_scale", 8, 16),
        ("default", "alpha", 2, 4),
        ("default", "tile_idx_to_expert_idx", 2, 4),
        ("default", "tile_idx_to_mn_limit", 2, 4),
        ("default", "token_id_mapping", 2, 4),
        ("default", "num_non_exiting_tiles", 2, 4),
        ("routing", "global_scale", 2, 4),
        ("per_token", "a_per_token_scale", 2, 4),
        ("routing", "clamped_relu2_limit", 2, 4),
        ("routing", "routing_weights", 2, 4),
    ],
)
def test_gather_cache_hit_rejects_misalignment(
    monkeypatch, launch_env, mode, name, delta, alignment
):
    compiled = Mock()
    monkeypatch.setattr(gather, "_gather_kernel_cache", HitCache(compiled))
    _forbid_slow_path(monkeypatch, gather, "_get_compiled_gather_kernel")
    kwargs = _gather_inputs(launch_env, mode)
    kwargs[name].address += delta
    with pytest.raises(
        AssertionError, match=f"pointer must be {alignment} bytes aligned"
    ):
        gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**kwargs)
    compiled.assert_not_called()


def _install_slow_path(monkeypatch, module, getter):
    pointers = []
    compiled = Mock()

    def make_pointer(dtype, address, space, **kwargs):
        assert space is cutlass.AddressSpace.gmem
        ptr = SimpleNamespace(address=address)
        pointers.append(ptr)
        return ptr

    get_compiled = Mock(return_value=compiled)
    monkeypatch.setattr(module, "make_ptr", make_pointer)
    monkeypatch.setattr(module.cuda, "CUstream", lambda value: ("stream", value))
    monkeypatch.setattr(module, getter, get_compiled)
    return pointers, compiled, get_compiled


def test_gather_cache_miss_uses_gmem_pointers_and_raw_launch(monkeypatch, launch_env):
    monkeypatch.setattr(gather, "_gather_kernel_cache", {})
    pointers, compiled, get_compiled = _install_slow_path(
        monkeypatch, gather, "_get_compiled_gather_kernel"
    )
    kwargs = _gather_inputs(launch_env, "per_token")
    gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**kwargs)
    assert len(pointers) == 11
    assert get_compiled.call_args.kwargs["a_ptr"] is pointers[0]
    compiled.assert_called_once_with(*_gather_expected(kwargs))


def test_gather_zero_output_uses_native_launch(monkeypatch, launch_env):
    cache = HitCache(Mock())
    monkeypatch.setattr(gather, "_gather_kernel_cache", cache)
    pointers, compiled, get_compiled = _install_slow_path(
        monkeypatch, gather, "_get_compiled_gather_kernel"
    )
    kwargs = _gather_inputs(launch_env)
    kwargs["zero_output"] = FakeTensor(0x11000, (4, 256), torch.bfloat16)
    gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**kwargs)
    assert get_compiled.call_count == 1
    assert cache.key is None
    assert compiled.call_args.kwargs["stream"] == ("stream", launch_env.cuda_stream)
    assert compiled.call_args.kwargs["zero_out_ptr"] is pointers[0]
    assert compiled.call_args.args[0] is pointers[1]


@pytest.mark.parametrize("per_token", [False, True])
def test_finalize_cache_hit_skips_pointer_and_stream_construction(
    monkeypatch, launch_env, per_token
):
    compiled = Mock()
    monkeypatch.setattr(finalize, "_finalize_kernel_cache", HitCache(compiled))
    _forbid_slow_path(monkeypatch, finalize, "_get_compiled_finalize_kernel")
    kwargs = _finalize_inputs(launch_env, per_token)
    out = finalize.blockscaled_contiguous_grouped_gemm_finalize_fusion(**kwargs)
    assert out is kwargs["out"]
    compiled.assert_called_once_with(*_finalize_expected(kwargs))
    assert len(compiled.call_args.args) == 19


@pytest.mark.parametrize(
    "name,delta,alignment",
    [
        ("a", 16, 32),
        ("b", 16, 32),
        ("out", 16, 32),
        ("a_scale", 8, 16),
        ("b_scale", 8, 16),
        ("token_final_scales", 8, 16),
        ("alpha", 2, 4),
        ("tile_idx_to_expert_idx", 2, 4),
        ("tile_idx_to_mn_limit", 2, 4),
        ("permuted_idx_to_expanded_idx", 2, 4),
        ("num_non_exiting_tiles", 2, 4),
        ("a_per_token_scale", 2, 4),
    ],
)
def test_finalize_cache_hit_rejects_misalignment(
    monkeypatch, launch_env, name, delta, alignment
):
    compiled = Mock()
    monkeypatch.setattr(finalize, "_finalize_kernel_cache", HitCache(compiled))
    _forbid_slow_path(monkeypatch, finalize, "_get_compiled_finalize_kernel")
    kwargs = _finalize_inputs(launch_env, name == "a_per_token_scale")
    kwargs[name].address += delta
    with pytest.raises(
        AssertionError, match=f"pointer must be {alignment} bytes aligned"
    ):
        finalize.blockscaled_contiguous_grouped_gemm_finalize_fusion(**kwargs)
    compiled.assert_not_called()


def test_finalize_cache_miss_uses_gmem_pointers_and_raw_launch(monkeypatch, launch_env):
    monkeypatch.setattr(finalize, "_finalize_kernel_cache", {})
    pointers, compiled, get_compiled = _install_slow_path(
        monkeypatch, finalize, "_get_compiled_finalize_kernel"
    )
    kwargs = _finalize_inputs(launch_env, True)
    finalize.blockscaled_contiguous_grouped_gemm_finalize_fusion(**kwargs)
    assert len(pointers) == 12
    assert get_compiled.call_args.kwargs["a_ptr"] is pointers[0]
    compiled.assert_called_once_with(*_finalize_expected(kwargs))


@pytest.mark.parametrize(
    "module_name,mode",
    [
        ("gather", "default"),
        ("gather", "per_token"),
        ("gather", "routing"),
        ("gather", "clamped_relu2"),
        ("gather", "fp8_unscaled"),
        ("gather", "fp8_scaled"),
        ("finalize", "default"),
        ("finalize", "per_token"),
    ],
)
def test_cache_key_matches_compile_getter(monkeypatch, launch_env, module_name, mode):
    module = gather if module_name == "gather" else finalize
    cache_name = (
        "_gather_kernel_cache" if module_name == "gather" else "_finalize_kernel_cache"
    )
    getter_name = (
        "_get_compiled_gather_kernel"
        if module_name == "gather"
        else "_get_compiled_finalize_kernel"
    )
    original_getter = getattr(module, getter_name)
    compiled = Mock()
    cache = HitCache(compiled)
    monkeypatch.setattr(module, cache_name, cache)
    kwargs = (
        _gather_inputs(launch_env, mode)
        if module_name == "gather"
        else _finalize_inputs(launch_env, mode == "per_token")
    )
    if module_name == "gather":
        module.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**kwargs)
    else:
        module.blockscaled_contiguous_grouped_gemm_finalize_fusion(**kwargs)
    expected_key = cache.key
    if module_name == "gather":
        expected_c_dtype = (
            "float4_e2m1fn"
            if mode == "routing"
            else "float8_e4m3fn"
            if mode in ("fp8_unscaled", "fp8_scaled")
            else "bfloat16"
        )
        assert expected_key == (
            "sm100",
            "float4_e2m1fn",
            "float4_e2m1fn",
            "float8_e4m3fn",
            expected_c_dtype,
            mode in ("routing", "fp8_unscaled", "fp8_scaled"),
            16,
            128,
            2,
            (128, 128),
            None,
            (1, 1),
            True,
            False,
            False,
            8,
            True,
            (
                ActivationType.ClampedRelu2.value
                if mode in ("routing", "clamped_relu2")
                else ActivationType.Swiglu.value
            ),
            gather.DEFAULT_SWIGLU_ALPHA,
            gather.DEFAULT_SWIGLU_BETA,
            gather.DEFAULT_SWIGLU_LIMIT,
            None,
            None,
            mode not in ("routing", "clamped_relu2"),
            mode == "per_token",
            mode == "routing",
            False,
            mode in ("routing", "fp8_scaled"),
            mode in ("routing", "clamped_relu2"),
        )
    else:
        assert expected_key == (
            "sm100",
            16,
            128,
            2,
            (128, 128),
            None,
            (1, 1),
            False,
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            cutlass.BFloat16,
            cutlass.Float32,
            8,
            True,
            mode == "per_token",
            True,
            1,
            0,
            1,
            False,
            False,
        )
    _, _, getter = _install_slow_path(monkeypatch, module, getter_name)
    monkeypatch.setattr(module, cache_name, {})
    if module_name == "gather":
        module.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**kwargs)
    else:
        module.blockscaled_contiguous_grouped_gemm_finalize_fusion(**kwargs)
    monkeypatch.setattr(module, cache_name, {expected_key: compiled})
    assert original_getter(**getter.call_args.kwargs) is compiled


def test_gather_cache_does_not_collide_across_optional_global_scale(
    monkeypatch, launch_env
):
    orig_get_compiled = gather._get_compiled_gather_kernel
    unscaled_compiled = Mock()
    scaled_compiled = Mock()
    cache = {}
    monkeypatch.setattr(gather, "_gather_kernel_cache", cache)

    # 1. Populate cache with unscaled FP8 quantized output (global_scale=None).
    _, _, get_unscaled = _install_slow_path(
        monkeypatch, gather, "_get_compiled_gather_kernel"
    )
    unscaled_kwargs = _gather_inputs(launch_env, "fp8_unscaled")
    gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**unscaled_kwargs)
    compile_kwargs = dict(get_unscaled.call_args.kwargs)
    unscaled_key = gather._build_gather_cache_key(
        "float4_e2m1fn",
        "float4_e2m1fn",
        "float8_e4m3fn",
        "float8_e4m3fn",
        True,
        16,
        128,
        2,
        (128, 128),
        None,
        None,
        (1, 1),
        True,
        False,
        False,
        8,
        True,
        ActivationType.Swiglu.value,
        gather.DEFAULT_SWIGLU_ALPHA,
        gather.DEFAULT_SWIGLU_BETA,
        gather.DEFAULT_SWIGLU_LIMIT,
        None,
        None,
        True,
        False,
        False,
        False,
        False,
        False,
    )
    cache[unscaled_key] = unscaled_compiled
    assert get_unscaled.call_count == 1

    # 2. A call with global_scale provided must miss unscaled_key and compile
    #    a distinct kernel specialized for global_sf_ptr is not None.
    _, compiled_miss, get_scaled = _install_slow_path(
        monkeypatch, gather, "_get_compiled_gather_kernel"
    )
    scaled_kwargs = _gather_inputs(launch_env, "fp8_scaled")
    gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**scaled_kwargs)
    assert get_scaled.call_count == 1
    unscaled_compiled.assert_not_called()
    compiled_miss.assert_called_once_with(*_gather_expected(scaled_kwargs))
    scaled_key = (*unscaled_key[:-2], True, False)
    assert scaled_key != unscaled_key

    # 3. Real _get_compiled_gather_kernel calls with clamped_relu2_limit_ptr
    #    None vs non-None compile and store distinct cache entries.
    monkeypatch.setattr(gather, "_compile_in_process", lambda fn: Mock())
    monkeypatch.setattr(gather.cute, "compile", Mock())
    assert orig_get_compiled(**compile_kwargs) is unscaled_compiled
    with_limit_kwargs = {
        **compile_kwargs,
        "clamped_relu2_limit_ptr": SimpleNamespace(address=0xE000),
    }
    compiled_with_limit = orig_get_compiled(**with_limit_kwargs)
    assert compiled_with_limit is not unscaled_compiled
    assert cache[(*unscaled_key[:-1], True)] is compiled_with_limit

    cache[scaled_key] = scaled_compiled
    _forbid_slow_path(monkeypatch, gather, "_get_compiled_gather_kernel")
    gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**scaled_kwargs)
    scaled_compiled.assert_called_once_with(*_gather_expected(scaled_kwargs))


@pytest.mark.parametrize("module_name", ["gather", "finalize"])
def test_default_stream_resolves_from_input_device(
    monkeypatch, launch_env, module_name
):
    target_device = torch.device("cuda:1")
    device_stream = SimpleNamespace(cuda_stream=0x111100)
    seen_devices = []
    seen_cluster_devices = []

    def fake_current_stream(device=None):
        seen_devices.append(device)
        assert device == target_device
        return device_stream

    def fake_max_active_clusters(cluster, device=None):
        seen_cluster_devices.append(device)
        assert device == target_device
        return 8

    monkeypatch.setattr(torch.cuda, "current_stream", fake_current_stream)
    compiled = Mock()
    if module_name == "gather":
        monkeypatch.setattr(gather, "get_max_active_clusters", fake_max_active_clusters)
        monkeypatch.setattr(gather, "_gather_kernel_cache", HitCache(compiled))
        _forbid_slow_path(monkeypatch, gather, "_get_compiled_gather_kernel")
        kwargs = _gather_inputs(device_stream)
        for val in kwargs.values():
            if isinstance(val, FakeTensor):
                val.device = target_device
        expected = _gather_expected(kwargs)
        kwargs["_main_stream"] = None
        gather.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**kwargs)
    else:
        monkeypatch.setattr(
            finalize, "get_max_active_clusters", fake_max_active_clusters
        )
        monkeypatch.setattr(finalize, "_finalize_kernel_cache", HitCache(compiled))
        _forbid_slow_path(monkeypatch, finalize, "_get_compiled_finalize_kernel")
        kwargs = _finalize_inputs(device_stream)
        for val in kwargs.values():
            if isinstance(val, FakeTensor):
                val.device = target_device
        expected = _finalize_expected(kwargs)
        kwargs["_main_stream"] = None
        finalize.blockscaled_contiguous_grouped_gemm_finalize_fusion(**kwargs)

    assert seen_devices == [target_device]
    assert seen_cluster_devices == [target_device]
    compiled.assert_called_once_with(*expected)
