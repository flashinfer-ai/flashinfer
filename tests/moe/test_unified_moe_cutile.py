"""Unified cuTile MoE adapter tests."""

from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.cutile import is_cuda_tile_available
from flashinfer.fused_moe import (
    ActivationConfig,
    BackendOptions,
    CuTileBf16Config,
    CuTileBf16Runner,
    CuTileFp8PerTensorBf16Config,
    CuTileFp8PerTensorBf16Runner,
    CuTileFp8PerTensorConfig,
    CuTileFp8PerTensorRunner,
    CuTileMxfp4Bf16Config,
    CuTileMxfp4Bf16Runner,
    CuTileMxfp4Config,
    CuTileMxfp4Fp8PerTensorConfig,
    CuTileMxfp4Fp8PerTensorRunner,
    CuTileMxfp4Runner,
    CuTileMxfp4Mxfp8Config,
    CuTileMxfp4Mxfp8Runner,
    CuTileMxfp8Bf16Config,
    CuTileMxfp8Bf16Runner,
    CuTileMxfp8Config,
    CuTileMxfp8Runner,
    CuTileNvfp4Bf16Config,
    CuTileNvfp4Bf16Runner,
    CuTileNvfp4Config,
    CuTileNvfp4Runner,
    ExecutionConfig,
    ExpertConfig,
    GELU,
    GeGLU,
    GeGLUTanh,
    Identity,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    ReLU,
    ReLU2,
    RoutingConfig,
    SM12xNvfp4Bf16Config,
    SM12xNvfp4Config,
    SM12xNvfp4Bf16Runner,
    SM12xNvfp4Runner,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
)
from flashinfer.fused_moe.runners import (
    _CuTileGemmProblem,
    _cutile_bucket_compile_token_counts,
    _cutile_fp8_gemm_candidates,
    _validate_cutile_int32_routing,
)
from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets
from flashinfer.tllm_enums import ActivationType

from .utils import compute_reference_activation, compute_reference_moe


# (num_experts, top_k, hidden_size, intermediate_size) from Qwen3.6-35B-A3B
# (SwiGLU) and NVIDIA-Nemotron-3.5-Lightning-30B-A3B (ReLU2), respectively.
_QWEN_MOE_SHAPE = (256, 8, 2048, 512)
_NEMOTRON_MOE_SHAPE = (128, 6, 2688, 1856)

_CUTILE_ACTIVATIONS = (
    SwiGLU(),
    SwiGLUStep(),
    GeGLU(),
    GeGLUTanh(),
    SiTU(),
    ReLU2(),
    Identity(),
    GELU(),
    ReLU(),
    SiLU(),
)


def test_cutile_moe_workload_sizes_are_runtime_kernel_parameters():
    """Prevent exact request sizes from becoming unbounded JIT cache keys."""
    runtime_parameters = {
        "assignments",
        "grid_m",
        "live_rows",
        "num_assignments",
        "num_blocks",
        "num_rows",
        "num_tokens",
        "numel",
        "rows",
        "tokens",
        "valid_rows",
    }
    cutile_dir = Path(__file__).parents[2] / "flashinfer" / "fused_moe" / "cutile"
    violations = []
    for path in sorted(cutile_dir.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
            for argument in arguments:
                if argument.arg.lower() not in runtime_parameters:
                    continue
                annotation = (
                    ""
                    if argument.annotation is None
                    else ast.unparse(argument.annotation)
                )
                if "Constant" in annotation or "ConstInt" in annotation:
                    violations.append(
                        f"{path.name}:{node.lineno} {node.name}({argument.arg})"
                    )
    assert not violations, (
        "token-dependent cuTile MoE parameters must remain runtime values: "
        + ", ".join(violations)
    )


def test_cutile_autotune_uses_bounded_dispatch_representatives():
    max_num_tokens = 8192
    buckets = get_hybrid_num_tokens_buckets(max_num_tokens)
    counts = tuple(
        count
        for bucket in buckets
        for count in _cutile_bucket_compile_token_counts(
            bucket,
            tune_max_num_tokens=max_num_tokens,
            num_experts=256,
            top_k=8,
            hidden_size=4096,
            intermediate_size=1024,
            block_size=32,
        )
    )

    assert set(buckets).issubset(counts)
    assert len(counts) < max_num_tokens // 16
    assert len(counts) == len(set(counts))
    assert all(1 <= count <= max_num_tokens for count in counts)


@pytest.mark.parametrize("arch", (80, 86, 89, 90, 100, 103, 120, 121))
@pytest.mark.parametrize("weight_format", (QuantFormat.NVFP4, QuantFormat.MXFP4))
@pytest.mark.parametrize("activation_fp4", (False, True))
def test_cutile_w4a16_default_backend_candidates(arch, weight_format, activation_fp4):
    from flashinfer.fused_moe.layer import _BACKEND_RUNNERS

    config = MoEConfig(
        routing=RoutingConfig(num_experts=4, top_k=2),
        quant=QuantConfig(
            weight_format, weight_format if activation_fp4 else QuantFormat.BF16
        ),
        experts=ExpertConfig(intermediate_size=128),
    )
    w4a16_configs = (CuTileNvfp4Bf16Config, CuTileMxfp4Bf16Config)
    candidates = [
        _BACKEND_RUNNERS[type(candidate)]
        for candidate in config.backend.valid_for(arch)
        if type(candidate) in w4a16_configs
        and _BACKEND_RUNNERS[type(candidate)].supports_quant(config.quant)
    ]
    expected = []
    if arch in (89, 90, 120, 121) and not activation_fp4:
        expected = [
            CuTileNvfp4Bf16Runner
            if weight_format == QuantFormat.NVFP4
            else CuTileMxfp4Bf16Runner
        ]
    assert candidates == expected


def test_cutile_activation_capabilities_and_scalar_lowering():
    from flashinfer.fused_moe.cutile.activation import _activation_kernel_args

    expected_classes = {type(activation) for activation in _CUTILE_ACTIVATIONS}
    assert set(CuTileBf16Runner.supported_activation_classes) == expected_classes
    assert set(CuTileNvfp4Runner.supported_activation_classes) == expected_classes
    assert set(CuTileNvfp4Bf16Runner.supported_activation_classes) == expected_classes
    assert set(CuTileMxfp4Runner.supported_activation_classes) == expected_classes
    assert set(CuTileMxfp4Bf16Runner.supported_activation_classes) == expected_classes
    assert (
        set(CuTileFp8PerTensorRunner.supported_activation_classes) == expected_classes
    )
    assert (
        set(CuTileFp8PerTensorBf16Runner.supported_activation_classes)
        == expected_classes
    )
    assert set(CuTileMxfp8Runner.supported_activation_classes) == expected_classes
    assert set(CuTileMxfp8Bf16Runner.supported_activation_classes) == expected_classes
    assert set(CuTileMxfp4Mxfp8Runner.supported_activation_classes) == expected_classes
    assert _activation_kernel_args(SwiGLU(alpha=1.7, beta=0.25, limit=6.0)) == (
        int(ActivationType.Swiglu),
        1.7,
        0.25,
        6.0,
    )
    assert _activation_kernel_args(SwiGLUStep(limit=5.0)) == (
        int(ActivationType.SwigluStep),
        5.0,
        0.0,
        0.0,
    )
    assert _activation_kernel_args(
        SiTU(gate_scale=2.0, linear_scale=None, clamp_limit=4.0)
    ) == (int(ActivationType.Situ), 2.0, 0.0, 4.0)


@pytest.mark.parametrize(
    "activation", (SwiGLU(alpha=1.7, beta=0.25, limit=6.0), GELU())
)
def test_batched_reference_matches_per_expert_reference(activation):
    torch.manual_seed(0)
    num_tokens, num_experts, top_k = 5, 4, 3
    hidden_size, intermediate_size = 8, 6
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16)
    w1 = torch.randn(
        num_experts,
        intermediate_size * (2 if activation.is_gated else 1),
        hidden_size,
        dtype=torch.bfloat16,
    )
    w2 = torch.randn(num_experts, hidden_size, intermediate_size, dtype=torch.bfloat16)
    topk_ids = torch.tensor(
        [[0, 1, 3], [1, 2, 3], [0, 1, 2], [1, 2, 3], [0, 2, 3]],
        dtype=torch.int32,
    )
    topk_weights = torch.rand(num_tokens, top_k)
    topk_weights /= topk_weights.sum(dim=1, keepdim=True)

    expected = torch.zeros(num_tokens, hidden_size, dtype=torch.float32)
    for expert_id in torch.unique(topk_ids).tolist():
        token_ids, slots = torch.where(topk_ids == expert_id)
        gemm1 = (hidden_states[token_ids].float() @ w1[expert_id].float().T).to(
            torch.bfloat16
        )
        intermediate = compute_reference_activation(
            gemm1, activation, intermediate_size
        )
        expert_output = (intermediate @ w2[expert_id].T).float()
        expected.index_add_(
            0,
            token_ids,
            expert_output * topk_weights[token_ids, slots, None],
        )

    actual = compute_reference_moe(
        hidden_states, topk_ids, topk_weights, w1, w2, activation
    )
    torch.testing.assert_close(actual, expected.to(torch.bfloat16), rtol=0, atol=0)


def test_cutile_rejects_int64_routing_ranges():
    _validate_cutile_int32_routing("CuTileTestRunner", (1 << 31) - 2, (1 << 31) - 1)
    with pytest.raises(
        NotImplementedError, match=r"fewer than 2\^31 routed and padded assignments"
    ):
        _validate_cutile_int32_routing("CuTileTestRunner", 1 << 31, 1 << 31)


def _config(
    *,
    num_experts: int = 4,
    top_k: int = 2,
    intermediate_size: int = 256,
    tune_max_num_tokens: int = 128,
    **overrides,
) -> MoEConfig:
    values = dict(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=intermediate_size),
        activation=SwiGLU(),
        backend=BackendOptions((CuTileBf16Config(),)),
        finalize=MoEFinalizeConfig(do_finalize=True),
        execution=ExecutionConfig(
            enable_pdl=False,
            tune_max_num_tokens=tune_max_num_tokens,
        ),
    )
    values.update(overrides)
    return MoEConfig(**values)


@pytest.mark.parametrize("precompile_fails", (False, True))
def test_cutile_single_runner_precompiles_bucket_before_caching(
    monkeypatch, precompile_fails
):
    from flashinfer.testing import utils as testing_utils

    inputs = [torch.empty((17, 128), dtype=torch.bfloat16)]
    tactic = (32, 1, 128, 64, 2, 128, 64, 2)
    output = object()
    launch_kwargs = {"enable_pdl": False}
    tuning_config = object()
    runner = SimpleNamespace(
        backend_key=CuTileBf16Runner.backend_key,
        supported_routing_modes=("pre_routed",),
        accepts=Mock(return_value=True),
        pack_inputs=Mock(return_value=inputs),
        launch_kwargs_for=Mock(return_value=launch_kwargs),
        tuning_config_for=Mock(return_value=tuning_config),
        forward=Mock(return_value=output),
    )
    layer = MoELayer.__new__(MoELayer)
    layer.config = _config()
    layer.runners = [runner]
    layer.tuner = SimpleNamespace(choose_one=Mock(return_value=(runner, tactic)))
    layer._winners = OrderedDict()

    def precompile(packed_inputs, selected_tactic):
        assert packed_inputs is inputs
        assert selected_tactic is tactic
        assert not layer._winners
        if precompile_fails:
            raise RuntimeError("bucket compilation failed")

    runner._precompile_bucket_variants = Mock(side_effect=precompile)
    benchmark = Mock(
        side_effect=AssertionError("single runner must not be benchmarked")
    )
    monkeypatch.setattr(testing_utils, "bench_gpu_time", benchmark)
    activations = SimpleNamespace(
        hidden_states_q=inputs[0],
        num_tokens=17,
        routing_input_mode="pre_routed",
    )
    weights = object()

    if precompile_fails:
        with pytest.raises(RuntimeError, match="bucket compilation failed"):
            layer(activations, weights)
        assert not layer._winners
        runner.forward.assert_not_called()
    else:
        assert layer(activations, weights) is output
        assert list(layer._winners.values()) == [(runner, tactic)]
        # Reusing the winner must not repeat either tuning or compilation.
        assert layer(activations, weights) is output
        assert runner.forward.call_count == 2
        runner.forward.assert_called_with(inputs, tactic=tactic, **launch_kwargs)

    runner._precompile_bucket_variants.assert_called_once_with(inputs, tactic)
    layer.tuner.choose_one.assert_called_once_with(
        custom_op=f"moe_{runner.backend_key}",
        runners=[runner],
        tuning_config=tuning_config,
        inputs=inputs,
        **launch_kwargs,
    )
    benchmark.assert_not_called()


@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_bf16_workspace_cache_uses_token_buckets(activation):
    class KernelModule:
        def __init__(self):
            self.calls = []

        def allocate_workspace(self, **kwargs):
            self.calls.append(kwargs)
            return object()

    module = KernelModule()
    runner = CuTileBf16Runner.__new__(CuTileBf16Runner)
    runner.config = _config(activation=activation)
    runner.device = torch.device("cpu")
    runner._built = True
    runner._kernel_module = module
    runner._workspace_cache = {}
    runner._workspace = None

    runner._ensure_workspace(17, 128)
    first = runner._workspace
    runner._ensure_workspace(31, 128)
    same_bucket = runner._workspace
    runner._ensure_workspace(33, 128)
    second = runner._workspace
    runner._ensure_workspace(17, 128)

    assert runner._workspace is first
    assert same_bucket is first
    assert first is not second
    assert len(module.calls) == 2
    assert [call["num_tokens"] for call in module.calls] == [32, 64]
    assert module.calls[0]["block_sizes"] == (32, 64, 128)
    assert module.calls[0]["is_gated"] is activation.is_gated
    assert set(runner._workspace_cache) == {(32, 128), (64, 128)}


def test_cutile_workspace_allocation_is_rejected_during_cuda_graph_capture(
    monkeypatch,
):
    class KernelModule:
        def allocate_workspace(self, **kwargs):
            raise AssertionError("workspace allocation must not run during capture")

    runner = CuTileBf16Runner.__new__(CuTileBf16Runner)
    runner.config = _config()
    runner.device = torch.device("cpu")
    runner._built = True
    runner._kernel_module = KernelModule()
    runner._workspace_cache = {}
    runner._workspace = None
    monkeypatch.setattr(runner, "_is_current_stream_capturing", lambda: True)

    with pytest.raises(RuntimeError, match="warm this bucket first"):
        runner._ensure_workspace(17, 128)


def test_prepare_cutile_bf16_weights_rejects_invalid_source_contract():
    with pytest.raises(TypeError, match="expects BF16 weights"):
        CuTileBf16Config.prepare_weights(
            torch.empty(2, 32, 16, dtype=torch.float16),
            torch.empty(2, 16, 16, dtype=torch.bfloat16),
            num_local_experts=2,
            hidden_size=16,
            intermediate_size=16,
        )

    with pytest.raises(ValueError, match="weight shapes"):
        CuTileBf16Config.prepare_weights(
            torch.empty(2, 31, 16, dtype=torch.bfloat16),
            torch.empty(2, 16, 16, dtype=torch.bfloat16),
            num_local_experts=2,
            hidden_size=16,
            intermediate_size=16,
        )

    with pytest.raises(ValueError, match="weight shapes"):
        CuTileBf16Config.prepare_weights(
            torch.empty(2, 32, 16, dtype=torch.bfloat16),
            torch.empty(2, 16, 16, dtype=torch.bfloat16),
            num_local_experts=2,
            hidden_size=16,
            intermediate_size=16,
            activation=ReLU2(),
        )


def _cutile_device_is_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return CuTileBf16Config.supported(major * 10 + minor) and is_cuda_tile_available()


cutile_bf16_required = pytest.mark.skipif(
    not _cutile_device_is_supported(),
    reason="requires a working cuTile toolchain on SM89/SM90/SM120/SM121",
)


def _force_cutile_int64(monkeypatch):
    from flashinfer.fused_moe.cutile import activation, fp4, moe

    for module in (activation, fp4, moe):
        monkeypatch.setattr(module, "needs_int64_indexing", lambda *_args: True)


@cutile_bf16_required
@pytest.mark.parametrize(
    "activation",
    _CUTILE_ACTIVATIONS
    + (
        SwiGLU(alpha=1.7, beta=0.25, limit=6.0),
        SwiGLUStep(limit=5.0),
        SiTU(gate_scale=2.0, linear_scale=None, clamp_limit=4.0),
    ),
    ids=repr,
)
def test_cutile_activation_matches_torch(activation):
    from flashinfer.fused_moe.cutile.activation import launch_activation

    rows, intermediate_size = 3, 257
    input_size = intermediate_size * (2 if activation.is_gated else 1)
    canonical = torch.linspace(
        -8.0,
        8.0,
        rows * input_size,
        dtype=torch.bfloat16,
        device="cuda",
    ).reshape(rows, input_size)
    kernel_input = canonical
    if activation.is_gated:
        up, gate = canonical.split(intermediate_size, dim=-1)
        kernel_input = torch.cat((gate, up), dim=-1)
    actual = torch.empty(rows, intermediate_size, dtype=torch.bfloat16, device="cuda")

    launch_activation(kernel_input, actual, activation)
    expected = compute_reference_activation(canonical, activation, intermediate_size)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)


@cutile_bf16_required
@pytest.mark.parametrize(
    ("override", "error"),
    (
        (
            {"execution": ExecutionConfig(enable_pdl=True, tune_max_num_tokens=8)},
            "does not support PDL",
        ),
        (
            {"finalize": MoEFinalizeConfig(do_finalize=False)},
            "requires do_finalize=True",
        ),
    ),
)
def test_cutile_check_support_rejects_unsupported_options(override, error):
    runner = CuTileBf16Runner(_config(**override), torch.device("cuda"))
    with pytest.raises(NotImplementedError, match=error):
        runner.check_support()


@cutile_bf16_required
@pytest.mark.parametrize("invalid_input", ("fp16", "non-contiguous"))
def test_cutile_pack_inputs_rejects_invalid_hidden_states(invalid_input):
    device = torch.device("cuda")
    num_tokens, hidden_size, intermediate_size = 2, 64, 64
    config = _config(
        intermediate_size=intermediate_size,
        tune_max_num_tokens=num_tokens,
    )
    w1 = torch.randn(
        4, 2 * intermediate_size, hidden_size, dtype=torch.bfloat16, device=device
    )
    w2 = torch.randn(
        4, hidden_size, intermediate_size, dtype=torch.bfloat16, device=device
    )
    weights = MoEWeightPack()
    weights.prepare_for(
        "cutile_bf16",
        CuTileBf16Config.prepare_weights(
            w1,
            w2,
            num_local_experts=4,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    if invalid_input == "fp16":
        hidden_states = torch.randn(
            num_tokens, hidden_size, dtype=torch.float16, device=device
        )
        error = "requires 2D BF16"
    else:
        hidden_states = torch.randn(
            num_tokens, hidden_size * 2, dtype=torch.bfloat16, device=device
        )[:, ::2]
        error = "requires contiguous hidden states"
    topk_ids = torch.zeros(num_tokens, 2, dtype=torch.int32, device=device)
    topk_weights = torch.full((num_tokens, 2), 0.5, device=device)
    runner = CuTileBf16Runner(config, device)
    runner.check_support()
    runner.build()
    with pytest.raises((TypeError, ValueError), match=error):
        runner.pack_inputs(
            MoEActivationPack(hidden_states, None, topk_ids, topk_weights), weights
        )


@cutile_bf16_required
@pytest.mark.parametrize(
    ("num_experts", "top_k", "capacity_tokens"),
    (
        (16, 8, 4096),
        (256, 8, 256),
        (512, 8, 128),
    ),
)
def test_cutile_workspace_covers_all_permute_shapes_in_bucket(
    num_experts, top_k, capacity_tokens
):
    from flashinfer.fused_moe.cutile import moe

    max_num_assignments = capacity_tokens * top_k
    epow2, max_ncp, max_num_slabs = moe._permute_workspace_shape(
        max_num_assignments, num_experts
    )
    for num_assignments in range(1, max_num_assignments + 1):
        actual_epow2, _, ncp = moe._permute_shape(num_assignments, num_experts)
        chunks_per_slab = max(1, min(ncp, moe._PERMUTE_TILE_CAP // actual_epow2))
        assert actual_epow2 == epow2
        assert ncp <= max_ncp
        assert ncp // chunks_per_slab <= max_num_slabs

    workspace = moe.allocate_workspace(
        num_tokens=capacity_tokens,
        hidden_size=64,
        intermediate_size=64,
        num_experts=num_experts,
        top_k=top_k,
        is_gated=True,
        block_sizes=(32, 64, 128),
        device=torch.device("cuda"),
    )
    assert workspace.hist.numel() == max_ncp * epow2
    assert workspace.base.numel() == max_ncp * epow2
    assert workspace.slab_tot.numel() == max_num_slabs * epow2


@cutile_bf16_required
@pytest.mark.parametrize(
    ("num_assignments", "num_experts", "block_size", "expected_rows"),
    (
        (8, 256, 32, 256),
        (256, 256, 32, 8192),
        (257, 256, 32, 8193),
    ),
)
def test_cutile_permute_workspace_does_not_pad_empty_experts(
    num_assignments, num_experts, block_size, expected_rows
):
    from flashinfer.fused_moe.cutile import moe

    assert (
        moe._max_permuted_rows(num_assignments, num_experts, block_size)
        == expected_rows
    )
    workspace = moe.allocate_workspace(
        num_tokens=num_assignments,
        hidden_size=64,
        intermediate_size=64,
        num_experts=num_experts,
        top_k=1,
        is_gated=True,
        block_sizes=(block_size,),
        device=torch.device("cuda"),
    )
    assert workspace.sorted_slots.numel() == expected_rows
    assert (
        workspace.block_expert.numel() == (expected_rows + block_size - 1) // block_size
    )


@cutile_bf16_required
@pytest.mark.parametrize(
    (
        "activation",
        "num_tokens",
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
    ),
    (
        pytest.param(SwiGLU(), 1, 2, 1, 64, 96, id="decode"),
        pytest.param(ReLU2(), 7, 3, 2, 96, 160, id="non-power-of-two-experts"),
        pytest.param(
            SwiGLU(alpha=1.7, beta=0.25, limit=6.0),
            5,
            4,
            2,
            64,
            64,
            id="swiglu-parameters",
        ),
        pytest.param(GeGLU(), 5, 4, 2, 64, 64, id="geglu"),
        pytest.param(
            SiTU(gate_scale=2.0, linear_scale=None, clamp_limit=4.0),
            5,
            4,
            2,
            64,
            64,
            id="situ-optional-parameters",
        ),
        pytest.param(GELU(), 5, 4, 2, 64, 64, id="gelu"),
        pytest.param(SwiGLU(), 33, 8, 4, 256, 128, id="top-k-4"),
        pytest.param(
            SwiGLU(),
            255,
            256,
            8,
            64,
            64,
            id="non-monotonic-workspace-bucket",
        ),
        pytest.param(SwiGLU(), 1, *_QWEN_MOE_SHAPE, id="qwen-tokens-1"),
        pytest.param(SwiGLU(), 128, *_QWEN_MOE_SHAPE, id="qwen-tokens-128"),
        pytest.param(ReLU2(), 1, *_NEMOTRON_MOE_SHAPE, id="nemotron-tokens-1"),
        pytest.param(ReLU2(), 128, *_NEMOTRON_MOE_SHAPE, id="nemotron-tokens-128"),
    ),
)
def test_cutile_bf16_runner_matches_reference(
    activation, num_tokens, num_experts, top_k, hidden_size, intermediate_size
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    config = _config(
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=intermediate_size,
        tune_max_num_tokens=max(128, num_tokens),
        activation=activation,
    )
    hidden_states = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device) / 2
    )
    canonical_w1 = (
        torch.randn(
            num_experts,
            intermediate_size * (2 if activation.is_gated else 1),
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / hidden_size**0.5
    )
    canonical_w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / intermediate_size**0.5
    )
    topk_ids = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        .reshape(num_tokens, top_k)
        .remainder(num_experts)
    )
    topk_weights = torch.rand(num_tokens, top_k, device=device)
    topk_weights /= topk_weights.sum(dim=1, keepdim=True)

    native = CuTileBf16Config.prepare_weights(
        canonical_w1,
        canonical_w2,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )
    weights = MoEWeightPack()
    weights.prepare_for("cutile_bf16", native)
    activations = MoEActivationPack(
        hidden_states,
        None,
        topk_ids,
        topk_weights,
    )
    runner = CuTileBf16Runner(config, device)
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(activations, weights)

    actual = runner.forward(inputs, tactic=-1)
    expected = compute_reference_moe(
        hidden_states,
        topk_ids,
        topk_weights,
        canonical_w1,
        canonical_w2,
        activation,
    )

    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=2e-1)


@cutile_bf16_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_bf16_sorted_io_matches_unsorted(activation, monkeypatch):
    from flashinfer.fused_moe import runners as runners_module

    device = torch.device("cuda")
    # 192 and 96 leave partial tiles on every GEMM edge, and 64 tokens x top_k 2
    # over 4 experts fill several routing blocks per expert.
    num_tokens, hidden_size, intermediate_size, num_experts, top_k = 64, 192, 96, 4, 2
    torch.manual_seed(1)
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    w1 = (
        torch.randn(
            num_experts,
            intermediate_size * (2 if activation.is_gated else 1),
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / hidden_size**0.5
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / intermediate_size**0.5
    )
    ids = torch.stack(
        [torch.randperm(num_experts, device=device)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    routing_weights = torch.softmax(
        torch.randn(num_tokens, top_k, device=device), dim=-1
    )
    weights = MoEWeightPack()
    weights.prepare_for(
        "cutile_bf16",
        CuTileBf16Config.prepare_weights(
            w1,
            w2,
            num_local_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
        ),
    )
    act = MoEActivationPack(hidden_states, None, ids, routing_weights)

    def run(min_assignments: int) -> torch.Tensor:
        monkeypatch.setattr(
            runners_module, "_CUTILE_BF16_SORTED_IO_MIN_ASSIGNMENTS", min_assignments
        )
        monkeypatch.setattr(
            runners_module, "_CUTILE_BF16_SORTED_IO_MIN_INTERMEDIATE", 0
        )
        config = _config(
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
            tune_max_num_tokens=num_tokens,
            activation=activation,
        )
        runner = CuTileBf16Runner(config, device)
        runner.check_support()
        runner.build()
        inputs = runner.pack_inputs(act, weights)
        tactic = runner._fallback_tactic(inputs)
        out = runner.forward(inputs, tactic=tactic).clone()
        assert runner._use_sorted_io(num_tokens * top_k) is (min_assignments == 0)
        assert runner._workspace.activation_out.shape[0] >= (
            num_tokens * top_k
            + (
                num_experts * (max(runner._block_sizes) - 1)
                if min_assignments == 0
                else 0
            )
        )
        return out

    unsorted = run(1 << 30)
    sorted_io = run(0)
    assert torch.isfinite(sorted_io).all()
    torch.testing.assert_close(sorted_io, unsorted, rtol=0, atol=0)


@cutile_bf16_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_bf16_int64_specialization_matches_int32(activation, monkeypatch):
    device = torch.device("cuda")
    num_tokens, hidden_size, intermediate_size = 3, 64, 64
    config = _config(
        intermediate_size=intermediate_size,
        tune_max_num_tokens=num_tokens,
        activation=activation,
    )
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    w1 = torch.randn(
        4,
        intermediate_size * (2 if activation.is_gated else 1),
        hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w2 = torch.randn(
        4, hidden_size, intermediate_size, dtype=torch.bfloat16, device=device
    )
    ids = torch.arange(6, dtype=torch.int32, device=device).reshape(3, 2) % 4
    routing_weights = torch.rand(num_tokens, 2, device=device)
    weights = MoEWeightPack()
    weights.prepare_for(
        "cutile_bf16",
        CuTileBf16Config.prepare_weights(
            w1,
            w2,
            num_local_experts=4,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
        ),
    )
    runner = CuTileBf16Runner(config, device)
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(
        MoEActivationPack(hidden_states, None, ids, routing_weights), weights
    )
    tactic = runner._fallback_tactic(inputs)
    expected = runner.forward(inputs, tactic=tactic).clone()
    _force_cutile_int64(monkeypatch)
    actual = runner.forward(inputs, tactic=tactic).clone()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cutile_bf16_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_bf16_runner_is_cuda_graph_capturable(activation):
    device = torch.device("cuda")
    num_tokens, hidden_size, intermediate_size = 4, 128, 256
    config = _config(
        intermediate_size=intermediate_size,
        tune_max_num_tokens=4,
        activation=activation,
    )
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    canonical_w1 = torch.randn(
        4,
        intermediate_size * (2 if activation.is_gated else 1),
        hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    canonical_w2 = torch.randn(
        4,
        hidden_size,
        intermediate_size,
        dtype=torch.bfloat16,
        device=device,
    )
    ids = torch.arange(8, dtype=torch.int32, device=device).reshape(4, 2) % 4
    routing_weights = torch.full((4, 2), 0.5, device=device)
    weights = MoEWeightPack()
    weights.prepare_for(
        "cutile_bf16",
        CuTileBf16Config.prepare_weights(
            canonical_w1,
            canonical_w2,
            num_local_experts=4,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
        ),
    )
    runner = CuTileBf16Runner(config, device)
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(
        MoEActivationPack(hidden_states, None, ids, routing_weights), weights
    )
    tactic = runner._fallback_tactic(inputs)
    runner.forward(inputs, tactic=tactic)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = runner.forward(inputs, tactic=tactic)
    graph.replay()
    torch.cuda.synchronize()

    expected = compute_reference_moe(
        hidden_states,
        ids,
        routing_weights,
        canonical_w1,
        canonical_w2,
        activation,
    )
    torch.testing.assert_close(output, expected, rtol=3e-2, atol=2e-1)


@cutile_bf16_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_bf16_runs_through_unified_layer(activation):
    torch.manual_seed(1)
    device = torch.device("cuda")
    num_tokens, hidden_size, intermediate_size = 4, 128, 256
    config = _config(
        intermediate_size=intermediate_size,
        tune_max_num_tokens=4,
        activation=activation,
    )
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    canonical_w1 = torch.randn(
        4,
        intermediate_size * (2 if activation.is_gated else 1),
        hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    canonical_w2 = torch.randn(
        4,
        hidden_size,
        intermediate_size,
        dtype=torch.bfloat16,
        device=device,
    )
    ids = torch.arange(8, dtype=torch.int32, device=device).reshape(4, 2) % 4
    routing_weights = torch.full((4, 2), 0.5, device=device)
    weights = MoEWeightPack()
    weights.prepare_for(
        "cutile_bf16",
        CuTileBf16Config.prepare_weights(
            canonical_w1,
            canonical_w2,
            num_local_experts=4,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
        ),
    )

    layer = MoELayer(config, device)
    actual = layer(
        MoEActivationPack(hidden_states, None, ids, routing_weights), weights
    )
    expected = compute_reference_moe(
        hidden_states,
        ids,
        routing_weights,
        canonical_w1,
        canonical_w2,
        activation,
    )

    assert layer.winner_backend == "cutile_bf16"
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=2e-1)


def _nvfp4_config(
    *,
    num_experts: int = 4,
    top_k: int = 2,
    intermediate_size: int = 128,
    activation: ActivationConfig | None = None,
    max_num_tokens: int = 128,
) -> MoEConfig:
    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        experts=ExpertConfig(intermediate_size=intermediate_size),
        activation=activation or SwiGLU(),
        backend=BackendOptions((CuTileNvfp4Config(),)),
        finalize=MoEFinalizeConfig(do_finalize=True),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=max_num_tokens),
    )


def test_prepare_cutile_nvfp4_weights_rejects_misaligned_dimensions():
    tensors = (
        torch.empty(2, 256, 64, dtype=torch.uint8),
        torch.empty(2, 256, 8, dtype=torch.float8_e4m3fn),
        torch.ones(2, dtype=torch.float32),
        torch.empty(2, 128, 64, dtype=torch.uint8),
        torch.empty(2, 128, 8, dtype=torch.float8_e4m3fn),
        torch.ones(2, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="divisible by 64"):
        CuTileNvfp4Config.prepare_weights(
            *tensors,
            num_local_experts=2,
            hidden_size=128,
            intermediate_size=96,
        )


def _unswizzle_cutile_fp4_scales(
    scale: torch.Tensor, padded_n: int, k_groups: int
) -> torch.Tensor:
    num_experts = scale.shape[0]
    padded_k_groups = (k_groups + 3) // 4 * 4
    return (
        scale.reshape(num_experts * padded_n // 128, padded_k_groups // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(num_experts, padded_n, padded_k_groups)[:, :, :k_groups]
    )


def test_prepare_cutile_nvfp4_weights_pads_only_scale_layout():
    num_experts, hidden_size, intermediate_size = 2, 192, 192
    w1 = torch.zeros(
        num_experts, intermediate_size, hidden_size // 2, dtype=torch.uint8
    )
    s1 = torch.arange(
        num_experts * intermediate_size * hidden_size // 16, dtype=torch.uint8
    ).reshape(num_experts, intermediate_size, hidden_size // 16)
    s1 = s1.view(torch.float8_e4m3fn)
    w2 = torch.zeros(
        num_experts, hidden_size, intermediate_size // 2, dtype=torch.uint8
    )
    s2 = torch.arange(
        num_experts * hidden_size * intermediate_size // 16, dtype=torch.uint8
    ).reshape(num_experts, hidden_size, intermediate_size // 16)
    s2 = s2.view(torch.float8_e4m3fn)

    view = CuTileNvfp4Config.prepare_weights(
        w1,
        s1,
        torch.ones(num_experts),
        w2,
        s2,
        torch.ones(num_experts),
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=ReLU2(),
    )

    assert view["w1"].shape == w1.shape
    assert view["w2"].shape == w2.shape
    assert view["w1_scale"].shape == (num_experts, 2, 3, 32, 16)
    assert view["w2_scale"].shape == (num_experts, 2, 3, 32, 16)
    for actual, expected in ((view["w1_scale"], s1), (view["w2_scale"], s2)):
        unswizzled = _unswizzle_cutile_fp4_scales(actual, 256, 12)
        torch.testing.assert_close(
            unswizzled[:, :192].view(torch.uint8),
            expected.view(torch.uint8),
        )
        assert torch.count_nonzero(unswizzled[:, 192:].view(torch.uint8)) == 0


def test_prepare_cutile_mxfp4_weights_uses_shared_padded_scale_layout():
    num_experts, hidden_size, intermediate_size = 2, 192, 160
    w1 = torch.zeros(
        num_experts, intermediate_size, hidden_size // 2, dtype=torch.uint8
    )
    s1 = torch.arange(
        num_experts * intermediate_size * hidden_size // 32, dtype=torch.uint8
    ).reshape(num_experts, intermediate_size, hidden_size // 32)
    s1 = s1.view(torch.float8_e8m0fnu)
    w2 = torch.zeros(
        num_experts, hidden_size, intermediate_size // 2, dtype=torch.uint8
    )
    s2 = torch.arange(
        num_experts * hidden_size * intermediate_size // 32, dtype=torch.uint8
    ).reshape(num_experts, hidden_size, intermediate_size // 32)
    s2 = s2.view(torch.float8_e8m0fnu)

    view = CuTileMxfp4Config.prepare_weights(
        w1,
        s1,
        w2,
        s2,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=ReLU2(),
    )

    assert CuTileMxfp4Runner.backend_key == CuTileMxfp4Bf16Runner.backend_key
    assert view["w1"].shape == w1.shape
    assert view["w2"].shape == w2.shape
    assert view["w1_scale"].shape == (num_experts, 2, 2, 32, 16)
    assert view["w2_scale"].shape == (num_experts, 2, 2, 32, 16)
    for actual, expected, padded_n, k_groups in (
        (view["w1_scale"], s1, 256, hidden_size // 32),
        (view["w2_scale"], s2, 256, intermediate_size // 32),
    ):
        unswizzled = _unswizzle_cutile_fp4_scales(actual, padded_n, k_groups)
        torch.testing.assert_close(
            unswizzled[:, : expected.shape[1]].view(torch.uint8),
            expected.view(torch.uint8),
        )
        assert (
            torch.count_nonzero(unswizzled[:, expected.shape[1] :].view(torch.uint8))
            == 0
        )


def test_prepare_cutile_fp4_scales_uses_compact_layout_before_sm100(monkeypatch):
    from flashinfer.fused_moe.prepare import _prepare_cutile_fp4_scales

    scales = torch.arange(2 * 192 * 6, dtype=torch.uint8).reshape(2, 192, 6)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))

    prepared = _prepare_cutile_fp4_scales(
        scales, scale_block_size=32, device=torch.device("cuda")
    )

    assert prepared.shape == scales.shape
    assert prepared.numel() == scales.numel()
    torch.testing.assert_close(prepared, scales)


def test_cutile_fp4_activation_modes_share_prepared_weight_keys():
    assert CuTileNvfp4Runner.backend_key == CuTileNvfp4Bf16Runner.backend_key
    assert CuTileMxfp4Runner.backend_key == CuTileMxfp4Bf16Runner.backend_key
    assert CuTileMxfp4Runner.backend_key == CuTileMxfp4Mxfp8Runner.backend_key
    assert CuTileMxfp4Runner.backend_key == CuTileMxfp4Fp8PerTensorRunner.backend_key
    for arch in (89, 90, 120, 121):
        assert CuTileNvfp4Bf16Config.supported(arch)
        assert CuTileMxfp4Bf16Config.supported(arch)
    for arch in (120, 121):
        assert CuTileMxfp4Config.supported(arch)
    assert not CuTileMxfp4Config.supported(90)


@torch.no_grad()
def _quantize_weights(
    weight: torch.Tensor,
    *,
    scale_block_size: int = 16,
):
    if scale_block_size not in (16, 32):
        raise ValueError(f"unsupported FP4 scale block size {scale_block_size}")
    shape = weight.shape
    columns = shape[-1]
    rows = weight.numel() // columns
    flat_weight = weight.reshape(rows, columns)
    packed = torch.empty(rows, columns // 2, dtype=torch.uint8, device=weight.device)
    scale_dtype = (
        torch.float8_e4m3fn if scale_block_size == 16 else torch.float8_e8m0fnu
    )
    scales = torch.empty(
        rows,
        columns // scale_block_size,
        dtype=scale_dtype,
        device=weight.device,
    )
    dequantized = torch.empty_like(flat_weight)
    boundaries = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        device=weight.device,
    )
    code_points = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=weight.device,
    )
    # Bound the FP32 and int64 quantization temporaries for model-sized expert
    # banks; the unchunked reference path peaks at tens of GiB.
    max_chunk_elements = 8 * 1024 * 1024
    chunk_rows = max(1, max_chunk_elements // columns)
    for begin in range(0, rows, chunk_rows):
        end = min(begin + chunk_rows, rows)
        groups = (
            flat_weight[begin:end]
            .float()
            .reshape(-1, columns // scale_block_size, scale_block_size)
        )
        if scale_block_size == 16:
            scale = (groups.abs().amax(dim=-1) / 6.0).to(scale_dtype)
            divisor = scale.float().clamp_min(2.0**-9)
        else:
            scale = torch.pow(
                2.0,
                torch.ceil(
                    torch.log2(groups.abs().amax(dim=-1).div(6.0).clamp_min(2.0**-127))
                ),
            ).to(scale_dtype)
            divisor = scale.float()
        scales[begin:end].copy_(scale)
        values = groups / divisor.unsqueeze(-1)
        codes = torch.bucketize(values.abs(), boundaries, right=False)
        codes |= (values < 0).to(torch.int64) << 3
        codes = codes.reshape(end - begin, columns)
        packed[begin:end].copy_(
            (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
        )
        decoded = code_points[codes & 7]
        decoded = torch.where((codes & 8).bool(), -decoded, decoded)
        dequantized[begin:end].copy_(
            (
                decoded.reshape(
                    end - begin, columns // scale_block_size, scale_block_size
                )
                * scale.float().unsqueeze(-1)
            ).reshape(end - begin, columns)
        )
    return (
        packed.reshape(*shape[:-1], columns // 2),
        scales.reshape(*shape[:-1], columns // scale_block_size),
        dequantized.reshape(shape),
    )


def _cutile_nvfp4_is_supported() -> bool:
    if not torch.cuda.is_available() or not is_cuda_tile_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return CuTileNvfp4Config.supported(major * 10 + minor)


cutile_nvfp4_required = pytest.mark.skipif(
    not _cutile_nvfp4_is_supported(),
    reason="requires a working cuTile toolchain on SM120/SM121",
)

cutile_mxfp4_required = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_cuda_tile_available()
    or not CuTileMxfp4Config.supported(
        torch.cuda.get_device_capability()[0] * 10
        + torch.cuda.get_device_capability()[1]
    ),
    reason="requires a working cuTile toolchain on SM120/SM121",
)


@cutile_nvfp4_required
@pytest.mark.parametrize(
    ("activation", "intermediate_size", "scale_row_major"),
    (
        (SwiGLU(), 128, False),
        (ReLU2(), 128, True),
        (SwiGLUStep(limit=5.0), 128, False),
        (GeGLU(), 128, True),
        (GeGLUTanh(), 128, False),
        (SiTU(), 128, True),
        (SiTU(gate_scale=2.0, linear_scale=None, clamp_limit=4.0), 128, False),
        (Identity(), 128, True),
        (GELU(), 128, False),
        (ReLU(), 128, True),
        (SiLU(), 128, False),
        (SwiGLU(alpha=1.7, beta=0.25, limit=6.0), 768, True),
        (ReLU2(), 768, False),
    ),
    ids=lambda case: repr(case) if isinstance(case, ActivationConfig) else None,
)
def test_cutile_fused_activation_quantize_matches_unfused(
    activation, intermediate_size, scale_row_major
):
    from flashinfer.fused_moe.cutile import activation as activation_kernels
    from flashinfer.fused_moe.cutile import fp4

    torch.manual_seed(0)
    rows = 17
    padded_rows = 128
    input_size = intermediate_size * (2 if activation.is_gated else 1)
    x = torch.randn(rows, input_size, dtype=torch.bfloat16, device="cuda")
    activation_out = torch.empty(
        rows, intermediate_size, dtype=torch.bfloat16, device="cuda"
    )
    expected_q = torch.empty(
        padded_rows, intermediate_size // 2, dtype=torch.uint8, device="cuda"
    )
    actual_q = torch.empty_like(expected_q)
    expected_q.fill_(0xA5)
    actual_q.copy_(expected_q)
    scale_shape = (
        (padded_rows, intermediate_size // 16)
        if scale_row_major
        else (intermediate_size // 16, padded_rows)
    )
    expected_scale = torch.empty(scale_shape, dtype=torch.float8_e4m3fn, device="cuda")
    actual_scale = torch.empty_like(expected_scale)
    expected_scale.view(torch.uint8).fill_(0xA5)
    actual_scale.view(torch.uint8).copy_(expected_scale.view(torch.uint8))

    activation_kernels.launch_activation(x, activation_out, activation)
    fp4._quantize(
        activation_out,
        expected_q,
        expected_scale,
        scale_row_major=scale_row_major,
    )
    fp4._launch_activation_quantize(
        x,
        actual_q,
        actual_scale,
        activation,
        scale_row_major=scale_row_major,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        actual_q[: rows + 1], expected_q[: rows + 1], rtol=0, atol=0
    )
    actual_valid_scale = (
        actual_scale[: rows + 1] if scale_row_major else actual_scale[:, : rows + 1]
    )
    expected_valid_scale = (
        expected_scale[: rows + 1] if scale_row_major else expected_scale[:, : rows + 1]
    )
    torch.testing.assert_close(
        actual_valid_scale.view(torch.uint8),
        expected_valid_scale.view(torch.uint8),
        rtol=0,
        atol=0,
    )


def _make_nvfp4_case(
    activation: ActivationConfig,
    *,
    num_tokens: int = 4,
    num_experts: int = 4,
    top_k: int = 2,
    hidden_size: int = 128,
    intermediate_size: int = 128,
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    w1_rows = intermediate_size * (2 if activation.is_gated else 1)
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    w1 = (
        torch.randn(
            num_experts,
            w1_rows,
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / hidden_size**0.5
    )
    w1_q, w1_scale, w1_dequant = _quantize_weights(w1)
    del w1
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / intermediate_size**0.5
    )
    w2_q, w2_scale, w2_dequant = _quantize_weights(w2)
    del w2
    ids = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        .reshape(num_tokens, top_k)
        .remainder(num_experts)
    )
    routing_weights = torch.rand(num_tokens, top_k, device=device)
    routing_weights /= routing_weights.sum(dim=1, keepdim=True)
    native = CuTileNvfp4Config.prepare_weights(
        w1_q,
        w1_scale,
        torch.ones(num_experts, device=device),
        w2_q,
        w2_scale,
        torch.ones(num_experts, device=device),
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )
    weights = MoEWeightPack()
    weights.prepare_for("cutile_nvfp4", native)
    config = _nvfp4_config(
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=intermediate_size,
        activation=activation,
        max_num_tokens=max(128, num_tokens),
    )
    activations = MoEActivationPack(hidden_states, None, ids, routing_weights)
    expected = compute_reference_moe(
        hidden_states,
        ids,
        routing_weights,
        w1_dequant,
        w2_dequant,
        activation,
    )
    return config, activations, weights, expected


def _fp4_config(
    config_type,
    quant_pair: tuple[QuantFormat, QuantFormat],
    *,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    activation: ActivationConfig,
    max_num_tokens: int,
) -> MoEConfig:
    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(*quant_pair),
        experts=ExpertConfig(intermediate_size=intermediate_size),
        activation=activation,
        backend=BackendOptions((config_type(),)),
        finalize=MoEFinalizeConfig(do_finalize=True),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=max_num_tokens),
    )


def _make_mxfp4_case(
    activation: ActivationConfig,
    *,
    num_tokens: int = 4,
    num_experts: int = 4,
    top_k: int = 2,
    hidden_size: int = 128,
    intermediate_size: int = 128,
):
    torch.manual_seed(3)
    device = torch.device("cuda")
    w1_rows = intermediate_size * (2 if activation.is_gated else 1)
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    w1 = torch.randn(
        num_experts,
        w1_rows,
        hidden_size,
        dtype=torch.bfloat16,
        device=device,
    ).div_(hidden_size**0.5)
    w2 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        dtype=torch.bfloat16,
        device=device,
    ).div_(intermediate_size**0.5)
    w1_q, w1_scale, w1_dequant = _quantize_weights(w1, scale_block_size=32)
    w2_q, w2_scale, w2_dequant = _quantize_weights(w2, scale_block_size=32)
    ids = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        .reshape(num_tokens, top_k)
        .remainder(num_experts)
    )
    routing_weights = torch.rand(num_tokens, top_k, device=device)
    routing_weights /= routing_weights.sum(dim=1, keepdim=True)
    view = CuTileMxfp4Config.prepare_weights(
        w1_q,
        w1_scale,
        w2_q,
        w2_scale,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )
    weights = MoEWeightPack()
    weights.prepare_for("cutile_mxfp4", view)
    activations = MoEActivationPack(hidden_states, None, ids, routing_weights)
    expected = compute_reference_moe(
        hidden_states,
        ids,
        routing_weights,
        w1_dequant,
        w2_dequant,
        activation,
    )
    return activations, weights, expected


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_cuda_tile_available(),
    reason="requires a working cuTile toolchain",
)
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
@pytest.mark.parametrize("weight_format", ("nvfp4", "mxfp4"))
def test_cutile_fp4_weight_view_supports_a4_and_a16(weight_format, activation):
    major, minor = torch.cuda.get_device_capability()
    arch = major * 10 + minor
    if weight_format == "nvfp4":
        _, activations, weights, expected = _make_nvfp4_case(activation, num_tokens=32)
        modes = (
            (
                CuTileNvfp4Config,
                CuTileNvfp4Runner,
                (QuantFormat.NVFP4, QuantFormat.NVFP4),
            ),
            (
                CuTileNvfp4Bf16Config,
                CuTileNvfp4Bf16Runner,
                (QuantFormat.NVFP4, QuantFormat.BF16),
            ),
        )
    else:
        activations, weights, expected = _make_mxfp4_case(activation, num_tokens=32)
        modes = (
            (
                CuTileMxfp4Config,
                CuTileMxfp4Runner,
                (QuantFormat.MXFP4, QuantFormat.MXFP4),
            ),
            (
                CuTileMxfp4Bf16Config,
                CuTileMxfp4Bf16Runner,
                (QuantFormat.MXFP4, QuantFormat.BF16),
            ),
        )

    supported_modes = [mode for mode in modes if mode[0].supported(arch)]
    if not supported_modes:
        pytest.skip(f"cuTile {weight_format} does not support SM{arch}")
    prepared_view = weights.get_view(modes[0][1].backend_key)
    expected_scale_ndim = 3 if arch < 100 else 5
    assert prepared_view["w1_scale"].ndim == expected_scale_ndim
    assert prepared_view["w2_scale"].ndim == expected_scale_ndim
    packed_weight_ids = set()
    for config_type, runner_type, quant_pair in supported_modes:
        config = _fp4_config(
            config_type,
            quant_pair,
            num_experts=4,
            top_k=2,
            intermediate_size=128,
            activation=activation,
            max_num_tokens=128,
        )
        runner = runner_type(config, torch.device("cuda"))
        runner.check_support()
        runner.build()
        inputs = runner.pack_inputs(activations, weights)
        packed_weight_ids.add(tuple(id(tensor) for tensor in inputs[4:]))
        fuse_gemm1 = int(not activation.is_gated)
        tactic = (32, fuse_gemm1, 128, 128, 2, 128, 128, 2)
        if quant_pair[1] is QuantFormat.BF16:
            tactic = runner._fp4_fallback_tactic(inputs)
            assert tactic[1] == fuse_gemm1
        output = runner.forward(
            inputs,
            tactic=tactic,
        ).clone()
        torch.testing.assert_close(output, expected, rtol=0.25, atol=1.0)
        if quant_pair[1] is QuantFormat.BF16:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = runner.forward(
                    inputs,
                    tactic=tactic,
                )
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(graph_output, expected, rtol=0.25, atol=1.0)

    # A16 differs from A4 only by omitting activation quantization; when both
    # are supported they consume exactly the same prepared tensor objects.
    assert len(packed_weight_ids) == 1


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_cuda_tile_available(),
    reason="requires a working cuTile toolchain",
)
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
@pytest.mark.parametrize("num_tokens", (4, 33))
@pytest.mark.parametrize(
    "config_type,runner_type,quant_pair",
    (
        pytest.param(
            CuTileMxfp4Config,
            CuTileMxfp4Runner,
            (QuantFormat.MXFP4, QuantFormat.MXFP4),
            id="w4a4",
        ),
        pytest.param(
            CuTileMxfp4Bf16Config,
            CuTileMxfp4Bf16Runner,
            (QuantFormat.MXFP4, QuantFormat.BF16),
            id="w4a16",
        ),
    ),
)
def test_cutile_mxfp4_supports_dimensions_divisible_by_32(
    activation, num_tokens, config_type, runner_type, quant_pair
):
    major, minor = torch.cuda.get_device_capability()
    arch = major * 10 + minor
    if not config_type.supported(arch):
        pytest.skip(f"{config_type.__name__} does not support SM{arch}")
    hidden_size, intermediate_size = 160, 160
    activations, weights, expected = _make_mxfp4_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    config = _fp4_config(
        config_type,
        quant_pair,
        num_experts=4,
        top_k=2,
        intermediate_size=intermediate_size,
        activation=activation,
        max_num_tokens=128,
    )
    runner = runner_type(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(activations, weights)
    output = runner.forward(
        inputs, tactic=(32, int(not activation.is_gated), 128, 128, 2, 128, 128, 2)
    ).clone()
    torch.testing.assert_close(output, expected, rtol=0.25, atol=1.0)


@cutile_mxfp4_required
@pytest.mark.parametrize("scale_row_major", (False, True))
def test_cutile_mxfp4_quantization_covers_tail(scale_row_major):
    from flashinfer.fused_moe.cutile import fp4

    # Exercise each row-count regime, including the row-major occupancy cutoff.
    for rows in (1, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 1024):
        x = torch.randn(rows, 160, dtype=torch.bfloat16, device="cuda")
        expected_q, expected_scale, _ = _quantize_weights(x, scale_block_size=32)
        padded_rows = (rows + 127) // 128 * 128
        q = torch.full((padded_rows, 80), 0xA5, dtype=torch.uint8, device="cuda")
        scale = torch.empty(
            (padded_rows, 5) if scale_row_major else (5, padded_rows),
            dtype=torch.float8_e8m0fnu,
            device="cuda",
        )
        scale.view(torch.uint8).fill_(255)
        fp4._quantize(x, q, scale, scale_block_size=32, scale_row_major=scale_row_major)
        torch.testing.assert_close(q[:rows], expected_q, rtol=0, atol=0)
        actual_scale = scale[:rows] if scale_row_major else scale[:, :rows].T
        torch.testing.assert_close(
            actual_scale.view(torch.uint8),
            expected_scale.view(torch.uint8),
            rtol=0,
            atol=0,
        )


@cutile_nvfp4_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_nvfp4_int64_specialization_matches_int32(activation, monkeypatch):
    config, activations, weights, _ = _make_nvfp4_case(activation)
    runner = CuTileNvfp4Runner(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(activations, weights)
    tactic = runner._fp4_fallback_tactic(inputs)
    expected = runner.forward(inputs, tactic=tactic).clone()
    _force_cutile_int64(monkeypatch)
    actual = runner.forward(inputs, tactic=tactic).clone()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cutile_nvfp4_required
@pytest.mark.parametrize(
    (
        "activation",
        "num_tokens",
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
    ),
    (
        pytest.param(
            SwiGLU(),
            21,
            4,
            3,
            128,
            128,
            id="bucketed-small-gated-activation",
        ),
        pytest.param(
            SwiGLU(alpha=1.7, beta=0.25, limit=6.0),
            4,
            4,
            2,
            128,
            128,
            id="swiglu-parameters",
        ),
        pytest.param(GeGLU(), 4, 4, 2, 128, 128, id="geglu"),
        pytest.param(
            SiTU(gate_scale=2.0, linear_scale=None, clamp_limit=4.0),
            4,
            4,
            2,
            128,
            128,
            id="situ",
        ),
        pytest.param(GELU(), 4, 4, 2, 128, 128, id="gelu"),
        pytest.param(SwiGLU(), 1, *_QWEN_MOE_SHAPE, id="qwen-tokens-1"),
        pytest.param(SwiGLU(), 128, *_QWEN_MOE_SHAPE, id="qwen-tokens-128"),
        pytest.param(ReLU2(), 1, *_NEMOTRON_MOE_SHAPE, id="nemotron-tokens-1"),
        pytest.param(ReLU2(), 128, *_NEMOTRON_MOE_SHAPE, id="nemotron-tokens-128"),
    ),
)
def test_cutile_nvfp4_runner_matches_reference(
    activation,
    num_tokens,
    num_experts,
    top_k,
    hidden_size,
    intermediate_size,
):
    config, activations, weights, expected = _make_nvfp4_case(
        activation,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    runner = CuTileNvfp4Runner(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(activations, weights)

    gemm1_tile_n = 256 if activation.is_gated else 128
    tactic = (32, 1, gemm1_tile_n, 64, 2, 128, 64, 2)
    actual = runner.forward(inputs, tactic=tactic).clone()
    unfused = runner.forward(inputs, tactic=(32, 0, 128, 64, 2, 128, 64, 2)).clone()
    torch.testing.assert_close(actual, unfused, rtol=0, atol=0)
    if activation.type is ActivationType.Relu2:
        fallback = runner.forward(inputs, tactic=-1).clone()
        torch.testing.assert_close(fallback, actual, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0.25, atol=1.0)


@cutile_nvfp4_required
def test_cutile_nvfp4_runner_rejects_stale_tactics():
    config, activations, weights, _ = _make_nvfp4_case(ReLU2())
    runner = CuTileNvfp4Runner(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(activations, weights)

    with pytest.raises(NotImplementedError, match="GEMM1 tactic is unsupported"):
        runner.forward(inputs, tactic=(32, 1, 64, 64, 2, 128, 64, 2))
    with pytest.raises(NotImplementedError, match="GEMM2 tactic is unsupported"):
        runner.forward(inputs, tactic=(32, 1, 128, 64, 2, 128, 64, 3))


@cutile_nvfp4_required
@pytest.mark.parametrize(
    ("activation", "fuse_gemm1"),
    (
        (ReLU2(), 1),
        (SwiGLU(), 0),
    ),
)
def test_cutile_nvfp4_supports_dimensions_divisible_by_64(activation, fuse_gemm1):
    torch.manual_seed(1)
    device = torch.device("cuda")
    num_tokens, num_experts, top_k = 4, 4, 2
    hidden_size = intermediate_size = 192
    w1_rows = intermediate_size * (2 if activation.is_gated else 1)
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    w1 = (
        torch.randn(
            num_experts,
            w1_rows,
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 16
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 16
    )
    w1_q, w1_scale, w1_dequant = _quantize_weights(w1)
    w2_q, w2_scale, w2_dequant = _quantize_weights(w2)
    if activation.is_gated:
        w1_global_scale = torch.tensor(
            [[0.75, 1.25]] * num_experts,
            dtype=torch.float32,
            device=device,
        )
        reference_w1 = w1_dequant.clone()
        reference_w1[:, :intermediate_size] *= 0.75
        reference_w1[:, intermediate_size:] *= 1.25
    else:
        w1_global_scale = torch.ones(num_experts, device=device)
        reference_w1 = w1_dequant
    ids = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        .reshape(num_tokens, top_k)
        .remainder(num_experts)
    )
    routing_weights = torch.rand(num_tokens, top_k, device=device)
    routing_weights /= routing_weights.sum(dim=1, keepdim=True)
    view = CuTileNvfp4Config.prepare_weights(
        w1_q,
        w1_scale,
        w1_global_scale,
        w2_q,
        w2_scale,
        torch.ones(num_experts, device=device),
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )
    weights = MoEWeightPack()
    weights.prepare_for("cutile_nvfp4", view)
    runner = CuTileNvfp4Runner(
        _nvfp4_config(
            intermediate_size=intermediate_size,
            activation=activation,
        ),
        device,
    )
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(
        MoEActivationPack(hidden_states, None, ids, routing_weights), weights
    )

    actual = runner.forward(
        inputs, tactic=(32, fuse_gemm1, 128, 128, 2, 128, 128, 2)
    ).clone()
    exact_k = runner.forward(
        inputs, tactic=(32, fuse_gemm1, 128, 64, 2, 128, 64, 2)
    ).clone()
    wide_partial = runner.forward(
        inputs, tactic=(32, fuse_gemm1, 256, 256, 1, 256, 256, 1)
    ).clone()
    expected = compute_reference_moe(
        hidden_states,
        ids,
        routing_weights,
        reference_w1,
        w2_dequant,
        activation,
    )
    a16_config = _fp4_config(
        CuTileNvfp4Bf16Config,
        (QuantFormat.NVFP4, QuantFormat.BF16),
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=intermediate_size,
        activation=activation,
        max_num_tokens=128,
    )
    a16_runner = CuTileNvfp4Bf16Runner(a16_config, device)
    a16_runner.check_support()
    a16_runner.build()
    a16_inputs = a16_runner.pack_inputs(
        MoEActivationPack(hidden_states, None, ids, routing_weights), weights
    )
    a16 = a16_runner.forward(
        a16_inputs,
        tactic=(
            32,
            int(not activation.is_gated),
            128,
            128,
            2,
            128,
            128,
            2,
        ),
    ).clone()
    if fuse_gemm1:
        unfused = runner.forward(
            inputs, tactic=(32, 0, 128, 128, 2, 128, 128, 2)
        ).clone()
        torch.testing.assert_close(actual, unfused, rtol=0, atol=0)
    torch.testing.assert_close(actual, exact_k, rtol=1e-2, atol=0.1)
    torch.testing.assert_close(wide_partial, exact_k, rtol=1e-2, atol=0.1)
    torch.testing.assert_close(actual, expected, rtol=0.25, atol=1.0)
    torch.testing.assert_close(a16, expected, rtol=0.25, atol=1.0)


@cutile_nvfp4_required
def test_cutile_nvfp4_sorted_io_matches_reference(monkeypatch):
    torch.manual_seed(2)
    from flashinfer.fused_moe.cutile import fp4

    monkeypatch.setattr(fp4, "_SORT_INPUT_MIN_ASSIGNMENTS", 1024)
    device = torch.device("cuda")
    num_tokens, num_experts, top_k = 512, 4, 2
    hidden_size, intermediate_size = 128, 1024
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )
    w1 = (
        torch.randn(
            num_experts,
            intermediate_size,
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 16
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 16
    )
    w1_q, w1_scale, w1_dequant = _quantize_weights(w1)
    w2_q, w2_scale, w2_dequant = _quantize_weights(w2)
    ids = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        .reshape(num_tokens, top_k)
        .remainder(num_experts)
    )
    routing_weights = torch.rand(num_tokens, top_k, device=device)
    routing_weights /= routing_weights.sum(dim=1, keepdim=True)
    view = CuTileNvfp4Config.prepare_weights(
        w1_q,
        w1_scale,
        torch.ones(num_experts, device=device),
        w2_q,
        w2_scale,
        torch.ones(num_experts, device=device),
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=ReLU2(),
    )
    weights = MoEWeightPack()
    weights.prepare_for("cutile_nvfp4", view)
    runner = CuTileNvfp4Runner(
        _nvfp4_config(
            intermediate_size=intermediate_size,
            activation=ReLU2(),
            max_num_tokens=num_tokens,
        ),
        device,
    )
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(
        MoEActivationPack(hidden_states, None, ids, routing_weights), weights
    )
    assert runner._fp4_gemm_problem(
        inputs, stage=1, block_size=64, fuse_gemm1=True
    ).input_sorted

    fused = runner.forward(inputs, tactic=(64, 1, 128, 128, 2, 128, 128, 2)).clone()
    unfused = runner.forward(inputs, tactic=(64, 0, 128, 128, 2, 128, 128, 2)).clone()
    expected = compute_reference_moe(
        hidden_states,
        ids,
        routing_weights,
        w1_dequant,
        w2_dequant,
        ReLU2(),
    )
    torch.testing.assert_close(fused, unfused, rtol=0, atol=0)
    torch.testing.assert_close(fused, expected, rtol=0.25, atol=1.0)


@cutile_nvfp4_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_nvfp4_runner_is_cuda_graph_capturable(activation):
    config, activations, weights, expected = _make_nvfp4_case(activation)
    runner = CuTileNvfp4Runner(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(activations, weights)
    gemm1_tile_n = 256 if activation.is_gated else 128
    tactic = (32, 1, gemm1_tile_n, 64, 2, 128, 64, 2)
    runner.forward(inputs, tactic=tactic)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = runner.forward(inputs, tactic=tactic)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=0.25, atol=1.0)


@cutile_nvfp4_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_cutile_nvfp4_runs_through_unified_layer(activation):
    config, activations, weights, expected = _make_nvfp4_case(activation)

    layer = MoELayer(config, torch.device("cuda"))
    actual = layer(activations, weights)

    assert layer.winner_backend == "cutile_nvfp4"
    torch.testing.assert_close(actual, expected, rtol=0.25, atol=1.0)


# ---------------------------------------------------------------------------
# cuTile FP8 and MXFP8 precision pairs
# ---------------------------------------------------------------------------


_CUTILE_FP8_MODES = (
    (
        CuTileFp8PerTensorBf16Config,
        CuTileFp8PerTensorBf16Runner,
        QuantFormat.FP8PerTensor,
        QuantFormat.BF16,
    ),
    (
        CuTileFp8PerTensorConfig,
        CuTileFp8PerTensorRunner,
        QuantFormat.FP8PerTensor,
        QuantFormat.FP8PerTensor,
    ),
    (
        CuTileMxfp8Bf16Config,
        CuTileMxfp8Bf16Runner,
        QuantFormat.MXFP8,
        QuantFormat.BF16,
    ),
    (
        CuTileMxfp8Config,
        CuTileMxfp8Runner,
        QuantFormat.MXFP8,
        QuantFormat.MXFP8,
    ),
    (
        CuTileMxfp4Mxfp8Config,
        CuTileMxfp4Mxfp8Runner,
        QuantFormat.MXFP4,
        QuantFormat.MXFP8,
    ),
    (
        CuTileMxfp4Fp8PerTensorConfig,
        CuTileMxfp4Fp8PerTensorRunner,
        QuantFormat.MXFP4,
        QuantFormat.FP8PerTensor,
    ),
)


def _require_cutile_fp8(config_type):
    if not torch.cuda.is_available() or not is_cuda_tile_available():
        pytest.skip("requires CUDA and cuTile")
    major, minor = torch.cuda.get_device_capability()
    arch = major * 10 + minor
    if not config_type.supported(arch):
        pytest.skip(f"{config_type.__name__} does not support SM{arch}")


def _quantize_fp8_reference(x, block_scaled, *, weight=False):
    shape = x.shape
    values = x.float().reshape(*shape[:-1], -1, 32) if block_scaled else x.float()
    dims = -1 if block_scaled else ((1, 2) if weight else (0, 1))
    amax = values.abs().amax(dims, keepdim=True)
    scale = (amax / 448).clamp_min(2.0 ** (-127 if block_scaled else -126))
    if block_scaled:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    q = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    dequantized = (q.float() * scale).reshape(shape)
    scale = (
        scale.squeeze(-1).to(torch.float8_e8m0fnu)
        if block_scaled
        else scale.reshape(-1)
    )
    return q.reshape(shape), scale, dequantized


def _make_cutile_fp8_case(mode, activation, tokens=4, hidden=128, inter=128):
    config_type, runner_type, weight_format, activation_format = mode
    _require_cutile_fp8(config_type)
    torch.manual_seed(17)
    experts, top_k = 4, 2
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(experts, (tokens, top_k), device="cuda", dtype=torch.int32)
    scores = torch.softmax(torch.randn(tokens, top_k, device="cuda"), -1)
    w1 = (
        torch.randn(
            experts,
            inter * (2 if activation.is_gated else 1),
            hidden,
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 0.08
    )
    w2 = torch.randn(experts, hidden, inter, device="cuda", dtype=torch.bfloat16) * 0.08
    weight_block_scaled = weight_format != QuantFormat.FP8PerTensor
    activation_block_scaled = activation_format == QuantFormat.MXFP8
    if weight_format == QuantFormat.MXFP4:
        q1, s1, d1 = _quantize_weights(w1, scale_block_size=32)
        q2, s2, d2 = _quantize_weights(w2, scale_block_size=32)
    else:
        q1, s1, d1 = _quantize_fp8_reference(w1, weight_block_scaled, weight=True)
        q2, s2, d2 = _quantize_fp8_reference(w2, weight_block_scaled, weight=True)
    view = config_type.prepare_weights(
        q1,
        s1,
        q2,
        s2,
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=activation,
    )
    weights = MoEWeightPack()
    weights.prepare_for(runner_type.backend_key, view)
    activations = MoEActivationPack(x, None, ids, scores)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=experts, top_k=top_k),
        quant=QuantConfig(weight_format, activation_format),
        activation=activation,
        experts=ExpertConfig(intermediate_size=inter),
        backend=BackendOptions((config_type(),)),
        execution=ExecutionConfig(tune_max_num_tokens=128),
    )
    runner = runner_type(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    inputs = runner.pack_inputs(activations, weights)

    reference_x = (
        x.float()
        if activation_format == QuantFormat.BF16
        else _quantize_fp8_reference(x, activation_block_scaled)[2]
    )
    selected_w1 = d1[ids.long().flatten()].float()
    selected_w2 = d2[ids.long().flatten()].float()
    gemm1 = (
        torch.bmm(selected_w1, reference_x.repeat_interleave(top_k, 0).unsqueeze(-1))
        .squeeze(-1)
        .bfloat16()
    )
    activated = compute_reference_activation(gemm1, activation, inter)
    reference_a = (
        activated.float()
        if activation_format == QuantFormat.BF16
        else _quantize_fp8_reference(activated, activation_block_scaled)[2]
    )
    gemm2 = torch.bmm(selected_w2, reference_a.unsqueeze(-1)).squeeze(-1).bfloat16()
    expected = (
        (gemm2.float().reshape(tokens, top_k, hidden) * scores.unsqueeze(-1))
        .sum(1)
        .bfloat16()
    )
    return runner, inputs, expected, activations, weights


@pytest.mark.parametrize(
    ("mode", "activation"),
    (
        (_CUTILE_FP8_MODES[0], SwiGLU()),
        (_CUTILE_FP8_MODES[1], ReLU2()),
        (_CUTILE_FP8_MODES[2], ReLU2()),
        (_CUTILE_FP8_MODES[3], SwiGLU()),
        (_CUTILE_FP8_MODES[4], SwiGLU()),
        (_CUTILE_FP8_MODES[5], SwiGLU()),
        (_CUTILE_FP8_MODES[5], ReLU2()),
    ),
    ids=lambda value: value[0].__name__ if isinstance(value, tuple) else repr(value),
)
def test_cutile_fp8_precision_pairs(mode, activation):
    runner, inputs, expected, _, _ = _make_cutile_fp8_case(mode, activation)
    torch.testing.assert_close(runner.forward(inputs), expected, atol=0.03, rtol=0.03)


@pytest.mark.parametrize(
    "mode",
    (_CUTILE_FP8_MODES[4], _CUTILE_FP8_MODES[5]),
    ids=lambda value: value[0].__name__,
)
def test_cutile_fp8_tail_graph_and_int64(monkeypatch, mode):
    runner, inputs, expected, _, _ = _make_cutile_fp8_case(
        mode, ReLU2(), tokens=33, hidden=160, inter=160
    )
    from flashinfer.fused_moe.cutile import fp8

    fallback = runner._fallback_tactic(inputs)
    sorted_tactic = (1, *fallback)

    actual_gather = runner.forward(inputs).clone()
    torch.testing.assert_close(actual_gather, expected, atol=0.06, rtol=0.04)
    actual_sorted = runner.forward(inputs, sorted_tactic).clone()
    torch.testing.assert_close(actual_sorted, expected, atol=0.06, rtol=0.04)

    monkeypatch.setattr(fp8, "needs_int64_indexing", lambda *_: True)
    wide_gather = runner.forward(inputs).clone()
    torch.testing.assert_close(actual_gather, wide_gather, atol=0, rtol=0)
    wide_sorted = runner.forward(inputs, sorted_tactic).clone()
    torch.testing.assert_close(actual_sorted, wide_sorted, atol=0, rtol=0)

    # Capture both the gather and sorted paths, mutating hidden-state magnitude,
    # routing IDs, and routing weights on replay so stale quantization scales or
    # routing state cannot pass undetected.
    orig_inputs = [t.clone() for t in inputs[1:4]]
    for seed, (graph_tactic, baseline) in enumerate(
        ((-1, wide_gather), (sorted_tactic, wide_sorted)), start=99
    ):
        for dst, src in zip(inputs[1:4], orig_inputs, strict=True):
            dst.copy_(src)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = runner.forward(inputs, graph_tactic)
        torch.manual_seed(seed)
        inputs[1].copy_(torch.randn_like(inputs[1]) * 3.5)
        inputs[2].copy_((inputs[2] + 1) % runner.config.routing.num_experts)
        inputs[3].copy_(torch.softmax(torch.randn_like(inputs[3]), dim=-1))
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        eager_inputs = [inputs[0].clone(), *inputs[1:]]
        eager_after = runner.forward(eager_inputs, graph_tactic).clone()
        torch.testing.assert_close(captured, eager_after, atol=0, rtol=0)
        assert not torch.allclose(captured, baseline)


def test_cutile_fp8_gated_tail_uses_unfused_path():
    mode = _CUTILE_FP8_MODES[4]
    runner, inputs, expected, _, _ = _make_cutile_fp8_case(
        mode, SwiGLU(), tokens=4, hidden=160, inter=160
    )
    tactic = (1, *runner._fallback_tactic(inputs))

    actual = runner.forward(inputs, tactic)

    torch.testing.assert_close(actual, expected, atol=0.06, rtol=0.04)


def test_cutile_fp8_gated_tail_rejects_fused_gemm1_quant(monkeypatch):
    mode = _CUTILE_FP8_MODES[4]
    runner, inputs, _, _, _ = _make_cutile_fp8_case(
        mode, SwiGLU(), tokens=128, hidden=160, inter=160
    )
    fallback = runner._fallback_tactic(inputs)
    ranked = (1, *fallback)
    monkeypatch.setattr(
        runner, "_factorized_sorted_tactics", lambda inputs, mode: [ranked]
    )

    assert all(tactic[0] != 5 for tactic in runner.get_valid_tactics(inputs, None))

    tactic = [5, *fallback]
    tactic[2:5] = (128, 128, 2)
    with pytest.raises(
        ValueError,
        match=(
            "gated fused GEMM1 quantization requires intermediate_size=160 "
            "to be divisible by tile_n=128"
        ),
    ):
        runner.forward(inputs, tuple(tactic))


@pytest.mark.parametrize(
    "mode",
    (_CUTILE_FP8_MODES[1], _CUTILE_FP8_MODES[3], _CUTILE_FP8_MODES[5]),
    ids=lambda value: value[0].__name__,
)
def test_cutile_fp8_gated_activation_int64_matches_int32(monkeypatch, mode):
    runner, inputs, _, _, _ = _make_cutile_fp8_case(
        mode, SwiGLU(), tokens=9, hidden=160, inter=160
    )
    from flashinfer.fused_moe.cutile import fp8

    sorted_tactic = (1, *runner._fallback_tactic(inputs))
    expected_gather = runner.forward(inputs).clone()
    expected_sorted = runner.forward(inputs, sorted_tactic).clone()
    # Materializing the natural >=2^31-element trigger is too memory-intensive
    # for CI; force dispatch to compile and execute the same int64 kernels.
    monkeypatch.setattr(fp8, "needs_int64_indexing", lambda *_: True)
    actual_gather = runner.forward(inputs).clone()
    actual_sorted = runner.forward(inputs, sorted_tactic).clone()
    torch.testing.assert_close(actual_gather, expected_gather, atol=0, rtol=0)
    torch.testing.assert_close(actual_sorted, expected_sorted, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("mode", "activation", "execution_modes"),
    (
        (_CUTILE_FP8_MODES[1], ReLU2(), (1, 2, 3, 4)),
        (_CUTILE_FP8_MODES[2], SwiGLU(), (1,)),
        (_CUTILE_FP8_MODES[4], SwiGLU(), (5,)),
        (_CUTILE_FP8_MODES[5], SwiGLU(), (0, 1, 2, 3, 4)),
    ),
)
def test_cutile_fp8_sorted_execution(mode, activation, execution_modes):
    runner, inputs, expected, _, _ = _make_cutile_fp8_case(mode, activation)
    fallback = runner._fallback_tactic(inputs)
    for execution_mode in execution_modes:
        tactic = list((execution_mode, *fallback))
        if execution_mode == 5:
            tactic[2:5] = (128, 128, 2)
        actual = runner.forward(inputs, tuple(tactic))
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)


def test_cutile_fp8_capabilities_and_shortlist():
    from flashinfer.fused_moe.layer import _BACKEND_RUNNERS

    for config_type, runner_type, weight_format, activation_format in _CUTILE_FP8_MODES:
        assert _BACKEND_RUNNERS[config_type] is runner_type
        assert runner_type.supports_quant(QuantConfig(weight_format, activation_format))
        for arch in (80, 86, 89, 90, 100, 103, 107, 110, 120, 121):
            assert config_type.supported(arch) == (arch in runner_type._supported_archs)

    default_mxfp4_fp8 = MoEConfig(
        routing=RoutingConfig(num_experts=4, top_k=2),
        quant=QuantConfig(QuantFormat.MXFP4, QuantFormat.FP8PerTensor),
        experts=ExpertConfig(intermediate_size=128),
    )
    for arch in (80, 86, 89, 90, 100, 103, 120, 121):
        candidates = [
            _BACKEND_RUNNERS[type(candidate)]
            for candidate in default_mxfp4_fp8.backend.valid_for(arch)
            if _BACKEND_RUNNERS[type(candidate)].supports_quant(default_mxfp4_fp8.quant)
        ]
        expected = [CuTileMxfp4Fp8PerTensorRunner] if arch in (90, 120, 121) else []
        assert candidates == expected

    for arch in (89, 90, 120, 121):
        for stage in (1, 2):
            for block_size in (16, 32, 64, 128):
                problem = _CuTileGemmProblem(
                    stage=stage,
                    arch=arch,
                    block_size=block_size,
                    n=2688,
                    k=1856,
                )
                candidates = _cutile_fp8_gemm_candidates(problem)
                assert len(candidates) <= 7
                assert len(candidates) == len(set(candidates))


@pytest.mark.parametrize(
    "mode",
    (_CUTILE_FP8_MODES[4], _CUTILE_FP8_MODES[5]),
    ids=lambda value: value[0].__name__,
)
def test_cutile_fp8_runs_through_unified_layer(mode):
    runner, _, expected, activations, weights = _make_cutile_fp8_case(mode, SwiGLU())
    layer = MoELayer(runner.config, torch.device("cuda"))

    actual = layer(activations, weights)

    assert layer.winner_backend == runner.backend_key
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)

    if mode[0] is CuTileMxfp4Fp8PerTensorConfig:
        default_config = MoEConfig(
            routing=runner.config.routing,
            quant=runner.config.quant,
            activation=runner.config.activation,
            experts=runner.config.experts,
            execution=runner.config.execution,
        )
        default_layer = MoELayer(default_config, torch.device("cuda"))
        default_actual = default_layer(activations, weights)
        assert default_layer.winner_backend == runner.backend_key
        torch.testing.assert_close(default_actual, expected, atol=0.03, rtol=0.03)


def test_cutile_mxfp4_fp8_contracts_and_negative_cases(monkeypatch):
    config_type, runner_type, weight_format, activation_format = _CUTILE_FP8_MODES[5]
    _require_cutile_fp8(config_type)
    device = torch.device("cuda")

    # 1. swizzled_scale_factors=True must be rejected in check_support.
    swizzled_cfg = MoEConfig(
        routing=RoutingConfig(num_experts=4, top_k=2),
        quant=QuantConfig(
            weight_format, activation_format, swizzled_scale_factors=True
        ),
        activation=SwiGLU(),
        experts=ExpertConfig(intermediate_size=128),
        backend=BackendOptions((config_type(),)),
        execution=ExecutionConfig(tune_max_num_tokens=128),
    )
    with pytest.raises(NotImplementedError, match="swizzled_scale_factors=True"):
        runner_type(swizzled_cfg, device).check_support()

    # 2. mode=5 fused GEMM1 quantization is MXFP8-only and must be rejected.
    runner, inputs, _, activations, weights = _make_cutile_fp8_case(
        _CUTILE_FP8_MODES[5], SwiGLU()
    )
    fallback = runner._fallback_tactic(inputs)
    with pytest.raises(ValueError, match="requires MXFP8 activations"):
        runner.forward(inputs, (5, *fallback))

    # 3. SM90 vs SM120 tile_n=64 rejection and persistent mode selection.
    problem = _CuTileGemmProblem(stage=1, arch=90, block_size=16, n=128, k=128)
    dense_inputs = [
        inputs[0],
        torch.empty((128, 128), device=device, dtype=torch.bfloat16),
        torch.zeros((128, 2), device=device, dtype=torch.int32),
        inputs[3],
    ]
    monkeypatch.setattr(runner, "_device_arch", 90)
    assert runner._fp8_rejection_reason(problem, (64, 128, 2)) is None
    assert 3 in runner._fp8_sorted_modes(dense_inputs)

    monkeypatch.setattr(runner, "_device_arch", 120)
    reason = runner._fp8_rejection_reason(problem, (64, 128, 2))
    assert reason is not None and "divisible by 128" in reason
    assert all(m not in (3, 4) for m in runner._fp8_sorted_modes(dense_inputs))

    # 4. pack_inputs rejects mismatched scale layouts for SM90 vs SM120.
    view = weights.get_view(runner.backend_key)
    wrong_arch = 120 if torch.cuda.get_device_capability(device)[0] < 10 else 90
    monkeypatch.setattr(runner, "_device_arch", wrong_arch)
    with pytest.raises(ValueError, match="w1_scale must have shape"):
        runner.pack_inputs(activations, weights)
    assert view["w1"].dtype == torch.uint8


def test_cutile_mxfp4_fp8_extreme_scale_no_overflow_or_zero_nan():
    config_type, runner_type, weight_format, activation_format = _CUTILE_FP8_MODES[5]
    _require_cutile_fp8(config_type)
    device = torch.device("cuda")
    experts, top_k, hidden, inter = 1, 1, 128, 128

    # Single nonzero lane: BF16 7.0 quantizes to Aq=448.0, XS=1/64.
    # With W1=1.0 and WS1=2^120, an unscaled Aq*WS1=448*2^120 overflows FP32,
    # while true x*W1*WS1 = 7*2^120 stays finite. With W2=1.0 and WS2=2^-120,
    # the final output cancels back to 7.0 (with Identity activation).
    x = torch.zeros((1, hidden), device=device, dtype=torch.bfloat16)
    x[0, 0] = 7.0
    ids = torch.zeros((1, top_k), device=device, dtype=torch.int32)
    scores = torch.ones((1, top_k), device=device, dtype=torch.float32)

    # E2M1 code 2 = +1.0 in the low nibble of byte 0 (k=0), 0 elsewhere.
    w1_q = torch.zeros((experts, inter, hidden // 2), device=device, dtype=torch.uint8)
    w1_q[0, 0, 0] = 0x02
    w1_s = torch.full(
        (experts, inter, hidden // 32), 127, device=device, dtype=torch.uint8
    )
    w1_s[0, 0, 0] = 247  # 2^(247 - 127) = 2^120
    w2_q = torch.zeros((experts, hidden, inter // 2), device=device, dtype=torch.uint8)
    w2_q[0, 0, 0] = 0x02
    w2_s = torch.full(
        (experts, hidden, inter // 32), 127, device=device, dtype=torch.uint8
    )
    w2_s[0, 0, 0] = 7  # 2^(7 - 127) = 2^-120

    view = config_type.prepare_weights(
        w1_q,
        w1_s.view(torch.float8_e8m0fnu),
        w2_q,
        w2_s.view(torch.float8_e8m0fnu),
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=Identity(),
    )
    weights = MoEWeightPack()
    weights.prepare_for(runner_type.backend_key, view)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=experts, top_k=top_k),
        quant=QuantConfig(weight_format, activation_format),
        activation=Identity(),
        experts=ExpertConfig(intermediate_size=inter),
        backend=BackendOptions((config_type(),)),
        execution=ExecutionConfig(tune_max_num_tokens=16),
    )
    runner = runner_type(config, device)
    runner.check_support()
    runner.build()

    activations = MoEActivationPack(x, None, ids, scores)
    inputs = runner.pack_inputs(activations, weights)
    fallback = runner._fallback_tactic(inputs)
    expected = torch.zeros((1, hidden), device=device, dtype=torch.bfloat16)
    expected[0, 0] = 7.0
    for execution_mode in (0, 1, 2):
        actual = runner.forward(inputs, (execution_mode, *fallback))
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.02)

    # Zero activations with max finite weight scale (2^127) must stay zero, not NaN.
    w1_s_max = torch.full(
        (experts, inter, hidden // 32), 254, device=device, dtype=torch.uint8
    )
    w2_s_unit = torch.full(
        (experts, hidden, inter // 32), 127, device=device, dtype=torch.uint8
    )
    zero_view = config_type.prepare_weights(
        w1_q,
        w1_s_max.view(torch.float8_e8m0fnu),
        w2_q,
        w2_s_unit.view(torch.float8_e8m0fnu),
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=Identity(),
    )
    zero_weights = MoEWeightPack()
    zero_weights.prepare_for(runner_type.backend_key, zero_view)
    zero_acts = MoEActivationPack(torch.zeros_like(x), None, ids, scores)
    zero_inputs = runner.pack_inputs(zero_acts, zero_weights)
    for execution_mode in (0, 1, 2):
        zero_out = runner.forward(zero_inputs, (execution_mode, *fallback))
        assert torch.isfinite(zero_out).all()
        torch.testing.assert_close(zero_out, torch.zeros_like(expected), atol=0, rtol=0)

    # Direct check that the SM90 MXFP4 E8M0 scale decoder matches torch and
    # decodes 0xFF as quiet NaN rather than +inf.
    import cuda.tile as ct
    from flashinfer.fused_moe.cutile.fp8 import _w4_e8m0_u8_to_float32

    @ct.kernel
    def _decode_w4_e8m0(IN_U8, OUT_F32):
        raw = ct.load(IN_U8, (0,), (256,))
        ct.store(OUT_F32, (0,), _w4_e8m0_u8_to_float32(raw))

    raw_bytes = torch.arange(256, dtype=torch.uint8, device=device)
    decoded_f32 = torch.empty(256, dtype=torch.float32, device=device)
    ct.launch(
        torch.cuda.current_stream(device),
        (1,),
        _decode_w4_e8m0,
        (raw_bytes, decoded_f32),
    )
    ref_f32 = raw_bytes.view(torch.float8_e8m0fnu).float()
    torch.testing.assert_close(decoded_f32[:255], ref_f32[:255], atol=0, rtol=0)
    assert torch.isnan(decoded_f32[255]) and not torch.isinf(decoded_f32[255])

    # E8M0 NaN scale byte (0xFF) in GEMM2 must propagate NaN rather than +inf
    # directly to the output without passing through inter-GEMM FP8 clamping.
    w1_s_unit = torch.full(
        (experts, inter, hidden // 32), 127, device=device, dtype=torch.uint8
    )
    w2_s_nan = w2_s_unit.clone()
    w2_s_nan[0, 0, 0] = 255
    nan_view = config_type.prepare_weights(
        w1_q,
        w1_s_unit.view(torch.float8_e8m0fnu),
        w2_q,
        w2_s_nan.view(torch.float8_e8m0fnu),
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        activation=Identity(),
    )
    nan_weights = MoEWeightPack()
    nan_weights.prepare_for(runner_type.backend_key, nan_view)
    nan_inputs = runner.pack_inputs(activations, nan_weights)
    for execution_mode in (0, 1, 2):
        nan_out = runner.forward(nan_inputs, (execution_mode, *fallback))
        assert torch.isnan(nan_out[0, 0]) and not torch.isinf(nan_out[0, 0])
        torch.testing.assert_close(nan_out[0, 1:], expected[0, 1:], atol=0, rtol=0)


@pytest.mark.parametrize(
    ("a16", "a8"),
    (
        (_CUTILE_FP8_MODES[0], _CUTILE_FP8_MODES[1]),
        (_CUTILE_FP8_MODES[2], _CUTILE_FP8_MODES[3]),
        (
            (
                CuTileMxfp4Bf16Config,
                CuTileMxfp4Bf16Runner,
                QuantFormat.MXFP4,
                QuantFormat.BF16,
            ),
            _CUTILE_FP8_MODES[5],
        ),
    ),
)
def test_cutile_fp8_shared_weight_views(a16, a8):
    _require_cutile_fp8(a8[0])
    runner, inputs, _, activations, weights = _make_cutile_fp8_case(a16, SwiGLU())
    config = replace(
        runner.config,
        quant=QuantConfig(a8[2], a8[3]),
        backend=BackendOptions((a8[0](),)),
    )
    other = a8[1](config, runner.device)
    other.check_support()
    other.build()
    other_inputs = other.pack_inputs(activations, weights)
    view = weights.get_view(runner.backend_key)
    expected_tensors = tuple(view[k] for k in ("w1", "w1_scale", "w2", "w2_scale"))
    assert all(a is b for a, b in zip(other_inputs[4:], expected_tensors, strict=True))
    packed_ptrs = {t.data_ptr() for t in inputs[4:]}
    assert all(t.data_ptr() in packed_ptrs for t in expected_tensors)
    assert all(any(t is v for t in inputs[4:]) for v in expected_tensors)


@pytest.mark.parametrize("block_scaled", (False, True), ids=("per_tensor", "mxfp8"))
def test_cutile_fp8_quantization_tails(block_scaled):
    _require_cutile_fp8(CuTileMxfp8Config if block_scaled else CuTileFp8PerTensorConfig)
    from flashinfer.fused_moe.cutile.fp8 import quantize

    x = torch.linspace(-448, 448, 33 * 160, device="cuda").bfloat16().reshape(33, 160)
    for values in (x, torch.zeros_like(x)):
        expected_q, expected_s, _ = _quantize_fp8_reference(values, block_scaled)
        q = torch.empty_like(expected_q)
        scale = torch.empty_like(expected_s)
        partials = torch.empty((values.numel() + 4095) // 4096, device="cuda")
        quantize(values, q, scale, partials, block_scaled=block_scaled)
        torch.testing.assert_close(q.float(), expected_q.float(), atol=0, rtol=0)
        torch.testing.assert_close(scale.float(), expected_s.float(), atol=0, rtol=0)


def test_cutile_fp8_prepare_rejects_invalid_weights():
    for mode in (_CUTILE_FP8_MODES[0], _CUTILE_FP8_MODES[2]):
        config_type, _, weight_format, _ = mode
        weight = torch.ones(4, 128, 128, dtype=torch.float8_e4m3fn)
        scales = (
            torch.ones(4, 128, 4).to(torch.float8_e8m0fnu)
            if weight_format == QuantFormat.MXFP8
            else torch.ones(4)
        )
        kwargs = dict(
            num_local_experts=4,
            hidden_size=128,
            intermediate_size=128,
            activation=ReLU2(),
        )
        with pytest.raises(TypeError, match="float8_e4m3fn"):
            config_type.prepare_weights(
                weight.bfloat16(), scales, weight, scales, **kwargs
            )
        with pytest.raises(ValueError, match="scale must have shape"):
            config_type.prepare_weights(weight, scales[:2], weight, scales, **kwargs)


# ---------------------------------------------------------------------------
# SM12x CuTe-DSL NVFP4 x BF16 over the shared cuTile NVFP4 weight view
# ---------------------------------------------------------------------------


def _sm12x_nvfp4_bf16_is_supported() -> bool:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    from flashinfer.cute_dsl import is_cute_dsl_available
    from flashinfer.jit.cpp_ext import get_cuda_version

    major, minor = torch.cuda.get_device_capability()
    return (
        SM12xNvfp4Bf16Config.supported(major * 10 + minor)
        and get_cuda_version().major >= 13
        and is_cute_dsl_available()
    )


sm12x_nvfp4_bf16_required = pytest.mark.skipif(
    not _sm12x_nvfp4_bf16_is_supported(),
    reason="requires SM120/SM121, CUDA 13 and the CuTe DSL package",
)


def _make_sm12x_nvfp4_bf16_case(
    activation: ActivationConfig,
    *,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    seed: int = 0,
):
    """Random routing and weights; the reference uses the dequantized weights."""
    torch.manual_seed(seed)
    device = torch.device("cuda")
    w1_rows = intermediate_size * (2 if activation.is_gated else 1)
    global_scales = []
    dequantized = []
    packed = []
    for rows, cols in ((w1_rows, hidden_size), (hidden_size, intermediate_size)):
        weight = torch.randn(
            num_experts, rows, cols, dtype=torch.bfloat16, device=device
        )
        weight /= cols**0.5
        q, scale, dequant = _quantize_weights(weight)
        del weight
        global_scale = torch.rand(num_experts, device=device) + 0.5
        packed.append((q, scale))
        global_scales.append(global_scale)
        dequantized.append(dequant * global_scale.to(dequant.dtype)[:, None, None])
    view = SM12xNvfp4Bf16Config.prepare_weights(
        packed[0][0],
        packed[0][1],
        global_scales[0],
        packed[1][0],
        packed[1][1],
        global_scales[1],
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )

    def make_activations(step: int) -> MoEActivationPack:
        gen = torch.Generator(device=device).manual_seed(seed + 1000 * step)
        hidden_states = torch.randn(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device, generator=gen
        )
        logits = torch.rand(num_tokens, num_experts, device=device, generator=gen)
        top = torch.topk(logits, top_k, dim=-1)
        return MoEActivationPack(
            hidden_states,
            None,
            top.indices.to(torch.int32),
            torch.softmax(top.values, dim=-1),
        )

    def reference(act: MoEActivationPack) -> torch.Tensor:
        return compute_reference_moe(
            act.hidden_states_q,
            act.topk_ids,
            act.topk_weights,
            dequantized[0],
            dequantized[1],
            activation,
        )

    return view, make_activations, reference


def _sm12x_nvfp4_bf16_config(
    activation: ActivationConfig,
    *,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    max_num_tokens: int,
    backends: tuple = (SM12xNvfp4Bf16Config(),),
) -> MoEConfig:
    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=intermediate_size),
        activation=activation,
        backend=BackendOptions(backends),
        finalize=MoEFinalizeConfig(do_finalize=True),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=max_num_tokens),
    )


def _assert_moe_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # The kernel keeps GEMM1 and the per-expert GEMM2 results in FP32 where the
    # reference rounds them to BF16; the gap is a few BF16 ulps of the output.
    torch.testing.assert_close(actual.float(), expected.float(), atol=5e-2, rtol=5e-2)


def test_sm12x_nvfp4_bf16_rejects_non_default_swiglu():
    config = _sm12x_nvfp4_bf16_config(
        SwiGLU(limit=7.0),
        num_experts=4,
        top_k=2,
        intermediate_size=128,
        max_num_tokens=8,
    )
    runner = SM12xNvfp4Bf16Runner(config, torch.device("cpu"))
    with pytest.raises(NotImplementedError, match="default SwiGLU"):
        runner._check_activation_parameters()


def test_sm12x_nvfp4_bf16_candidate_accepts_shared_weight_view():
    runner = SM12xNvfp4Bf16Runner.__new__(SM12xNvfp4Bf16Runner)
    shared, own = {}, {}
    weights = MoEWeightPack({"cutile_nvfp4": shared})
    assert runner.accepts(None, weights)
    assert runner._weight_view(weights) is shared
    weights.prepare_for(runner.backend_key, own)
    assert runner.accepts(None, weights)
    assert runner._weight_view(weights) is own
    weights.native_views.clear()
    assert not runner.accepts(None, weights)


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_sm12x_nvfp4_bf16_reads_the_shared_cutile_view(activation):
    view, make_activations, reference = _make_sm12x_nvfp4_bf16_case(
        activation,
        num_tokens=4,
        hidden_size=256,
        intermediate_size=192,
        num_experts=8,
        top_k=2,
    )
    weights = MoEWeightPack()
    # Registered only under the cuTile key: the view is shared, not copied.
    weights.prepare_for(CuTileNvfp4Runner.backend_key, view)
    config = _sm12x_nvfp4_bf16_config(
        activation, num_experts=8, top_k=2, intermediate_size=192, max_num_tokens=8
    )
    runner = SM12xNvfp4Bf16Runner(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    act = make_activations(0)
    inputs = runner.pack_inputs(act, weights)
    for tensor, key in zip(
        inputs[4:],
        ("w1", "w1_scale", "w1_global_scale", "w2", "w2_scale", "w2_global_scale"),
        strict=True,
    ):
        assert tensor.data_ptr() == view[key].data_ptr(), key
    _assert_moe_close(runner.forward(inputs), reference(act))


_SM12X_NVFP4_BF16_GEOMETRIES = (
    # (case, num_tokens, hidden, intermediate, experts, top_k, activation)
    ("qwen3.8_flash_next_t1", 1, 2560, 640, 512, 10, SwiGLU()),
    ("qwen3.8_flash_next_t3", 3, 2560, 640, 512, 10, SwiGLU()),
    ("qwen3.8_flash_next_t16", 16, 2560, 640, 512, 10, SwiGLU()),
    ("qwen3.8_flash_next_t128", 128, 2560, 640, 512, 10, SwiGLU()),
    # MoE geometries of benchmarks/samples/sample_testlist.txt
    ("trtllm_e256_k8", 1024, 1024, 1024, 256, 8, SwiGLU()),
    ("trtllm_e128_k8", 1024, 1024, 1024, 128, 8, SwiGLU()),
    ("trtllm_e128_k1", 1024, 1024, 1024, 128, 1, SwiGLU()),
    ("cutlass_e2_k2", 32, 128, 128, 2, 2, SwiGLU()),
    ("cutlass_e8_k2", 32, 128, 128, 8, 2, SwiGLU()),
    ("qwen3.6_35b_a3b_t8", 8, 2048, 512, 256, 8, SwiGLU()),
    ("qwen3.6_35b_a3b_t128", 128, 2048, 512, 256, 8, SwiGLU()),
    ("nemotron_3.5_relu2_t8", 8, 2688, 1856, 128, 6, ReLU2()),
    ("nemotron_3.5_relu2_t128", 128, 2688, 1856, 128, 6, ReLU2()),
    ("cute_dsl_large", 1024, 7168, 2048, 256, 8, SwiGLU()),
    ("cute_dsl_small", 256, 1024, 512, 256, 2, SwiGLU()),
    ("qwen3_30b_decode", 1, 2048, 768, 128, 8, SwiGLU()),
    ("qwen3_30b_prefill", 4096, 2048, 768, 128, 8, SwiGLU()),
    ("qwen3_235b_tp4", 256, 4096, 384, 128, 8, SwiGLU()),
    ("qwen3_next_e512_k10", 1024, 2048, 512, 512, 10, SwiGLU()),
    ("mixtral_8x7b", 256, 4096, 14336, 8, 2, SwiGLU()),
    ("b12x_swiglu_k22", 1024, 1024, 2688, 512, 22, SwiGLU()),
    ("b12x_relu2_k22", 1, 1024, 2688, 512, 22, ReLU2()),
)


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize(
    "num_tokens,hidden_size,intermediate_size,num_experts,top_k,activation",
    [case[1:] for case in _SM12X_NVFP4_BF16_GEOMETRIES],
    ids=[case[0] for case in _SM12X_NVFP4_BF16_GEOMETRIES],
)
def test_sm12x_nvfp4_bf16_matches_reference(
    num_tokens, hidden_size, intermediate_size, num_experts, top_k, activation
):
    view, make_activations, reference = _make_sm12x_nvfp4_bf16_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
    )
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Bf16Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_bf16_config(
            activation,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
            max_num_tokens=max(8, num_tokens),
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    actual = layer(act, weights)
    assert actual.shape == (num_tokens, hidden_size)
    assert layer.winner_backend == SM12xNvfp4Bf16Runner.backend_key
    _assert_moe_close(actual, reference(act))


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize("num_tokens", (1, 4, 16, 128))
def test_sm12x_nvfp4_bf16_ignores_out_of_range_expert_ids(num_tokens):
    # Serving frameworks route padding rows to expert -1 and expert-parallel
    # non-local slots to num_experts; such slots contribute nothing. With one
    # token, every row is padding, as in a CUDA-graph warmup forward.
    activation = SwiGLU()
    num_experts, top_k = 128, 8
    view, make_activations, reference = _make_sm12x_nvfp4_bf16_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=2048,
        intermediate_size=768,
        num_experts=num_experts,
        top_k=top_k,
    )
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Bf16Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_bf16_config(
            activation,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=768,
            max_num_tokens=num_tokens,
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    num_valid = num_tokens // 2
    act.topk_ids[num_valid:] = -1
    act.topk_ids[:num_valid, -1] = num_experts

    actual = layer(act, weights)
    torch.cuda.synchronize()

    assert torch.count_nonzero(actual[num_valid:]) == 0
    if num_valid:
        ids = act.topk_ids[:num_valid].clone()
        ids[:, -1] = 0
        topk_weights = act.topk_weights[:num_valid].clone()
        topk_weights[:, -1] = 0
        expected = reference(
            MoEActivationPack(act.hidden_states_q[:num_valid], None, ids, topk_weights)
        )
        _assert_moe_close(actual[:num_valid], expected)


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize("num_tokens", (1, 16, 128))
def test_sm12x_nvfp4_bf16_dead_slots_stay_finite_on_overflowing_fallback(num_tokens):
    # Dead slots run expert 0 under a zero weight. With expert 0 overflowing the
    # FP16 activation, multiplying its inf partial by zero would write NaN; so
    # would a non-finite router weight left on a dead slot.
    activation = ReLU2()
    num_experts, top_k = 64, 4
    view, make_activations, reference = _make_sm12x_nvfp4_bf16_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=2048,
        intermediate_size=768,
        num_experts=num_experts,
        top_k=top_k,
    )
    view["w1_global_scale"][0] = 1.0e4
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Bf16Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_bf16_config(
            activation,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=768,
            max_num_tokens=num_tokens,
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    logits = torch.rand(num_tokens, num_experts - 1, device="cuda")
    act.topk_ids.copy_(torch.topk(logits, top_k, dim=-1).indices.to(torch.int32) + 1)
    num_valid = num_tokens // 2
    act.topk_ids[num_valid:] = -1
    act.topk_ids[:num_valid, -1] = num_experts
    act.topk_weights[num_valid:] = float("nan")
    act.topk_weights[:num_valid, -1] = float("inf")

    actual = layer(act, weights)
    torch.cuda.synchronize()

    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[num_valid:]) == 0
    if num_valid:
        ids = act.topk_ids[:num_valid].clone()
        ids[:, -1] = 1
        topk_weights = act.topk_weights[:num_valid].clone()
        topk_weights[:, -1] = 0
        expected = reference(
            MoEActivationPack(act.hidden_states_q[:num_valid], None, ids, topk_weights)
        )
        _assert_moe_close(actual[:num_valid], expected)


@sm12x_nvfp4_bf16_required
def test_sm12x_nvfp4_bf16_layers_do_not_share_scratch():
    # Two layers of the same geometry interleaved on two streams must not race
    # on routing lists or persistent-kernel counters.
    activation = SwiGLU()
    num_experts, top_k, num_tokens = 128, 8, 4
    cases = [
        _make_sm12x_nvfp4_bf16_case(
            activation,
            num_tokens=num_tokens,
            hidden_size=2048,
            intermediate_size=768,
            num_experts=num_experts,
            top_k=top_k,
            seed=seed,
        )
        for seed in (0, 1)
    ]
    layers, packs = [], []
    for view, _, _ in cases:
        pack = MoEWeightPack()
        pack.prepare_for(SM12xNvfp4Bf16Runner.backend_key, view)
        packs.append(pack)
        layers.append(
            MoELayer(
                _sm12x_nvfp4_bf16_config(
                    activation,
                    num_experts=num_experts,
                    top_k=top_k,
                    intermediate_size=768,
                    max_num_tokens=num_tokens,
                ),
                torch.device("cuda"),
            )
        )
    acts = [make(step) for step, (_, make, _) in enumerate(cases)]
    for layer, act, pack in zip(layers, acts, packs, strict=True):
        layer(act, pack)
    torch.cuda.synchronize()

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outs: list[list[torch.Tensor]] = [[], []]
    for _ in range(20):
        for i, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                outs[i].append(layers[i](acts[i], packs[i]).clone())
    torch.cuda.synchronize()

    for i, (_, _, reference) in enumerate(cases):
        expected = reference(acts[i])
        for actual in outs[i]:
            _assert_moe_close(actual, expected)


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize(
    "num_tokens,hidden_size,intermediate_size,num_experts,top_k,activation",
    (
        (4, 2560, 640, 512, 10, SwiGLU()),
        (64, 2048, 512, 256, 8, SwiGLU()),
        (8, 2688, 1856, 128, 6, ReLU2()),
    ),
)
def test_sm12x_nvfp4_bf16_cuda_graph_replays_new_inputs_and_routing(
    num_tokens, hidden_size, intermediate_size, num_experts, top_k, activation
):
    view, make_activations, reference = _make_sm12x_nvfp4_bf16_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
    )
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Bf16Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_bf16_config(
            activation,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
            max_num_tokens=num_tokens,
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    _assert_moe_close(layer(act, weights), reference(act))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(act, weights)
    for step in (1, 2):
        update = make_activations(step)
        act.hidden_states_q.copy_(update.hidden_states_q)
        act.topk_ids.copy_(update.topk_ids)
        act.topk_weights.copy_(update.topk_weights)
        graph.replay()
        torch.cuda.synchronize()
        _assert_moe_close(captured, reference(update))


@sm12x_nvfp4_bf16_required
def test_sm12x_nvfp4_bf16_competes_with_cutile_in_one_layer():
    if not _cutile_nvfp4_is_supported():
        pytest.skip("requires a working cuTile toolchain")
    activation = SwiGLU()
    view, make_activations, reference = _make_sm12x_nvfp4_bf16_case(
        activation,
        num_tokens=4,
        hidden_size=2560,
        intermediate_size=640,
        num_experts=512,
        top_k=10,
    )
    weights = MoEWeightPack()
    weights.prepare_for(CuTileNvfp4Bf16Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_bf16_config(
            activation,
            num_experts=512,
            top_k=10,
            intermediate_size=640,
            max_num_tokens=16,
            backends=(CuTileNvfp4Bf16Config(), SM12xNvfp4Bf16Config()),
        ),
        torch.device("cuda"),
    )
    assert {r.backend_key for r in layer.runners} == {
        CuTileNvfp4Bf16Runner.backend_key,
        SM12xNvfp4Bf16Runner.backend_key,
    }
    act = make_activations(0)
    _assert_moe_close(layer(act, weights), reference(act))


# ---------------------------------------------------------------------------
# SM12x CuTe-DSL NVFP4 x NVFP4 over the shared cuTile NVFP4 weight view
# ---------------------------------------------------------------------------


def _nvfp4_fake_quant(x: torch.Tensor, global_scale: float) -> torch.Tensor:
    """NVFP4 round trip of FP32 rows: 16-element E4M3 block scales, E2M1 RNE."""
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // 16, 16)
    scale = (blocks.abs().amax(-1) * (global_scale / 6)).clamp(max=448.0)
    scale = scale.to(torch.float8_e4m3fn).float()
    ratio = torch.where(scale > 0, global_scale / scale, torch.zeros_like(scale))
    y = blocks * ratio.unsqueeze(-1)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    dist = (y.abs().clamp(max=6.0).unsqueeze(-1) - grid).abs()
    index = torch.arange(8, device=x.device)
    # Among equally near grid points pick the even code (ties to even).
    key = torch.where(
        dist == dist.amin(-1, keepdim=True),
        index + 100 * (index % 2),
        torch.full_like(index, 10**6),
    )
    q = grid[key.argmin(-1)] * torch.sign(y)
    return (q * (scale / global_scale).unsqueeze(-1)).reshape(rows, cols)


def _make_sm12x_nvfp4_case(
    activation: ActivationConfig,
    *,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    seed: int = 0,
    activation_global_scales: tuple[float, float] | None = None,
):
    """Random routing and weights; the reference fake-quantizes activations."""
    torch.manual_seed(seed)
    device = torch.device("cuda")
    w1_rows = intermediate_size * (2 if activation.is_gated else 1)
    global_scales = []
    dequantized = []
    packed = []
    for rows, cols in ((w1_rows, hidden_size), (hidden_size, intermediate_size)):
        weight = torch.randn(
            num_experts, rows, cols, dtype=torch.bfloat16, device=device
        )
        weight /= cols**0.5
        q, scale, dequant = _quantize_weights(weight)
        del weight
        global_scale = torch.rand(num_experts, device=device) + 0.5
        packed.append((q, scale))
        global_scales.append(global_scale)
        # E2M1 x E4M3 products are exact in BF16; the FP32 global scale is
        # applied per expert so GEMM1 does not move FP4 rounding boundaries.
        dequantized.append(dequant)
    view = SM12xNvfp4Config.prepare_weights(
        packed[0][0],
        packed[0][1],
        global_scales[0],
        packed[1][0],
        packed[1][1],
        global_scales[1],
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )
    g1, g2 = activation_global_scales or (1.0, 1.0)
    if activation_global_scales is not None:
        view["w1_input_global_scale"] = torch.tensor([g1], device=device)
        view["w2_input_global_scale"] = torch.tensor([g2], device=device)

    def make_activations(step: int) -> MoEActivationPack:
        gen = torch.Generator(device=device).manual_seed(seed + 1000 * step)
        hidden_states = torch.randn(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device, generator=gen
        )
        logits = torch.rand(num_tokens, num_experts, device=device, generator=gen)
        top = torch.topk(logits, top_k, dim=-1)
        return MoEActivationPack(
            hidden_states,
            None,
            top.indices.to(torch.int32),
            torch.softmax(top.values, dim=-1),
        )

    def reference(act: MoEActivationPack) -> torch.Tensor:
        x = _nvfp4_fake_quant(act.hidden_states_q.float(), g1)
        out = torch.zeros_like(x)
        ids = act.topk_ids.long()
        for e in torch.unique(ids).tolist():
            if not 0 <= e < num_experts:
                continue
            token, slot = (ids == e).nonzero(as_tuple=True)
            h = x[token] @ (dequantized[0][e].float() * global_scales[0][e]).T
            a = compute_reference_activation(h, activation, intermediate_size)
            a = _nvfp4_fake_quant(a.float(), g2)
            y = a @ (dequantized[1][e].float() * global_scales[1][e]).T
            out.index_add_(0, token, y * act.topk_weights[token, slot, None])
        return out.to(torch.bfloat16)

    return view, make_activations, reference


def _sm12x_nvfp4_config(
    activation: ActivationConfig,
    *,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    max_num_tokens: int,
    backends: tuple = (SM12xNvfp4Config(),),
    enable_pdl: bool = False,
) -> MoEConfig:
    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        experts=ExpertConfig(intermediate_size=intermediate_size),
        activation=activation,
        backend=BackendOptions(backends),
        finalize=MoEFinalizeConfig(do_finalize=True),
        execution=ExecutionConfig(
            enable_pdl=enable_pdl, tune_max_num_tokens=max_num_tokens
        ),
    )


def _assert_w4a4_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # An FP32 accumulation-order difference can move an activation across an
    # FP4 rounding boundary, and partials are reduced in BF16, so a few output
    # elements may differ by more than the elementwise tolerance.
    actual, expected = actual.float(), expected.float()
    assert torch.isfinite(actual).all()
    close = (actual - expected).abs() <= 0.06 + 0.06 * expected.abs()
    assert close.float().mean().item() >= 0.98, close.float().mean().item()
    rel = ((actual - expected).norm() / expected.norm().clamp(min=1e-6)).item()
    assert rel < 0.03, rel


@pytest.mark.parametrize("activation", [SwiGLU(alpha=2.0), SwiGLU(beta=1.0)])
def test_sm12x_nvfp4_rejects_non_default_swiglu_scalars(activation):
    config = _sm12x_nvfp4_config(
        activation,
        num_experts=4,
        top_k=2,
        intermediate_size=128,
        max_num_tokens=8,
    )
    runner = SM12xNvfp4Runner(config, torch.device("cpu"))
    with pytest.raises(NotImplementedError, match="default SwiGLU alpha and beta"):
        runner._check_activation_parameters()


@pytest.mark.parametrize(
    "activation,tokens,hidden,inter,experts,topk,enable_pdl,native",
    [
        (SwiGLU(), 4, 256, 128, 8, 2, False, False),
        (SwiGLU(), 256, 2048, 768, 128, 8, False, False),
        (SwiGLU(), 576, 2048, 768, 128, 8, False, True),
        (SwiGLU(), 1366, 4096, 2048, 256, 6, False, False),
        (SwiGLU(), 4096, 4096, 2048, 256, 6, False, True),
        (SwiGLU(), 190, 512, 1024, 4, 2, False, False),
        (SwiGLU(), 192, 512, 1024, 4, 2, False, True),
        (SwiGLU(), 190, 512, 896, 4, 2, False, True),
        (SwiGLU(), 128, 1024, 192, 64, 4, False, False),
        (ReLU2(), 8, 2688, 1856, 128, 6, False, True),
        (SwiGLU(limit=10.0), 4, 256, 128, 8, 2, False, True),
        (SiTU(), 4, 256, 128, 8, 2, False, True),
        (SwiGLU(), 4, 256, 128, 8, 2, True, True),
    ],
)
def test_sm12x_nvfp4_dispatch_policy(
    activation, tokens, hidden, inter, experts, topk, enable_pdl, native
):
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.heuristic import (
        select_fp4_fc1_act_q1_tile,
    )

    config = _sm12x_nvfp4_config(
        activation,
        num_experts=experts,
        top_k=topk,
        intermediate_size=inter,
        max_num_tokens=tokens,
        enable_pdl=enable_pdl,
    )
    runner = SM12xNvfp4Runner(config, torch.device("cpu"))
    runner._num_sms = 188
    runner._fc1_module = SimpleNamespace(
        select_tactic=lambda **kwargs: (select_fp4_fc1_act_q1_tile(**kwargs), None)
    )
    runner._check_activation_parameters()
    x = torch.empty((tokens, hidden), device="meta")
    ids = torch.empty((tokens, topk), dtype=torch.int32, device="meta")
    assert runner._use_native(x, ids) is native


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize(
    "activation,enable_pdl",
    [(SwiGLU(limit=7.0), False), (SiTU(), False), (SwiGLU(), True)],
)
def test_sm12x_nvfp4_rejects_unavailable_modular_gated_alignment(
    activation, enable_pdl
):
    config = _sm12x_nvfp4_config(
        activation,
        num_experts=4,
        top_k=2,
        intermediate_size=192,
        max_num_tokens=8,
        enable_pdl=enable_pdl,
    )
    runner = SM12xNvfp4Runner(config, torch.device("cuda"))
    with pytest.raises(NotImplementedError, match="modular gated activations"):
        runner._check_support()


@sm12x_nvfp4_bf16_required
def test_sm12x_nvfp4_rejects_relu2_narrower_than_one_n_tile():
    # Unfused ReLU2 GEMM1 tiles N in 128 columns; a narrower I has no valid tile.
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_nvfp4_w4a4 import (
        _check_shape,
    )

    with pytest.raises(ValueError, match="ReLU2"):
        _check_shape(256, 64, 64)
    _check_shape(256, 64, 128)  # fused SwiGLU GEMM1 tiles I in 64 columns
    config = _sm12x_nvfp4_config(
        ReLU2(), num_experts=4, top_k=2, intermediate_size=64, max_num_tokens=8
    )
    runner = SM12xNvfp4Runner(config, torch.device("cuda"))
    with pytest.raises(NotImplementedError, match="ReLU2"):
        runner._check_support()


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_sm12x_nvfp4_reads_the_shared_cutile_view(activation):
    view, make_activations, reference = _make_sm12x_nvfp4_case(
        activation,
        num_tokens=4,
        hidden_size=256,
        intermediate_size=192,
        num_experts=8,
        top_k=2,
    )
    weights = MoEWeightPack()
    # Registered only under the cuTile key: the view is shared, not copied.
    weights.prepare_for(CuTileNvfp4Runner.backend_key, view)
    config = _sm12x_nvfp4_config(
        activation, num_experts=8, top_k=2, intermediate_size=192, max_num_tokens=8
    )
    runner = SM12xNvfp4Runner(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    act = make_activations(0)
    inputs = runner.pack_inputs(act, weights)
    for tensor, key in zip(
        inputs[4:10],
        ("w1", "w1_scale", "w1_global_scale", "w2", "w2_scale", "w2_global_scale"),
        strict=True,
    ):
        assert tensor.data_ptr() == view[key].data_ptr(), key
    _assert_w4a4_close(runner.forward(inputs), reference(act))


@pytest.mark.gpu_resources(count=2)
@pytest.mark.parametrize("num_tokens", (8, 257))
def test_sm12x_nvfp4_native_layer_on_noncurrent_device(monkeypatch, num_tokens):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    device = torch.device("cuda:1")
    activation = SwiGLU(limit=7.0)
    with torch.cuda.device(device):
        if not _sm12x_nvfp4_bf16_is_supported():
            pytest.skip("requires an SM12x input device, CUDA 13 and CuTe DSL")
        view, make_activations, reference = _make_sm12x_nvfp4_case(
            activation,
            num_tokens=num_tokens,
            hidden_size=512,
            intermediate_size=512,
            num_experts=4,
            top_k=2,
        )
        weights = MoEWeightPack()
        weights.prepare_for(SM12xNvfp4Runner.backend_key, view)
        layer = MoELayer(
            _sm12x_nvfp4_config(
                activation,
                num_experts=4,
                top_k=2,
                intermediate_size=512,
                max_num_tokens=num_tokens,
            ),
            device,
        )
        act = make_activations(0)
        expected = reference(act)
        runner = next(r for r in layer.runners if isinstance(r, SM12xNvfp4Runner))
        assert runner._requires_native()
        monkeypatch.setattr(runner._fc1_module, "_COMPILED", {})
        monkeypatch.setattr(runner._fc2_module, "_COMPILED", {})
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
    other_stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream), torch.cuda.stream(other_stream):
        for _ in range(2):
            assert torch.cuda.current_device() == 0
            actual = layer(act, weights).clone()
            assert torch.cuda.current_device() == 0
            stream.synchronize()
            _assert_w4a4_close(actual, expected)
    assert layer.winner_backend == SM12xNvfp4Runner.backend_key

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), torch.cuda.stream(other_stream):
        actual = layer(act, weights)
        assert torch.cuda.current_device() == 0
    with torch.cuda.stream(stream), torch.cuda.stream(other_stream):
        graph.replay()
        assert torch.cuda.current_device() == 0
    stream.synchronize()
    _assert_w4a4_close(actual, expected)


_SM12X_NVFP4_GEOMETRIES = (
    # (case, num_tokens, hidden, intermediate, experts, top_k, activation)
    ("qwen3.8_flash_next_t1", 1, 2560, 640, 512, 10, SwiGLU()),
    ("qwen3.8_flash_next_t16", 16, 2560, 640, 512, 10, SwiGLU()),
    ("qwen3.8_flash_next_t128", 128, 2560, 640, 512, 10, SwiGLU()),
    ("qwen3.8_flash_next_t2048", 2048, 2560, 640, 512, 10, SwiGLU()),
    ("qwen3_30b_t1", 1, 2048, 768, 128, 8, SwiGLU()),
    ("qwen3_30b_t16", 16, 2048, 768, 128, 8, SwiGLU()),
    ("qwen3_30b_t128", 128, 2048, 768, 128, 8, SwiGLU()),
    ("qwen3_30b_t2048", 2048, 2048, 768, 128, 8, SwiGLU()),
    # SwiGLU whose up half starts mid 128-row scale block
    ("swiglu_i192", 64, 1024, 192, 64, 4, SwiGLU()),
    # MoE geometries of benchmarks/samples/sample_testlist.txt
    ("trtllm_e256_k8", 1024, 1024, 1024, 256, 8, SwiGLU()),
    ("trtllm_e128_k8", 1024, 1024, 1024, 128, 8, SwiGLU()),
    ("trtllm_e128_k1", 1024, 1024, 1024, 128, 1, SwiGLU()),
    ("cutlass_e2_k2", 32, 128, 128, 2, 2, SwiGLU()),
    ("cutlass_e8_k2", 32, 128, 128, 8, 2, SwiGLU()),
    ("qwen3.6_35b_a3b_t8", 8, 2048, 512, 256, 8, SwiGLU()),
    ("qwen3.6_35b_a3b_t128", 128, 2048, 512, 256, 8, SwiGLU()),
    ("nemotron_3.5_relu2_t8", 8, 2688, 1856, 128, 6, ReLU2()),
    ("nemotron_3.5_relu2_t128", 128, 2688, 1856, 128, 6, ReLU2()),
    ("cute_dsl_large", 1024, 7168, 2048, 256, 8, SwiGLU()),
    ("cute_dsl_small", 256, 1024, 512, 256, 2, SwiGLU()),
    ("qwen3_30b_prefill", 4096, 2048, 768, 128, 8, SwiGLU()),
    ("qwen3_235b_tp4", 256, 4096, 384, 128, 8, SwiGLU()),
    ("qwen3_next_e512_k10", 1024, 2048, 512, 512, 10, SwiGLU()),
    ("mixtral_8x7b", 256, 4096, 14336, 8, 2, SwiGLU()),
    ("b12x_swiglu_k22", 1024, 1024, 2688, 512, 22, SwiGLU()),
    ("b12x_relu2_k22", 1, 1024, 2688, 512, 22, ReLU2()),
)


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize(
    "num_tokens,hidden_size,intermediate_size,num_experts,top_k,activation",
    [case[1:] for case in _SM12X_NVFP4_GEOMETRIES],
    ids=[case[0] for case in _SM12X_NVFP4_GEOMETRIES],
)
def test_sm12x_nvfp4_matches_reference(
    num_tokens, hidden_size, intermediate_size, num_experts, top_k, activation
):
    view, make_activations, reference = _make_sm12x_nvfp4_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
    )
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_config(
            activation,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
            max_num_tokens=max(8, num_tokens),
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    actual = layer(act, weights)
    assert actual.shape == (num_tokens, hidden_size)
    assert layer.winner_backend == SM12xNvfp4Runner.backend_key
    _assert_w4a4_close(actual, reference(act))


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
def test_sm12x_nvfp4_uses_activation_global_scales(activation):
    # ModelOpt-style calibrated scales (448 * 6 / amax) from the weight view.
    view, make_activations, reference = _make_sm12x_nvfp4_case(
        activation,
        num_tokens=16,
        hidden_size=2048,
        intermediate_size=768,
        num_experts=128,
        top_k=8,
        activation_global_scales=(448.0 * 6.0 / 5.0, 448.0 * 6.0 / 3.0),
    )
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_config(
            activation,
            num_experts=128,
            top_k=8,
            intermediate_size=768,
            max_num_tokens=16,
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    _assert_w4a4_close(layer(act, weights), reference(act))


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize("num_tokens", (1, 4, 16, 128, 2048))
def test_sm12x_nvfp4_ignores_out_of_range_expert_ids(num_tokens):
    # Padding rows route to expert -1 and expert-parallel non-local slots to
    # num_experts; such slots contribute nothing.
    activation = SwiGLU()
    num_experts, top_k = 128, 8
    view, make_activations, reference = _make_sm12x_nvfp4_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=2048,
        intermediate_size=768,
        num_experts=num_experts,
        top_k=top_k,
    )
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_config(
            activation,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=768,
            max_num_tokens=num_tokens,
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    num_valid = num_tokens // 2
    act.topk_ids[num_valid:] = -1
    act.topk_ids[:num_valid, -1] = num_experts

    actual = layer(act, weights)
    torch.cuda.synchronize()

    assert torch.count_nonzero(actual[num_valid:]) == 0
    if num_valid:
        _assert_w4a4_close(actual, reference(act))


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize(
    "num_tokens,hidden_size,intermediate_size,num_experts,top_k,activation,enable_pdl,input_scale",
    (
        (4, 2560, 640, 512, 10, SwiGLU(), False, 1.0),
        (256, 2048, 768, 128, 8, SwiGLU(), False, 1.0),
        (8, 2688, 1856, 128, 6, ReLU2(), False, 1.0),
        (257, 512, 512, 16, 2, SwiGLU(limit=10.0), False, 16.0),
        (257, 512, 512, 16, 2, SiTU(), True, 1.0),
        (8, 512, 512, 16, 2, SwiGLU(), True, 1.0),
        (1024, 512, 512, 8, 2, SwiGLU(), False, 1.0),
    ),
)
def test_sm12x_nvfp4_cuda_graph_replays_new_inputs_and_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    num_experts,
    top_k,
    activation,
    enable_pdl,
    input_scale,
):
    view, make_activations, reference = _make_sm12x_nvfp4_case(
        activation,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
    )
    weights = MoEWeightPack()
    weights.prepare_for(SM12xNvfp4Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_config(
            activation,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
            max_num_tokens=num_tokens,
            enable_pdl=enable_pdl,
        ),
        torch.device("cuda"),
    )
    act = make_activations(0)
    act.hidden_states_q.mul_(input_scale)
    _assert_w4a4_close(layer(act, weights), reference(act))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(act, weights)
    for step in (1, 2):
        update = make_activations(step)
        update.hidden_states_q.mul_(input_scale)
        act.hidden_states_q.copy_(update.hidden_states_q)
        act.topk_ids.copy_(update.topk_ids)
        act.topk_weights.copy_(update.topk_weights)
        graph.replay()
        torch.cuda.synchronize()
        _assert_w4a4_close(captured, reference(update))


@sm12x_nvfp4_bf16_required
@pytest.mark.parametrize("enable_pdl", (False, True))
def test_sm12x_nvfp4_padded_bucket_graph(enable_pdl):
    view, make_activations, reference = _make_sm12x_nvfp4_case(
        SwiGLU(),
        num_tokens=17,
        hidden_size=512,
        intermediate_size=512,
        num_experts=8,
        top_k=2,
    )
    weights = MoEWeightPack()
    weights.prepare_for(CuTileNvfp4Runner.backend_key, view)
    config = _sm12x_nvfp4_config(
        SwiGLU(),
        num_experts=8,
        top_k=2,
        intermediate_size=512,
        max_num_tokens=64,
        enable_pdl=enable_pdl,
    )
    runner = SM12xNvfp4Runner(config, torch.device("cuda"))
    runner.check_support()
    runner.build()
    act = make_activations(0)
    inputs = runner.pack_inputs(act, weights)
    assert inputs.num_tokens == 17
    assert inputs[1].shape[0] > inputs.num_tokens
    assert (inputs[2][17:] == -1).all()
    assert runner._use_native(inputs[1], inputs[2]) is enable_pdl
    _assert_w4a4_close(runner.forward(inputs), reference(act))
    scratch = runner._native_workspaces.get(tuple(inputs[1].shape))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = runner.forward(inputs)
    for step in (1, 2):
        update = make_activations(step)
        inputs[1][:17].copy_(update.hidden_states_q)
        inputs[2][:17].copy_(update.topk_ids)
        inputs[3][:17].copy_(update.topk_weights)
        graph.replay()
        torch.cuda.synchronize()
        assert captured.shape == (17, 512)
        assert runner._native_workspaces.get(tuple(inputs[1].shape)) is scratch
        _assert_w4a4_close(captured, reference(update))


@sm12x_nvfp4_bf16_required
def test_sm12x_nvfp4_competes_with_cutile_in_one_layer():
    if not _cutile_nvfp4_is_supported():
        pytest.skip("requires a working cuTile toolchain")
    activation = SwiGLU()
    view, make_activations, reference = _make_sm12x_nvfp4_case(
        activation,
        num_tokens=256,
        hidden_size=2560,
        intermediate_size=640,
        num_experts=512,
        top_k=10,
    )
    weights = MoEWeightPack()
    weights.prepare_for(CuTileNvfp4Runner.backend_key, view)
    layer = MoELayer(
        _sm12x_nvfp4_config(
            activation,
            num_experts=512,
            top_k=10,
            intermediate_size=640,
            max_num_tokens=256,
            backends=(CuTileNvfp4Config(), SM12xNvfp4Config()),
        ),
        torch.device("cuda"),
    )
    assert {r.backend_key for r in layer.runners} == {
        CuTileNvfp4Runner.backend_key,
        SM12xNvfp4Runner.backend_key,
    }
    act = make_activations(0)
    _assert_w4a4_close(layer(act, weights), reference(act))
