"""Tests for the unified MoE API (config dataclasses + MoELayer + Packs).

Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Two sections:

  * CPU-only config/dataclass tests (no GPU or JIT). These track the actual
    API surface (three-axis ``QuantConfig`` / ``QuantFormat``, explicit
    ``BackendOptions(candidates=(...))``); see
    ``docs/design_docs/flashinfer_moe_api.md``.

  * SM100 (Blackwell) GPU tests for ``MoELayer`` + Packs, parametrized per
    MMA pair via ``VariantSpec`` (currently NVFP4 + BF16, pre-routed
    path): accuracy vs an independent reference, direct-runner conformance,
    CUDA-graph replay, autotune candidate visitation, and the packed-topk-id
    contract (CR3). Adding a variant = registering one spec.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from types import SimpleNamespace
from typing import Callable, ClassVar

import pytest
import torch
import torch.nn.functional as F

from flashinfer.autotuner import TuningConfig, autotune
from flashinfer.autotuner.autotuner import ProfilingCacheKey
from flashinfer.fused_moe.layer import _BACKEND_RUNNERS
from flashinfer.fused_moe import (
    # Typed activation values
    GELU,
    GeGLU,
    GeGLUTanh,
    Identity,
    PowLU,
    ReLU,
    ReLU2,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
    # Unified configs, packs, and runners
    ActivationType,
    BackendOptions,
    CuteDslConfig,
    CuteDslRunner,
    PrimsTsRunner,
    CutlassBf16Config,
    CutlassBf16Runner,
    CutlassFp8BlockConfig,
    CutlassFp8PerTensorConfig,
    CutlassMxfp8Config,
    CutlassNvfp4Config,
    CutlassW4A16Runner,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    RoutingInputMode,
    RoutingMethodType,
    TrtllmBf16Config,
    TrtllmBf16RoutedRunner,
    TrtllmFp4Config,
    TrtllmFp4RoutedRunner,
    TrtllmFp8BlockConfig,
    TrtllmFp8BlockRunner,
    TrtllmFp8PerTensorConfig,
    TrtllmFp8PerTensorRunner,
    TrtllmMxInt4Config,
    TrtllmMxInt4RoutedRunner,
)
from flashinfer.fused_moe.runners import (
    MoERunner,
    _TrtllmLaunchState,
    _TrtllmPackedInputs,
)
from flashinfer.fused_moe.core import _fake_trtllm_moe_output
from flashinfer.fused_moe.backends.trtllm.sm100_runner import (
    MoERunner as TrtllmKernelRunner,
)
from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
from flashinfer.tllm_enums import (
    DEFAULT_SITU_BETA,
    DEFAULT_SITU_LINEAR_BETA,
    DtypeTrtllmGen,
    Fp8QuantizationType,
    WeightLayout,
)
from flashinfer.quantization.nvfp4_quantization_utils import (
    NVFP44Over6Config,
    _UNSET,
    nvfp4_4over6_cache_key,
)
from flashinfer.utils import get_compute_capability

# The explicit states of QuantConfig.nvfp4_4over6 (the field's default, an
# unset sentinel, is the third: "read the environment").  ``None`` (off) and
# an explicit config are only legal with activation=QuantFormat.NVFP4 (see
# TestQuantConfig below), so this list is used with NVFP4 configs.
NVFP4_4OVER6_SETTINGS = [
    None,
    NVFP44Over6Config(),
    NVFP44Over6Config(e4m3_max=256, err_mode="MSE", err_use_fast_math=True),
]

NVFP4_4OVER6_ENV_VARS = (
    "FLASHINFER_NVFP4_4OVER6",
    "FLASHINFER_NVFP4_4OVER6_ERR_MODE",
    "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH",
    "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256",
)


def _clear_4over6_env(monkeypatch) -> None:
    """Delete every 4over6 variable so ambient shell state cannot skew a test."""
    for name in NVFP4_4OVER6_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _build_direct_runner(runner_type, config, device):
    runner = runner_type(config, device=device)
    runner.check_support()
    runner.build()
    return runner


# Reuse the canonical reference implementation + accuracy helpers from the
# existing CuteDSL test — keeps tolerance bounds consistent across tests.
from tests.moe.test_cute_dsl_fused_moe import (  # noqa: E402
    check_accuracy,
    compute_reference_moe_fp4,
    create_moe_tensors,
)
from tests.moe.utils import (  # noqa: E402
    assert_trtllm_packed_call_contract,
    create_relu2_moe_tensors,
)


def test_noaux_tc_ref_excludes_unselected_groups_with_negative_scores():
    from tests.moe.trtllm_gen_fused_moe_utils import noaux_tc_ref

    logits = torch.zeros((1, 8), dtype=torch.float32)
    bias = torch.tensor(
        [[2.5, 1.5, 0.5, -1.5, 0.0, -0.1, -0.2, -0.3]],
        dtype=torch.float32,
    )

    scores = noaux_tc_ref(
        logits,
        bias,
        n_group=2,
        topk_group=1,
        top_k=4,
        routed_scaling_factor=1.0,
    )

    selected = torch.where(scores[0] != 0)[0]
    assert set(selected.tolist()) == {0, 1, 2, 3}


# ---------------------------------------------------------------------------
# Enum repr round-trip
# ---------------------------------------------------------------------------


class TestEnumRepr:
    @pytest.mark.parametrize("member", list(RoutingMethodType))
    def test_routing_method_repr(self, member):
        assert eval(repr(member)) == member

    @pytest.mark.parametrize("member", list(ActivationType))
    def test_activation_repr(self, member):
        assert eval(repr(member)) == member

    @pytest.mark.parametrize("member", list(QuantFormat))
    def test_quant_format_repr(self, member):
        assert eval(repr(member)) == member


class TestTrtllmFakeOutputContract:
    class _FakeContext:
        def __init__(self):
            self._next = 16

        def new_dynamic_size(self):
            self._next += 1
            return self._next

    def test_unfinalized_generated_weights(self, monkeypatch):
        monkeypatch.setattr(torch.library, "get_ctx", lambda: self._FakeContext())
        hidden_states = torch.empty((4, 32), device="meta")
        result = _fake_trtllm_moe_output(
            hidden_states,
            hidden_size=32,
            intermediate_size=64,
            top_k=2,
            do_finalize=False,
        )

        assert len(result) == 3
        assert result[0].shape == (17, 32)
        assert result[1].shape == (4, 2)
        assert result[1].dtype == torch.bfloat16
        assert result[2].shape == (8,)
        assert result[2].dtype == torch.int32

    def test_unfinalized_preserves_precomputed_weights(self, monkeypatch):
        monkeypatch.setattr(torch.library, "get_ctx", lambda: self._FakeContext())
        hidden_states = torch.empty((4, 32), device="meta")
        weights = torch.empty((4, 2), dtype=torch.float32, device="meta")
        result = _fake_trtllm_moe_output(
            hidden_states,
            hidden_size=32,
            intermediate_size=64,
            top_k=2,
            do_finalize=False,
            expert_weights=weights,
        )

        assert result[1] is weights

    def test_finalized_lora_arity(self, monkeypatch):
        monkeypatch.setattr(torch.library, "get_ctx", lambda: self._FakeContext())
        hidden_states = torch.empty((4, 32), device="meta")
        lora_delta = torch.empty((4, 128), device="meta")
        result = _fake_trtllm_moe_output(
            hidden_states,
            hidden_size=32,
            intermediate_size=64,
            top_k=2,
            do_finalize=True,
            gemm1_lora_delta=lora_delta,
        )

        assert len(result) == 3
        assert result[0].shape == (4, 32)
        assert result[1].shape == (8,)
        assert result[2].shape == (17, 64)

    def test_extracted_runner_returns_unfinalized_native_result(self):
        gemm2 = torch.empty((5, 4), dtype=torch.bfloat16)
        permutation = torch.arange(4, dtype=torch.int32)
        native_result = [gemm2, torch.empty(0), permutation]

        runner = TrtllmKernelRunner.__new__(TrtllmKernelRunner)
        runner.moe_op = SimpleNamespace(trtllm_bf16_moe=lambda *args: native_result)
        runner.num_local_experts = 2
        runner.top_k = 2
        runner.intermediate_size = 8
        runner.dtype_act = DtypeTrtllmGen.Bfloat16
        runner.dtype_weights = DtypeTrtllmGen.Bfloat16
        runner.fp8_quantization_type = Fp8QuantizationType.NoneFp8
        runner.activation_type = ActivationType.Swiglu

        weights = torch.empty((2, 2), dtype=torch.bfloat16)
        inputs = MoeRunnerInputs(
            output=torch.empty((2, 0), dtype=torch.bfloat16),
            routing_logits=None,
            topk_ids=torch.zeros((2, 2), dtype=torch.int32),
            expert_weights=weights,
            hidden_states=torch.empty((2, 4), dtype=torch.bfloat16),
            hidden_states_scale=None,
            gemm1_lora_delta=None,
            per_token_scale=None,
        ).to_list()
        result = runner.forward(
            inputs,
            routing_bias=None,
            gemm1_weights=torch.empty(0),
            gemm2_weights=torch.empty(0),
            num_experts=2,
            n_group=0,
            topk_group=0,
            local_expert_offset=0,
            routed_scaling_factor=None,
            routing_method_type=RoutingMethodType.Default,
            use_shuffled_weight=True,
            weight_layout=WeightLayout.BlockMajorK,
            do_finalize=False,
            enable_pdl=False,
        )

        assert result[0].data_ptr() == gemm2.data_ptr()
        assert result[1] is weights
        assert result[2].data_ptr() == permutation.data_ptr()


def test_trtllm_synthetic_packed_calls_keep_their_launch_state():
    """Exercise launch-state isolation without requiring a TRTLLM GPU."""

    class RecordingInner:
        def __init__(self):
            self.call_ids = []

        def forward(self, inputs, **kwargs):
            self.call_ids.append(kwargs["call_id"])
            return inputs[0]

    runner = TrtllmBf16RoutedRunner.__new__(TrtllmBf16RoutedRunner)
    runner._built = True
    runner._support_checked = True
    runner.config = SimpleNamespace(
        finalize=SimpleNamespace(do_finalize=True),
    )
    runner._inner = RecordingInner()

    def pack(call_id):
        return _TrtllmPackedInputs(
            [torch.tensor([call_id])],
            tuning_config=TuningConfig(),
            launch_state=_TrtllmLaunchState({"call_id": call_id}),
        )

    first = pack(1)
    second = pack(2)
    assert_trtllm_packed_call_contract(runner, first)
    assert_trtllm_packed_call_contract(runner, second)

    runner.forward(first)
    runner.forward(second)
    runner.forward(first)

    assert runner._inner.call_ids == [1, 2, 1]
    assert isinstance(hash(first.launch_state), int)
    with pytest.raises(TypeError):
        first.launch_state.static_kwargs["call_id"] = 3


# ---------------------------------------------------------------------------
# ActivationType helpers
# ---------------------------------------------------------------------------


class TestActivation:
    def test_is_gated(self):
        assert ActivationType.Swiglu.is_gated
        assert ActivationType.Geglu.is_gated
        assert ActivationType.SwigluBias.is_gated
        assert ActivationType.SwigluStep.is_gated
        assert not ActivationType.Identity.is_gated
        assert not ActivationType.Relu2.is_gated
        assert not ActivationType.Gelu.is_gated


# ---------------------------------------------------------------------------
# Config immutability
# ---------------------------------------------------------------------------


class TestImmutability:
    def test_routing_config_frozen(self):
        cfg = RoutingConfig(num_experts=64, top_k=8)
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.top_k = 4

    def test_quant_config_frozen(self):
        cfg = QuantConfig(
            weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.weight = QuantFormat.BF16

    def test_moe_config_frozen(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.routing = RoutingConfig(num_experts=16, top_k=2)


# ---------------------------------------------------------------------------
# Config repr round-trip (critical for repro serialization)
# ---------------------------------------------------------------------------


def _eval_repr(obj):
    """Evaluate repr(obj) in the config namespace — must reconstruct the object."""
    from flashinfer.fused_moe import api as ns

    return eval(
        repr(obj), {k: getattr(ns, k) for k in dir(ns) if not k.startswith("_")}
    )


class TestReprRoundTrip:
    def test_routing_config_minimal(self):
        cfg = RoutingConfig(num_experts=64, top_k=8)
        assert _eval_repr(cfg) == cfg

    def test_routing_config_full(self):
        cfg = RoutingConfig(
            num_experts=256,
            top_k=8,
            method=RoutingMethodType.DeepSeekV3,
            n_group=8,
            topk_group=4,
            routed_scaling_factor=1.0,
        )
        assert _eval_repr(cfg) == cfg

    @pytest.mark.parametrize(
        "quant",
        [
            QuantConfig(),
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            QuantConfig(weight=QuantFormat.MXINT4, activation=QuantFormat.BF16),
        ],
    )
    def test_quant_config(self, quant):
        assert _eval_repr(quant) == quant

    def test_quant_config_w4a16_pairs(self):
        for cfg in (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.BF16),
        ):
            assert _eval_repr(cfg) == cfg

    @pytest.mark.parametrize("setting", NVFP4_4OVER6_SETTINGS, ids=repr)
    def test_quant_config_nvfp4_4over6(self, setting):
        """Every explicit 4over6 setting must survive repr/eval.

        This is why ``NVFP44Over6Config`` and ``NVFP44Over6ErrMode`` carry a
        hand-written ``__repr__`` and why
        ``flashinfer/fused_moe/api.py`` imports the two type names it never
        calls — ``_eval_repr`` evaluates in that module's namespace.
        """
        cfg = QuantConfig(
            weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, nvfp4_4over6=setting
        )
        assert _eval_repr(cfg) == cfg

    def test_quant_config_repr_keeps_none_but_elides_unset(self):
        """``None`` means 4over6 off; the unset default is not emitted.

        Eliding ``None`` would make ``eval(repr(cfg))`` return an unset config,
        which compares unequal to the original.
        """
        axes = (
            "weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, "
            "output=QuantFormat.BF16"
        )
        assert repr(
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
        ) == (f"QuantConfig({axes})")
        assert (
            repr(
                QuantConfig(
                    weight=QuantFormat.NVFP4,
                    activation=QuantFormat.NVFP4,
                    nvfp4_4over6=None,
                )
            )
            == f"QuantConfig({axes}, nvfp4_4over6=None)"
        )

    @pytest.mark.parametrize("setting", NVFP4_4OVER6_SETTINGS, ids=repr)
    def test_moe_config_with_nvfp4_4over6(self, setting):
        """The setting must round-trip through a whole MoEConfig too."""
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=32, top_k=2),
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=setting,
            ),
            experts=ExpertConfig(intermediate_size=512),
            activation=SwiGLU(),
            backend=BackendOptions(candidates=(CuteDslConfig(),)),
        )
        assert _eval_repr(cfg) == cfg
        # MoEConfig is used as a dict key elsewhere in this file; the new field
        # must not make it unhashable.
        assert hash(cfg) == hash(_eval_repr(cfg))

    def test_activation_config(self):
        for cfg in (
            SwiGLU(),
            SwiGLU(alpha=1.5, beta=0.25, limit=7.0),
            SiTU(gate_scale=2.0, linear_scale=3.0, clamp_limit=4.0),
            GeGLU(),
            ReLU2(),
            GeGLUTanh(),
            SwiGLUStep(),
            PowLU(),
            PowLU(m=3.5, limit=7.0),
            Identity(),
            GELU(),
            ReLU(),
            SiLU(),
        ):
            assert _eval_repr(cfg) == cfg
            assert hash(_eval_repr(cfg)) == hash(cfg)

    def test_expert_config(self):
        cfg = ExpertConfig(
            intermediate_size=2048,
            local_expert_offset=4,
            local_num_experts=8,
            num_fused_shared_experts=2,
        )
        assert _eval_repr(cfg) == cfg

    def test_execution_config_default(self):
        cfg = ExecutionConfig()
        assert _eval_repr(cfg) == cfg

    def test_execution_config_custom(self):
        cfg = ExecutionConfig(enable_pdl=True, tune_max_num_tokens=1024)
        assert _eval_repr(cfg) == cfg

    def test_finalize_config_default(self):
        cfg = MoEFinalizeConfig()
        assert _eval_repr(cfg) == cfg

    def test_finalize_config_custom(self):
        cfg = MoEFinalizeConfig(do_finalize=False, use_fused_finalize=False)
        assert _eval_repr(cfg) == cfg

    def test_backend_options_multi(self):
        opts = BackendOptions(candidates=(TrtllmFp4Config(), CutlassNvfp4Config()))
        reconstructed = _eval_repr(opts)
        assert len(reconstructed) == 2
        assert isinstance(reconstructed.candidates[0], TrtllmFp4Config)
        assert isinstance(reconstructed.candidates[1], CutlassNvfp4Config)

    def test_backend_options_single(self):
        opts = BackendOptions(candidates=(TrtllmFp8PerTensorConfig(),))
        reconstructed = _eval_repr(opts)
        assert len(reconstructed) == 1
        assert isinstance(reconstructed.candidates[0], TrtllmFp8PerTensorConfig)

    def test_moe_config_minimal(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
        )
        assert _eval_repr(cfg) == cfg

    def test_moe_config_full(self):
        cfg = MoEConfig(
            routing=RoutingConfig(
                num_experts=256,
                top_k=8,
                method=RoutingMethodType.DeepSeekV3,
                n_group=8,
                topk_group=4,
                routed_scaling_factor=1.0,
            ),
            quant=QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
            experts=ExpertConfig(intermediate_size=2048, local_num_experts=32),
            activation=GeGLU(),
            backend=BackendOptions(
                candidates=(TrtllmFp8BlockConfig(), CutlassMxfp8Config())
            ),
            execution=ExecutionConfig(enable_pdl=True, tune_max_num_tokens=4096),
        )
        assert _eval_repr(cfg) == cfg


# ---------------------------------------------------------------------------
# BackendOptions
# ---------------------------------------------------------------------------


class TestBackendOptions:
    def test_explicit_candidates(self):
        opts = BackendOptions(candidates=(TrtllmFp4Config(), CutlassNvfp4Config()))
        assert isinstance(opts, BackendOptions)
        assert len(opts) == 2

    def test_multiple_candidates(self):
        opts = BackendOptions(
            candidates=(TrtllmFp4Config(), TrtllmFp8BlockConfig(), CutlassNvfp4Config())
        )
        assert len(opts) == 3

    def test_valid_for_filtering(self):
        opts = BackendOptions(
            candidates=(TrtllmBf16Config(), TrtllmFp8BlockConfig(), CutlassBf16Config())
        )
        # SM90 is supported by CUTLASS BF16 but not the TRTLLM runners above.
        valid = opts.valid_for(90)
        assert len(valid) == 1
        assert isinstance(valid[0], CutlassBf16Config)

    def test_valid_for_blackwell(self):
        opts = BackendOptions(
            candidates=(TrtllmBf16Config(), TrtllmFp8BlockConfig(), CutlassBf16Config())
        )
        valid = opts.valid_for(100)
        assert len(valid) == 3
        assert CutlassBf16Config.supported(100)
        assert TrtllmBf16Config.supported(100)
        assert TrtllmBf16Config.supported(103)
        assert TrtllmFp4Config.supported(107)
        assert TrtllmFp8BlockConfig.supported(107)
        assert TrtllmBf16Config.supported(107)
        assert not TrtllmBf16Config.supported(110)
        assert not TrtllmBf16Config.supported(120)
        assert not TrtllmBf16Config.supported(121)
        assert not TrtllmFp8BlockConfig.supported(110)
        assert not TrtllmFp8BlockConfig.supported(120)
        assert TrtllmFp8PerTensorConfig.supported(100)
        assert TrtllmFp8PerTensorConfig.supported(103)
        assert TrtllmFp8PerTensorConfig.supported(107)
        assert not TrtllmFp8PerTensorConfig.supported(90)
        assert not TrtllmFp8PerTensorConfig.supported(120)

    def test_iteration(self):
        opts = BackendOptions(candidates=(TrtllmFp4Config(), CutlassNvfp4Config()))
        items = list(opts)
        assert len(items) == 2
        assert any(isinstance(c, TrtllmFp4Config) for c in items)
        assert any(isinstance(c, CutlassNvfp4Config) for c in items)

    def test_empty(self):
        opts = BackendOptions()
        assert len(opts) == 0
        assert opts.valid_for(100) == []


# ---------------------------------------------------------------------------
# QuantConfig
# ---------------------------------------------------------------------------


class TestQuantConfig:
    def test_default_is_bf16(self):
        cfg = QuantConfig()
        assert cfg.pair == (QuantFormat.BF16, QuantFormat.BF16)
        assert cfg.output is QuantFormat.BF16

    def test_explicit_pair(self):
        assert QuantConfig(
            weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4
        ).pair == (QuantFormat.NVFP4, QuantFormat.NVFP4)

    @pytest.mark.parametrize("fmt", list(QuantFormat))
    def test_same_format_pair_constructible(self, fmt):
        cfg = QuantConfig(weight=fmt, activation=fmt)
        assert cfg.pair == (fmt, fmt)

    def test_w4a16_pairs_are_distinct(self):
        mx = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16)
        nv = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.BF16)
        assert mx.weight is QuantFormat.MXFP4
        assert nv.weight is QuantFormat.NVFP4
        assert mx.activation is QuantFormat.BF16
        assert nv.activation is QuantFormat.BF16

    def test_mxfp4_pair_is_mxfp8_activation(self):
        cfg = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)
        assert cfg.pair == (QuantFormat.MXFP4, QuantFormat.MXFP8)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"weight": QuantFormat.MXFP4},
            {"weight": QuantFormat.NVFP4},
            {"activation": QuantFormat.BF16},
        ],
    )
    def test_omitted_axis_defaults_to_bf16(self, kwargs):
        cfg = QuantConfig(**kwargs)
        expected = (
            kwargs.get("weight", QuantFormat.BF16),
            kwargs.get("activation", QuantFormat.BF16),
        )
        assert cfg.pair == expected
        assert cfg.output is QuantFormat.BF16

    def test_weight_only_mxfp4_is_w4a16(self):
        cfg = QuantConfig(weight=QuantFormat.MXFP4)
        assert cfg.pair == (QuantFormat.MXFP4, QuantFormat.BF16)

    def test_knobs_are_keyword_only(self):
        with pytest.raises(TypeError):
            QuantConfig(QuantFormat.MXFP4, QuantFormat.MXFP8, QuantFormat.BF16, None)
        cfg = QuantConfig(QuantFormat.MXFP4, QuantFormat.MXFP8, QuantFormat.BF16)
        assert cfg.pair == (QuantFormat.MXFP4, QuantFormat.MXFP8)

    def test_explicit_pair_with_default_output(self):
        cfg = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16)
        assert cfg.pair == (QuantFormat.MXFP4, QuantFormat.BF16)
        assert cfg.output is QuantFormat.BF16

    def test_rejects_torch_dtype(self):
        with pytest.raises(TypeError, match="must be a QuantFormat"):
            QuantConfig(output=torch.bfloat16)

    def test_replace_keeps_pair_and_can_change_output(self):
        cfg = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
        replaced = dataclasses.replace(cfg, output=QuantFormat.FP16)
        assert replaced.pair == cfg.pair
        assert replaced.output is QuantFormat.FP16
        changed = dataclasses.replace(
            cfg, weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8
        )
        assert changed.pair == (QuantFormat.MXFP4, QuantFormat.MXFP8)

    def test_nvfp4_4over6_defaults_to_unset(self):
        assert QuantConfig().nvfp4_4over6 is _UNSET
        assert "nvfp4_4over6" not in repr(QuantConfig())

    @pytest.mark.parametrize("activation", list(QuantFormat))
    def test_unset_is_legal_on_every_activation_format(self, activation):
        """The default must not break a single existing non-NVFP4 config."""
        cfg = QuantConfig(activation=activation)
        assert cfg.nvfp4_4over6 is _UNSET
        assert _eval_repr(cfg) == cfg

    @pytest.mark.parametrize(
        "activation", [f for f in QuantFormat if f is not QuantFormat.NVFP4]
    )
    @pytest.mark.parametrize(
        "setting",
        [
            None,
            NVFP44Over6Config(),
            NVFP44Over6Config(e4m3_max=256, err_mode="MSE"),
        ],
        ids=repr,
    )
    def test_explicit_4over6_rejected_on_non_nvfp4_activation(
        self, activation, setting
    ):
        """A cross-field mistake must name itself, not vanish.

        Raised in ``__post_init__`` rather than a runner's ``_check_support``
        on purpose: ``MoELayer`` swallows support-check exceptions to filter
        backends, so this would otherwise surface as "no backend available".
        The recipe governs activation quantization, so the weight axis may be
        NVFP4 (W4A16) and the config is still rejected.
        """
        with pytest.raises(ValueError, match=r"activation=QuantFormat\.NVFP4"):
            QuantConfig(
                weight=QuantFormat.NVFP4, activation=activation, nvfp4_4over6=setting
            )

    @pytest.mark.parametrize("bogus", ["auto", 3, 1.5, ["MAE"]])
    def test_bogus_4over6_rejected_where_it_is_written(self, bogus):
        """Type errors surface at config construction, not at kernel launch."""
        with pytest.raises(TypeError, match="nvfp4_4over6"):
            QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=bogus,
            )

    @pytest.mark.parametrize("setting", NVFP4_4OVER6_SETTINGS, ids=repr)
    def test_quant_config_stays_hashable(self, setting):
        cfg = QuantConfig(
            weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, nvfp4_4over6=setting
        )
        assert hash(cfg) == hash(
            QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=setting,
            )
        )


# ---------------------------------------------------------------------------
# MoEConfig dict-unpacking protocol
# ---------------------------------------------------------------------------


class TestMoEConfigDictProtocol:
    def test_keys(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
        )
        keys = list(cfg.keys())
        assert "routing" in keys
        assert "quant" in keys
        assert "experts" in keys
        assert "activation" in keys
        assert "backend" in keys
        assert "execution" in keys

    def test_getitem(self):
        routing = RoutingConfig(num_experts=8, top_k=2)
        cfg = MoEConfig(
            routing=routing,
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
        )
        assert cfg["routing"] is routing

    def test_unpack(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
        )
        d = dict(**cfg)
        assert isinstance(d["routing"], RoutingConfig)
        assert isinstance(d["backend"], BackendOptions)


# ---------------------------------------------------------------------------
# Dataclasses.replace for immutable overrides
# ---------------------------------------------------------------------------


class TestImmutableReplace:
    def test_replace_quant(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=64, top_k=8),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=2048),
        )
        fp8_cfg = dataclasses.replace(
            cfg,
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
        )
        assert fp8_cfg.quant.pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8)
        assert cfg.quant.pair == (
            QuantFormat.BF16,
            QuantFormat.BF16,
        )  # original unchanged

    def test_replace_backend(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=512),
        )
        narrow = dataclasses.replace(
            cfg, backend=BackendOptions((CutlassNvfp4Config(),))
        )
        assert len(narrow.backend) == 1


# ---------------------------------------------------------------------------
# Hashability (needed for cache keys)
# ---------------------------------------------------------------------------


class TestHashability:
    def test_routing_config_hashable(self):
        a = RoutingConfig(num_experts=64, top_k=8)
        b = RoutingConfig(num_experts=64, top_k=8)
        assert hash(a) == hash(b)
        assert {a, b} == {a}

    def test_moe_config_hashable(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
            backend=BackendOptions(
                candidates=(TrtllmBf16Config(), CutlassBf16Config())
            ),
        )
        # Must not raise
        h = hash(cfg)
        assert isinstance(h, int)

    def test_moe_config_as_dict_key(self):
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
        )
        d = {cfg: "value"}
        assert d[cfg] == "value"


# ---------------------------------------------------------------------------
# Typed activation values
# ---------------------------------------------------------------------------


class TestTypedActivationConfig:
    def test_parameter_free_activations_are_public(self):
        import flashinfer.fused_moe as fused_moe

        for name, activation_type in (
            ("GELU", ActivationType.Gelu),
            ("ReLU", ActivationType.Relu),
            ("SiLU", ActivationType.Silu),
        ):
            activation_cls = getattr(fused_moe, name)
            activation = activation_cls()
            assert name in fused_moe.__all__
            assert activation.type is activation_type
            assert not activation.is_gated
            assert eval(repr(activation), vars(fused_moe)) == activation
            assert hash(activation) == hash(activation_cls())

    def test_type_and_gating(self):
        assert SwiGLU().type is ActivationType.Swiglu
        assert GeGLU().type is ActivationType.Geglu
        assert ReLU2().type is ActivationType.Relu2
        assert Identity().type is ActivationType.Identity
        assert GELU().type is ActivationType.Gelu
        assert ReLU().type is ActivationType.Relu
        assert SiLU().type is ActivationType.Silu
        assert SwiGLU().is_gated
        assert not Identity().is_gated
        assert not GELU().is_gated
        assert not ReLU().is_gated
        assert not SiLU().is_gated

    def test_common_base_is_not_a_concrete_activation(self):
        from flashinfer.fused_moe import ActivationConfig

        with pytest.raises(TypeError, match="common base"):
            ActivationConfig()

    @pytest.mark.parametrize(
        "factory",
        (
            lambda: SwiGLU(alpha=float("nan")),
            lambda: SwiGLU(limit=0),
            lambda: SiTU(gate_scale=0),
            lambda: SiTU(linear_scale=float("inf")),
            lambda: SiTU(clamp_limit=-1),
            lambda: SwiGLUStep(limit=0),
        ),
    )
    def test_scalar_validation(self, factory):
        with pytest.raises(ValueError):
            factory()

    def test_trtllm_scalar_expansion_keeps_per_expert_abi(self):
        from flashinfer.fused_moe.prepare import _activation_param_view

        assert _activation_param_view(SwiGLU(), 3, torch.device("cpu")) == {}
        assert _activation_param_view(SwiGLUStep(), 3, torch.device("cpu")) == {}
        step = _activation_param_view(SwiGLUStep(limit=16.0), 3, torch.device("cpu"))
        assert set(step) == {"gemm1_clamp_limit"}
        torch.testing.assert_close(step["gemm1_clamp_limit"], torch.full((3,), 16.0))
        view = _activation_param_view(
            SwiGLU(alpha=1.7, beta=0.25, limit=6.0),
            3,
            torch.device("cpu"),
        )
        torch.testing.assert_close(view["gemm1_alpha"], torch.full((3,), 1.7))
        torch.testing.assert_close(view["gemm1_beta"], torch.full((3,), 0.25))
        torch.testing.assert_close(view["gemm1_clamp_limit"], torch.full((3,), 6.0))

        situ = _activation_param_view(
            SiTU(gate_scale=2.0, linear_scale=3.0, clamp_limit=4.0),
            2,
            torch.device("cpu"),
        )
        torch.testing.assert_close(situ["gemm1_alpha"], torch.full((2,), 2.0))
        torch.testing.assert_close(situ["gemm1_beta"], torch.full((2,), 3.0))
        torch.testing.assert_close(situ["gemm1_clamp_limit"], torch.full((2,), 4.0))

    def test_cute_dsl_scalar_mapping(self):
        from flashinfer.fused_moe.runners import _cute_dsl_activation_kwargs

        assert _cute_dsl_activation_kwargs(SwiGLU(alpha=1.5, beta=0.5, limit=7.0)) == {
            "activation_type": int(ActivationType.Swiglu),
            "swiglu_alpha": 1.5,
            "swiglu_beta": 0.5,
            "swiglu_limit": 7.0,
        }
        assert _cute_dsl_activation_kwargs(SiTU(gate_scale=2.0, linear_scale=3.0)) == {
            "activation_type": int(ActivationType.Swiglu),
            "situ_beta": 2.0,
            "situ_linear_beta": 3.0,
        }
        # linear_scale=None reaches the CuTe-DSL ABI as "no linear-branch clamp".
        assert _cute_dsl_activation_kwargs(SiTU(linear_scale=None)) == {
            "activation_type": int(ActivationType.Swiglu),
            "situ_beta": DEFAULT_SITU_BETA,
            "situ_linear_beta": None,
        }

    def test_sm12x_mxfp8_mxfp4_activation_mapping(self):
        from flashinfer.fused_moe.runners import _sm12x_mxfp8_mxfp4_activation_kwargs

        assert _sm12x_mxfp8_mxfp4_activation_kwargs(SwiGLU()) == {
            "activation": ActivationType.Swiglu,
            "swiglu_limit": None,
        }
        assert _sm12x_mxfp8_mxfp4_activation_kwargs(SwiGLU(limit=10.0)) == {
            "activation": ActivationType.Swiglu,
            "swiglu_limit": 10.0,
        }
        assert _sm12x_mxfp8_mxfp4_activation_kwargs(SiTU()) == {
            "activation": ActivationType.Situ,
            "situ_beta": DEFAULT_SITU_BETA,
            "situ_linear_beta": DEFAULT_SITU_LINEAR_BETA,
        }
        with pytest.raises(NotImplementedError):
            _sm12x_mxfp8_mxfp4_activation_kwargs(SwiGLU(alpha=2.0))
        with pytest.raises(NotImplementedError):
            _sm12x_mxfp8_mxfp4_activation_kwargs(SiTU(clamp_limit=1.0))

    def test_sm12x_mxfp8_mxfp4_weight_view_validation(self):
        from flashinfer.fused_moe.runners import _validate_sm12x_mxfp8_mxfp4_weight_view

        config = MoEConfig(
            routing=RoutingConfig(num_experts=2, top_k=1),
            quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            experts=ExpertConfig(intermediate_size=128, local_num_experts=2),
        )
        x = torch.empty(3, 128, dtype=torch.bfloat16)
        view = {
            "w1_weight": torch.empty(2, 256, 64, dtype=torch.uint8),
            "w1_weight_sf": torch.empty(2, 1, 1024, dtype=torch.uint8),
            "w2_weight": torch.empty(2, 128, 64, dtype=torch.uint8),
            "w2_weight_sf": torch.empty(2, 1, 512, dtype=torch.uint8),
        }
        _validate_sm12x_mxfp8_mxfp4_weight_view(view, x, config)
        with pytest.raises(ValueError, match="w1_weight shape"):
            _validate_sm12x_mxfp8_mxfp4_weight_view(
                {**view, "w1_weight": view["w1_weight"][:, :-1]}, x, config
            )
        with pytest.raises(TypeError, match="w2_weight must be uint8"):
            _validate_sm12x_mxfp8_mxfp4_weight_view(
                {**view, "w2_weight": view["w2_weight"].float()}, x, config
            )

    def test_situ_unclamped_linear_branch_is_expressible(self):
        activation = SiTU(linear_scale=None)
        assert activation.linear_scale is None
        # The unclamped mode must stay hashable/frozen like every other value.
        assert activation == SiTU(linear_scale=None)
        assert hash(activation) == hash(SiTU(linear_scale=None))
        assert activation != SiTU()
        # The default stays the clamped canonical scale.
        assert SiTU().linear_scale == DEFAULT_SITU_LINEAR_BETA

    def test_situ_unclamped_linear_branch_has_no_per_expert_tensor(self):
        from flashinfer.fused_moe.prepare import _activation_param_view

        view = _activation_param_view(
            SiTU(gate_scale=2.0, linear_scale=None), 2, torch.device("cpu")
        )
        torch.testing.assert_close(view["gemm1_alpha"], torch.full((2,), 2.0))
        assert "gemm1_beta" not in view

    def test_typed_scalars_require_matching_prepared_metadata(self):
        from flashinfer.fused_moe.runners import (
            _validate_prepared_activation_params,
        )

        with pytest.raises(ValueError, match="missing activation parameters"):
            _validate_prepared_activation_params({}, SwiGLU(alpha=1.5), "TestRunner")
        with pytest.raises(ValueError, match="missing activation parameters"):
            _validate_prepared_activation_params({}, SiTU(), "TestRunner")

        overrides = {
            "gemm1_alpha": torch.ones(2),
            "gemm1_beta": torch.ones(2),
            "gemm1_clamp_limit": torch.ones(2),
        }
        _validate_prepared_activation_params(overrides, SwiGLU(alpha=1.5), "TestRunner")
        _validate_prepared_activation_params(
            overrides, SiTU(clamp_limit=4.0), "TestRunner"
        )
        # Only the parameters that actually differ from the defaults need a
        # tensor: a view carrying just gemm1_alpha is valid for SwiGLU(alpha=..),
        # whose beta/limit are exactly the kernel's neutral values.
        _validate_prepared_activation_params(
            {"gemm1_alpha": torch.ones(2)}, SwiGLU(alpha=1.5), "TestRunner"
        )
        _validate_prepared_activation_params(
            {"gemm1_clamp_limit": torch.ones(2)}, SwiGLU(limit=7.0), "TestRunner"
        )
        with pytest.raises(ValueError, match=r"\['gemm1_beta'\]"):
            _validate_prepared_activation_params(
                {"gemm1_alpha": torch.ones(2)},
                SwiGLU(alpha=1.5, beta=1.0),
                "TestRunner",
            )

        # linear_scale=None has no per-expert encoding, so gemm1_beta is not
        # required; gemm1_alpha still is.
        _validate_prepared_activation_params(
            {"gemm1_alpha": torch.ones(2)}, SiTU(linear_scale=None), "TestRunner"
        )
        with pytest.raises(ValueError, match="missing activation parameters"):
            _validate_prepared_activation_params(
                {}, SiTU(linear_scale=None), "TestRunner"
            )

    def test_none_valued_scalar_key_counts_as_missing(self):
        """A key present with value None is absent, not supplied.

        The launcher reads a null pointer as "use the neutral value", which is
        exactly what a non-default typed scalar says it must not do, so keying
        on presence alone would let it through.
        """
        from flashinfer.fused_moe.runners import (
            _validate_prepared_activation_params,
        )

        with pytest.raises(ValueError, match="missing activation parameters"):
            _validate_prepared_activation_params(
                {"gemm1_alpha": None}, SwiGLU(alpha=1.5), "TestRunner"
            )

    def test_scalar_overrides_rejected_for_non_gated_activation(self):
        """The gated epilogue is what reads the per-expert scalar tensors.

        GeGLU is gated and does consume alpha/beta -- its formula is
        (x0 + beta) * (x1 * phi(alpha * x1)) -- so only a non-gated activation
        should reject them. Accepting one there reads as a working override
        while the kernel discards it.
        """
        from flashinfer.fused_moe.runners import (
            _validate_prepared_activation_params,
        )

        assert not ReLU2().is_gated
        with pytest.raises(ValueError, match="does not consume"):
            _validate_prepared_activation_params(
                {"gemm1_alpha": torch.ones(2)}, ReLU2(), "TestRunner"
            )
        # No override is still fine.
        _validate_prepared_activation_params({}, ReLU2(), "TestRunner")
        # Deliberately no positive case for a gated non-SwiGLU activation.
        # Whether one accepts these overrides is backend-specific, so this
        # shared helper -- which serves the TRTLLM preparation contract -- must
        # not be read as asserting generic acceptance.

    @pytest.mark.parametrize(
        "activation,expected_rows",
        (
            (SwiGLU(), 256),
            (SiTU(), 256),
            (GeGLU(), 256),
            (GeGLUTanh(), 256),
            (SwiGLUStep(), 256),
            (ReLU2(), 128),
            (Identity(), 128),
            (GELU(), 128),
            (ReLU(), 128),
            (SiLU(), 128),
        ),
    )
    def test_typed_activation_controls_gemm1_rows(self, activation, expected_rows):
        from flashinfer.fused_moe.prepare import _gemm1_rows

        assert _gemm1_rows(128, activation) == expected_rows

    def test_defaults_match_flat_abi(self):
        activation = SwiGLU()
        assert activation.alpha == 1.0
        assert activation.beta == 0.0
        assert activation.limit == torch.finfo(torch.float32).max
        # The canonical SiTU (Kimi-K3) scales, matching the CUTLASS
        # SituAdaptor compile-time defaults.
        assert SiTU() == SiTU(
            gate_scale=DEFAULT_SITU_BETA, linear_scale=DEFAULT_SITU_LINEAR_BETA
        )
        assert SwiGLUStep().limit == 7.0


@pytest.mark.parametrize(
    "activation", (SwiGLU(), SwiGLUStep(), SwiGLUStep(limit=16.0), ReLU2())
)
def test_trtllm_bf16_preparation_shapes_for_declared_activations(activation):
    experts, hidden, intermediate = 2, 128, 128
    rows = intermediate * (2 if activation.is_gated else 1)
    view = TrtllmBf16Config.prepare_weights(
        torch.randn(experts, rows, hidden, dtype=torch.bfloat16),
        torch.randn(experts, hidden, intermediate, dtype=torch.bfloat16),
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        activation=activation,
        device="cpu",
    )
    assert view["gemm1_weights"].shape[0] == experts
    assert view["gemm1_weights"].numel() == experts * rows * hidden
    assert view["gemm2_weights"].numel() == experts * hidden * intermediate


@pytest.mark.parametrize(
    "activation", (SwiGLU(), SwiGLUStep(), SwiGLUStep(limit=16.0), ReLU2())
)
def test_trtllm_fp8_per_tensor_preparation_shapes_for_declared_activations(
    activation,
):
    experts, hidden, intermediate = 2, 128, 128
    rows = intermediate * (2 if activation.is_gated else 1)
    view = TrtllmFp8PerTensorConfig.prepare_weights(
        torch.randn(experts, rows, hidden, dtype=torch.bfloat16),
        torch.randn(experts, hidden, intermediate, dtype=torch.bfloat16),
        hidden_states_scale_global=1.0,
        intermediate_scale_global=1.0,
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        activation=activation,
        device="cpu",
    )
    assert view["gemm1_weights"].shape == (experts, rows, hidden)
    assert view["gemm2_weights"].shape == (experts, hidden, intermediate)


# ---------------------------------------------------------------------------
# Expressiveness: can we represent the existing test configurations?
# ---------------------------------------------------------------------------


class TestExpressiveness:
    """Verify that the unified config can express every existing test scenario.

    Each scenario maps a legacy flat-API configuration onto three-axis
    ``QuantConfig``.
    """

    def test_trtllm_fp4_deepseekv3(self):
        """The most common DeepSeek-V3 FP4 config from test_trtllm_gen_fused_moe.py."""
        cfg = MoEConfig(
            routing=RoutingConfig(
                num_experts=256,
                top_k=8,
                method=RoutingMethodType.DeepSeekV3,
                n_group=8,
                topk_group=4,
                routed_scaling_factor=1.0,
            ),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=1024),
            activation=SwiGLU(),
            backend=BackendOptions(
                candidates=(TrtllmFp4Config(), CutlassNvfp4Config())
            ),
        )
        assert cfg.routing.method == RoutingMethodType.DeepSeekV3
        assert cfg.quant.pair == (QuantFormat.NVFP4, QuantFormat.NVFP4)
        assert cfg.activation.is_gated

    def test_trtllm_fp8_block_mxfp8(self):
        """MxFP8 block-scale config."""
        cfg = MoEConfig(
            routing=RoutingConfig(
                num_experts=64,
                top_k=8,
                method=RoutingMethodType.Renormalize,
            ),
            quant=QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
            experts=ExpertConfig(intermediate_size=512),
            activation=SwiGLU(),
            backend=BackendOptions(
                candidates=(TrtllmFp8BlockConfig(), CutlassMxfp8Config())
            ),
        )
        assert cfg.quant.pair == (QuantFormat.MXFP8, QuantFormat.MXFP8)

    def test_trtllm_fp8_per_tensor(self):
        """Per-tensor FP8 config."""
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(
                weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
            ),
            experts=ExpertConfig(intermediate_size=512),
            backend=BackendOptions(
                candidates=(TrtllmFp8PerTensorConfig(), CutlassFp8PerTensorConfig())
            ),
        )
        assert cfg.quant.pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor)

    def test_trtllm_bf16(self):
        """BF16 unquantized config."""
        cfg = MoEConfig(
            routing=RoutingConfig(
                num_experts=8,
                top_k=2,
                method=RoutingMethodType.Renormalize,
            ),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
            backend=BackendOptions(
                candidates=(TrtllmBf16Config(), CutlassBf16Config())
            ),
        )
        assert cfg.quant.pair == (QuantFormat.BF16, QuantFormat.BF16)

    def test_trtllm_mxint4(self):
        """MxInt4 config."""
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.MXINT4, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=512),
            backend=BackendOptions((TrtllmMxInt4Config(),)),
        )
        assert cfg.quant.pair == (QuantFormat.MXINT4, QuantFormat.BF16)

    def test_cutlass_modular_fp8(self):
        """CUTLASS DeepSeek block-scale FP8 config."""
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=64, top_k=8),
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            experts=ExpertConfig(intermediate_size=2048),
            activation=SwiGLU(),
            backend=BackendOptions((CutlassFp8BlockConfig(),)),
        )
        assert any(isinstance(c, CutlassFp8BlockConfig) for c in cfg.backend)

    def test_cutedsl_nvfp4(self):
        """CuteDSL NVFP4 config."""
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=64, top_k=8),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=1024),
            activation=SwiGLU(),
            backend=BackendOptions(candidates=(CuteDslConfig(), CutlassNvfp4Config())),
        )
        assert any(isinstance(c, CuteDslConfig) for c in cfg.backend)

    @pytest.mark.parametrize("activation", (SwiGLU(), ReLU2()))
    def test_cutedsl_mixed_layout_candidates(self, activation):
        kwargs = dict(
            routing=RoutingConfig(num_experts=8, top_k=2),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=128),
            activation=activation,
            backend=BackendOptions((CuteDslConfig(), CuteDslConfig(swap_ab=True))),
        )
        if activation.is_gated:
            with pytest.raises(ValueError, match="separate gated weight views"):
                MoEConfig(**kwargs)
        else:
            assert len(MoEConfig(**kwargs).backend) == 2

    @pytest.mark.parametrize("swap_ab", (False, True))
    def test_cutedsl_weight_interleave_on_cpu(self, swap_ab):
        from flashinfer.fused_moe import interleave_cute_dsl_moe_weights

        rows = torch.arange(256, dtype=torch.int32)
        weight = rows.to(torch.uint8).view(1, 256, 1).expand(2, 256, 4).clone()
        scales = rows.float().view(1, 256, 1).expand(2, 256, 2).clone()
        group_size = 16 if swap_ab else 64
        order = torch.tensor(
            [
                row
                for start in range(0, 128, group_size)
                for half in (0, 128)
                for row in range(start + half, start + half + group_size)
            ]
        )
        actual_weight, actual_scales = interleave_cute_dsl_moe_weights(
            weight, scales, swap_ab=swap_ab
        )
        torch.testing.assert_close(actual_weight, weight[:, order], atol=0, rtol=0)
        torch.testing.assert_close(actual_scales, scales[:, order], atol=0, rtol=0)

    def test_expert_parallel(self):
        """Config with expert parallelism (EP)."""
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=256, top_k=8),
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            experts=ExpertConfig(
                intermediate_size=2048,
                local_expert_offset=32,
                local_num_experts=32,
            ),
        )
        assert cfg.experts.local_expert_offset == 32
        assert cfg.experts.local_num_experts == 32

    def test_llama4_routing(self):
        """Llama4 top-1 sigmoid routing."""
        cfg = MoEConfig(
            routing=RoutingConfig(
                num_experts=16,
                top_k=1,
                method=RoutingMethodType.Llama4,
            ),
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            experts=ExpertConfig(intermediate_size=4096),
        )
        assert cfg.routing.method == RoutingMethodType.Llama4
        assert cfg.routing.top_k == 1

    def test_qwen3_renormalize_naive(self):
        """Qwen3 RenormalizeNaive routing."""
        cfg = MoEConfig(
            routing=RoutingConfig(
                num_experts=64,
                top_k=8,
                method=RoutingMethodType.RenormalizeNaive,
            ),
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            experts=ExpertConfig(intermediate_size=1024),
        )
        assert cfg.routing.method == RoutingMethodType.RenormalizeNaive


# ---------------------------------------------------------------------------
# Unified runner support validation
# ---------------------------------------------------------------------------


class TestMoERunnerSupport:
    def test_registered_runners_declare_activation_capabilities(self):
        for runner_cls in set(_BACKEND_RUNNERS.values()):
            by_quant = runner_cls.supported_activation_classes_by_quant
            if by_quant:
                assert set(by_quant) == set(runner_cls.supported_quant_variants)
                assert all(by_quant.values())
            else:
                assert runner_cls.supported_activation_classes, (
                    f"{runner_cls.__name__} must explicitly declare supported "
                    "activation classes"
                )

    def test_declarative_activation_capabilities(self):
        cutlass = (
            SwiGLU,
            SwiGLUStep,
            GeGLU,
            GeGLUTanh,
            ReLU2,
            SiTU,
            PowLU,
            Identity,
            GELU,
            ReLU,
            SiLU,
        )
        assert CutlassBf16Runner.supported_activation_classes == cutlass
        assert CutlassW4A16Runner.supported_activation_classes == cutlass
        cute_dsl = (SwiGLU, GeGLUTanh, ReLU2, SiTU)
        assert CuteDslRunner.supported_activation_classes_by_quant == {
            (QuantFormat.NVFP4, QuantFormat.NVFP4): cute_dsl,
            (QuantFormat.MXFP4, QuantFormat.MXFP8): cute_dsl,
            (QuantFormat.MXFP8, QuantFormat.MXFP8): cute_dsl,
            (QuantFormat.NVFP4, QuantFormat.BF16): cute_dsl,
        }
        assert TrtllmFp4RoutedRunner.supported_activation_classes_by_quant == {
            (QuantFormat.NVFP4, QuantFormat.NVFP4): (
                SwiGLU,
                SwiGLUStep,
                GeGLU,
                SiTU,
                ReLU2,
            ),
            (QuantFormat.MXFP4, QuantFormat.MXFP8): (SwiGLU, GeGLU, SiTU, ReLU2),
            (QuantFormat.MXFP4, QuantFormat.BF16): (SwiGLU,),
        }
        assert TrtllmBf16RoutedRunner.supported_activation_classes == (
            SwiGLU,
            SwiGLUStep,
            ReLU2,
        )
        assert TrtllmFp8PerTensorRunner.supported_activation_classes == (
            SwiGLU,
            SwiGLUStep,
            ReLU2,
        )
        assert TrtllmFp8BlockRunner.supported_activation_classes_by_quant == {
            (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8): (SwiGLU,),
            (QuantFormat.MXFP8, QuantFormat.MXFP8): (
                SwiGLU,
                SwiGLUStep,
                GeGLU,
                ReLU2,
            ),
        }
        assert TrtllmMxInt4RoutedRunner.supported_activation_classes == (SwiGLU,)

    def _nvfp4_swiglu(self, **overrides):
        base = dict(
            routing=RoutingConfig(num_experts=32, top_k=2),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=512),
            activation=SwiGLU(),
        )
        base.update(overrides)
        return MoEConfig(**base)

    @pytest.mark.parametrize(
        ("compute_capability", "supported"),
        [((10, 0), True), ((10, 3), True), ((10, 7), False)],
    )
    def test_trtllm_fp4_situ_rejected_on_rubin(
        self, monkeypatch, compute_capability, supported
    ):
        """SM107 must reject SiTU while the Rubin BMM pin predates SiTuGlu.

        Rubin's gemmGatedAct::ActType is {SwiGlu, GeGlu, None}, so None holds
        the value SiTuGlu carries elsewhere. activationTypeToGatedActType still
        maps Situ to it and the static asserts are compiled out under
        TLLM_RUBIN_FEATURES, so without this guard SM107 would run SiTU with no
        activation at all rather than fail.
        """
        import flashinfer.utils as utils

        runner = TrtllmFp4RoutedRunner.__new__(TrtllmFp4RoutedRunner)
        runner.config = self._nvfp4_swiglu(activation=SiTU())
        runner.device = torch.device("cuda")
        monkeypatch.setattr(
            utils, "get_compute_capability", lambda _: compute_capability
        )
        if supported:
            assert runner.check_support() is None
        else:
            with pytest.raises(NotImplementedError, match="SiTU on SM107"):
                runner.check_support()

    @pytest.mark.parametrize(
        "variant",
        (
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.BF16),
        ),
    )
    def test_cute_dsl_quant_variants_supported(self, variant):
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(quant=variant)
        assert runner.check_support() is None

    def test_cute_dsl_w4a8_rejected_on_rubin(self, monkeypatch):
        import flashinfer.utils as utils

        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)
        )
        runner.device = torch.device("cuda")
        monkeypatch.setattr(utils, "get_compute_capability", lambda _: (10, 7))
        with pytest.raises(NotImplementedError, match=r"W4A8.*SM107"):
            runner.check_support()

    def test_cute_dsl_pinned_4over6_requires_per_token_scale(self):
        """The guard lives in _check_support(), so it fires on every device.

        Without per-token scales GEMM1's NVFP4 epilogue produces the GEMM2
        input and has no 4over6 variant; a pinned recipe must be refused, not
        silently dropped.  ``None`` (off) is what that path already does.
        """
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=NVFP44Over6Config(),
            )
        )
        with pytest.raises(NotImplementedError, match="per_token_scale=True"):
            runner.check_support()

        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=None,
            )
        )
        assert runner.check_support() is None

    def test_trtllm_fp4_pinned_4over6_requires_per_token_scale(self, monkeypatch):
        """TRT-LLM sibling of the CuteDSL guard above.

        The per-token kernel is the only TRT-LLM path that requantizes the
        GEMM2 input, so a pinned recipe without per_token_scale must be refused
        rather than dropped. ``None`` passes: the standard path never reads the
        environment either.
        """
        import flashinfer.utils as utils

        monkeypatch.setattr(utils, "get_compute_capability", lambda _: (10, 0))
        runner = TrtllmFp4RoutedRunner.__new__(TrtllmFp4RoutedRunner)
        runner.device = torch.device("cuda")
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=NVFP44Over6Config(),
            )
        )
        with pytest.raises(NotImplementedError, match="per_token_scale=True"):
            runner.check_support()

        for quant in (
            QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=None,
            ),
            QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                per_token_scale=True,
                nvfp4_4over6=NVFP44Over6Config(),
            ),
        ):
            runner.config = self._nvfp4_swiglu(quant=quant)
            assert runner.check_support() is None

    def test_cute_dsl_w4a8_requires_fused_finalize(self):
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            finalize=MoEFinalizeConfig(use_fused_finalize=False),
        )
        with pytest.raises(NotImplementedError, match="requires fused finalize"):
            runner.check_support()

    @pytest.mark.parametrize("weight_format", (QuantFormat.MXFP4, QuantFormat.MXFP8))
    def test_cute_dsl_mxfp_situ_supports_unfused_finalize(self, weight_format):
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(weight=weight_format, activation=QuantFormat.MXFP8),
            activation=SiTU(),
            backend=BackendOptions(candidates=(CuteDslConfig(swap_ab=True),)),
            finalize=MoEFinalizeConfig(use_fused_finalize=False),
        )
        assert runner.check_support() is None

    def test_cute_dsl_rejects_gated_rows_for_non_gated_activation(self):
        """A ReLU2 config paired with a default-prepared (SwiGLU) view.

        prepare_weights defaults to SwiGLU, so the view carries 2I rows while
        the config wants I. The tuner infers intermediate_size from this tensor,
        so without a boundary check the mismatch surfaces deep in the kernel.
        """
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(activation=ReLU2())
        runner._built = True
        runner._inner = SimpleNamespace(top_k=2)

        intermediate = runner.config.experts.intermediate_size
        weights = MoEWeightPack()
        weights.prepare_for(
            "cute_dsl",
            {"w1_weight": torch.empty(32, 2 * intermediate, 64, dtype=torch.uint8)},
        )
        act = MoEActivationPack(
            hidden_states_q=torch.empty(4, 64, dtype=torch.uint8),
            hidden_states_scale=torch.empty(4, 4, dtype=torch.uint8),
            topk_ids=torch.zeros(4, 2, dtype=torch.int32),
            topk_weights=torch.ones(4, 2, dtype=torch.bfloat16),
        )
        with pytest.raises(ValueError, match="GEMM1 rows"):
            runner.pack_inputs(act, weights)

    @pytest.mark.parametrize(
        "swap_ab,group_size,valid",
        (
            (False, None, True),
            (False, 64, True),
            (False, 16, False),
            (True, None, False),
            (True, 64, False),
            (True, 16, True),
        ),
    )
    def test_cute_dsl_mxfp4_pack_uses_unpacked_mxfp8_and_no_fc2_scale(
        self, swap_ab, group_size, valid
    ):
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            backend=BackendOptions((CuteDslConfig(swap_ab=swap_ab),)),
        )
        runner._built = True
        runner._inner = SimpleNamespace(top_k=2)
        intermediate = runner.config.experts.intermediate_size
        weights = MoEWeightPack()
        weights.prepare_for(
            "cute_dsl",
            {
                "w1_weight": torch.empty(32, 2 * intermediate, 64, dtype=torch.uint8),
                "w1_weight_sf": torch.empty(1, dtype=torch.uint8),
                "w1_alpha": torch.ones(32),
                "w2_weight": torch.empty(32, 128, intermediate // 2, dtype=torch.uint8),
                "w2_weight_sf": torch.empty(1, dtype=torch.uint8),
                "w2_alpha": torch.ones(32),
            },
        )
        if group_size is not None:
            weights.get_view("cute_dsl")["gated_weight_group_size"] = group_size
        act = MoEActivationPack(
            hidden_states_q=torch.empty(4, 128, dtype=torch.float8_e4m3fn),
            hidden_states_scale=torch.empty(4, 4, dtype=torch.uint8),
            topk_ids=torch.zeros(4, 2, dtype=torch.int32),
            topk_weights=torch.ones(4, 2, dtype=torch.float32),
        )
        if not valid:
            with pytest.raises(ValueError, match="gated_weight_group_size"):
                runner.pack_inputs(act, weights)
            return
        packed = runner.pack_inputs(act, weights)
        assert packed[0].shape == (4, 128)
        assert packed[1].shape == (4, 4)
        assert packed[7] is None
        assert packed[-1].shape == (4, 128)

    def test_cute_dsl_mxfp4_pack_rejects_unaligned_geometry(self):
        w1 = torch.zeros(2, 2 * 96, 256, dtype=torch.bfloat16)
        w2 = torch.zeros(2, 256, 96, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="divisible by 128"):
            CuteDslConfig.prepare_weights(
                w1,
                w2,
                quant=QuantConfig(
                    weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8
                ),
                num_local_experts=2,
                hidden_size=256,
                intermediate_size=96,
                device="cpu",
            )

    def test_cute_dsl_rejects_unrepresentable_situ_clamp(self):
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(activation=SiTU(clamp_limit=4.0))
        with pytest.raises(NotImplementedError, match="clamp_limit"):
            runner.check_support()

    def test_cute_dsl_accepts_unclamped_situ_linear_branch(self):
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(activation=SiTU(linear_scale=None))
        assert runner.check_support() is None

    @pytest.mark.parametrize(
        ("runner_cls", "quant"),
        (
            (
                TrtllmFp4RoutedRunner,
                QuantConfig(
                    weight=QuantFormat.MXFP4,
                    activation=QuantFormat.MXFP8,
                    swizzled_scale_factors=True,
                ),
            ),
            (
                TrtllmFp8BlockRunner,
                QuantConfig(
                    weight=QuantFormat.MXFP8,
                    activation=QuantFormat.MXFP8,
                    swizzled_scale_factors=True,
                ),
            ),
            (
                CuteDslRunner,
                QuantConfig(
                    weight=QuantFormat.MXFP4,
                    activation=QuantFormat.MXFP8,
                    swizzled_scale_factors=True,
                ),
            ),
        ),
    )
    def test_swizzled_scale_factors_rejected_outside_cutlass_mxfp8(
        self, runner_cls, quant
    ):
        """The flat swizzled input_sf is a CUTLASS MXFP8 opt-in; every other
        candidate for the pair must refuse it in check_support rather than
        fail at pack_inputs with a shape error."""
        runner = runner_cls.__new__(runner_cls)
        runner.config = self._nvfp4_swiglu(quant=quant)
        with pytest.raises(NotImplementedError, match="swizzled_scale_factors=True"):
            runner.check_support()

    def test_trtllm_rejects_unclamped_situ_linear_branch(self):
        # The TRT-LLM per-expert gemm1_beta tensor cannot encode "no clamp",
        # so the mode CuTe-DSL accepts must be rejected here rather than
        # silently dropping the parameter.
        runner = TrtllmFp4RoutedRunner.__new__(TrtllmFp4RoutedRunner)
        runner.config = self._nvfp4_swiglu(activation=SiTU(linear_scale=None))
        with pytest.raises(NotImplementedError, match="linear_scale=None"):
            runner.check_support()

    def test_b12x_construction_does_not_validate_activation(self):
        # Regression: resolving the b12x activation name in __init__ raised
        # before backend selection could filter the runner, so an unsupported
        # activation aborted MoELayer construction instead of falling back to
        # another backend that supports it.
        from flashinfer.fused_moe.runners import B12xNvfp4Runner

        config = self._nvfp4_swiglu(activation=GeGLU())
        runner = B12xNvfp4Runner(config, device=torch.device("cpu"))
        assert runner.activation is None

    def test_missing_per_quant_capability_entry_is_rejected(self):
        # A runner declaring per-quant activation support must declare it for
        # every MMA pair it accepts; an unmapped pair must not fall back to
        # the permissive class default.
        class _UnmappedRunner(TrtllmFp4RoutedRunner):
            supported_quant_variants: ClassVar[
                tuple[tuple[QuantFormat, QuantFormat], ...]
            ] = (
                (QuantFormat.NVFP4, QuantFormat.NVFP4),
                (QuantFormat.MXFP4, QuantFormat.MXFP8),
            )
            supported_activation_classes_by_quant: ClassVar[dict] = {
                (QuantFormat.NVFP4, QuantFormat.NVFP4): (SwiGLU,),
            }

        runner = _UnmappedRunner.__new__(_UnmappedRunner)
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            activation=GeGLU(),
        )
        with pytest.raises(NotImplementedError, match="no entry for weight="):
            runner.check_support()

    def test_unmapped_same_format_pair_is_accepted_when_declared(self):
        # A pair with no legacy name (e.g. MXFP4×MXFP4) can be declared; dispatch
        # is pair-keyed, so check_support succeeds when the runner lists it.
        class _Mxfp4xMxfp4Runner(MoERunner):
            supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP4),)
            supported_activation_classes_by_quant = {
                (QuantFormat.MXFP4, QuantFormat.MXFP4): (SwiGLU,),
            }

            def get_valid_tactics(self, inputs, profile):
                return [-1]

            def forward(self, inputs, **kwargs):
                return None

        runner = _Mxfp4xMxfp4Runner()
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)
        )
        runner.check_support()

    def test_moe_layer_rejects_unsupported_output_format(self, monkeypatch):
        from flashinfer.fused_moe import layer as layer_module

        monkeypatch.setattr(
            layer_module, "get_compute_capability", lambda device: (9, 0)
        )
        config = MoEConfig(
            routing=RoutingConfig(num_experts=4, top_k=2),
            quant=QuantConfig(output=QuantFormat.FP16),
            experts=ExpertConfig(intermediate_size=256),
            backend=BackendOptions(candidates=(CutlassBf16Config(),)),
        )
        with pytest.raises(
            RuntimeError, match=r"none of the configured backends"
        ) as exc:
            MoELayer(config, device=torch.device("cpu"))
        assert "output=FP16" in str(exc.value)

    @pytest.mark.parametrize(
        "runner_type,variant",
        (
            (
                CuteDslRunner,
                QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            ),
            (
                TrtllmFp4RoutedRunner,
                QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            ),
            (
                TrtllmBf16RoutedRunner,
                QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            ),
            (
                TrtllmFp8BlockRunner,
                QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            ),
        ),
    )
    def test_unsupported_quant_variant_rejected(self, runner_type, variant):
        cfg = self._nvfp4_swiglu(quant=variant)
        runner = runner_type.__new__(runner_type)
        runner.config = cfg
        with pytest.raises(
            NotImplementedError,
            match=f"weight={variant.weight.name}, activation={variant.activation.name}",
        ):
            runner.check_support()

    def test_unsupported_output_format_rejected(self):
        runner = CuteDslRunner.__new__(CuteDslRunner)
        runner.config = self._nvfp4_swiglu(
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                output=QuantFormat.FP16,
            )
        )
        with pytest.raises(NotImplementedError, match="output=FP16"):
            runner.check_support()

    @pytest.mark.parametrize(
        "act",
        (Identity(),),
    )
    @pytest.mark.parametrize(
        "runner_type,variant",
        (
            (
                CuteDslRunner,
                QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            ),
            (
                TrtllmFp4RoutedRunner,
                QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            ),
            (
                TrtllmBf16RoutedRunner,
                QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            ),
            (
                TrtllmFp8BlockRunner,
                QuantConfig(
                    weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
                ),
            ),
        ),
    )
    def test_not_supported_activation(self, runner_type, variant, act):
        cfg = self._nvfp4_swiglu(
            quant=variant,
            activation=act,
        )
        runner = runner_type.__new__(runner_type)
        runner.config = cfg
        with pytest.raises(NotImplementedError, match="supported activations"):
            runner.check_support()

    def test_fp8_block_unfinalized_supported(self, monkeypatch):
        import flashinfer.utils as utils

        cfg = self._nvfp4_swiglu(
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            finalize=MoEFinalizeConfig(do_finalize=False),
        )
        runner = TrtllmFp8BlockRunner.__new__(TrtllmFp8BlockRunner)
        runner.config = cfg
        runner.device = torch.device("cuda")
        monkeypatch.setattr(utils, "get_compute_capability", lambda _: (10, 0))
        runner.check_support()

    @pytest.mark.parametrize(
        ("runner_type", "variant"),
        [
            (
                TrtllmFp8BlockRunner,
                QuantConfig(
                    weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
                ),
            ),
            (
                TrtllmFp8PerTensorRunner,
                QuantConfig(
                    weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
                ),
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("compute_capability", "supported"),
        [((10, 0), True), ((10, 3), True), ((10, 7), True)],
    )
    def test_fp8_runner_arch_support(
        self, monkeypatch, runner_type, variant, compute_capability, supported
    ):
        import flashinfer.utils as utils

        cfg = self._nvfp4_swiglu(quant=variant)
        runner = runner_type.__new__(runner_type)
        runner.config = cfg
        runner.device = torch.device("cuda")
        monkeypatch.setattr(
            utils, "get_compute_capability", lambda _: compute_capability
        )
        if supported:
            runner.check_support()
        else:
            with pytest.raises(NotImplementedError, match="SM100/SM103"):
                runner.check_support()

    def test_bf16_unfinalized_supported(self, monkeypatch):
        import flashinfer.utils as utils

        cfg = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            finalize=MoEFinalizeConfig(do_finalize=False),
        )
        runner = TrtllmBf16RoutedRunner.__new__(TrtllmBf16RoutedRunner)
        runner.config = cfg
        runner.device = torch.device("cuda")
        monkeypatch.setattr(utils, "get_compute_capability", lambda _: (10, 0))
        runner.check_support()

    def test_bf16_sm120_rejected_before_launch(self, monkeypatch):
        import flashinfer.utils as utils

        cfg = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16)
        )
        runner = TrtllmBf16RoutedRunner.__new__(TrtllmBf16RoutedRunner)
        runner.config = cfg
        runner.device = torch.device("cuda")
        monkeypatch.setattr(utils, "get_compute_capability", lambda _: (12, 0))
        with pytest.raises(NotImplementedError, match="SM100/SM103/SM107"):
            runner.check_support()

    def test_bf16_sm107_supported_after_reland(self, monkeypatch):
        import flashinfer.utils as utils

        cfg = self._nvfp4_swiglu(
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16)
        )
        runner = TrtllmBf16RoutedRunner.__new__(TrtllmBf16RoutedRunner)
        runner.config = cfg
        runner.device = torch.device("cuda")
        monkeypatch.setattr(utils, "get_compute_capability", lambda _: (10, 7))
        runner.check_support()

    @pytest.mark.parametrize(
        "variant",
        [
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
        ],
    )
    def test_fp4_sm107_variant_support_after_reland(self, monkeypatch, variant):
        import flashinfer.utils as utils

        cfg = self._nvfp4_swiglu(quant=variant)
        runner = TrtllmFp4RoutedRunner.__new__(TrtllmFp4RoutedRunner)
        runner.config = cfg
        runner.device = torch.device("cuda")
        monkeypatch.setattr(utils, "get_compute_capability", lambda _: (10, 7))
        runner.check_support()

    def test_moe_runner_quant_support_check(self):
        class Runner(MoERunner):
            supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
            supported_activation_classes = (SwiGLU,)

            def get_valid_tactics(self, inputs, profile):
                return []

            def forward(self, inputs, **kwargs):
                return None

        runner = Runner()
        runner.config = self._nvfp4_swiglu()
        assert runner.check_support() is None

    def test_moe_runner_without_activation_capability_is_rejected(self):
        class Runner(MoERunner):
            supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)

            def get_valid_tactics(self, inputs, profile):
                return []

            def forward(self, inputs, **kwargs):
                return None

        runner = Runner()
        runner.config = self._nvfp4_swiglu()
        with pytest.raises(
            NotImplementedError, match="declares no supported activation classes"
        ):
            runner.check_support()


def _make_4over6_runner_class(supports: bool):
    """A minimal concrete MoERunner that only varies in 4over6 support."""

    class _Runner(MoERunner):
        backend_key = "fake_4over6" if supports else "fake_env_only"
        supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
        supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
        supported_activation_classes = (SwiGLU,)
        supports_nvfp4_4over6 = supports

        def __init__(self, config, device=None):
            super().__init__()
            self.config = config
            self.device = device

        def get_valid_tactics(self, inputs, profile):
            return []

        def forward(self, inputs, **kwargs):
            return None

    return _Runner


class TestRunner4Over6Support:
    """``MoERunner.supports_nvfp4_4over6`` is an opt-in.

    A runner whose quantizer still reads ``FLASHINFER_NVFP4_4OVER6*`` cannot
    honor a pinned recipe and must refuse it instead of quantizing with
    whatever the environment says.
    """

    @staticmethod
    def _config(setting, **overrides):
        base = dict(
            routing=RoutingConfig(num_experts=32, top_k=2),
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=setting,
            ),
            experts=ExpertConfig(intermediate_size=512),
            activation=SwiGLU(),
        )
        base.update(overrides)
        return MoEConfig(**base)

    def test_base_default_is_opt_out(self):
        """Default False: a new runner cannot accidentally claim support."""
        assert MoERunner.supports_nvfp4_4over6 is False

    @pytest.mark.parametrize("setting", NVFP4_4OVER6_SETTINGS, ids=repr)
    def test_unsupporting_runner_rejects_explicit_recipe(self, setting):
        runner_cls = _make_4over6_runner_class(supports=False)
        runner = runner_cls(self._config(setting))
        with pytest.raises(NotImplementedError, match="nvfp4_4over6"):
            runner.check_support()

    def test_unsupporting_runner_accepts_unset(self):
        """Reading the environment is what every backend already does — stay silent."""
        runner_cls = _make_4over6_runner_class(supports=False)
        runner = runner_cls(self._config(_UNSET))
        assert runner.check_support() is None

    @pytest.mark.parametrize("setting", NVFP4_4OVER6_SETTINGS + [_UNSET], ids=repr)
    def test_supporting_runner_accepts_every_state(self, setting):
        runner_cls = _make_4over6_runner_class(supports=True)
        runner = runner_cls(self._config(setting))
        assert runner.check_support() is None

    @pytest.mark.parametrize("setting", [None, NVFP44Over6Config()], ids=repr)
    def test_prims_ts_runner_rejects_explicit_recipe(self, setting):
        """The real not-opted-in backend, not just the synthetic one.

        Prims-TS has no GEMM2-input requantization step (its FC1 epilogue
        emits NVFP4 on every tactic), so it must refuse an explicit value
        rather than drop it.
        """
        runner = PrimsTsRunner.__new__(PrimsTsRunner)
        runner.config = self._config(setting)
        runner.device = torch.device("cuda")
        with pytest.raises(NotImplementedError, match="nvfp4_4over6"):
            runner.check_support()

    def test_moe_layer_names_the_setting_when_no_backend_can_honor_it(
        self, monkeypatch
    ):
        """A pinned recipe nobody implements must be named in the error.

        ``MoELayer`` swallows ``check_support()`` failures to filter backends,
        so the "no usable backend" message has to mention ``nvfp4_4over6``.
        """
        from flashinfer.fused_moe import layer as layer_mod

        monkeypatch.setattr(layer_mod, "get_compute_capability", lambda _: (10, 0))
        monkeypatch.setitem(
            layer_mod._BACKEND_RUNNERS,
            CuteDslConfig,
            _make_4over6_runner_class(supports=False),
        )
        config = self._config(
            NVFP44Over6Config(),
            backend=BackendOptions(candidates=(CuteDslConfig(),)),
        )
        with pytest.raises((RuntimeError, NotImplementedError)) as excinfo:
            MoELayer(config, device=torch.device("cuda"))
        assert "nvfp4_4over6" in str(excinfo.value), (
            "MoELayer dropped the reason each backend was rejected. "
            "flashinfer/fused_moe/layer.py must collect the check_support() "
            "messages it swallows and include them in the RuntimeError, or a "
            "pinned 4over6 recipe fails as an unexplained 'no usable backend'."
        )


class TestBuiltInRunnerLifecycle:
    @staticmethod
    def _config(variant):
        return MoEConfig(
            routing=RoutingConfig(num_experts=32, top_k=2),
            quant=variant,
            experts=ExpertConfig(intermediate_size=512),
            activation=SwiGLU(),
            execution=ExecutionConfig(enable_pdl=False),
        )

    @pytest.mark.parametrize(
        "runner_type,variant",
        (
            (
                TrtllmFp4RoutedRunner,
                QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            ),
            (
                TrtllmFp8BlockRunner,
                QuantConfig(
                    weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
                ),
            ),
            (
                TrtllmFp8PerTensorRunner,
                QuantConfig(
                    weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
                ),
            ),
            (
                TrtllmBf16RoutedRunner,
                QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            ),
            (
                TrtllmMxInt4RoutedRunner,
                QuantConfig(weight=QuantFormat.MXINT4, activation=QuantFormat.BF16),
            ),
        ),
    )
    def test_trtllm_constructor_defers_idempotent_module_build(
        self, monkeypatch, runner_type, variant
    ):
        from flashinfer.fused_moe import core

        module = object()
        loads = []

        def load_module():
            loads.append("module")
            return module

        monkeypatch.setattr(core, "get_trtllm_moe_sm100_module", load_module)
        runner = runner_type(self._config(variant), torch.device("cuda:0"))
        runner._check_support = lambda: None

        assert runner._module is None
        assert loads == []

        runner.check_support()
        runner.build()
        runner.build()

        assert runner._module is module
        assert runner._built
        assert loads == ["module"]

    def test_cute_dsl_constructor_defers_idempotent_inner_build(self, monkeypatch):
        from flashinfer.fused_moe.cute_dsl import fused_moe, tuner

        events = []
        tuning_config = object()

        class Inner:
            def __init__(self, **kwargs):
                events.append(("build", kwargs))
                self.tuning_config = tuning_config
                self.use_fused_finalize = kwargs["use_fused_finalize"]
                self.enable_pdl = kwargs["enable_pdl"]

        monkeypatch.setattr(tuner, "CuteDslFusedMoERunner", Inner)
        monkeypatch.setattr(fused_moe, "_cute_dsl_fused_moe_impl", object())
        runner = CuteDslRunner(
            self._config(
                QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
            ),
            torch.device("cuda:0"),
        )
        runner._check_support = lambda: None

        assert runner._inner is None
        assert events == []

        runner.check_support()
        runner.build()
        runner.build()

        assert len(events) == 1
        assert runner._built
        assert runner.tuning_config is tuning_config
        assert hash(runner) == hash((runner.get_cache_key_extras([]), 0))


# ---------------------------------------------------------------------------
# MoEActivationPack construction + runner-boundary validation (CPU-only)
# ---------------------------------------------------------------------------
# The runner helpers are tested DIRECTLY (private imports) on purpose: the
# public path (pack_inputs) needs a JIT'd runner + GPU, which would push these
# regressions out of the always-on CPU tier.


def _pack_tensors(num_tokens=4, top_k=2, hidden_packed=8, num_experts=16):
    x = torch.zeros(num_tokens, hidden_packed, dtype=torch.uint8)
    sf = torch.zeros(num_tokens, 1, dtype=torch.uint8)
    ids = torch.zeros(num_tokens, top_k, dtype=torch.int32)
    w = torch.ones(num_tokens, top_k)
    logits = torch.zeros(num_tokens, num_experts, dtype=torch.float32)
    return x, sf, ids, w, logits


class TestActivationPackValidation:
    """``MoEActivationPack.__post_init__`` contract (raises, survives -O)."""

    def test_valid_prerouted_and_positional_compat(self):
        x, sf, ids, w, _ = _pack_tensors()
        pack = MoEActivationPack(x, sf, ids, w)  # positional, pre-rename order
        assert pack.topk_ids is ids and pack.topk_weights is w

    @pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
    def test_valid_unpacked_prerouted(self, weights_dtype):
        from flashinfer.fused_moe.core import RoutingInputMode

        x, sf, ids, w, _ = _pack_tensors()
        pack = MoEActivationPack(
            x,
            sf,
            ids,
            w.to(weights_dtype),
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )
        assert pack.topk_ids is ids
        assert pack.topk_weights.dtype is weights_dtype

    def test_routing_fields_are_keyword_only(self):
        x, sf, ids, w, _ = _pack_tensors()
        with pytest.raises(TypeError):
            MoEActivationPack(x, sf, ids, w, torch.zeros(4, 16))

    def test_valid_fromlogits_mixed_dtypes(self):
        from flashinfer.fused_moe.core import RoutingInputMode

        x, sf, _, _, logits = _pack_tensors()
        # fp32 logits + bf16 bias is the standard DeepSeek-V3 shape; dtypes
        # are independent (test_routing_dtype_flexibility).
        pack = MoEActivationPack(
            x,
            sf,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
            routing_bias=torch.zeros(16, dtype=torch.bfloat16),
        )
        assert pack.topk_ids is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(topk_ids=None),  # missing ids in pre-routed
            dict(topk_weights=None),  # missing weights in pre-routed
            dict(routing_logits="LOGITS"),  # logits smuggled into pre-routed
            dict(routing_bias="BIAS"),  # bias smuggled into pre-routed
        ],
    )
    def test_prerouted_field_mismatch_raises(self, kwargs):
        x, sf, ids, w, logits = _pack_tensors()
        fields = dict(topk_ids=ids, topk_weights=w)
        for k, v in kwargs.items():
            fields[k] = (
                logits
                if v == "LOGITS"
                else torch.zeros(16, dtype=torch.bfloat16)
                if v == "BIAS"
                else v
            )
        with pytest.raises(ValueError):
            MoEActivationPack(x, sf, **fields)

    def test_fromlogits_field_mismatch_raises(self):
        from flashinfer.fused_moe.core import RoutingInputMode

        x, sf, ids, w, logits = _pack_tensors()
        with pytest.raises(ValueError):  # missing logits
            MoEActivationPack(x, sf, routing_input_mode=RoutingInputMode.FromLogits)
        with pytest.raises(ValueError):  # topk fields must stay None
            MoEActivationPack(
                x,
                sf,
                ids,
                w,
                routing_input_mode=RoutingInputMode.FromLogits,
                routing_logits=logits,
            )

    @pytest.mark.parametrize(
        ("ids_transform", "weights_transform", "match"),
        [
            pytest.param(
                lambda x: x.long(),
                lambda x: x.to(torch.bfloat16),
                "int32",
                id="int64-ids",
            ),
            pytest.param(
                lambda x: x,
                lambda x: x.half(),
                "bfloat16",
                id="fp16-weights",
            ),
            pytest.param(
                lambda x: x[:, :1],
                lambda x: x.to(torch.bfloat16),
                "matching",
                id="mismatched-shapes",
            ),
            pytest.param(
                lambda x: x,
                lambda x: x.to(torch.bfloat16)[:, :1].expand_as(x),
                "contiguous",
                id="noncontiguous-weights",
            ),
        ],
    )
    def test_unpacked_contract_rejected(self, ids_transform, weights_transform, match):
        """Reject invalid unpacked dtypes, shapes, and layouts before launch."""
        from flashinfer.fused_moe.core import RoutingInputMode

        x, sf, ids, w, _ = _pack_tensors()
        with pytest.raises((TypeError, ValueError), match=match):
            MoEActivationPack(
                x,
                sf,
                ids_transform(ids),
                weights_transform(w),
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            )

    def test_int64_topk_ids_rejected(self):
        # torch.topk returns int64; the launcher casts data_ptr without a
        # dtype ICHECK, so int64 reaching it is read as int32 bytes (silent
        # garbage routing) -- must fail loudly at construction.
        x, sf, ids, w, _ = _pack_tensors()
        with pytest.raises(TypeError, match="int32"):
            MoEActivationPack(x, sf, ids.long(), w)

    @pytest.mark.parametrize(
        "field_name",
        ["topk_ids", "topk_weights", "hidden_states_scale", "per_token_scale"],
    )
    def test_device_mismatch_rejected(self, field_name):
        # meta-device tensors give a second device without needing a GPU.
        x, sf, ids, w, _ = _pack_tensors()
        fields = dict(
            hidden_states_scale=sf,
            topk_ids=ids,
            topk_weights=w,
            per_token_scale=torch.ones(x.shape[0]),
        )
        t = fields[field_name]
        fields[field_name] = torch.zeros(t.shape, dtype=t.dtype, device="meta")
        with pytest.raises(ValueError, match="device"):
            MoEActivationPack(x, **fields)


class TestRunnerBoundaryValidation:
    """The shared ``_validate_*`` helpers, called directly (CPU, no JIT).

    They duplicate ``__post_init__`` BY DESIGN: the pack is mutable, so the
    launch boundary is the authoritative validation layer. The mutation tests
    below pin exactly the bypass that motivates the duplication -- do not
    "deduplicate" these checks against ``__post_init__``.
    """

    def test_trtllm_fp4_rejects_ungated_gemm1_rows_below_epilogue_tile(self):
        """A non-gated activation halves GEMM1 rows past the tile constraint.

        intermediate_size=64 clears the 16-element NVFP4 alignment check, and
        SwiGLU is fine because gating gives 128 rows. ReLU2 gives 64, which the
        scale permutation cannot tile -- previously a bare AssertionError from
        inside the permutation rather than a diagnosable rejection.
        """
        E, H, I = 2, 128, 64
        w2 = torch.empty(E, H, I, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="GEMM1 rows divisible by 128"):
            TrtllmFp4Config.prepare_weights(
                torch.empty(E, I, H, dtype=torch.bfloat16),
                w2,
                num_local_experts=E,
                hidden_size=H,
                intermediate_size=I,
                activation=ReLU2(),
            )

    def test_prerouted_valid_passes(self):
        from flashinfer.fused_moe.runners import _validate_prerouted_inputs

        x, sf, ids, w, _ = _pack_tensors()
        _validate_prerouted_inputs(MoEActivationPack(x, sf, ids, w), 4, 2, "T")

    def test_prerouted_column_mismatch_raises(self):
        from flashinfer.fused_moe.runners import _validate_prerouted_inputs

        x, sf, _, _, _ = _pack_tensors()
        ids3 = torch.zeros(4, 3, dtype=torch.int32)
        w3 = torch.ones(4, 3)
        pack = MoEActivationPack(x, sf, ids3, w3)
        # config top_k=2 but the pack carries 3 columns: mis-packs against the
        # kernel's top_k-sized buffers.
        with pytest.raises(ValueError, match="top_k"):
            _validate_prerouted_inputs(pack, 4, 2, "T")

    def test_mutation_to_int64_caught_at_runner_boundary(self):
        from flashinfer.fused_moe.runners import _validate_prerouted_inputs

        x, sf, ids, w, _ = _pack_tensors()
        pack = MoEActivationPack(x, sf, ids, w)  # valid at construction
        pack.topk_ids = pack.topk_ids.long()  # bypasses __post_init__
        with pytest.raises(TypeError, match="int32"):
            _validate_prerouted_inputs(pack, 4, 2, "T")

    def test_mutation_smuggling_logits_caught_at_runner_boundary(self):
        from flashinfer.fused_moe.runners import _validate_prerouted_inputs

        x, sf, ids, w, logits = _pack_tensors()
        pack = MoEActivationPack(x, sf, ids, w)
        pack.routing_logits = logits  # bypasses __post_init__
        with pytest.raises(ValueError, match="FromLogits"):
            _validate_prerouted_inputs(pack, 4, 2, "T")

    def test_prerouted_device_mutation_caught_at_runner_boundary(self):
        from flashinfer.fused_moe.runners import _validate_prerouted_inputs

        x, sf, ids, w, _ = _pack_tensors()
        pack = MoEActivationPack(x, sf, ids, w)
        pack.topk_ids = torch.zeros(
            pack.topk_ids.shape, dtype=torch.int32, device="meta"
        )
        with pytest.raises(ValueError, match="device"):
            _validate_prerouted_inputs(pack, 4, 2, "T")

    def _logits_pack(self, logits, bias=None):
        from flashinfer.fused_moe.core import RoutingInputMode

        x, sf, _, _, _ = _pack_tensors()
        return MoEActivationPack(
            x,
            sf,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
            routing_bias=bias,
        )

    def test_logits_valid_passes_including_mixed_dtypes(self):
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        pack = self._logits_pack(
            torch.zeros(4, 16, dtype=torch.float32),
            bias=torch.zeros(16, dtype=torch.bfloat16),
        )
        _validate_logits_inputs(pack, 4, 16, "T")

    def test_logits_shape_mismatch_raises(self):
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        pack = self._logits_pack(torch.zeros(4, 9))
        with pytest.raises(ValueError, match="num_experts"):
            _validate_logits_inputs(pack, 4, 16, "T")

    def test_noncontiguous_logits_rejected(self):
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        logits = torch.zeros(16, 4, dtype=torch.float32).T
        assert logits.shape == (4, 16) and not logits.is_contiguous()
        with pytest.raises(ValueError, match="routing_logits must be contiguous"):
            _validate_logits_inputs(self._logits_pack(logits), 4, 16, "T")

    @pytest.mark.parametrize("bad_dtype", [torch.float16, torch.float64])
    def test_logits_dtype_rejected(self, bad_dtype):
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        pack = self._logits_pack(torch.zeros(4, 16, dtype=torch.float32))
        pack.routing_logits = pack.routing_logits.to(bad_dtype)  # mutation
        with pytest.raises(TypeError, match="float32 or bfloat16"):
            _validate_logits_inputs(pack, 4, 16, "T")

    def test_bias_dtype_rejected(self):
        # The launcher maps bf16->Bfloat16 and anything-else->Fp32 with no
        # ICHECK: an fp16 bias would be silently reinterpreted as fp32 bits.
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        pack = self._logits_pack(torch.zeros(4, 16, dtype=torch.float32))
        pack.routing_bias = torch.zeros(16, dtype=torch.float16)  # mutation
        with pytest.raises(TypeError, match="bfloat16 or float32"):
            _validate_logits_inputs(pack, 4, 16, "T")

    def test_bias_shape_rejected(self):
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        pack = self._logits_pack(
            torch.zeros(4, 16, dtype=torch.float32),
            bias=torch.zeros(15, dtype=torch.bfloat16),
        )
        with pytest.raises(ValueError, match="num_experts"):
            _validate_logits_inputs(pack, 4, 16, "T")

    def test_noncontiguous_bias_rejected(self):
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        bias = torch.zeros(32, dtype=torch.bfloat16)[::2]
        assert bias.shape == (16,) and not bias.is_contiguous()
        pack = self._logits_pack(torch.zeros(4, 16), bias=bias)
        with pytest.raises(ValueError, match="routing_bias must be contiguous"):
            _validate_logits_inputs(pack, 4, 16, "T")

    def test_logits_device_mutation_caught_at_runner_boundary(self):
        from flashinfer.fused_moe.runners import _validate_logits_inputs

        pack = self._logits_pack(torch.zeros(4, 16, dtype=torch.float32))
        pack.routing_logits = torch.zeros(
            pack.routing_logits.shape, dtype=torch.float32, device="meta"
        )
        with pytest.raises(ValueError, match="device"):
            _validate_logits_inputs(pack, 4, 16, "T")

    def test_packed_ids_normalize_noncontiguous_inputs(self):
        from flashinfer.fused_moe.runners import _pack_prerouted_topk_ids

        x, sf, _, _, _ = _pack_tensors()
        ids = torch.arange(8, dtype=torch.int32).reshape(2, 4).T
        weights = torch.linspace(-1, 1, 8).reshape(2, 4).T
        assert not ids.is_contiguous() and not weights.is_contiguous()
        packed = _pack_prerouted_topk_ids(MoEActivationPack(x, sf, ids, weights))
        expected_bits = (
            weights.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        )
        assert packed.is_contiguous()
        assert torch.equal(packed >> 16, ids)
        assert torch.equal(packed & 0xFFFF, expected_bits)


def _is_unified_nvfp4_arch() -> bool:
    return torch.cuda.is_available() and get_compute_capability(
        torch.device("cuda")
    ) in ((10, 0), (10, 3), (10, 7))


sm100_required = pytest.mark.skipif(
    not _is_unified_nvfp4_arch(),
    reason="Unified NVFP4 MoE requires SM100, SM103, or SM107",
)


cute_dsl_sm100_required = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and get_compute_capability(torch.device("cuda")) in ((10, 0), (10, 3), (10, 7))
    ),
    reason="CuTeDSL unified MoE requires SM100, SM103, or SM107",
)


# Small-scale geometry for fast accuracy + dispatch tests.
SMALL = dict(hidden_size=1024, intermediate_size=512, num_experts=32, top_k=2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_NVFP4_NVFP4 = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)


def _make_packs_and_config(
    num_tokens: int,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    local_num_experts: int | None = None,
    max_tokens: int | None = None,
    activation=None,
    quant: QuantConfig = _NVFP4_NVFP4,
    swap_ab: bool = False,
):
    """Build (act_pack, weight_pack, config, tensors_dict) for a given shape.

    ``tensors_dict`` contains the original bf16 reference weights used to
    compute ground truth via ``compute_reference_moe_fp4``.
    """
    local_num_experts = local_num_experts or num_experts
    max_tokens = max_tokens or max(num_tokens, 8192)
    device = torch.device("cuda", torch.cuda.current_device())

    activation = activation or SwiGLU()
    # CuteDSL views come pre-built by the flat-test tensor factories.
    tensor_factory = (
        create_relu2_moe_tensors
        if isinstance(activation, ReLU2)
        else create_moe_tensors
    )
    tensors = tensor_factory(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        num_local_experts=local_num_experts,
        top_k=top_k,
        **({} if isinstance(activation, ReLU2) else {"swap_ab": swap_ab}),
    )

    w4a16 = quant.pair == (QuantFormat.NVFP4, QuantFormat.BF16)
    act_pack = MoEActivationPack(
        hidden_states_q=tensors["x_bf16"] if w4a16 else tensors["x"],
        hidden_states_scale=None if w4a16 else tensors["x_sf"].squeeze(-1),
        topk_ids=tensors["token_selected_experts"],
        topk_weights=tensors["token_final_scales"],
    )

    weight_pack = MoEWeightPack()
    weight_pack.prepare_for(
        "cute_dsl",
        {
            "w1_weight": tensors["w1_weight"],
            "w1_weight_sf": tensors["w1_weight_sf"],
            "w1_alpha": tensors["w1_alpha"],
            "fc2_input_scale": tensors["fc2_input_scale"],
            "w2_weight": tensors["w2_weight"],
            "w2_weight_sf": tensors["w2_weight_sf"],
            "w2_alpha": tensors["w2_alpha"],
        },
    )
    if activation.is_gated and swap_ab:
        weight_pack.get_view("cute_dsl")["gated_weight_group_size"] = 16
    # CuteDSL W4A16 is NVFP4×BF16; TRTLLM W4A16 is MXFP4×BF16, so this helper
    # only prepares the TRTLLM view for pairs that runner actually accepts.
    if quant.pair != (QuantFormat.NVFP4, QuantFormat.BF16):
        weight_pack.prepare_for(
            "trtllm_fp4_routed",
            TrtllmFp4Config.prepare_weights(
                tensors["w1_weight_bf16"],
                tensors["w2_weight_bf16"],
                quant=quant,
                num_local_experts=local_num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                activation=activation,
                device=device,
            ),
        )

    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=quant,
        experts=ExpertConfig(
            intermediate_size=intermediate_size,
            local_num_experts=local_num_experts,
        ),
        activation=activation,
        backend=BackendOptions(
            candidates=(CuteDslConfig(swap_ab=swap_ab), TrtllmFp4Config())
        ),
        execution=ExecutionConfig(tune_max_num_tokens=max_tokens),
    )
    return act_pack, weight_pack, config, tensors


# ---------------------------------------------------------------------------
# 1. NVFP4 reference helper
# ---------------------------------------------------------------------------


def _compute_ref(act_pack, tensors, shape, activation=None, wrong_formula=False):
    """bf16 ground-truth MoE output for the given pack + shape.

    ``wrong_formula`` evaluates a deliberately different activation over the
    same weights (plain ReLU where ReLU^2 is called for), for use as a negative
    control that proves a tolerance can distinguish activation formulas.
    """
    activation = activation or SwiGLU()
    activation_kwargs = {
        "activation_type": int(activation.type),
        "wrong_formula": wrong_formula,
    }
    if isinstance(activation, SwiGLU):
        activation_kwargs.update(
            swiglu_alpha=activation.alpha,
            swiglu_beta=activation.beta,
            swiglu_limit=activation.limit,
        )
    elif isinstance(activation, SiTU):
        activation_kwargs.update(
            activation_type=int(ActivationType.Swiglu),
            situ_beta=activation.gate_scale,
            situ_linear_beta=activation.linear_scale,
        )
    return compute_reference_moe_fp4(
        hidden_states=tensors["x_bf16"].float().cuda(),
        gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
        gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
        gemm1_alpha=tensors["w1_alpha"],
        gemm2_alpha=tensors["w2_alpha"],
        token_selected_experts=act_pack.topk_ids,
        token_final_scales=act_pack.topk_weights,
        num_tokens=act_pack.num_tokens,
        num_experts=shape["num_experts"],
        top_k=shape["top_k"],
        hidden_size=shape["hidden_size"],
        intermediate_size=shape["intermediate_size"],
        fc2_input_scale=tensors["fc2_input_scale"],
        **activation_kwargs,
    )


@cute_dsl_sm100_required
@pytest.mark.usefixtures("observe_swap_ab_mma_plans")
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize(
    "quant",
    (
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.BF16),
    ),
)
@pytest.mark.parametrize(
    "activation",
    (
        SwiGLU(alpha=1.7, beta=1.0, limit=7.0),
        SiTU(gate_scale=2.0, linear_scale=3.0),
        GeGLUTanh(),
        ReLU2(),
    ),
)
def test_cute_dsl_typed_activation_matches_flat_reference(quant, activation, swap_ab):
    if swap_ab and get_compute_capability(torch.device("cuda")) == (10, 7):
        pytest.skip("swap_ab requires SM100 or SM103")
    if (
        get_compute_capability(torch.device("cuda")) == (10, 7)
        and quant.activation is QuantFormat.NVFP4
        and (
            isinstance(activation, (GeGLUTanh, ReLU2))
            or isinstance(activation, SwiGLU)
            and activation != SwiGLU()
        )
    ):
        pytest.skip("SM107 CuTe DSL MoE supports only default SwiGLU and SiTU")
    shape = dict(
        hidden_size=1024,
        intermediate_size=512,
        num_experts=8,
        top_k=2,
    )
    act_pack, weight_pack, config, tensors = _make_packs_and_config(
        8,
        activation=activation,
        quant=quant,
        swap_ab=swap_ab,
        **shape,
    )
    if swap_ab or quant.pair == (QuantFormat.NVFP4, QuantFormat.BF16):
        config = dataclasses.replace(
            config,
            finalize=dataclasses.replace(config.finalize, use_fused_finalize=False),
        )
    elif quant.pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
        pass
    else:
        raise ValueError(f"Unsupported test quantization pair {quant.pair!r}")
    config = dataclasses.replace(
        config,
        backend=BackendOptions(candidates=(CuteDslConfig(swap_ab=swap_ab),)),
    )
    layer = MoELayer(config)
    runner = layer.runners[0]
    layer._select_winner = lambda *_: (runner, -1)
    actual = layer(act_pack, weight_pack)
    if swap_ab and quant.pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
        from tests.moe.test_helpers.cute_dsl_moe_swap_ab_reference import (
            assert_cute_dsl_moe_bits,
            cute_dsl_moe_reference,
        )

        activation_options = {"activation_type": activation.type}
        if isinstance(activation, SwiGLU):
            activation_options.update(
                swiglu_alpha=activation.alpha,
                swiglu_beta=activation.beta,
                swiglu_limit=activation.limit,
            )
        elif isinstance(activation, SiTU):
            activation_options.update(
                activation_type=ActivationType.Swiglu,
                situ_beta=activation.gate_scale,
                situ_linear_beta=activation.linear_scale,
            )
        elif isinstance(activation, (GeGLUTanh, ReLU2)):
            pass
        else:
            raise ValueError(f"Unsupported test activation {activation!r}")
        reference = cute_dsl_moe_reference(
            x=act_pack.hidden_states_q,
            x_sf=act_pack.hidden_states_scale,
            token_selected_experts=act_pack.topk_ids,
            token_final_scales=act_pack.topk_weights,
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            local_expert_offset=config.experts.local_expert_offset,
            swap_ab=True,
            **activation_options,
        )
        assert_cute_dsl_moe_bits(actual, reference)
        return
    if quant.pair == (QuantFormat.NVFP4, QuantFormat.BF16):
        from tests.moe_ep.test_helpers.w4a16_reference import (
            assert_w4a16_bits,
            split_w4a16_reference_from_tensors,
        )

        def exact_reference(value, wrong_formula=False):
            activation_options = {"activation_type": value.type}
            if isinstance(value, SwiGLU):
                activation_options.update(
                    swiglu_alpha=value.alpha,
                    swiglu_beta=value.beta,
                    swiglu_limit=value.limit,
                )
            elif isinstance(value, SiTU):
                activation_options.update(
                    situ_beta=value.gate_scale,
                    situ_linear_beta=value.linear_scale,
                )
            elif isinstance(value, (GeGLUTanh, ReLU2)):
                pass
            else:
                raise ValueError(f"Unsupported test activation {value!r}")
            return split_w4a16_reference_from_tensors(
                tensors,
                token_selected_experts=act_pack.topk_ids,
                token_final_scales=act_pack.topk_weights,
                local_expert_offset=config.experts.local_expert_offset,
                wrong_formula=wrong_formula,
                swap_ab=swap_ab,
                **activation_options,
            )

        reference = exact_reference(activation)
        assert_w4a16_bits(actual, reference)
        # The same packed inputs must distinguish the intended formula from
        # a counterfactual with matching gated/non-gated geometry.
        if activation.type in (ActivationType.Swiglu, ActivationType.GegluTanh):
            control_reference = exact_reference(SwiGLU(alpha=0.25, beta=2.0, limit=0.5))
        elif activation.type == ActivationType.Situ:
            control_reference = exact_reference(SiTU(gate_scale=0.25, linear_scale=0.5))
        elif activation.type == ActivationType.Relu2:
            control_reference = exact_reference(activation, wrong_formula=True)
        else:
            raise ValueError(f"Unsupported test activation {activation!r}")
        assert torch.isfinite(control_reference).all()
        assert not torch.equal(
            actual.view(torch.int16), control_reference.view(torch.int16)
        ), f"{activation!r}: the exact fixture cannot distinguish the wrong formula"
    elif quant.pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
        reference = _compute_ref(act_pack, tensors, shape, activation)
        passed, pct, atol = check_accuracy(actual, reference)
        assert passed, (
            f"{activation!r}: {pct * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}) vs flat reference"
        )

        # Use a tighter percentage bound to distinguish activation formulas while
        # tolerating FP4 quantization outliers.
        def _agreement(a: torch.Tensor, b: torch.Tensor) -> float:
            a, b = a.float(), b.float()
            atol = 0.05 + 0.5 * b.std().item()
            close = (a - b).abs() < atol + 0.1 * b.abs()
            return close.float().mean().item()

        # Do not let the percentage allowance absorb non-finite values.
        for name, tensor in (("output", actual), ("reference", reference)):
            assert torch.isfinite(tensor).all(), (
                f"{activation!r}: {name} contains non-finite values "
                f"({(~torch.isfinite(tensor)).sum().item()} of {tensor.numel()})."
            )
        agreement = _agreement(actual, reference)
        assert agreement >= 0.97, (
            f"{activation!r}: only {agreement * 100:.2f}% of elements agree with the "
            f"flat reference under the discriminating bound."
        )

        # Verify that the tighter bound rejects a wrong formula with matching
        # gated/non-gated geometry.
        if activation.type in (ActivationType.Swiglu, ActivationType.GegluTanh):
            control_reference = _compute_ref(
                act_pack, tensors, shape, SwiGLU(alpha=0.25, beta=2.0, limit=0.5)
            )
        elif activation.type == ActivationType.Situ:
            control_reference = _compute_ref(
                act_pack, tensors, shape, SiTU(gate_scale=0.25, linear_scale=0.5)
            )
        elif activation.type == ActivationType.Relu2:
            control_reference = _compute_ref(
                act_pack, tensors, shape, activation, wrong_formula=True
            )
        else:
            raise ValueError(f"Unsupported test activation {activation!r}")
        control_agreement = _agreement(actual, control_reference)
        assert control_agreement < 0.97, (
            f"{activation!r}: output also agreed with a deliberately wrong reference "
            f"at {control_agreement * 100:.2f}%; the bound cannot detect a "
            f"wrong-formula regression."
        )

    else:
        raise ValueError(f"Unsupported test quantization pair {quant.pair!r}")


# ---------------------------------------------------------------------------
# 2. Dispatch plumbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reverse_candidates", (False, True))
def test_layer_selection_includes_per_call_packing(monkeypatch, reverse_candidates):
    from flashinfer.testing import utils as testing_utils

    gpu_work = []
    measured = []
    activations, weights = object(), object()
    tactic = ("selected",)

    class Runner:
        def __init__(self, name, packing_cost, forward_cost):
            self.backend_key = name
            self.packing_cost = packing_cost
            self.forward_cost = forward_cost
            self.prepared = False

        def pack_inputs(self, act_pack, weight_pack):
            assert act_pack is activations and weight_pack is weights
            if not self.prepared:
                gpu_work.append(1000)  # One-time weight preparation is excluded.
                self.prepared = True
            gpu_work.append(self.packing_cost)
            return [object()]

        def launch_kwargs_for(self, inputs):
            return {"launch_state": inputs[0]}

        def tuning_config_for(self, inputs):
            return TuningConfig()

        def forward(self, inputs, *, tactic, launch_state):
            # A fresh pack must use its own launch state, not the tuning pack's.
            assert launch_state is inputs[0]
            gpu_work.append(self.forward_cost)

    def benchmark(fn, **kwargs):
        assert kwargs["use_cuda_graph"]
        times = []
        for _ in range(2):
            gpu_work.clear()
            fn()
            times.append(sum(gpu_work))
        measured.append(times)
        return times

    monkeypatch.setattr(testing_utils, "bench_gpu_time", benchmark)
    fast_kernel = Runner("fast_kernel", packing_cost=8, forward_cost=1)
    fast_call = Runner("fast_call", packing_cost=1, forward_cost=4)
    candidates = [fast_kernel, fast_call]
    if reverse_candidates:
        candidates.reverse()
    layer = MoELayer.__new__(MoELayer)
    layer.tuner = SimpleNamespace(
        choose_one=lambda *, runners, **kwargs: (runners[0], tactic)
    )

    winner, selected_tactic = layer._select_winner(activations, weights, candidates)

    assert winner is fast_call
    assert selected_tactic == tactic
    assert sorted(measured) == [[5, 5], [9, 9]]


@sm100_required
class TestUnifiedMoEDispatch:
    """Plumbing tests — invariants MoELayer must guarantee."""

    def test_autotune_visits_all_candidate_backends(self):
        """The autotuner actually profiles every candidate backend.

        Shape-robust: doesn't commit to a specific winner (those change with
        kernel updates), just asserts each backend's `forward` was invoked
        during _select_winner.
        """
        act_pack, weight_pack, config, _ = _make_packs_and_config(256, **SMALL)
        layer = MoELayer(config)
        if len(layer.runners) < 2:
            pytest.skip(
                "cross-backend autotune needs >=2 instantiable backends on "
                "this device/stack (e.g. the installed CuTe DSL cannot "
                "target this arch)"
            )

        # Wrap each runner's forward to count invocations.
        call_counts: dict = {}
        for runner in layer.runners:
            key = runner.backend_key
            call_counts[key] = 0
            original = runner.forward

            def counted(*args, __key=key, __orig=original, **kwargs):
                call_counts[__key] += 1
                return __orig(*args, **kwargs)

            runner.forward = counted  # type: ignore[assignment]

        with autotune(True):
            _ = layer(act_pack, weight_pack)

        assert len(call_counts) >= 2, (
            f"Expected ≥2 candidate backends, got {list(call_counts)}"
        )
        for key, count in call_counts.items():
            assert count > 0, (
                f"Backend {key!r} was never invoked — autotuner skipped it "
                f"(call counts: {call_counts})"
            )


@sm100_required
@pytest.mark.parametrize(
    "mode", [RoutingInputMode.FromLogits, RoutingInputMode.PackedPrecomputed]
)
def test_layer_selection_times_serving_like_inputs(monkeypatch, mode):
    """A warm-up-like first call (identical tokens, so every token on the same
    experts, as in a framework's warm-up batch on static, often zero-filled
    CUDA-graph buffers) times the candidates on the same serving-like pack as
    a first call on served routing, and still computes on its own tensors."""
    monkeypatch.delenv("FLASHINFER_MOE_SELECT_ON_CALL_INPUTS", raising=False)
    num_tokens, num_experts, top_k = 6, 256, 8
    # Two candidates engage the cross-backend timing on real kernels.
    act, weights, config, _ = _make_bf16_packs_and_config(
        num_tokens,
        hidden_size=1024,
        intermediate_size=256,
        num_experts=num_experts,
        top_k=top_k,
        max_tokens=16,
        backend_configs=(TrtllmBf16Config(), TrtllmBf16Config()),
    )
    device = act.hidden_states_q.device
    if mode is RoutingInputMode.FromLogits:
        # GLM-5.2-style routing: DeepSeekV3 scores plus a correction bias.
        config = dataclasses.replace(
            config,
            routing=RoutingConfig(
                num_experts=num_experts,
                top_k=top_k,
                method=RoutingMethodType.DeepSeekV3,
                n_group=1,
                topk_group=1,
                routed_scaling_factor=2.5,
            ),
        )
        bias = (torch.rand(num_experts, device=device) - 0.5) * 0.1

        def logits_pack(logits):
            return MoEActivationPack(
                hidden_states_q=act.hidden_states_q,
                hidden_states_scale=None,
                routing_input_mode=mode,
                routing_logits=logits,
                routing_bias=bias,
            )

        warmup_pack = logits_pack(torch.zeros(num_tokens, num_experts, device=device))
        served_pack = logits_pack(torch.randn(num_tokens, num_experts, device=device))
    else:
        shared = torch.arange(top_k, dtype=torch.int32, device=device)
        warmup_pack = dataclasses.replace(
            act, topk_ids=shared.expand(num_tokens, top_k).contiguous()
        )
        served_pack = act

    timed = []
    for caller in (warmup_pack, served_pack):
        layer = MoELayer(config)
        assert len(layer.runners) == 2
        select = layer._select_winner
        monkeypatch.setattr(
            layer,
            "_select_winner",
            lambda pack, packed_weights, runners, _select=select: timed.append(pack)
            or _select(pack, packed_weights, runners),
        )
        out = layer(caller, weights)
        runner, tactic = next(iter(layer._winners.values()))
        inputs = runner.pack_inputs(caller, weights)
        expected = runner.forward(
            inputs, tactic=tactic, **runner.launch_kwargs_for(inputs)
        )
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    from_warmup, from_served = timed
    assert from_warmup is not warmup_pack and from_served is not served_pack
    for name in ("hidden_states_q", "routing_logits", "topk_ids", "topk_weights"):
        a, b = getattr(from_warmup, name), getattr(from_served, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert torch.equal(a, b), name
    if mode is RoutingInputMode.FromLogits:
        assert from_warmup.routing_bias is bias
        scores = torch.sigmoid(from_warmup.routing_logits.float()) + bias
        experts = torch.topk(scores, top_k, dim=-1).indices
    else:
        experts = from_warmup.topk_ids
    # The warm-up batch routes to top_k=8 experts; the timed pack spreads.
    assert experts.unique().numel() >= 32


@sm100_required
def test_layer_selects_before_capture_and_replays_the_winner(monkeypatch):
    """The eager call selects; capturing the same bucket neither selects nor
    synthesizes inputs, the replay matches eager, and ``warmup()`` refuses to
    run inside a capture."""
    from flashinfer.fused_moe import layer as moe_layer_module

    act, weights, config, _ = _make_bf16_packs_and_config(
        6,
        hidden_size=1024,
        intermediate_size=256,
        num_experts=32,
        top_k=4,
        max_tokens=16,
        backend_configs=(TrtllmBf16Config(), TrtllmBf16Config()),
    )
    layer = MoELayer(config)
    eager = layer(act, weights).clone()

    def fail(*args, **kwargs):
        raise AssertionError("MoELayer selected inside a CUDA-graph capture")

    monkeypatch.setattr(layer, "_select_winner", fail)
    monkeypatch.setattr(moe_layer_module, "representative_pack", fail)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(act, weights)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, eager, rtol=1e-2, atol=1e-2)

    with (
        pytest.raises(RuntimeError, match="before capturing"),
        torch.cuda.graph(torch.cuda.CUDAGraph()),
    ):
        layer.warmup(act, weights)


# ---------------------------------------------------------------------------
# 4. BF16 conformance (trtllm_bf16_routed)
# ---------------------------------------------------------------------------
# Pre-routed BF16 through the unified MoELayer. Every assertion here compares
# against an independent fp32 dense reference — deliberately NOT against the
# same kernel driven another way (e.g. EP vs non-EP), which would let a
# numerical bug cancel out.

# Starting point from tests/moe_ep/test_moe_ep_compute_correctness.py: weights at
# ~1/sqrt(fan_in) keep activations O(1), so the fp32-reference vs bf16-kernel gap
# is precision-bound, not scale-bound.  Recalibrate on SM100 if a kernel change
# legitimately shifts the floor.
BF16_RTOL = 3e-2
BF16_ATOL = 3e-2


def _bf16_dense_reference(
    x,
    w1,
    w2,
    selected_experts,
    final_scales,
    intermediate_size,
    expert_offset=0,
    *,
    narrow_routing_weights=True,
):
    """fp32 dense MoE authority for the bf16 path.

    trtllm-gen gated-activation convention (same as the dense reference in
    trtllm_gen_fused_moe_utils.py): with ``a = x @ w1.T`` of shape [T, 2I],
    ``x1 = a[:, :I]`` is the linear half, ``x2 = a[:, I:]`` the gate, and the
    SwiGLU output is ``silu(x2) * x1``.  ``w1``/``w2`` hold only this rank's
    LOCAL experts; a token routed to global id ``g`` uses local weight
    ``g - expert_offset``.
    """
    if narrow_routing_weights:
        final_scales = final_scales.to(torch.bfloat16)
    final_scales = final_scales.float()
    x32 = x.float()
    out = torch.zeros_like(x32)
    for local_e in range(w1.shape[0]):
        mask = selected_experts == local_e + expert_offset
        if not mask.any():
            continue
        tok, nth = torch.where(mask)
        a = x32[tok] @ w1[local_e].float().t()
        inter = F.silu(a[:, intermediate_size:]) * a[:, :intermediate_size]
        inter = inter.to(torch.bfloat16).float()  # gemm1 output is stored bf16
        expert_out = (inter @ w2[local_e].float().t()).to(torch.bfloat16).float()
        out[tok] += final_scales[tok, nth, None].float() * expert_out
    return out


def _make_bf16_packs_and_config(
    num_tokens: int,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    local_num_experts: int | None = None,
    local_expert_offset: int = 0,
    max_tokens: int | None = None,
    seed: int = 42,
    routing_input_mode: RoutingInputMode = RoutingInputMode.PackedPrecomputed,
    routing_weights_dtype: torch.dtype = torch.float32,
    gate_up_scale: tuple[float, float] | None = None,
    backend_configs: tuple = (TrtllmBf16Config(),),
):
    """Build (act_pack, weight_pack, config, tensors_dict) for the bf16 path.

    Mirrors ``_make_packs_and_config`` but with raw bf16 activations — no
    quantization and no scale tensors (the runner reads ``hidden_states_q``
    directly and ignores ``hidden_states_scale``).  ``tensors_dict`` holds the
    UNSHUFFLED weights for ``_bf16_dense_reference``.  ``gate_up_scale``
    multiplies the canonical ``[up, gate]`` halves of ``w1`` so a swapped
    reading is numerically distinguishable.  One native view is prepared per
    entry of ``backend_configs``.
    """
    local_num_experts = local_num_experts or num_experts
    max_tokens = max_tokens or max(num_tokens, 8192)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(seed)

    x = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
    w1 = (
        torch.randn(
            local_num_experts,
            2 * intermediate_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / hidden_size**0.5
    )
    if gate_up_scale is not None:
        up, gate = w1.chunk(2, dim=1)
        w1 = torch.cat((up * gate_up_scale[0], gate * gate_up_scale[1]), dim=1)
    w2 = (
        torch.randn(
            local_num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / intermediate_size**0.5
    )

    # Distinct top-k global expert ids per token, drawn from this rank's local
    # shard [offset, offset + local_num_experts).
    logits = torch.rand(num_tokens, local_num_experts, device=device)
    selected_experts = (
        torch.topk(logits, top_k, dim=-1).indices + local_expert_offset
    ).to(torch.int32)
    final_scales = torch.rand(num_tokens, top_k, device=device)
    final_scales = final_scales / final_scales.sum(-1, keepdim=True)
    if routing_input_mode is RoutingInputMode.PackedPrecomputed:
        # Packed IDs truncate weights to BF16 bits, so the reference must see
        # the same values. Unpacked FP32 routing intentionally preserves the
        # full caller-provided precision.
        final_scales = final_scales.to(torch.bfloat16).float()

    act_pack = MoEActivationPack(
        hidden_states_q=x,  # raw bf16 on this path
        hidden_states_scale=None,  # unused by trtllm_bf16_routed
        topk_ids=selected_experts,
        topk_weights=final_scales.to(routing_weights_dtype),
        routing_input_mode=routing_input_mode,
    )

    weight_pack = MoEWeightPack()
    for backend_cfg in backend_configs:
        weight_pack.prepare_for(
            _BACKEND_RUNNERS[type(backend_cfg)].backend_key,
            type(backend_cfg).prepare_weights(
                w1,
                w2,
                num_local_experts=local_num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                device=device,
            ),
        )

    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(
            intermediate_size=intermediate_size,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
        ),
        activation=SwiGLU(),
        backend=BackendOptions(candidates=backend_configs),
        execution=ExecutionConfig(tune_max_num_tokens=max_tokens),
    )
    return act_pack, weight_pack, config, {"x": x, "w1": w1, "w2": w2}


@sm100_required
def test_trtllm_interleaved_real_packs_keep_their_launch_state():
    """A real later pack must not replace the kwargs paired with an earlier call."""

    class RecordingInner:
        def __init__(self):
            self.gemm1_weights = []

        def forward(self, inputs, **kwargs):
            self.gemm1_weights.append(kwargs["gemm1_weights"])
            return inputs[0]

    first_act, first_weights, config, _ = _make_bf16_packs_and_config(
        4,
        hidden_size=256,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        max_tokens=8,
        seed=1,
    )
    second_act, second_weights, _, _ = _make_bf16_packs_and_config(
        4,
        hidden_size=256,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        max_tokens=8,
        seed=2,
    )
    runner = _build_direct_runner(
        TrtllmBf16RoutedRunner, config, first_act.hidden_states_q.device
    )

    first = runner.pack_inputs(first_act, first_weights)
    second = runner.pack_inputs(second_act, second_weights)
    first_gemm1 = first_weights.get_view(runner.backend_key)["gemm1_weights"]
    second_gemm1 = second_weights.get_view(runner.backend_key)["gemm1_weights"]

    assert_trtllm_packed_call_contract(runner, first)
    assert_trtllm_packed_call_contract(runner, second)
    assert first.launch_state.static_kwargs["gemm1_weights"] is first_gemm1
    assert second.launch_state.static_kwargs["gemm1_weights"] is second_gemm1
    assert first.tuning_config is not second.tuning_config

    recording_inner = RecordingInner()
    runner._inner = recording_inner
    runner.forward(first)
    runner.forward(second)
    runner.forward(first)

    assert len(recording_inner.gemm1_weights) == 3
    assert recording_inner.gemm1_weights[0] is first_gemm1
    assert recording_inner.gemm1_weights[1] is second_gemm1
    assert recording_inner.gemm1_weights[2] is first_gemm1
    assert isinstance(hash(first.launch_state), int)
    with pytest.raises(TypeError):
        first.launch_state.static_kwargs["gemm1_weights"] = second_gemm1


@sm100_required
def test_trtllm_dual_stream_packed_calls_match_reference():
    """One runner may launch distinct packed calls concurrently on two streams."""
    cases = [
        _make_bf16_packs_and_config(
            64,
            hidden_size=256,
            intermediate_size=256,
            num_experts=4,
            top_k=2,
            max_tokens=64,
            seed=seed,
        )
        for seed in (1, 2)
    ]
    runner = _build_direct_runner(
        TrtllmBf16RoutedRunner,
        cases[0][2],
        cases[0][0].hidden_states_q.device,
    )
    packed_calls = [
        runner.pack_inputs(act_pack, weight_pack)
        for act_pack, weight_pack, _, _ in cases
    ]
    references = [
        _bf16_dense_reference(
            tensors["x"],
            tensors["w1"],
            tensors["w2"],
            act_pack.topk_ids,
            act_pack.topk_weights,
            intermediate_size=256,
        )
        for act_pack, _, _, tensors in cases
    ]

    producer = torch.cuda.current_stream()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    gate_stream = torch.cuda.Stream()
    launch_gate = torch.cuda.Event()
    with torch.cuda.stream(gate_stream):
        gate_stream.wait_stream(producer)
        torch.cuda._sleep(1_000_000)
        launch_gate.record()
    for stream in streams:
        stream.wait_stream(producer)
        stream.wait_event(launch_gate)

    for _ in range(16):
        for stream, packed in zip(streams, packed_calls, strict=True):
            with torch.cuda.stream(stream):
                runner.forward(packed, tactic=-1)
    for stream in streams:
        stream.synchronize()

    for packed, reference in zip(packed_calls, references, strict=True):
        torch.testing.assert_close(
            packed[0].float(),
            reference,
            rtol=BF16_RTOL,
            atol=BF16_ATOL,
        )


# ---------------------------------------------------------------------------
# 5. Variant-parametrized conformance + packing contract
# ---------------------------------------------------------------------------
# One VariantSpec per executable MMA pair drives the shared GPU test
# bodies below; the variant shows up in the test id (e.g. ``[nvfp4-128]``).
# Adding a variant (FP8, MxInt4, ...) = register one spec.  ``check``
# deliberately preserves each variant's assertion semantics (percent-within
# for NVFP4's quantization noise, hard rtol/atol for BF16).


def _nvfp4_make(
    num_tokens, *, max_tokens=None, local_num_experts=None, local_expert_offset=0
):
    assert local_expert_offset == 0, "NVFP4 pack builder has no offset support yet"
    return _make_packs_and_config(
        num_tokens,
        max_tokens=max_tokens,
        local_num_experts=local_num_experts,
        **SMALL,
    )


def _nvfp4_ref(act_pack, tensors, expert_offset=0):
    assert expert_offset == 0
    return _compute_ref(act_pack, tensors, SMALL)


def _nvfp4_check(out, ref, label):
    passed, pct, atol = check_accuracy(out, ref)
    assert passed, (
        f"{label}: {pct * 100:.2f}% within tolerance (atol={atol:.4f}) vs reference"
    )


def _bf16_make(
    num_tokens, *, max_tokens=None, local_num_experts=None, local_expert_offset=0
):
    return _make_bf16_packs_and_config(
        num_tokens,
        max_tokens=max_tokens,
        local_num_experts=local_num_experts,
        local_expert_offset=local_expert_offset,
        **SMALL,
    )


def _bf16_ref(act_pack, tensors, expert_offset=0):
    return _bf16_dense_reference(
        tensors["x"],
        tensors["w1"],
        tensors["w2"],
        act_pack.topk_ids,
        act_pack.topk_weights,
        tensors["w2"].shape[-1],  # intermediate_size, derived not hardcoded
        expert_offset=expert_offset,
        narrow_routing_weights=(
            act_pack.routing_input_mode is not RoutingInputMode.UnpackedPrecomputed
        ),
    )


def _bf16_check(out, ref, label):
    torch.testing.assert_close(out.float(), ref, rtol=BF16_RTOL, atol=BF16_ATOL)


@sm100_required
def test_bf16_gate_up_row_order_is_up_then_gate():
    """TRT-LLM and CUTLASS BF16 read canonical gated ``w1`` rows as ``[up, gate]``.

    Random weights let a backend and a reference that share the same swapped
    reading agree; scaling the halves apart makes ``[gate, up]`` fail loudly.
    """
    arch = get_compute_capability(torch.device("cuda"))
    arch = arch[0] * 10 + arch[1]
    configs = tuple(
        cfg for cfg in (TrtllmBf16Config(), CutlassBf16Config()) if cfg.supported(arch)
    )
    act, weights, config, tensors = _make_bf16_packs_and_config(
        256,
        max_tokens=256,
        gate_up_scale=(0.25, 4.0),
        backend_configs=configs,
        **SMALL,
    )
    ref = _bf16_ref(act, tensors)
    swapped_w1 = torch.cat(tensors["w1"].chunk(2, dim=1)[::-1], dim=1)
    swapped_ref = _bf16_ref(act, {**tensors, "w1": swapped_w1})
    assert not torch.allclose(ref, swapped_ref, rtol=BF16_RTOL, atol=BF16_ATOL), (
        "fixture cannot distinguish [up, gate] from [gate, up]"
    )

    layer = MoELayer(config)
    assert {r.backend_key for r in layer.runners} == {
        _BACKEND_RUNNERS[type(cfg)].backend_key for cfg in configs
    }
    for runner in layer.runners:
        out = runner.forward(runner.pack_inputs(act, weights), tactic=-1)
        _bf16_check(out, ref, runner.backend_key)


@sm100_required
@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
def test_bf16_unpacked_routing_forwards_inputs_and_matches_reference(weights_dtype):
    from flashinfer.fused_moe.core import MoeRunnerInputs

    act, weights, config, tensors = _make_bf16_packs_and_config(
        64,
        hidden_size=256,
        intermediate_size=256,
        num_experts=8,
        top_k=2,
        local_num_experts=4,
        local_expert_offset=4,
        max_tokens=64,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        routing_weights_dtype=weights_dtype,
    )
    ids = act.topk_ids
    route_weights = act.topk_weights
    reference = _bf16_ref(act, tensors, expert_offset=4)
    runner = _build_direct_runner(
        TrtllmBf16RoutedRunner, config, act.hidden_states_q.device
    )
    inputs = runner.pack_inputs(act, weights)
    moe_inputs = MoeRunnerInputs.from_list(inputs)

    assert moe_inputs.topk_ids is ids
    assert moe_inputs.expert_weights is route_weights
    assert (
        inputs.launch_state.static_kwargs["routing_input_mode"]
        is RoutingInputMode.UnpackedPrecomputed
    )
    _bf16_check(runner.forward(inputs, tactic=-1), reference, "bf16 direct")
    _bf16_check(MoELayer(config)(act, weights), reference, "bf16 layer")


@dataclasses.dataclass(frozen=True)
class VariantSpec:
    """Everything the shared conformance bodies need for one MMA pair."""

    id: str
    backend_keys: tuple  # runner backend_key strings to exercise directly
    make: Callable  # (num_tokens, *, max_tokens, local_num_experts, local_expert_offset) -> (act, wp, config, tensors)
    reference: Callable  # (act_pack, tensors, expert_offset=0) -> fp32 [T, H]
    check: Callable  # (out, ref, label) -> asserts
    supports_runtime_offset: bool


_VARIANT_SPECS = (
    VariantSpec(
        id="nvfp4",
        backend_keys=("cute_dsl", "trtllm_fp4_routed"),
        make=_nvfp4_make,
        reference=_nvfp4_ref,
        check=_nvfp4_check,
        supports_runtime_offset=False,
    ),
    VariantSpec(
        id="bf16",
        backend_keys=("trtllm_bf16_routed",),
        make=_bf16_make,
        reference=_bf16_ref,
        check=_bf16_check,
        supports_runtime_offset=True,
    ),
)

_variant_params = pytest.mark.parametrize(
    "spec", _VARIANT_SPECS, ids=[s.id for s in _VARIANT_SPECS]
)


@sm100_required
@_variant_params
class TestUnifiedMoEConformance:
    """Every wired backend vs an independent reference, per variant.

    Catches a semantically wrong weight view or pack translation even when
    all backends agree with each other.
    """

    @pytest.mark.parametrize("num_tokens", [128, 512])
    def test_layer_output_matches_reference(self, spec, num_tokens):
        """MoELayer end-to-end output matches the variant's reference."""
        act_pack, weight_pack, config, tensors = spec.make(
            num_tokens, max_tokens=num_tokens
        )
        with autotune(True):
            layer = MoELayer(config)
            out = layer(act_pack, weight_pack)
        spec.check(out, spec.reference(act_pack, tensors), f"{spec.id} MoELayer")

    def test_each_backend_matches_reference(self, spec):
        """Each backend, driven directly (pack_inputs + forward), matches the
        same reference."""
        act_pack, weight_pack, config, tensors = spec.make(256, max_tokens=256)
        layer = MoELayer(config)
        ref = spec.reference(act_pack, tensors)
        checked = 0
        for backend_key in spec.backend_keys:
            runner = next(
                (r for r in layer.runners if r.backend_key == backend_key), None
            )
            if runner is None:
                # Backend not instantiable on this device/stack (e.g. the
                # installed CuTe DSL cannot target this arch) — MoELayer
                # already dropped it from the candidate list.
                continue
            out = runner.forward(runner.pack_inputs(act_pack, weight_pack), tactic=-1)
            spec.check(out, ref, backend_key)
            checked += 1
        if checked == 0:
            pytest.skip(
                f"none of {spec.backend_keys} is available on this device/stack"
            )

    def test_runner_with_local_expert_offset(self, spec):
        """Nonzero local shard offset through the real kernel: global ids in
        the pack + separately-passed offset must produce the local-shard MoE
        output."""
        if not spec.supports_runtime_offset:
            pytest.skip(f"{spec.id} pack builder has no local_expert_offset support")
        offset = 16
        act_pack, weight_pack, config, tensors = spec.make(
            256, max_tokens=256, local_num_experts=16, local_expert_offset=offset
        )
        layer = MoELayer(config)
        runner = next(r for r in layer.runners if r.backend_key == spec.backend_keys[0])
        inputs = runner.pack_inputs(act_pack, weight_pack)
        # The output buffer is new_empty(); zero it so the all-zero check below
        # reads what the kernel wrote, not uninitialized memory.
        inputs[0].zero_()
        out = runner.forward(inputs, tactic=-1)
        assert out.float().abs().max().item() > 0, (
            "all-zero output — the kernel treated every routed expert as "
            "non-local (offset handling broken)"
        )
        spec.check(
            out,
            spec.reference(act_pack, tensors, expert_offset=offset),
            f"{spec.id} offset={offset}",
        )

    def test_graph_capture_replay(self, spec):
        """CUDA-graph-captured replay matches eager output."""
        num_tokens = 256
        act_pack, weight_pack, config, _ = spec.make(num_tokens, max_tokens=num_tokens)

        # Warm up: populate autotune cache + stabilize allocator
        with autotune(True):
            layer = MoELayer(config)
            for _ in range(3):
                _ = layer(act_pack, weight_pack)
        for _ in range(3):
            _ = layer(act_pack, weight_pack)

        eager_out = layer(act_pack, weight_pack).clone()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = layer(act_pack, weight_pack)

        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()

        spec.check(captured, eager_out.float(), f"{spec.id} graph replay")


def _fp4_dummy_hidden(num_tokens, hidden_size, device):
    return (
        torch.zeros(num_tokens, hidden_size // 2, dtype=torch.uint8, device=device),
        torch.zeros(
            num_tokens, hidden_size // 16, dtype=torch.uint8, device=device
        ).view(torch.float8_e4m3fn),
    )


def _fp4_dummy_weight_view(num_experts, hidden_size, intermediate_size, device):
    """Shape-valid FP4 placeholders for packing-only tests (never launched)."""
    return {
        "gemm1_weights": torch.empty(
            num_experts,
            2 * intermediate_size,
            hidden_size // 2,
            dtype=torch.uint8,
            device=device,
        ),
        "gemm1_weights_scale": torch.empty(
            num_experts,
            2 * intermediate_size,
            hidden_size // 16,
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        "gemm1_alpha": torch.empty(num_experts, dtype=torch.float32, device=device),
        "gemm2_weights": torch.empty(
            num_experts,
            hidden_size,
            intermediate_size // 2,
            dtype=torch.uint8,
            device=device,
        ),
        "gemm2_weights_scale": torch.empty(
            num_experts,
            hidden_size,
            intermediate_size // 16,
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
    }


def _bf16_dummy_hidden(num_tokens, hidden_size, device):
    return (
        torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device=device),
        None,
    )


@dataclasses.dataclass(frozen=True)
class PackingSpec:
    """Per-runner inputs for the packed-topk-id contract test."""

    id: str
    runner_cls: type
    quant: QuantConfig
    view_keys: tuple  # weight-view keys the runner's pack_inputs requires
    make_hidden: Callable  # (num_tokens, hidden_size, device) -> (q, scale)


_PACKING_SPECS = (
    PackingSpec(
        id="fp4",
        runner_cls=TrtllmFp4RoutedRunner,
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        view_keys=(
            "gemm1_weights",
            "gemm1_weights_scale",
            "gemm1_alpha",
            "gemm2_weights",
            "gemm2_weights_scale",
        ),
        make_hidden=_fp4_dummy_hidden,
    ),
    PackingSpec(
        id="bf16",
        runner_cls=TrtllmBf16RoutedRunner,
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        view_keys=("gemm1_weights", "gemm2_weights"),
        make_hidden=_bf16_dummy_hidden,
    ),
)


@sm100_required
@pytest.mark.parametrize(
    ("mutation", "match"),
    (
        (lambda t: t.to(torch.float16), "must be float32"),
        (lambda t: t[:1], "shape"),
        (lambda t: t.cpu(), "expected"),
    ),
    ids=("dtype", "shape", "device"),
)
def test_bf16_runner_rejects_malformed_activation_override(mutation, match):
    """Verify BF16 ``pack_inputs`` validates activation override metadata.

    Presence checks alone let an invalid dtype, shape, or device reach the FFI
    boundary. Testing through the runner also pins the helper wiring and the
    expert count used for validation.
    """
    act_pack, weight_pack, config, _ = _make_bf16_packs_and_config(
        8, hidden_size=128, intermediate_size=256, num_experts=4, top_k=2
    )
    view = weight_pack.get_view("trtllm_bf16_routed")
    view["gemm1_alpha"] = mutation(
        torch.ones(4, dtype=torch.float32, device=act_pack.hidden_states_q.device)
    )

    layer = MoELayer(config)
    runner = layer.runners[0]
    with pytest.raises((ValueError, TypeError), match=match):
        runner.pack_inputs(act_pack, weight_pack)


@sm100_required
@pytest.mark.parametrize("spec", _PACKING_SPECS, ids=[s.id for s in _PACKING_SPECS])
class TestTrtllmRoutedPackingContract:
    """TRTLLM routed packing must keep GLOBAL expert ids.

    The packed int32 top-k id is ``(GLOBAL expert_id << 16) | bf16(weight)``;
    the kernel maps ids onto its local shard via the separately passed
    ``local_expert_offset``.  Pre-subtracting the offset yields ids the kernel
    treats as non-local and silently skips → zero output on offset>0 ranks
    (gh #3547).
    """

    @pytest.mark.parametrize("local_expert_offset", [0, 32, 96])
    def test_pack_inputs_keeps_global_ids(self, spec, local_expert_offset):
        device = torch.device("cuda", torch.cuda.current_device())
        num_experts = 128
        local_num_experts = 32
        top_k = 4
        num_tokens = 16
        hidden_size = 256

        config = MoEConfig(
            routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
            quant=spec.quant,
            experts=ExpertConfig(
                intermediate_size=512,
                local_expert_offset=local_expert_offset,
                local_num_experts=local_num_experts,
            ),
        )
        runner = _build_direct_runner(spec.runner_cls, config, device)

        # Global expert ids drawn from this rank's local shard.
        selected_experts = (
            torch.randint(0, local_num_experts, (num_tokens, top_k), device=device).to(
                torch.int32
            )
            + local_expert_offset
        )
        final_scales = torch.rand(num_tokens, top_k, device=device)
        # One negative weight: its bf16 sign bit makes the int16->int32 widen
        # sign-extend, so a dropped `& 0xFFFF` mask corrupts the id field and
        # fails the assertions below (all-positive scales mask that regression).
        final_scales[0, 0] = -final_scales[0, 0]
        hidden_q, hidden_scale = spec.make_hidden(num_tokens, hidden_size, device)
        act_pack = MoEActivationPack(
            hidden_states_q=hidden_q,
            hidden_states_scale=hidden_scale,
            topk_ids=selected_experts,
            topk_weights=final_scales,
        )

        # No kernel launches, but runners still validate their backend-native
        # weight contracts before exposing the packed routing buffers.
        if spec.quant.pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            weight_view = _fp4_dummy_weight_view(
                local_num_experts,
                hidden_size,
                config.experts.intermediate_size,
                device,
            )
        else:
            weight_view = {k: torch.empty(0, device=device) for k in spec.view_keys}
        weight_pack = MoEWeightPack()
        weight_pack.prepare_for(runner.backend_key, weight_view)

        from flashinfer.fused_moe.core import MoeRunnerInputs

        inputs = runner.pack_inputs(act_pack, weight_pack)
        assert_trtllm_packed_call_contract(runner, inputs)
        topk_ids = MoeRunnerInputs.from_list(inputs).topk_ids

        # Upper 16 bits hold the GLOBAL expert id — NOT offset-shifted.
        decoded_ids = topk_ids >> 16
        assert torch.equal(decoded_ids, selected_experts), (
            f"{spec.id} offset={local_expert_offset}: packed ids {decoded_ids} != "
            f"global ids {selected_experts} — pre-subtracting the offset makes "
            f"the kernel skip these experts as non-local"
        )
        # Low 16 bits hold the bf16 gate-weight bits.
        expected_bits = (
            final_scales.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        )
        assert torch.equal(topk_ids & 0xFFFF, expected_bits)
        # The offset travels to the kernel as a separate argument.
        assert (
            inputs.launch_state.static_kwargs["local_expert_offset"]
            == local_expert_offset
        )


_DEFAULT_4OVER6_RECIPE = NVFP44Over6Config()


@contextlib.contextmanager
def _nvfp4_4over6_env(on: bool, recipe: NVFP44Over6Config = _DEFAULT_4OVER6_RECIPE):
    """Pin every FLASHINFER_NVFP4_4OVER6* variable to ``recipe``.

    The two legs of a config-equals-env check then differ only in the on/off
    switch, and ``recipe`` names exactly what the "on" leg reads from the
    environment.
    """
    values = {
        "FLASHINFER_NVFP4_4OVER6": "1" if on else "0",
        "FLASHINFER_NVFP4_4OVER6_ERR_MODE": str(recipe.err_mode.name),
        "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH": "1"
        if recipe.err_use_fast_math
        else "0",
        "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256": "1" if recipe.e4m3_max == 256 else "0",
    }
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _per_token_recipe_outputs(runner_cls, device, recipe=_DEFAULT_4OVER6_RECIPE):
    """Run ``runner_cls`` on one per-token NVFP4 problem under each recipe source.

    Returns ``(env_on, env_off, pinned_under_env_off, none_under_env_on)``:
    the unset default with ``recipe`` on and off in the environment, then
    ``recipe`` pinned with the environment off and ``None`` with it on.
    Inputs and weights are built once, so the legs differ only in the GEMM2
    input requantization that reads the recipe.
    """
    num_tokens, hidden_size, intermediate_size = 64, 1024, 512
    num_experts, top_k = 8, 2
    with _nvfp4_4over6_env(True):
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            use_per_token_activation=True,
            use_nontrivial_alphas=False,
        )
        prepared_weights = TrtllmFp4Config.prepare_weights(
            tensors["w1_weight_bf16"],
            tensors["w2_weight_bf16"],
            num_local_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=SwiGLU(),
            device=device,
        )
    act_pack = MoEActivationPack(
        hidden_states_q=tensors["x"],
        hidden_states_scale=tensors["x_sf"].squeeze(-1),
        topk_ids=tensors["token_selected_experts"],
        topk_weights=tensors["token_final_scales"].to(torch.bfloat16),
        per_token_scale=tensors["x_per_token_scale"],
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )

    def run(nvfp4_4over6):
        config = MoEConfig(
            routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                per_token_scale=True,
                nvfp4_4over6=nvfp4_4over6,
            ),
            experts=ExpertConfig(
                intermediate_size=intermediate_size,
                local_num_experts=num_experts,
            ),
            activation=SwiGLU(),
        )
        runner = _build_direct_runner(runner_cls, config, device)
        weight_pack = MoEWeightPack()
        weight_pack.prepare_for(runner.backend_key, prepared_weights)
        out = runner.forward(runner.pack_inputs(act_pack, weight_pack), tactic=-1)
        torch.cuda.synchronize()
        return out.clone()

    with _nvfp4_4over6_env(True, recipe):
        env_on = run(_UNSET)
        none_under_env_on = run(None)
    with _nvfp4_4over6_env(False):
        env_off = run(_UNSET)
        pinned_under_env_off = run(recipe)
    return env_on, env_off, pinned_under_env_off, none_under_env_on


def _assert_recipe_matches_env(
    env_on, env_off, pinned_under_env_off, none_under_env_on
):
    # The recipe must change the output, or the equalities below are vacuous.
    assert not torch.equal(env_on, env_off)
    assert torch.equal(pinned_under_env_off, env_on)
    assert torch.equal(none_under_env_on, env_off)


@sm100_required
class TestTrtllmFp4UnpackedContract:
    @pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
    def test_pack_inputs_forwards_separate_routing_tensors(self, weights_dtype):
        from flashinfer.fused_moe.core import MoeRunnerInputs, RoutingInputMode

        device = torch.device("cuda", torch.cuda.current_device())
        num_tokens, hidden_size, top_k = 16, 256, 4
        config = MoEConfig(
            routing=RoutingConfig(num_experts=128, top_k=top_k),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(
                intermediate_size=512,
                local_expert_offset=32,
                local_num_experts=32,
            ),
        )
        runner = _build_direct_runner(TrtllmFp4RoutedRunner, config, device)
        ids = torch.randint(
            32, 64, (num_tokens, top_k), dtype=torch.int32, device=device
        )
        weights = torch.rand(num_tokens, top_k, dtype=weights_dtype, device=device)
        act_pack = MoEActivationPack(
            hidden_states_q=torch.zeros(
                num_tokens, hidden_size // 2, dtype=torch.uint8, device=device
            ),
            hidden_states_scale=torch.zeros(
                num_tokens, hidden_size // 16, dtype=torch.uint8, device=device
            ).view(torch.float8_e4m3fn),
            topk_ids=ids,
            topk_weights=weights,
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )
        weight_pack = MoEWeightPack()
        weight_pack.prepare_for(
            runner.backend_key,
            _fp4_dummy_weight_view(
                config.experts.local_num_experts,
                hidden_size,
                config.experts.intermediate_size,
                device,
            ),
        )

        inputs = runner.pack_inputs(act_pack, weight_pack)
        moe_inputs = MoeRunnerInputs.from_list(inputs)
        assert moe_inputs.topk_ids is ids
        assert moe_inputs.expert_weights is weights
        assert (
            inputs.launch_state.static_kwargs["routing_input_mode"]
            == RoutingInputMode.UnpackedPrecomputed
        )
        assert inputs.launch_state.static_kwargs["local_expert_offset"] == 32

    @pytest.mark.parametrize(
        "activation",
        [
            pytest.param(SwiGLU(), id="swiglu"),
            pytest.param(SwiGLUStep(), id="swiglu-step"),
            pytest.param(SwiGLUStep(limit=16.0), id="swiglu-step-16"),
            pytest.param(SwiGLUStep(limit=0.25), id="swiglu-step-025"),
            pytest.param(ReLU2(), id="relu2"),
        ],
    )
    @pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
    def test_cuda_graph_replay_matches_eager(self, weights_dtype, activation):
        device = torch.device("cuda", torch.cuda.current_device())
        num_tokens, hidden_size, intermediate_size = 16, 1024, 512
        num_experts, top_k = 8, 2
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            gated=activation.is_gated,
            use_per_token_activation=True,
            use_nontrivial_alphas=False,
        )
        if isinstance(activation, SwiGLUStep):
            # Exercise clipping while keeping identical quantized payloads.
            tensors["x_per_token_scale"] *= 64.0
            tensors["x_ref"] *= 64.0
        config = MoEConfig(
            routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                per_token_scale=True,
            ),
            experts=ExpertConfig(
                intermediate_size=intermediate_size,
                local_num_experts=num_experts,
            ),
            activation=activation,
        )
        runner = _build_direct_runner(TrtllmFp4RoutedRunner, config, device)
        act_pack = MoEActivationPack(
            hidden_states_q=tensors["x"],
            hidden_states_scale=tensors["x_sf"].squeeze(-1),
            topk_ids=tensors["token_selected_experts"],
            topk_weights=tensors["token_final_scales"].to(weights_dtype),
            per_token_scale=tensors["x_per_token_scale"],
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )
        weight_pack = MoEWeightPack()
        prepared_weights = TrtllmFp4Config.prepare_weights(
            tensors["w1_weight_bf16"],
            tensors["w2_weight_bf16"],
            num_local_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )
        if isinstance(activation, SwiGLUStep):
            # Cover physical limits with both global and per-token dequantization.
            # Preparation can share the default scale tensor with FC2.
            for key in ("output1_scale_scalar", "output1_scale_gate_scalar"):
                prepared_weights[key] = torch.full_like(prepared_weights[key], 2.0)
            if "gemm1_clamp_limit" in prepared_weights:
                prepared_weights["gemm1_clamp_limit"] /= 2.0
        weight_pack.prepare_for(
            runner.backend_key,
            prepared_weights,
        )
        inputs = runner.pack_inputs(act_pack, weight_pack)
        for _ in range(3):
            runner.forward(inputs, tactic=-1)
        torch.cuda.synchronize()
        eager = runner.forward(inputs, tactic=-1).clone()

        ones = torch.ones(num_experts, device=device, dtype=torch.float32)
        reference = compute_reference_moe_fp4(
            hidden_states=tensors["x_ref"],
            gemm1_weights=tensors["w1_weight_bf16"],
            gemm2_weights=tensors["w2_weight_bf16"],
            gemm1_alpha=ones * 2.0 if isinstance(activation, SwiGLUStep) else ones,
            gemm2_alpha=ones,
            token_selected_experts=act_pack.topk_ids,
            token_final_scales=act_pack.topk_weights,
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            use_per_token_activation=True,
            activation_type=activation.type,
            swiglu_limit=activation.limit
            if isinstance(activation, SwiGLUStep)
            else None,
        )
        passed, pct, atol = check_accuracy(eager, reference)
        assert passed, (
            f"{activation.type.name}: only {pct * 100:.2f}% values within "
            f"tolerance (atol={atol:.4f})"
        )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = runner.forward(inputs, tactic=-1)
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(captured, eager)

    @pytest.mark.parametrize(
        "recipe",
        [
            pytest.param(NVFP44Over6Config(), id="e4m3_max448"),
            pytest.param(NVFP44Over6Config(e4m3_max=256), id="e4m3_max256"),
        ],
    )
    def test_pinned_recipe_matches_env(self, recipe):
        """QuantConfig.nvfp4_4over6 reaches MoERunnerArgs.nvfp4_4over6_code.

        A pinned recipe must select, bit for bit, the per-token GEMM2-input
        requantization the environment selects, and ``None`` must ignore an
        environment that turns 4over6 on. ``e4m3_max=256`` also moves the
        per-token global scale, not just the candidate search.
        """
        device = torch.device("cuda", torch.cuda.current_device())
        _assert_recipe_matches_env(
            *_per_token_recipe_outputs(TrtllmFp4RoutedRunner, device, recipe)
        )


@sm100_required
class TestTrtllmEPOffset:
    """EP-shard forward regression (gh #3547): an offset>0 run over the same
    local-shard weights must reproduce the offset-0 baseline, not silently
    zero out.  The packed-id bit contract itself is covered per-variant by
    ``TestTrtllmRoutedPackingContract``.
    """

    @pytest.mark.parametrize("local_expert_offset", [32, 96])
    @pytest.mark.parametrize(
        "routing_input_mode",
        [
            RoutingInputMode.PackedPrecomputed,
            RoutingInputMode.UnpackedPrecomputed,
        ],
        ids=["packed", "unpacked"],
    )
    def test_ep_shard_forward_matches_offset_zero(
        self, local_expert_offset, routing_input_mode
    ):
        """Full EP-shard forward equals the identical offset-0 run.

        Same local-shard weights, same tokens, global ids shifted up by the
        shard offset — the output must match the offset-0 baseline.  Before
        the gh #3547 fix the EP run returned bit-exactly zero output.
        """
        device = torch.device("cuda", torch.cuda.current_device())
        num_experts = 128  # global expert count across all EP ranks
        local_num_experts = 32
        top_k = 4
        num_tokens = 64
        hidden_size = 512
        intermediate_size = 512

        # Sample routing within one shard so the same tensors serve both runs.
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=local_num_experts,
            num_local_experts=local_num_experts,
            top_k=top_k,
        )
        weight_pack = MoEWeightPack()
        weight_pack.prepare_for(
            "trtllm_fp4_routed",
            TrtllmFp4Config.prepare_weights(
                tensors["w1_weight_bf16"],
                tensors["w2_weight_bf16"],
                num_local_experts=local_num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                device=device,
            ),
        )

        def run(offset: int) -> torch.Tensor:
            config = MoEConfig(
                routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
                quant=QuantConfig(
                    weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4
                ),
                experts=ExpertConfig(
                    intermediate_size=intermediate_size,
                    local_expert_offset=offset,
                    local_num_experts=local_num_experts,
                ),
            )
            act_pack = MoEActivationPack(
                hidden_states_q=tensors["x"],
                hidden_states_scale=tensors["x_sf"].squeeze(-1),
                topk_ids=tensors["token_selected_experts"] + offset,
                topk_weights=(
                    tensors["token_final_scales"].to(torch.bfloat16)
                    if routing_input_mode == RoutingInputMode.UnpackedPrecomputed
                    else tensors["token_final_scales"]
                ),
                routing_input_mode=routing_input_mode,
            )
            runner = _build_direct_runner(TrtllmFp4RoutedRunner, config, device)
            inputs = runner.pack_inputs(act_pack, weight_pack)
            return runner.forward(inputs, tactic=-1).clone()

        baseline = run(0)
        ep_out = run(local_expert_offset)

        # gh #3547 symptom: the EP-shard output was bit-exactly zero.
        assert not bool((ep_out == 0).all()), (
            f"offset={local_expert_offset}: EP-shard output is all-zero (gh #3547)"
        )
        passed, pct, atol = check_accuracy(ep_out, baseline)
        assert passed, (
            f"offset={local_expert_offset}: EP-shard output diverges from the "
            f"offset-0 baseline ({pct * 100:.2f}% within tolerance, atol={atol:.4f})"
        )


# ---------------------------------------------------------------------------
# 4. FromLogits packing contract (gh #3595)
# ---------------------------------------------------------------------------


@sm100_required
class TestTrtllmFromLogitsPackingContract:
    """FromLogits buffer allocation must follow the kernel's output contract.

    TRTLLM routing kernels write bf16 expert weights regardless of the logits
    dtype; allocating ``expert_weights`` with ``routing_logits.dtype`` (fp32
    DeepSeekV3 logits) mislabels the kernel-filled buffer, so an unfinalized
    read interprets bf16 bits as fp32 garbage (gh #3595 — same bug previously
    fixed in the canonical ``trtllm_fp4_block_scale_moe`` wrapper).  Packing
    inspection only; no kernel launch.
    """

    @pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
    def test_expert_weights_buffer_is_bf16(self, logits_dtype):
        from flashinfer.fused_moe.core import MoeRunnerInputs, RoutingInputMode

        device = torch.device("cuda", torch.cuda.current_device())
        num_experts, top_k, num_tokens, hidden_size = 128, 4, 16, 256

        config = MoEConfig(
            routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=512),
        )
        runner = _build_direct_runner(TrtllmFp4RoutedRunner, config, device)

        routing_logits = torch.randn(
            num_tokens, num_experts, dtype=logits_dtype, device=device
        )
        act_pack = MoEActivationPack(
            hidden_states_q=torch.zeros(
                num_tokens, hidden_size // 2, dtype=torch.uint8, device=device
            ),
            hidden_states_scale=torch.zeros(
                num_tokens, hidden_size // 16, dtype=torch.uint8, device=device
            ).view(torch.float8_e4m3fn),
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=routing_logits,
        )
        weight_pack = MoEWeightPack()
        weight_pack.prepare_for(
            "trtllm_fp4_routed",
            _fp4_dummy_weight_view(
                num_experts,
                hidden_size,
                config.experts.intermediate_size,
                device,
            ),
        )

        inputs = runner.pack_inputs(act_pack, weight_pack)
        moe_inputs = MoeRunnerInputs.from_list(inputs)

        # Kernel-filled OUTPUT buffers: bf16 weights (gh #3595), int32 ids.
        assert moe_inputs.expert_weights.dtype == torch.bfloat16, (
            f"logits_dtype={logits_dtype}: expert_weights buffer is "
            f"{moe_inputs.expert_weights.dtype}, but the fp4 routing kernel "
            f"writes bf16 — an unfinalized read would mislabel the data"
        )
        assert moe_inputs.expert_weights.shape == (num_tokens, top_k)
        assert moe_inputs.topk_ids.dtype == torch.int32
        # Logits thread through unchanged; mode reaches the kernel kwargs.
        assert moe_inputs.routing_logits is routing_logits
        assert (
            inputs.launch_state.static_kwargs["routing_input_mode"]
            == RoutingInputMode.FromLogits
        )

    def _make_bf16_from_logits_inputs(self, logits_dtype):
        from flashinfer.fused_moe.core import MoeRunnerInputs

        act, weights, config, _ = _make_bf16_packs_and_config(
            16,
            hidden_size=256,
            intermediate_size=512,
            num_experts=8,
            top_k=2,
            max_tokens=16,
        )
        logits = torch.randn(
            16, 8, dtype=logits_dtype, device=act.hidden_states_q.device
        )
        logits_act = MoEActivationPack(
            hidden_states_q=act.hidden_states_q,
            hidden_states_scale=None,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
        )
        runner = _build_direct_runner(TrtllmBf16RoutedRunner, config, logits.device)
        inputs = runner.pack_inputs(logits_act, weights)
        return runner, inputs, MoeRunnerInputs.from_list(inputs), logits

    @pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
    def test_bf16_expert_weights_buffer_is_bf16(self, logits_dtype):
        _runner, inputs, moe_inputs, logits = self._make_bf16_from_logits_inputs(
            logits_dtype
        )
        assert moe_inputs.routing_logits is logits
        assert moe_inputs.topk_ids.dtype == torch.int32
        assert moe_inputs.expert_weights.dtype == torch.bfloat16
        assert (
            inputs.launch_state.static_kwargs["routing_input_mode"]
            == RoutingInputMode.FromLogits
        )

    @pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "routing_method",
        [RoutingMethodType.Default, RoutingMethodType.DeepSeekV3],
        ids=["default", "deepseek-v3"],
    )
    def test_bf16_from_logits_matches_host_reference(
        self, routing_method, logits_dtype
    ):
        from tests.moe.trtllm_gen_fused_moe_utils import noaux_tc_ref

        num_tokens, num_experts, top_k = 16, 8, 2
        intermediate_size = 512
        act, weights, config, tensors = _make_bf16_packs_and_config(
            num_tokens,
            hidden_size=256,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            max_tokens=num_tokens,
        )
        logits = torch.randn(
            num_tokens,
            num_experts,
            dtype=logits_dtype,
            device=act.hidden_states_q.device,
        )
        routing_bias = None
        if routing_method is RoutingMethodType.DeepSeekV3:
            routing_bias = torch.randn(
                num_experts,
                dtype=torch.bfloat16,
                device=logits.device,
            )
            dense_scores = noaux_tc_ref(
                logits.float(),
                routing_bias.float(),
                n_group=4,
                topk_group=2,
                top_k=top_k,
                routed_scaling_factor=1.0,
            )
            topk_weights, topk_ids = torch.topk(dense_scores, top_k, dim=-1)
            routing = RoutingConfig(
                num_experts=num_experts,
                top_k=top_k,
                method=routing_method,
                n_group=4,
                topk_group=2,
                routed_scaling_factor=1.0,
            )
        else:
            topk_weights, topk_ids = torch.topk(
                torch.softmax(logits.float(), dim=-1), top_k, dim=-1
            )
            routing = RoutingConfig(
                num_experts=num_experts,
                top_k=top_k,
                method=routing_method,
            )

        logits_act = MoEActivationPack(
            hidden_states_q=act.hidden_states_q,
            hidden_states_scale=None,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
            routing_bias=routing_bias,
        )
        config = dataclasses.replace(config, routing=routing)
        output = MoELayer(config)(logits_act, weights)
        reference = _bf16_dense_reference(
            tensors["x"],
            tensors["w1"],
            tensors["w2"],
            topk_ids.to(torch.int32),
            topk_weights,
            intermediate_size,
        )
        torch.testing.assert_close(
            output.float(), reference, rtol=BF16_RTOL, atol=BF16_ATOL
        )

    @pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
    def test_bf16_cuda_graph_replay_matches_eager(self, logits_dtype):
        runner, inputs, _, _ = self._make_bf16_from_logits_inputs(logits_dtype)
        for _ in range(3):
            runner.forward(inputs, tactic=-1)
        torch.cuda.synchronize()
        eager = runner.forward(inputs, tactic=-1).clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = runner.forward(inputs, tactic=-1)
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(captured, eager)

    def test_bf16_from_logits_with_local_expert_offset(self):
        act, weights, config, tensors = _make_bf16_packs_and_config(
            16,
            hidden_size=256,
            intermediate_size=512,
            num_experts=8,
            top_k=2,
            local_num_experts=4,
            local_expert_offset=4,
            max_tokens=16,
        )
        logits = torch.full(
            (16, 8), -4.0, dtype=torch.float32, device=act.hidden_states_q.device
        )
        logits[:8, :4] = torch.randn_like(logits[:8, :4]) + 4.0
        logits[8:, 4:] = torch.randn_like(logits[8:, 4:]) + 4.0
        topk_weights, topk_ids = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1)
        logits_act = MoEActivationPack(
            hidden_states_q=act.hidden_states_q,
            hidden_states_scale=None,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
        )
        layer = MoELayer(config, device=act.hidden_states_q.device)
        output = layer(logits_act, weights)
        reference = _bf16_dense_reference(
            tensors["x"],
            tensors["w1"],
            tensors["w2"],
            topk_ids.to(torch.int32),
            topk_weights,
            512,
            expert_offset=4,
        )
        assert torch.count_nonzero(reference)
        torch.testing.assert_close(
            output.float(), reference, rtol=BF16_RTOL, atol=BF16_ATOL
        )


# 6. prepare_trtllm_bf16_weights input contract
# ---------------------------------------------------------------------------
# Validation fires before any CUDA work, so the negative tests are CPU-only.


class TestPrepareTrtllmBf16Weights:
    _E, _I, _H = 2, 64, 128

    def _weights(self, dtype=torch.bfloat16):
        E, I, H = self._E, self._I, self._H
        return (
            torch.randn(E, 2 * I, H).to(dtype),
            torch.randn(E, H, I).to(dtype),
        )

    def _prepare(self, w1, w2, **overrides):
        kwargs = dict(
            num_local_experts=self._E,
            hidden_size=self._H,
            intermediate_size=self._I,
        )
        kwargs.update(overrides)
        return TrtllmBf16Config.prepare_weights(w1, w2, **kwargs)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_rejects_non_bf16_dtype(self, dtype):
        w1, w2 = self._weights(dtype)
        with pytest.raises(ValueError, match="bf16"):
            self._prepare(w1, w2)

    def test_rejects_wrong_shape(self):
        w1, w2 = self._weights()
        with pytest.raises(ValueError, match="shape"):
            self._prepare(w1[:, : self._I], w2)  # missing the gate half of gemm1

    @sm100_required
    def test_normalizes_noncontiguous_and_cpu_inputs(self):
        """Non-contiguous and CPU-resident inputs yield the same views as the
        contiguous on-device call (the .to(device).contiguous() normalization)."""
        w1, w2 = self._weights()
        w1, w2 = w1.cuda(), w2.cuda()
        base = self._prepare(w1, w2)

        # Same values, non-contiguous layout.
        w1_nc = w1.transpose(1, 2).contiguous().transpose(1, 2)
        assert not w1_nc.is_contiguous()
        nc = self._prepare(w1_nc, w2)

        # CPU-resident inputs with an explicit device target.
        cpu = self._prepare(w1.cpu(), w2.cpu(), device=torch.device("cuda"))

        for view in (nc, cpu):
            for key in ("gemm1_weights", "gemm2_weights"):
                assert torch.equal(view[key], base[key])


# ---------------------------------------------------------------------------
# Fused shared experts — configuration boundaries and backend gating
# ---------------------------------------------------------------------------


class TestFusedSharedExpertsConfig:
    """Geometry rejections live on the config, not in ``check_support()``.

    ``MoELayer.__init__`` swallows ``check_support()`` exceptions to filter
    unusable backends, so a geometry error raised there would surface as
    "no backend available" rather than naming the offending value.
    """

    def _cfg(self, *, num_shared, **overrides):
        routing = dict(
            num_experts=64,
            top_k=8,
            method=RoutingMethodType.DeepSeekV3,
            n_group=8,
            topk_group=4,
            routed_scaling_factor=2.5,
        )
        experts = dict(intermediate_size=512, num_fused_shared_experts=num_shared)
        routing.update(overrides.pop("routing", {}))
        experts.update(overrides.pop("experts", {}))
        return MoEConfig(
            routing=RoutingConfig(**routing),
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            experts=ExpertConfig(**experts),
        )

    def test_zero_is_the_default_and_stays_out_of_repr(self):
        cfg = ExpertConfig(intermediate_size=512)
        assert cfg.num_fused_shared_experts == 0
        assert "num_fused_shared_experts" not in repr(cfg)

    def test_negative_rejected(self):
        with pytest.raises(ValueError, match="must be >= 0"):
            ExpertConfig(intermediate_size=512, num_fused_shared_experts=-1)

    def test_non_deepseek_routing_rejected(self):
        # Only the DeepSeek routing kernel emits the appended shared slots.
        with pytest.raises(ValueError, match="requires DeepSeekV3 routing"):
            self._cfg(num_shared=1, routing=dict(method=RoutingMethodType.Default))

    def test_top_k_plus_shared_bounded(self):
        # MaxSupportedTopExperts == 32 applies to the *fused* total.
        self._cfg(num_shared=24)  # 8 + 24 == 32, allowed
        with pytest.raises(ValueError, match=r"top_k \+ num_fused_shared_experts"):
            self._cfg(num_shared=25)

    def test_num_experts_plus_shared_bounded(self):
        # NumNemotronExperts == 512, likewise on the fused total.
        with pytest.raises(
            ValueError, match=r"num_experts \+ num_fused_shared_experts"
        ):
            self._cfg(num_shared=1, routing=dict(num_experts=512))

    @pytest.mark.parametrize(
        "experts_override",
        [
            dict(local_expert_offset=8),
            dict(local_num_experts=32),
        ],
    )
    def test_expert_parallelism_rejected(self, experts_override):
        # The routing kernel maps a shared id to a weight row as
        # (global_id - local_expert_offset), which only lands on the intended
        # slot when this rank holds the whole routed set.
        with pytest.raises(ValueError, match="does not support expert"):
            self._cfg(num_shared=1, experts=experts_override)

    def test_full_local_set_accepted(self):
        cfg = self._cfg(num_shared=1, experts=dict(local_num_experts=64))
        assert cfg.experts.num_fused_shared_experts == 1


class TestFusedSharedExpertsBackendGating:
    """Backends must opt in before ``check_support()`` accepts S > 0."""

    def _shared_cfg(self, quant):
        return MoEConfig(
            routing=RoutingConfig(
                num_experts=64,
                top_k=2,
                method=RoutingMethodType.DeepSeekV3,
                n_group=8,
                topk_group=4,
                routed_scaling_factor=2.5,
            ),
            quant=quant,
            experts=ExpertConfig(intermediate_size=512, num_fused_shared_experts=2),
        )

    def test_registry_is_split_into_supporting_and_not(self):
        from flashinfer.fused_moe.layer import _BACKEND_RUNNERS

        supporting = {
            r.__name__
            for r in _BACKEND_RUNNERS.values()
            if r.supports_fused_shared_experts
        }
        assert supporting == {
            "ColonelsRunnerBF16",
            "ColonelsRunnerFP8",
            "TrtllmFp4RoutedRunner",
            "TrtllmFp8BlockRunner",
        }, (
            "backends claiming fused shared-expert support changed; confirm the "
            f"new backend forwards num_fused_shared_experts: {supporting}"
        )

    def test_every_non_supporting_runner_rejects_at_check_support(self):
        from flashinfer.fused_moe.layer import _BACKEND_RUNNERS

        checked = 0
        for runner_cls in set(_BACKEND_RUNNERS.values()):
            if runner_cls.supports_fused_shared_experts:
                continue
            pair = runner_cls.supported_quant_variants[0]
            runner = runner_cls.__new__(runner_cls)
            runner.config = self._shared_cfg(
                QuantConfig(weight=pair[0], activation=pair[1])
            )
            with pytest.raises(
                NotImplementedError, match="does not support fused shared experts"
            ):
                runner.check_support()
            checked += 1
        assert checked, "no non-supporting runners exercised"


# ---------------------------------------------------------------------------
# Autotune cache keying
# ---------------------------------------------------------------------------
#
# In-memory tuning keys include runner_hash, nearest_profile, and extras.
# nearest_profile sees only profiled activation/routing tensors, so weight and
# config geometry must come from _cache_key_extras(). Persisted file_key drops
# runner_hash, making those same extras the config discriminator on disk. Every
# tactic-relevant field must therefore appear in the shared extras tuple.

# FP8 and FP4 exercise cross-variant keys; MxInt4 covers the single-variant case.
_RUNNERS = [
    pytest.param(
        TrtllmFp8BlockRunner,
        TrtllmFp8BlockConfig(),
        QuantConfig(weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8),
        QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
        id="fp8_block",
    ),
    pytest.param(
        TrtllmFp4RoutedRunner,
        TrtllmFp4Config(),
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        id="fp4",
    ),
    pytest.param(
        TrtllmMxInt4RoutedRunner,
        TrtllmMxInt4Config(),
        QuantConfig(weight=QuantFormat.MXINT4, activation=QuantFormat.BF16),
        None,
        id="mxint4",
    ),
]


def _cache_key_config(backend_cfg, variant, **overrides):
    fields = dict(
        num_experts=64,
        top_k=2,
        intermediate_size=256,
        local_expert_offset=0,
        local_num_experts=None,
        activation=SwiGLU(),
    )
    fields.update(overrides)
    return MoEConfig(
        routing=RoutingConfig(
            num_experts=fields["num_experts"],
            top_k=fields["top_k"],
            method=RoutingMethodType.DeepSeekV3,
            n_group=8,
            topk_group=4,
            routed_scaling_factor=2.5,
        ),
        quant=variant,
        experts=ExpertConfig(
            intermediate_size=fields["intermediate_size"],
            local_expert_offset=fields["local_expert_offset"],
            local_num_experts=fields["local_num_experts"],
        ),
        activation=fields["activation"],
        backend=BackendOptions(candidates=(backend_cfg,)),
    )


def _cache_key_runner(runner_cls, config):
    """Build a config-only runner without loading architecture-specific modules."""
    runner = runner_cls.__new__(runner_cls)
    runner.config = config
    return runner


# Dimensions that change which tactics are legal but are NOT recoverable from
# the profiled tensor shapes. Each must move both cache keys.
_DIMENSIONS = [
    ("intermediate_size", dict(intermediate_size=512)),
    ("top_k", dict(top_k=4)),
    ("num_experts", dict(num_experts=128)),
    ("local_num_experts", dict(local_num_experts=32)),
    ("activation", dict(activation=GeGLU())),
]


@pytest.mark.parametrize("runner_cls,backend_cfg,variant,alt_variant", _RUNNERS)
@pytest.mark.parametrize(
    "dimension,override", _DIMENSIONS, ids=[d[0] for d in _DIMENSIONS]
)
def test_tactic_dimension_changes_both_cache_keys(
    runner_cls, backend_cfg, variant, alt_variant, dimension, override
):
    """A tactic-relevant dimension must separate memory *and* file cache keys."""
    base = _cache_key_runner(runner_cls, _cache_key_config(backend_cfg, variant))
    other = _cache_key_runner(
        runner_cls, _cache_key_config(backend_cfg, variant, **override)
    )

    assert hash(base) != hash(other), (
        f"{runner_cls.__name__}: {dimension} does not change runner_hash, so two "
        "configurations share one in-memory tuned tactic."
    )
    # Compare serialized extras because the persisted key uses their string form.
    assert str(base.get_cache_key_extras([])) != str(other.get_cache_key_extras([])), (
        f"{runner_cls.__name__}: {dimension} does not change get_cache_key_extras(), "
        "so the on-disk cache (which drops runner_hash) collides."
    )


@pytest.mark.parametrize("runner_cls,backend_cfg,variant,alt_variant", _RUNNERS)
def test_quant_variant_changes_both_cache_keys(
    runner_cls, backend_cfg, variant, alt_variant
):
    if alt_variant is None:
        pytest.skip(f"{runner_cls.__name__} supports a single quant variant")
    base = _cache_key_runner(runner_cls, _cache_key_config(backend_cfg, variant))
    other = _cache_key_runner(runner_cls, _cache_key_config(backend_cfg, alt_variant))
    assert hash(base) != hash(other)
    assert str(base.get_cache_key_extras([])) != str(other.get_cache_key_extras([]))


# ---------------------------------------------------------------------------
# 4over6 in the tactic cache key
# ---------------------------------------------------------------------------
# The recipe changes the quantized activation values a tactic is timed and
# ranked on, and nothing else in the extras tuple reflects it. Both halves
# matter: an explicit recipe must separate from ``None`` (off), and an unset
# field must resolve before it is keyed — otherwise two processes with opposite
# FLASHINFER_NVFP4_4OVER6 settings write the same ``file_key`` to disk.


def _nvfp4_cache_key_config(setting, **overrides):
    """``_cache_key_config`` for TRT-LLM FP4, with a 4over6 setting attached."""
    return _cache_key_config(
        TrtllmFp4Config(),
        QuantConfig(
            weight=QuantFormat.NVFP4,
            activation=QuantFormat.NVFP4,
            nvfp4_4over6=setting,
        ),
        **overrides,
    )


def _extras_for(setting, **overrides):
    """Build a fresh runner and return its (memory, on-disk) key pair.

    Fresh every time on purpose: ``MoERunner._nvfp4_4over6_key`` is a
    ``functools.cached_property``, so one instance cannot observe two different
    environments.
    """
    runner = _cache_key_runner(
        TrtllmFp4RoutedRunner, _nvfp4_cache_key_config(setting, **overrides)
    )
    return hash(runner), str(runner.get_cache_key_extras([]))


def test_off_and_explicit_recipe_have_different_cache_keys(monkeypatch):
    _clear_4over6_env(monkeypatch)
    standard = _extras_for(None)
    enabled = _extras_for(NVFP44Over6Config())
    assert standard[0] != enabled[0], (
        "None and NVFP44Over6Config() share a runner_hash, so one in-memory "
        "tuned tactic would serve both recipes."
    )
    assert standard[1] != enabled[1], (
        "None and NVFP44Over6Config() share a persisted cache key, so the "
        "on-disk tactic (which drops runner_hash) collides."
    )


@pytest.mark.parametrize(
    "a,b",
    [
        (NVFP44Over6Config(), NVFP44Over6Config(e4m3_max=256)),
        (NVFP44Over6Config(), NVFP44Over6Config(err_mode="MSE")),
        (NVFP44Over6Config(), NVFP44Over6Config(err_use_fast_math=True)),
    ],
    ids=["e4m3_max", "err_mode", "err_use_fast_math"],
)
def test_every_recipe_field_changes_both_cache_keys(monkeypatch, a, b):
    _clear_4over6_env(monkeypatch)
    assert _extras_for(a) != _extras_for(b)


def test_unset_cache_key_follows_the_environment(monkeypatch):
    """An unset field must be *resolved* before it lands in the key.

    The sentinel's ``str`` renders identically in a process running with
    ``FLASHINFER_NVFP4_4OVER6=1`` and one running without it, so keying the
    unresolved setting would let a tactic tuned for 4over6 be replayed for
    standard NVFP4 (and vice versa) through the on-disk cache.
    """
    _clear_4over6_env(monkeypatch)
    env_off = _extras_for(_UNSET)

    monkeypatch.setenv("FLASHINFER_NVFP4_4OVER6", "1")
    env_on = _extras_for(_UNSET)

    assert env_off[0] != env_on[0]
    assert env_off[1] != env_on[1]

    # ... and each must agree with the pinned recipe it resolves to, so a
    # process that pins the recipe reuses the tactics an env-driven process
    # tuned rather than re-tuning from scratch.
    assert env_on == _extras_for(NVFP44Over6Config())
    monkeypatch.delenv("FLASHINFER_NVFP4_4OVER6")
    assert env_off == _extras_for(None)


def test_unset_cache_key_tracks_every_environment_variable(monkeypatch):
    _clear_4over6_env(monkeypatch)
    monkeypatch.setenv("FLASHINFER_NVFP4_4OVER6", "1")
    base = _extras_for(_UNSET)
    for name, value, pinned in (
        ("FLASHINFER_NVFP4_4OVER6_ERR_MODE", "MSE", {"err_mode": "MSE"}),
        (
            "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH",
            "1",
            {"err_use_fast_math": True},
        ),
        ("FLASHINFER_NVFP4_4OVER6_E4M3_USE_256", "1", {"e4m3_max": 256}),
    ):
        monkeypatch.setenv(name, value)
        varied = _extras_for(_UNSET)
        assert varied != base, f"{name} does not reach the tactic cache key"
        assert varied == _extras_for(NVFP44Over6Config(**pinned))
        monkeypatch.delenv(name)


def test_4over6_cache_key_element_is_the_canonical_token(monkeypatch):
    """The keyed element is the shared ``nvfp4_4over6_cache_key`` string.

    A plain ``str`` (not the enum or the dataclass) because
    ``ProfilingCacheKey.file_key`` stringifies the extras and writes them to
    disk; reusing the canonical token keeps that file key aligned with the
    CuTe-DSL kernel-artifact name for the same recipe.
    """
    _clear_4over6_env(monkeypatch)
    for setting, resolved in (
        (None, None),
        (NVFP44Over6Config(), NVFP44Over6Config()),
        (
            NVFP44Over6Config(e4m3_max=256, err_mode="MSE", err_use_fast_math=True),
            NVFP44Over6Config(e4m3_max=256, err_mode="MSE", err_use_fast_math=True),
        ),
    ):
        runner = _cache_key_runner(
            TrtllmFp4RoutedRunner, _nvfp4_cache_key_config(setting)
        )
        extras = runner.get_cache_key_extras([])
        token = nvfp4_4over6_cache_key(resolved)
        assert token in extras, (
            f"expected the canonical token {token!r} in the cache-key extras "
            f"for nvfp4_4over6={setting!r}, got {extras!r}"
        )
        assert all(
            isinstance(e, (int, float, str, bool, tuple, type(None))) for e in extras
        )


def test_4over6_does_not_split_the_key_for_identical_configs(monkeypatch):
    """Guard the opposite failure: over-keying makes every layer re-tune."""
    _clear_4over6_env(monkeypatch)
    for setting in (_UNSET, None, NVFP44Over6Config()):
        assert _extras_for(setting) == _extras_for(setting)


@pytest.mark.parametrize("runner_cls,backend_cfg,variant,alt_variant", _RUNNERS)
def test_identical_config_shares_cache_key(
    runner_cls, backend_cfg, variant, alt_variant
):
    """Two runners built from the same configuration must still share a key.

    Guards the opposite failure: over-keying (e.g. folding in object identity)
    would make every layer re-tune from scratch.
    """
    a = _cache_key_runner(runner_cls, _cache_key_config(backend_cfg, variant))
    b = _cache_key_runner(runner_cls, _cache_key_config(backend_cfg, variant))
    assert hash(a) == hash(b)
    assert str(a.get_cache_key_extras([])) == str(b.get_cache_key_extras([]))


def test_trtllm_runtime_routing_cache_preserves_runner_hash():
    """Per-call routing tensor identity must not invalidate a tuned tactic."""
    moe_op = object()

    def make_runner():
        return TrtllmKernelRunner(
            moe_op,
            top_k=4,
            num_local_experts=8,
            dtype_act=DtypeTrtllmGen.E4m3,
            dtype_weights=DtypeTrtllmGen.E4m3,
            fp8_quantization_type=Fp8QuantizationType.NoneFp8,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
        )

    def make_inputs():
        return MoeRunnerInputs(
            output=torch.empty(4, 128),
            routing_logits=None,
            topk_ids=torch.zeros(4, 4, dtype=torch.int32),
            expert_weights=torch.empty(4, 4),
            hidden_states=torch.empty(4, 128),
            hidden_states_scale=None,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )

    first, second = make_runner(), make_runner()
    first_inputs, second_inputs = make_inputs(), make_inputs()
    assert hash(first) == hash(second)

    first._make_tuning_config(first_inputs, tune_max_num_tokens=4)
    second._make_tuning_config(second_inputs, tune_max_num_tokens=4)

    assert first._topk_initializer_cache[0] is first_inputs.topk_ids
    assert second._topk_initializer_cache[0] is second_inputs.topk_ids
    assert hash(first) == hash(second)


@pytest.mark.parametrize("runner_cls,backend_cfg,variant,alt_variant", _RUNNERS)
def test_cache_key_extras_are_str_stable(runner_cls, backend_cfg, variant, alt_variant):
    """Every element must survive the str() round trip the file cache performs.

    ``ProfilingCacheKey.file_key`` is ``str((custom_op, class, profile, extras))``
    and is written to disk, so an element whose repr embeds an address (or
    otherwise varies per process) would never match on reload.
    """
    runner = _cache_key_runner(runner_cls, _cache_key_config(backend_cfg, variant))
    extras = runner.get_cache_key_extras([])
    assert isinstance(extras, tuple)
    rendered = str(extras)
    assert "0x" not in rendered, (
        f"{runner_cls.__name__}: cache-key extras contain what looks like an "
        f"object address and will not match across processes: {rendered}"
    )
    for element in extras:
        # None is permitted: str(None) == "None" is stable across processes,
        # and optional config fields (n_group, per_token_scale, ...) are keyed.
        assert isinstance(element, (int, float, str, bool, tuple, type(None))), (
            f"{runner_cls.__name__}: cache-key element {element!r} of type "
            f"{type(element).__name__} has no guaranteed stable repr."
        )


def test_every_registered_runner_defines_stable_extras():
    """Every runner must use the unified in-memory and persisted-key entrypoints."""
    assert _BACKEND_RUNNERS, "no unified runners registered"
    for runner_cls in set(_BACKEND_RUNNERS.values()):
        assert runner_cls.__hash__ is MoERunner.__hash__
        assert runner_cls.get_cache_key_extras is MoERunner.get_cache_key_extras


def test_cute_dsl_cache_key_extends_unified_fields():
    class Inner:
        use_fused_finalize = False
        enable_pdl = True

    runner = CuteDslRunner.__new__(CuteDslRunner)
    runner.config = _cache_key_config(
        CuteDslConfig(),
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
    )
    runner._inner = Inner()

    shared = MoERunner._cache_key_extras(runner)
    assert runner.get_cache_key_extras([]) == shared + (False, True)


@pytest.mark.parametrize(
    "runner_cls,backend_cfg,variant,first,second",
    (
        (
            CutlassBf16Runner,
            CutlassBf16Config(),
            QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            SwiGLU(),
            SwiGLU(alpha=1.7, beta=1.0, limit=7.0),
        ),
        (
            CutlassBf16Runner,
            CutlassBf16Config(),
            QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            SwiGLUStep(limit=7.0),
            SwiGLUStep(limit=6.0),
        ),
        (
            CuteDslRunner,
            CuteDslConfig(),
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            SwiGLU(),
            SwiGLU(alpha=1.7, beta=1.0, limit=7.0),
        ),
        (
            CuteDslRunner,
            CuteDslConfig(),
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            SiTU(gate_scale=1.0, linear_scale=1.0),
            SiTU(gate_scale=2.0, linear_scale=3.0),
        ),
    ),
)
def test_scalar_activation_values_separate_cache_identity(
    runner_cls, backend_cfg, variant, first, second
):
    first_runner = _cache_key_runner(
        runner_cls,
        _cache_key_config(backend_cfg, variant, activation=first),
    )
    second_runner = _cache_key_runner(
        runner_cls,
        _cache_key_config(backend_cfg, variant, activation=second),
    )
    if issubclass(runner_cls, CutlassBf16Runner):
        first_runner._device_arch = second_runner._device_arch = 100
        first_runner._enable_pdl = second_runner._enable_pdl = False
    elif runner_cls is CuteDslRunner:

        class Inner:
            use_fused_finalize = True
            enable_pdl = False

        first_runner._inner = second_runner._inner = Inner()
    assert hash(first_runner) != hash(second_runner)
    assert first_runner.get_cache_key_extras([]) != second_runner.get_cache_key_extras(
        []
    )


def test_profiling_cache_key_file_key_separates_configs():
    """The on-disk key must separate configs that share a profile.

    Builds ``ProfilingCacheKey`` directly with an identical
    ``nearest_profile`` — the situation the adapters actually hit, since the
    weights are not in the profiled tensor list — and asserts ``file_key``
    still differs. ``file_key`` drops ``runner_hash``, so this is the check
    that the in-memory assertions above cannot make.
    """
    base = _cache_key_runner(
        TrtllmFp8BlockRunner,
        _cache_key_config(
            TrtllmFp8BlockConfig(),
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
        ),
    )
    other = _cache_key_runner(
        TrtllmFp8BlockRunner,
        _cache_key_config(
            TrtllmFp8BlockConfig(),
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            intermediate_size=512,
        ),
    )
    shared_profile = ((64, 256), (64, 2))

    def key_for(runner):
        return ProfilingCacheKey(
            custom_op="moe_trtllm_fp8_block",
            runner_class_name=type(runner).__name__,
            runner_hash=hash(runner),
            nearest_profile=shared_profile,
            extras=runner.get_cache_key_extras([]),
        )

    key_a, key_b = key_for(base), key_for(other)
    assert key_a != key_b
    assert key_a.file_key != key_b.file_key, (
        "identical profiles with different intermediate_size produced the same "
        "file_key; the persisted tactic would be reused across both."
    )


def test_fused_shared_experts_change_both_cache_keys():
    """S must separate cache entries.

    S widens the counts the tactic enumeration keys on (top_k + S,
    num_local_experts + S) but changes no profiled shape, so without it in the
    extras an S=0 layer and an S>0 layer in the same process would share one
    tuned tactic -- and the persisted cache would reuse it across runs.
    """
    base = _cache_key_runner(
        TrtllmFp8BlockRunner,
        _cache_key_config(
            TrtllmFp8BlockConfig(),
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
        ),
    )
    keys = {0: (hash(base), str(base.get_cache_key_extras([])))}
    for num_shared in (1, 2):
        cfg = _cache_key_config(
            TrtllmFp8BlockConfig(),
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
        )
        cfg = dataclasses.replace(
            cfg,
            experts=dataclasses.replace(
                cfg.experts, num_fused_shared_experts=num_shared
            ),
        )
        runner = _cache_key_runner(TrtllmFp8BlockRunner, cfg)
        keys[num_shared] = (hash(runner), str(runner.get_cache_key_extras([])))

    assert len({h for h, _ in keys.values()}) == 3, (
        f"S values share a runner_hash: {keys}"
    )
    assert len({e for _, e in keys.values()}) == 3, (
        f"S values share cache-key extras: {keys}"
    )


# Routing shape and declared-but-unconsumed quant flags. Neither changes which
# tactics are *legal*, so they are not in _DIMENSIONS above; they are keyed
# because they change how a tactic ranks (routing shape alters the expert-token
# distribution) or will feed tactic enumeration once honored (quant flags).
_SOFT_DIMENSIONS = [
    ("routing_method", dict(method=RoutingMethodType.Renormalize)),
    ("n_group", dict(n_group=4)),
    ("topk_group", dict(topk_group=2)),
    ("per_token_scale", dict(per_token_scale=True)),
    ("swizzled_scale_factors", dict(swizzled_scale_factors=True)),
]


def _cache_key_config_with(backend_cfg, variant, **overrides):
    quant_kwargs = {
        k: overrides.pop(k)
        for k in ("per_token_scale", "swizzled_scale_factors")
        if k in overrides
    }
    routing_kwargs = {
        k: overrides.pop(k)
        for k in ("method", "n_group", "topk_group")
        if k in overrides
    }
    cfg = _cache_key_config(backend_cfg, variant, **overrides)
    if routing_kwargs:
        cfg = dataclasses.replace(
            cfg, routing=dataclasses.replace(cfg.routing, **routing_kwargs)
        )
    if quant_kwargs:
        cfg = dataclasses.replace(
            cfg, quant=dataclasses.replace(cfg.quant, **quant_kwargs)
        )
    return cfg


@pytest.mark.parametrize(
    "dimension,override", _SOFT_DIMENSIONS, ids=[d[0] for d in _SOFT_DIMENSIONS]
)
def test_ranking_relevant_dimension_changes_both_cache_keys(dimension, override):
    base = _cache_key_runner(
        TrtllmFp8BlockRunner,
        _cache_key_config(
            TrtllmFp8BlockConfig(),
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
        ),
    )
    other = _cache_key_runner(
        TrtllmFp8BlockRunner,
        _cache_key_config_with(
            TrtllmFp8BlockConfig(),
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            **override,
        ),
    )
    assert hash(base) != hash(other), f"{dimension} does not change runner_hash"
    assert str(base.get_cache_key_extras([])) != str(other.get_cache_key_extras([])), (
        f"{dimension} does not change get_cache_key_extras()"
    )
