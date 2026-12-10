"""Unit tests for ``materialize_fused_moe_weights``."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")


@pytest.mark.parametrize("quant_pair", [("NVFP4", "NVFP4"), ("MXFP4", "MXFP8")])
@pytest.mark.parametrize(
    "candidates",
    [
        ("cute", "trt"),
        ("trt", "cute"),
        ("cute",),
        ("trt",),
        ("cute", "trt", "cute", "trt"),
        ("bf16", "cute", "trt"),
    ],
)
def test_materializes_all_matching_candidates(monkeypatch, candidates, quant_pair):
    import dataclasses
    from unittest.mock import Mock

    import torch

    from flashinfer.fused_moe.api import (
        BackendOptions,
        CuteDslConfig,
        QuantConfig,
        QuantFormat,
        TrtllmBf16Config,
        TrtllmFp4Config,
    )
    from flashinfer.moe_ep import MoEWeightPack
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
        materialize_fused_moe_weights,
    )

    configs = {
        "cute": CuteDslConfig(),
        "trt": TrtllmFp4Config(),
        "bf16": TrtllmBf16Config(),
    }
    preparers = {}
    for name in ("cute", "trt"):
        preparers[name] = Mock(return_value={"weight": torch.tensor([len(preparers)])})
        monkeypatch.setattr(type(configs[name]), "prepare_weights", preparers[name])
    cfg = dataclasses.replace(
        _nvfp4_moe_config(
            num_experts=8, local_num_experts=2, offset=2, intermediate=128
        ),
        quant=QuantConfig(
            weight=QuantFormat[quant_pair[0]], activation=QuantFormat[quant_pair[1]]
        ),
        backend=BackendOptions(candidates=tuple(configs[name] for name in candidates)),
    )
    weights = MoEWeightPack(
        w13=torch.empty(2, 256, 256, dtype=torch.bfloat16),
        w2=torch.empty(2, 256, 128, dtype=torch.bfloat16),
    )
    pack = materialize_fused_moe_weights(weights, cfg)
    keys = {"cute": "cute_dsl", "trt": "trtllm_fp4_routed"}
    assert set(pack.native_views) == {keys[name] for name in candidates if name in keys}
    for name, preparer in preparers.items():
        assert preparer.call_count == int(name in candidates)
        if name in candidates:
            assert pack.get_view(keys[name]) is preparer.return_value
            assert preparer.call_args.args[0] is weights.w13
            assert preparer.call_args.args[1] is weights.w2
            assert preparer.call_args.kwargs["num_local_experts"] == 2
            assert preparer.call_args.kwargs["activation"] == cfg.activation
            assert preparer.call_args.kwargs["quant"] is cfg.quant


def test_materializes_trtllm_fp8_block_view(monkeypatch):
    import dataclasses
    from unittest.mock import Mock

    import torch

    from flashinfer.fused_moe.api import (
        BackendOptions,
        QuantConfig,
        QuantFormat,
        TrtllmFp8BlockConfig,
    )
    from flashinfer.moe_ep import MoEWeightPack
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
        materialize_fused_moe_weights,
    )

    preparer = Mock(return_value={"weight": torch.tensor([0])})
    monkeypatch.setattr(TrtllmFp8BlockConfig, "prepare_weights", preparer)
    cfg = dataclasses.replace(
        _nvfp4_moe_config(
            num_experts=8, local_num_experts=2, offset=2, intermediate=128
        ),
        quant=QuantConfig(
            weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
        ),
        backend=BackendOptions(
            candidates=(TrtllmFp8BlockConfig(), TrtllmFp8BlockConfig())
        ),
    )
    weights = MoEWeightPack(
        w13=torch.empty(2, 256, 256, dtype=torch.bfloat16),
        w2=torch.empty(2, 256, 128, dtype=torch.bfloat16),
    )
    pack = materialize_fused_moe_weights(weights, cfg)
    assert set(pack.native_views) == {"trtllm_fp8_block"}
    assert pack.get_view("trtllm_fp8_block") is preparer.return_value
    preparer.assert_called_once()
    assert preparer.call_args.args[0] is weights.w13
    assert preparer.call_args.args[1] is weights.w2
    assert preparer.call_args.kwargs["num_local_experts"] == 2
    assert preparer.call_args.kwargs["quant"] is cfg.quant


def _firefly_case(monkeypatch, arch, candidates, activation=None):
    """An NVFP4 config with ``candidates`` ("trt" / "firefly") on a device of
    compute capability ``arch``, both backends' weight preparation mocked."""
    import dataclasses
    from unittest.mock import Mock

    import torch

    import flashinfer.utils
    from flashinfer.fused_moe.api import (
        BackendOptions,
        FireflyNvfp4Config,
        TrtllmFp4Config,
    )
    from flashinfer.moe_ep import MoEWeightPack

    monkeypatch.setattr(flashinfer.utils, "get_compute_capability", lambda d: arch)
    configs = {"trt": TrtllmFp4Config(), "firefly": FireflyNvfp4Config()}
    preparers = {
        "trt": Mock(return_value={"weight": torch.tensor([0])}),
        "firefly": Mock(return_value={"weight": torch.tensor([1])}),
    }
    for name, preparer in preparers.items():
        monkeypatch.setattr(type(configs[name]), "prepare_weights", preparer)
    cfg = dataclasses.replace(
        _nvfp4_moe_config(
            num_experts=8, local_num_experts=2, offset=2, intermediate=128
        ),
        backend=BackendOptions(candidates=tuple(configs[n] for n in candidates)),
    )
    if activation is not None:
        cfg = dataclasses.replace(cfg, activation=activation)
    weights = MoEWeightPack(
        w13=torch.empty(2, 256, 256, dtype=torch.bfloat16),
        w2=torch.empty(2, 256, 128, dtype=torch.bfloat16),
    )
    return cfg, weights, preparers


@pytest.mark.parametrize("case", ["situ_clamp_limit", "arch"])
def test_firefly_view_skipped_where_moelayer_rejects_it(monkeypatch, case):
    """A configuration Firefly does not run (SiTU with clamp_limit, an arch it
    does not support) skips its view, so the layer falls back to TRT-LLM."""
    from flashinfer.fused_moe.api import SiTU
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
        materialize_fused_moe_weights,
    )

    situ = case == "situ_clamp_limit"
    cfg, weights, preparers = _firefly_case(
        monkeypatch,
        (10, 0) if situ else (9, 0),
        ("trt", "firefly"),
        SiTU(linear_scale=25.0, clamp_limit=1.0) if situ else None,
    )
    pack = materialize_fused_moe_weights(weights, cfg)
    assert set(pack.native_views) == {"trtllm_fp4_routed"}
    preparers["trt"].assert_called_once()
    preparers["firefly"].assert_not_called()


def test_firefly_only_candidate_rejected_names_the_reason(monkeypatch):
    from flashinfer.fused_moe.api import SiTU
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
        materialize_fused_moe_weights,
    )

    cfg, weights, preparers = _firefly_case(
        monkeypatch, (10, 0), ("firefly",), SiTU(linear_scale=25.0, clamp_limit=1.0)
    )
    with pytest.raises(ValueError, match="FireflyNvfp4Config: .*clamp_limit"):
        materialize_fused_moe_weights(weights, cfg)
    preparers["firefly"].assert_not_called()


def test_firefly_preparation_errors_propagate(monkeypatch):
    """Where Firefly is eligible, a failure to prepare its view is not swallowed."""
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
        materialize_fused_moe_weights,
    )

    cfg, weights, preparers = _firefly_case(monkeypatch, (10, 0), ("trt", "firefly"))
    preparers["firefly"].side_effect = RuntimeError("preparation failed")
    with pytest.raises(RuntimeError, match="preparation failed"):
        materialize_fused_moe_weights(weights, cfg)
    preparers["firefly"].assert_called_once()


@pytest.mark.parametrize(
    "layout,algorithm,eligible",
    [
        ("EXPERT_MAJOR", "LOW_LATENCY", True),
        ("RANK_MAJOR", "LOW_LATENCY", False),
        ("EXPERT_MAJOR", "HIGH_THROUGHPUT", False),
    ],
)
def test_split_backend_checks_firefly_on_its_compute_config(
    monkeypatch, layout, algorithm, eligible
):
    """The split backend prepares the views for the configuration its compute
    layer runs: top_k 1 where each received row is one route (expert-major,
    low latency), the received routing's own top_k otherwise. Firefly's
    eligibility (top_k <= 32) follows the same configuration."""
    import dataclasses

    from flashinfer.fused_moe.api import RoutingConfig
    from flashinfer.moe_ep import FleetParams
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.backend import (
        FusedMoeSplitKernelBackend,
    )
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.config import (
        FusedMoeKernelConfig,
    )
    from flashinfer.moe_ep.config import EpAlgorithm, EpLayout

    cfg, weights, preparers = _firefly_case(monkeypatch, (10, 0), ("firefly",))
    cfg = dataclasses.replace(cfg, routing=RoutingConfig(num_experts=64, top_k=33))
    backend = FusedMoeSplitKernelBackend(FusedMoeKernelConfig(moe_config=cfg))
    fleet = FleetParams(
        num_experts=64,
        max_tokens_per_rank=128,
        token_hidden_size=256,
        layout=EpLayout[layout],
        algorithm=EpAlgorithm[algorithm],
    )
    assert backend._compute_config(fleet).routing.top_k == (1 if eligible else 33)
    if eligible:
        pack = backend.preprocess_weights(weights, fleet)
        assert set(pack.native_views) == {"firefly_nvfp4"}
        preparers["firefly"].assert_called_once()
    else:
        with pytest.raises(ValueError, match="FireflyNvfp4Config: .*topk=33"):
            backend.preprocess_weights(weights, fleet)
        preparers["firefly"].assert_not_called()


def test_prequantized_weights_raise():
    import torch

    from flashinfer.moe_ep import MoEWeightPack, PrequantizedMoEWeights
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
        materialize_fused_moe_weights,
    )

    weights = MoEWeightPack(
        w13=torch.empty(2, 256, 128, dtype=torch.uint8),
        w2=torch.empty(2, 256, 64, dtype=torch.uint8),
        w13_scale=torch.empty(2, 256, 16, dtype=torch.uint8),
        w2_scale=torch.empty(2, 256, 8, dtype=torch.uint8),
    )
    assert isinstance(weights, PrequantizedMoEWeights)
    cfg = _nvfp4_moe_config(
        num_experts=8, local_num_experts=2, offset=2, intermediate=128
    )
    with pytest.raises(NotImplementedError, match="PrequantizedMoEWeights"):
        materialize_fused_moe_weights(weights, cfg)


def _bf16_moe_config(
    *,
    num_experts,
    local_num_experts,
    offset,
    intermediate,
    top_k=4,
    activation=None,
):
    from flashinfer.fused_moe.api import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
        TrtllmBf16Config,
    )

    kwargs = {}
    if activation is not None:
        kwargs["activation"] = activation
    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(
            intermediate_size=intermediate,
            local_expert_offset=offset,
            local_num_experts=local_num_experts,
        ),
        backend=BackendOptions(candidates=(TrtllmBf16Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=512),
        **kwargs,
    )


def _nvfp4_moe_config(*, num_experts, local_num_experts, offset, intermediate, top_k=4):
    from flashinfer.fused_moe.api import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
        TrtllmFp4Config,
    )

    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        experts=ExpertConfig(
            intermediate_size=intermediate,
            local_expert_offset=offset,
            local_num_experts=local_num_experts,
        ),
        backend=BackendOptions(candidates=(TrtllmFp4Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=512),
    )


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(),
    reason="CUDA required for weight layout transforms",
)
class TestMaterializeFusedMoeWeights:
    @pytest.mark.parametrize("activation_name", ["swiglu", "relu2"])
    def test_bf16_matches_manual_prepare(self, activation_name):
        import torch

        from flashinfer.fused_moe.api import ReLU2, SwiGLU
        from flashinfer.fused_moe.core import (
            _maybe_get_cached_w3_w1_permute_indices,
            convert_to_block_layout,
            get_w2_permute_indices_with_cache,
        )
        from flashinfer.moe_ep import MoEWeightPack
        from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
            materialize_fused_moe_weights,
        )

        device = "cuda"
        local_n, hidden, intermediate = 2, 256, 128
        activation = SwiGLU() if activation_name == "swiglu" else ReLU2()
        gemm1_rows = intermediate * (2 if activation.is_gated else 1)
        w13 = torch.randn(local_n, gemm1_rows, hidden, device=device).to(torch.bfloat16)
        w2 = torch.randn(local_n, hidden, intermediate, device=device).to(
            torch.bfloat16
        )
        cfg = _bf16_moe_config(
            num_experts=4,
            local_num_experts=local_n,
            offset=0,
            intermediate=intermediate,
            activation=activation,
        )
        canonical = MoEWeightPack(w13=w13, w2=w2)

        got = materialize_fused_moe_weights(canonical, cfg).get_view(
            "trtllm_bf16_routed"
        )
        cache = {}
        gemm1_expected = []
        gemm2_expected = []
        for expert in range(local_n):
            w1_u8 = w13[expert].view(torch.uint8)
            p1 = _maybe_get_cached_w3_w1_permute_indices(
                cache,
                w1_u8,
                128,
                is_gated_act_gemm=activation.is_gated,
            )
            gemm1_expected.append(
                convert_to_block_layout(w1_u8[p1.to(device)].contiguous(), 128)
            )

            w2_u8 = w2[expert].view(torch.uint8)
            p2 = get_w2_permute_indices_with_cache(
                cache,
                w2_u8,
                128,
                is_gated_act_gemm=activation.is_gated,
            )
            gemm2_expected.append(
                convert_to_block_layout(w2_u8[p2.to(device)].contiguous(), 128)
            )
        expected = {
            "gemm1_weights": torch.stack(gemm1_expected).view(torch.bfloat16),
            "gemm2_weights": torch.stack(gemm2_expected).view(torch.bfloat16),
        }
        assert set(got) == set(expected)
        for key in expected:
            torch.testing.assert_close(got[key], expected[key])
        assert got["gemm1_weights"].dtype == torch.bfloat16
        if not activation.is_gated:
            gated_cache = {}
            gated_gemm1 = []
            for expert in range(local_n):
                w1_u8 = w13[expert].view(torch.uint8)
                p1 = _maybe_get_cached_w3_w1_permute_indices(
                    gated_cache,
                    w1_u8,
                    128,
                    is_gated_act_gemm=True,
                )
                gated_gemm1.append(
                    convert_to_block_layout(w1_u8[p1.to(device)].contiguous(), 128)
                )
            gated_gemm1 = torch.stack(gated_gemm1).view(torch.bfloat16)
            assert not torch.equal(got["gemm1_weights"], gated_gemm1)

    def test_bf16_view_keys(self):
        import torch

        from flashinfer.moe_ep import MoEWeightPack
        from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
            materialize_fused_moe_weights,
        )

        device = "cuda"
        local_n, hidden, intermediate = 2, 256, 128
        w13 = torch.randn(local_n, 2 * intermediate, hidden, device=device).to(
            torch.bfloat16
        )
        w2 = torch.randn(local_n, hidden, intermediate, device=device).to(
            torch.bfloat16
        )
        cfg = _bf16_moe_config(
            num_experts=4,
            local_num_experts=local_n,
            offset=0,
            intermediate=intermediate,
        )
        pack = materialize_fused_moe_weights(MoEWeightPack(w13=w13, w2=w2), cfg)
        view = pack.get_view("trtllm_bf16_routed")
        assert set(view) == {"gemm1_weights", "gemm2_weights"}

    @pytest.mark.skipif(
        not __import__("torch").cuda.is_available()
        or __import__("torch").cuda.get_device_capability()[0] < 10,
        reason="FP4 weight prep needs SM100+",
    )
    @pytest.mark.parametrize("quant_pair", [("NVFP4", "NVFP4"), ("MXFP4", "MXFP8")])
    def test_fp4_trtllm_matches_manual_prepare(self, quant_pair):
        from dataclasses import replace

        import torch

        from flashinfer.fused_moe.api import (
            MoEWeightPack as FusedMoEWeightPack,
            QuantConfig,
            QuantFormat,
            TrtllmFp4Config,
        )
        from flashinfer.moe_ep import MoEWeightPack
        from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
            materialize_fused_moe_weights,
        )

        device = "cuda"
        local_n, hidden, intermediate = 2, 256, 128
        w13 = (
            torch.randn(local_n, 2 * intermediate, hidden, device=device).to(
                torch.bfloat16
            )
            * 0.1
        )
        w2 = (
            torch.randn(local_n, hidden, intermediate, device=device).to(torch.bfloat16)
            * 0.1
        )
        cfg = _nvfp4_moe_config(
            num_experts=4,
            local_num_experts=local_n,
            offset=0,
            intermediate=intermediate,
        )
        cfg = replace(
            cfg,
            quant=QuantConfig(
                weight=QuantFormat[quant_pair[0]], activation=QuantFormat[quant_pair[1]]
            ),
        )

        got = materialize_fused_moe_weights(MoEWeightPack(w13=w13, w2=w2), cfg)
        manual = FusedMoEWeightPack()
        manual.prepare_for(
            "trtllm_fp4_routed",
            TrtllmFp4Config.prepare_weights(
                w13,
                w2,
                quant=cfg.quant,
                num_local_experts=local_n,
                hidden_size=hidden,
                intermediate_size=intermediate,
                device=device,
            ),
        )
        got_view = got.get_view("trtllm_fp4_routed")
        manual_view = manual.get_view("trtllm_fp4_routed")
        assert set(got_view) == set(manual_view)
        for key in manual_view:
            if got_view[key].dtype.is_floating_point:
                torch.testing.assert_close(got_view[key], manual_view[key])
            else:
                assert torch.equal(got_view[key], manual_view[key])

    def test_unsupported_variant_raises(self):
        import torch

        from flashinfer.fused_moe.api import (
            BackendOptions,
            ExecutionConfig,
            ExpertConfig,
            MoEConfig,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
            TrtllmBf16Config,
        )
        from flashinfer.moe_ep import MoEWeightPack
        from flashinfer.moe_ep.backends.split.kernel.fused_moe.weights import (
            materialize_fused_moe_weights,
        )

        device = "cuda"
        w13 = torch.randn(1, 256, 128, device=device).to(torch.bfloat16)
        w2 = torch.randn(1, 128, 128, device=device).to(torch.bfloat16)
        cfg = MoEConfig(
            routing=RoutingConfig(num_experts=2, top_k=2),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=128, local_num_experts=1),
            backend=BackendOptions(candidates=(TrtllmBf16Config(),)),
            execution=ExecutionConfig(tune_max_num_tokens=64),
        )
        with pytest.raises(ValueError, match="No fused_moe backend"):
            materialize_fused_moe_weights(MoEWeightPack(w13=w13, w2=w2), cfg)
