# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for ExpertConfig.hidden_size and batch-invariant static support checks."""

from __future__ import annotations

import pytest
import torch

from flashinfer.batch_invariant.support import BatchInvariantUnsupportedError
from flashinfer.fused_moe import (
    BackendOptions,
    BatchInvariantBf16Config,
    BatchInvariantFp4Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
    BatchInvariantW4A16Config,
    ExpertConfig,
    MoEConfig,
    MoEFinalizeConfig,
    QuantConfig,
    QuantFormat,
    ReLU2,
    RoutingConfig,
    SwiGLU,
)
from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantMoeRunner
from flashinfer.fused_moe.batch_invariant.runner_fp4 import BatchInvariantFp4Runner
from flashinfer.fused_moe.batch_invariant.runner_fp8 import (
    BatchInvariantFp8PerTensorRunner,
)
from flashinfer.fused_moe.batch_invariant.runner_fp8_block import (
    BatchInvariantFp8BlockRunner,
)
from flashinfer.fused_moe.batch_invariant.runner_w4a16 import (
    BatchInvariantW4A16Runner,
)
from flashinfer.tllm_enums import RoutingMethodType

ALL_BI_CONFIGS = (
    BatchInvariantBf16Config,
    BatchInvariantFp8PerTensorConfig,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp4Config,
    BatchInvariantW4A16Config,
)


def _cfg(
    *,
    quant: QuantConfig,
    backend_cfg,
    intermediate_size: int = 256,
    hidden_size=None,
    num_experts: int = 8,
    top_k: int = 2,
    local_expert_offset: int = 0,
    local_num_experts=None,
    num_fused_shared_experts: int = 0,
    do_finalize: bool = True,
    activation=None,
    routing_method: RoutingMethodType = RoutingMethodType.Renormalize,
) -> MoEConfig:
    return MoEConfig(
        routing=RoutingConfig(
            num_experts=num_experts, top_k=top_k, method=routing_method
        ),
        quant=quant,
        experts=ExpertConfig(
            intermediate_size=intermediate_size,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
            num_fused_shared_experts=num_fused_shared_experts,
            hidden_size=hidden_size,
        ),
        activation=SwiGLU() if activation is None else activation,
        finalize=MoEFinalizeConfig(do_finalize=do_finalize),
        backend=BackendOptions((backend_cfg,)),
    )


class TestExpertConfigHiddenSize:
    def test_default_and_repr(self):
        c = ExpertConfig(intermediate_size=256)
        assert c.hidden_size is None
        assert "hidden_size" not in repr(c)

        c2 = ExpertConfig(intermediate_size=256, hidden_size=1024)
        assert c2.hidden_size == 1024
        assert "hidden_size=1024" in repr(c2)

    def test_keyword_only(self):
        with pytest.raises(TypeError):
            ExpertConfig(256, 0, None, 0, 1024)  # type: ignore[misc]

    @pytest.mark.parametrize("bad", [0, -16, True, False, 1.5, "128"])
    def test_invalid_hidden_size_rejected(self, bad):
        with pytest.raises(ValueError, match="hidden_size"):
            ExpertConfig(intermediate_size=256, hidden_size=bad)


class TestArchOnlyBackwardCompat:
    @pytest.mark.parametrize("cfg_cls", ALL_BI_CONFIGS)
    @pytest.mark.parametrize("arch", [100, 103, 107])
    def test_supported_archs(self, cfg_cls, arch):
        assert cfg_cls.supported(arch) is True
        assert cfg_cls.supported(arch, raise_on_unsupported=True) is True
        assert not hasattr(cfg_cls, "unsupported_reason")

    @pytest.mark.parametrize("cfg_cls", ALL_BI_CONFIGS)
    @pytest.mark.parametrize("arch", [80, 90, 120])
    def test_unsupported_archs(self, cfg_cls, arch):
        assert cfg_cls.supported(arch) is False
        with pytest.raises(BatchInvariantUnsupportedError, match=f"sm_{arch}"):
            cfg_cls.supported(arch, raise_on_unsupported=True)


class TestStaticConfigChecks:
    def test_bf16_rules(self):
        ok = _cfg(
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            backend_cfg=BatchInvariantBf16Config(),
            intermediate_size=256,
            hidden_size=512,
            local_expert_offset=2,
            local_num_experts=4,
            do_finalize=False,
        )
        assert BatchInvariantBf16Config.supported(100, ok)
        assert BatchInvariantBf16Config.supported(100, ok, raise_on_unsupported=True)

        bad_h = _cfg(
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            backend_cfg=BatchInvariantBf16Config(),
            intermediate_size=256,
            hidden_size=516,
        )
        assert not BatchInvariantBf16Config.supported(100, bad_h)
        with pytest.raises(BatchInvariantUnsupportedError, match="hidden_size 516"):
            BatchInvariantBf16Config.supported(100, bad_h, raise_on_unsupported=True)

        # hidden_size=None skips H validation
        none_h = _cfg(
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            backend_cfg=BatchInvariantBf16Config(),
            intermediate_size=256,
            hidden_size=None,
        )
        assert BatchInvariantBf16Config.supported(100, none_h)

        # Pre-routed compatibility: RoutingConfig.method (e.g. Llama4 with top_k=2) is deferred
        llama4_prerouted = _cfg(
            quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            backend_cfg=BatchInvariantBf16Config(),
            routing_method=RoutingMethodType.Llama4,
            top_k=2,
        )
        assert BatchInvariantBf16Config.supported(100, llama4_prerouted)

    def test_fp8_per_tensor_rules(self):
        q = QuantConfig(
            weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
        )
        ok = _cfg(
            quant=q,
            backend_cfg=BatchInvariantFp8PerTensorConfig(),
            intermediate_size=256,
            hidden_size=512,
        )
        assert BatchInvariantFp8PerTensorConfig.supported(100, ok)

        # Alignment % 16
        bad_h = _cfg(
            quant=q,
            backend_cfg=BatchInvariantFp8PerTensorConfig(),
            intermediate_size=256,
            hidden_size=520,
        )
        assert not BatchInvariantFp8PerTensorConfig.supported(100, bad_h)

        # EP shard rejected
        ep = _cfg(
            quant=q,
            backend_cfg=BatchInvariantFp8PerTensorConfig(),
            local_expert_offset=4,
            local_num_experts=4,
        )
        with pytest.raises(BatchInvariantUnsupportedError, match="expert-parallel"):
            BatchInvariantFp8PerTensorConfig.supported(
                100, ep, raise_on_unsupported=True
            )

        # do_finalize=False rejected
        unfin = _cfg(
            quant=q,
            backend_cfg=BatchInvariantFp8PerTensorConfig(),
            do_finalize=False,
        )
        with pytest.raises(BatchInvariantUnsupportedError, match="do_finalize=False"):
            BatchInvariantFp8PerTensorConfig.supported(
                100, unfin, raise_on_unsupported=True
            )

    def test_fp8_block_mxfp8_and_deepseek_rules(self):
        q_mx = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
        q_ds = QuantConfig(
            weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
        )
        assert BatchInvariantFp8BlockConfig.supported(
            100,
            _cfg(
                quant=q_mx,
                backend_cfg=BatchInvariantFp8BlockConfig(),
                intermediate_size=64,
                hidden_size=256,
            ),
        )
        # MXFP8 K-split rejected when hidden_size is provided (H=16384, I=128 splits GEMM1)
        ksplit = _cfg(
            quant=q_mx,
            backend_cfg=BatchInvariantFp8BlockConfig(),
            intermediate_size=128,
            hidden_size=16384,
        )
        with pytest.raises(BatchInvariantUnsupportedError, match="one chunk"):
            BatchInvariantFp8BlockConfig.supported(
                100, ksplit, raise_on_unsupported=True
            )

        # DeepSeekFp8 requires % 128
        assert BatchInvariantFp8BlockConfig.supported(
            100,
            _cfg(
                quant=q_ds,
                backend_cfg=BatchInvariantFp8BlockConfig(),
                intermediate_size=256,
                hidden_size=512,
            ),
        )
        bad_ds_h = _cfg(
            quant=q_ds,
            backend_cfg=BatchInvariantFp8BlockConfig(),
            intermediate_size=256,
            hidden_size=320,
        )
        assert not BatchInvariantFp8BlockConfig.supported(100, bad_ds_h)

        # swizzled_scale_factors=True rejected for both pairs
        for fmt in (QuantFormat.MXFP8, QuantFormat.DeepSeekFp8):
            swiz = _cfg(
                quant=QuantConfig(
                    weight=fmt, activation=fmt, swizzled_scale_factors=True
                ),
                backend_cfg=BatchInvariantFp8BlockConfig(),
            )
            with pytest.raises(
                BatchInvariantUnsupportedError, match="swizzled_scale_factors"
            ):
                BatchInvariantFp8BlockConfig.supported(
                    100, swiz, raise_on_unsupported=True
                )

    def test_fp4_rules_including_mixed_arch_granule(self):
        q_nv = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
        q_mx = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)
        q_mix = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)

        assert BatchInvariantFp4Config.supported(
            100,
            _cfg(
                quant=QuantConfig(
                    weight=QuantFormat.NVFP4,
                    activation=QuantFormat.NVFP4,
                    per_token_scale=True,
                ),
                backend_cfg=BatchInvariantFp4Config(intermediate="static"),
                intermediate_size=256,
                hidden_size=512,
            ),
        )
        # MXFP4 rejects static intermediate and per_token_scale
        assert not BatchInvariantFp4Config.supported(
            100,
            _cfg(
                quant=q_mx,
                backend_cfg=BatchInvariantFp4Config(intermediate="static"),
            ),
        )
        assert not BatchInvariantFp4Config.supported(
            100,
            _cfg(
                quant=QuantConfig(
                    weight=QuantFormat.MXFP4,
                    activation=QuantFormat.MXFP4,
                    per_token_scale=True,
                ),
                backend_cfg=BatchInvariantFp4Config(),
            ),
        )
        # MXFP4xMXFP8 granule: 128 on SM100/SM103, 32 on SM107
        mix_64 = _cfg(
            quant=q_mix,
            backend_cfg=BatchInvariantFp4Config(),
            intermediate_size=64,
            hidden_size=256,
        )
        assert not BatchInvariantFp4Config.supported(100, mix_64)
        assert not BatchInvariantFp4Config.supported(103, mix_64)
        assert BatchInvariantFp4Config.supported(107, mix_64)

        # NVFP4 K-split caught statically when hidden_size is provided
        nv_ksplit = _cfg(
            quant=q_nv,
            backend_cfg=BatchInvariantFp4Config(),
            intermediate_size=64,
            hidden_size=16384,
            activation=ReLU2(),
        )
        with pytest.raises(BatchInvariantUnsupportedError, match="K-split"):
            BatchInvariantFp4Config.supported(100, nv_ksplit, raise_on_unsupported=True)

    def test_w4a16_rules(self):
        q = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16)
        ok = _cfg(
            quant=q,
            backend_cfg=BatchInvariantW4A16Config(),
            intermediate_size=256,
            hidden_size=512,
            local_expert_offset=2,
            local_num_experts=4,
            do_finalize=False,
        )
        assert BatchInvariantW4A16Config.supported(100, ok)

        bad_h = _cfg(
            quant=q,
            backend_cfg=BatchInvariantW4A16Config(),
            intermediate_size=256,
            hidden_size=320,
        )
        assert not BatchInvariantW4A16Config.supported(100, bad_h)

        for flags in ({"per_token_scale": True}, {"swizzled_scale_factors": True}):
            bad = _cfg(
                quant=QuantConfig(
                    weight=QuantFormat.MXFP4, activation=QuantFormat.BF16, **flags
                ),
                backend_cfg=BatchInvariantW4A16Config(),
            )
            assert not BatchInvariantW4A16Config.supported(100, bad)

    def test_common_bounds(self):
        q = QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16)
        too_many_e = _cfg(
            quant=q, backend_cfg=BatchInvariantBf16Config(), num_experts=1025, top_k=2
        )
        with pytest.raises(BatchInvariantUnsupportedError, match="1024"):
            BatchInvariantBf16Config.supported(
                100, too_many_e, raise_on_unsupported=True
            )

        bad_k = _cfg(
            quant=q, backend_cfg=BatchInvariantBf16Config(), num_experts=32, top_k=17
        )
        with pytest.raises(BatchInvariantUnsupportedError, match="top_k"):
            BatchInvariantBf16Config.supported(100, bad_k, raise_on_unsupported=True)

        shared = _cfg(
            quant=q,
            backend_cfg=BatchInvariantBf16Config(),
            routing_method=RoutingMethodType.DeepSeekV3,
            num_fused_shared_experts=1,
        )
        with pytest.raises(NotImplementedError, match="shared experts"):
            BatchInvariantBf16Config.supported(100, shared, raise_on_unsupported=True)


class TestRunnerReusesStaticChecks:
    @pytest.mark.parametrize(
        "runner_cls,quant,backend_cfg,bad_h",
        [
            (
                BatchInvariantMoeRunner,
                QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
                BatchInvariantBf16Config(),
                516,
            ),
            (
                BatchInvariantFp8PerTensorRunner,
                QuantConfig(
                    weight=QuantFormat.FP8PerTensor,
                    activation=QuantFormat.FP8PerTensor,
                ),
                BatchInvariantFp8PerTensorConfig(),
                520,
            ),
            (
                BatchInvariantFp8BlockRunner,
                QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
                BatchInvariantFp8BlockConfig(),
                528,
            ),
            (
                BatchInvariantFp8BlockRunner,
                QuantConfig(
                    weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
                ),
                BatchInvariantFp8BlockConfig(),
                576,
            ),
            (
                BatchInvariantFp4Runner,
                QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
                BatchInvariantFp4Config(),
                528,
            ),
            (
                BatchInvariantW4A16Runner,
                QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
                BatchInvariantW4A16Config(),
                576,
            ),
        ],
    )
    def test_runner_rejects_bad_hidden_size_before_device_check(
        self, runner_cls, quant, backend_cfg, bad_h
    ):
        cfg = _cfg(
            quant=quant,
            backend_cfg=backend_cfg,
            intermediate_size=256,
            hidden_size=bad_h,
        )
        runner = runner_cls(cfg, torch.device("cpu"))
        with pytest.raises(BatchInvariantUnsupportedError) as exc_info:
            runner.check_support()
        assert "cpu" not in str(exc_info.value).lower()

        ok_cfg = _cfg(
            quant=quant,
            backend_cfg=backend_cfg,
            intermediate_size=256,
            hidden_size=512,
        )
        ok_runner = runner_cls(ok_cfg, torch.device("cpu"))
        with pytest.raises(BatchInvariantUnsupportedError, match="cpu"):
            ok_runner.check_support()

    def test_unserved_quant_pair_preserves_runner_error_wording(self):
        w4a16 = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16)
        cfg_fp4 = _cfg(
            quant=w4a16,
            backend_cfg=BatchInvariantFp4Config(),
            local_expert_offset=4,
            local_num_experts=4,
        )
        with pytest.raises(BatchInvariantUnsupportedError) as e_static:
            BatchInvariantFp4Config.supported(100, cfg_fp4, raise_on_unsupported=True)
        assert "does not serve" in str(e_static.value)
        assert "expert-parallel" not in str(e_static.value)

        runner = BatchInvariantFp4Runner(cfg_fp4, torch.device("cpu"))
        with pytest.raises(BatchInvariantUnsupportedError) as e:
            runner.check_support()
        assert "does not serve" in str(e.value) and "expert-parallel" not in str(
            e.value
        )

        with pytest.raises(BatchInvariantUnsupportedError, match="serves"):
            BatchInvariantFp8BlockConfig.supported(
                100,
                _cfg(quant=w4a16, backend_cfg=BatchInvariantFp8BlockConfig()),
                raise_on_unsupported=True,
            )

    def test_fp4_mixed_arch_none_defers_arch_dependent_ksplit_check(self):
        from flashinfer.fused_moe.batch_invariant.static_support import (
            check_static_support,
        )
        from flashinfer.gemm.batch_invariant.schedule import chunks_for

        # Find a (N, H) shape legal on SM107 (mxfp4w8a_k64) that K-splits on SM100 (mxfp4w8a)
        # or is non-128-aligned (valid on SM107's 32-element granule, invalid on SM100's 128).
        q_mix = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)
        # Confirm SM107 accepts (I=64, H=256) and arch=None does NOT reject it before device check
        cfg = _cfg(
            quant=q_mix,
            backend_cfg=BatchInvariantFp4Config(),
            intermediate_size=64,
            hidden_size=256,
        )
        check_static_support("fp4", arch=None, config=cfg)
        assert BatchInvariantFp4Config.supported(107, cfg)
        assert not BatchInvariantFp4Config.supported(100, cfg)

        # Also test a shape where chunks_for differs between mxfp4w8a and mxfp4w8a_k64 if one exists
        for H in (2048, 4096, 8192, 16384):
            for I in (128, 256, 512):
                if (
                    chunks_for(2 * I, H, "mxfp4w8a") > 1
                    and chunks_for(2 * I, H, "mxfp4w8a_k64") == 1
                    and chunks_for(H, I, "mxfp4w8a_k64") == 1
                ):
                    diff_cfg = _cfg(
                        quant=q_mix,
                        backend_cfg=BatchInvariantFp4Config(),
                        intermediate_size=I,
                        hidden_size=H,
                    )
                    check_static_support("fp4", arch=None, config=diff_cfg)
                    assert BatchInvariantFp4Config.supported(107, diff_cfg)
                    assert not BatchInvariantFp4Config.supported(100, diff_cfg)
                    break

    def test_fp4_instance_supported_honors_self_intermediate(self):
        q_mx = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)
        # backend_cfg does NOT carry intermediate="static"; instance itself does
        cfg = _cfg(quant=q_mx, backend_cfg=BatchInvariantFp4Config())
        assert BatchInvariantFp4Config.supported(100, cfg)
        static_inst = BatchInvariantFp4Config(intermediate="static")
        assert not static_inst.supported(100, cfg)
        with pytest.raises(BatchInvariantUnsupportedError, match="static"):
            static_inst.supported(100, cfg, raise_on_unsupported=True)

    def test_jit_source_closure_excludes_host_static_support_and_runners(self):
        import os

        from flashinfer.batch_invariant import jit

        srcs = jit.module_sources("batch_invariant_moe")
        names = [os.path.basename(s) for s in srcs]
        assert "static_support.py" not in names
        assert not any(n.startswith("runner") for n in names)
        assert not any("fp8_" in n for n in names)
