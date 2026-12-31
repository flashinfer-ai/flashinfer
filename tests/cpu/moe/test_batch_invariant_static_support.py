# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Minimal CPU-only tests verifying batch-invariant static support checks run without GPU or CuTe-DSL."""

from __future__ import annotations

import os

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
    RoutingConfig,
    SwiGLU,
)
from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantBf16Runner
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
    hidden_size: int | None = 512,
    num_experts: int = 8,
    top_k: int = 2,
    routing_method: RoutingMethodType = RoutingMethodType.Renormalize,
) -> MoEConfig:
    return MoEConfig(
        routing=RoutingConfig(
            num_experts=num_experts, top_k=top_k, method=routing_method
        ),
        quant=quant,
        experts=ExpertConfig(
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
        ),
        activation=SwiGLU(),
        backend=BackendOptions((backend_cfg,)),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )


def test_expert_config_hidden_size_is_optional_and_keyword_only():
    assert ExpertConfig(intermediate_size=256).hidden_size is None
    assert ExpertConfig(intermediate_size=256, hidden_size=4096).hidden_size == 4096
    with pytest.raises(TypeError):
        ExpertConfig(256, 0, None, 0, 4096)  # type: ignore[misc]


@pytest.mark.parametrize("cfg_cls", ALL_BI_CONFIGS)
def test_arch_only_supported_and_raise_on_unsupported(cfg_cls):
    assert not hasattr(cfg_cls, "unsupported_reason")
    for arch in (100, 103, 107):
        assert cfg_cls.supported(arch) is True
        assert cfg_cls.supported(arch, raise_on_unsupported=True) is True
    for arch in (80, 90, 120):
        assert cfg_cls.supported(arch) is False
        with pytest.raises(BatchInvariantUnsupportedError, match=f"sm_{arch}"):
            cfg_cls.supported(arch, raise_on_unsupported=True)


@pytest.mark.parametrize(
    "cfg_cls,runner_cls,quant,bad_h",
    [
        (
            BatchInvariantBf16Config,
            BatchInvariantBf16Runner,
            QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            516,
        ),
        (
            BatchInvariantFp8PerTensorConfig,
            BatchInvariantFp8PerTensorRunner,
            QuantConfig(
                weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
            ),
            520,
        ),
        (
            BatchInvariantFp8BlockConfig,
            BatchInvariantFp8BlockRunner,
            QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
            528,
        ),
        (
            BatchInvariantFp8BlockConfig,
            BatchInvariantFp8BlockRunner,
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            576,
        ),
        (
            BatchInvariantFp4Config,
            BatchInvariantFp4Runner,
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            528,
        ),
        (
            BatchInvariantW4A16Config,
            BatchInvariantW4A16Runner,
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
            576,
        ),
    ],
)
def test_cpu_static_check_and_runner_reuse(cfg_cls, runner_cls, quant, bad_h):
    ok_none = _cfg(quant=quant, backend_cfg=cfg_cls(), hidden_size=None)
    ok_h = _cfg(quant=quant, backend_cfg=cfg_cls(), hidden_size=512)
    bad = _cfg(quant=quant, backend_cfg=cfg_cls(), hidden_size=bad_h)

    assert cfg_cls.supported(100, ok_none) is True
    assert cfg_cls.supported(100, ok_h) is True
    assert cfg_cls.supported(100, bad) is False
    with pytest.raises(BatchInvariantUnsupportedError):
        cfg_cls.supported(100, bad, raise_on_unsupported=True)

    # Runner runs static checks before check_device()
    with pytest.raises(BatchInvariantUnsupportedError) as e_bad:
        runner_cls(bad, torch.device("cpu")).check_support()
    assert "cpu" not in str(e_bad.value).lower()
    with pytest.raises(BatchInvariantUnsupportedError, match="cpu"):
        runner_cls(ok_h, torch.device("cpu")).check_support()


def test_fp4_instance_intermediate_and_sm107_mixed_granule():
    from flashinfer.fused_moe.batch_invariant.static_support import check_static_support

    q_mx = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)
    cfg_mx = _cfg(quant=q_mx, backend_cfg=BatchInvariantFp4Config())
    assert BatchInvariantFp4Config.supported(100, cfg_mx)
    static_inst = BatchInvariantFp4Config(intermediate="static")
    assert not static_inst.supported(100, cfg_mx)
    with pytest.raises(BatchInvariantUnsupportedError, match="static"):
        static_inst.supported(100, cfg_mx, raise_on_unsupported=True)

    q_mix = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)
    cfg_mix = _cfg(
        quant=q_mix,
        backend_cfg=BatchInvariantFp4Config(),
        intermediate_size=64,
        hidden_size=256,
    )
    check_static_support("batch_invariant_fp4", arch=None, config=cfg_mix)
    assert BatchInvariantFp4Config.supported(107, cfg_mix)
    assert not BatchInvariantFp4Config.supported(100, cfg_mix)

    ksplit = _cfg(
        quant=QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
        backend_cfg=BatchInvariantFp8BlockConfig(),
        intermediate_size=128,
        hidden_size=16384,
    )
    assert not BatchInvariantFp8BlockConfig.supported(100, ksplit)
    with pytest.raises(BatchInvariantUnsupportedError, match="one chunk"):
        BatchInvariantFp8BlockConfig.supported(100, ksplit, raise_on_unsupported=True)

    # With config, arch refusal names the resolved pair class rather than the group.
    mxfp8_ok = _cfg(
        quant=QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
        backend_cfg=BatchInvariantFp8BlockConfig(),
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="moe\\.mxfp8.*sm_90"):
        BatchInvariantFp8BlockConfig.supported(90, mxfp8_ok, raise_on_unsupported=True)


def test_jit_source_closure_excludes_host_static_support_and_runners():
    from flashinfer.batch_invariant import jit

    names = [os.path.basename(s) for s in jit.module_sources("batch_invariant_moe")]
    assert "static_support.py" not in names
    assert not any(n.startswith("runner") for n in names)
    assert not any("fp8_" in n for n in names)


def test_declarative_support_table_and_single_entrypoint():
    from flashinfer.fused_moe.batch_invariant import static_support as ss

    assert not hasattr(ss, "is_statically_supported")
    assert len(ss.STATIC_SUPPORT_SPECS) == 8
    table = ss.format_support_table()
    lines = table.splitlines()
    assert len(lines) == 2 + len(ss.STATIC_SUPPORT_SPECS)
    for spec in ss.STATIC_SUPPORT_SPECS:
        assert f"`{spec.config_name}`" in table
        assert f"`{spec.quant_pair[0]}×{spec.quant_pair[1]}`" in table
