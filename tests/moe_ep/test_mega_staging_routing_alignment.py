# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 4-byte routing pointer alignment in MegaMoE staging.

``fused_quant_stage`` binds ``topk_ids`` and ``topk_weights`` with
``assumed_align=4`` and reads them element-wise. Requiring 16-byte alignment
on routing pointers caused sliced views such as ``[4, 1, 6]`` int32/fp32
batches (24-byte row stride, ``data_ptr() % 16 == 8``) to silently fall back
to the slow PyTorch staging path (issue #10694).
"""

from __future__ import annotations

import importlib

import pytest
import torch

_STAGING_MODULES = [
    (
        "flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl.staging",
        "nvfp4",
        16,
    ),
    (
        "flashinfer.moe_ep.backends.mega.kernel.sm107.mxfp8_mxfp8_bf16_cutedsl.staging",
        "mxfp8_e4m3",
        32,
    ),
    (
        "flashinfer.moe_ep.backends.mega.kernel.sm100.mxfp8_mxfp8_bf16_cutedsl.staging",
        "mxfp4_mxfp8",
        32,
    ),
]


def _sliced_routes(
    top_k: int,
    *,
    weight_dtype: torch.dtype = torch.float32,
    expected_mod16: int,
    expected_mod4: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids_buf = torch.arange(4 * top_k, device="cuda", dtype=torch.int32).reshape(
        4, 1, top_k
    )
    weights_buf = (
        torch.linspace(0.1, 1.0, 4 * top_k, device="cuda", dtype=torch.float32)
        .to(weight_dtype)
        .reshape(4, 1, top_k)
    )
    topk_ids = ids_buf[1]
    topk_weights = weights_buf[1]
    assert topk_ids.is_contiguous() and topk_weights.is_contiguous()
    assert topk_ids.data_ptr() % 16 == expected_mod16
    assert topk_ids.data_ptr() % 4 == 0
    assert topk_weights.data_ptr() % 4 == expected_mod4
    return topk_ids, topk_weights


def _patch_fused_stage(monkeypatch, replacement):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import pre_unification

    # Stagers can import the launcher directly or through the adapter re-export.
    launcher = importlib.import_module(pre_unification.fused_quant_stage.__module__)
    monkeypatch.setattr(launcher, "fused_quant_stage", replacement)
    monkeypatch.setattr(pre_unification, "fused_quant_stage", replacement)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("module_path", "quant_kind", "sf_vec"), _STAGING_MODULES)
@pytest.mark.parametrize(
    ("top_k", "expected_mod16"),
    [
        (6, 8),  # 24B stride (issue #10694 T=1, top_k=6 repro)
        (5, 4),  # 20B stride (strictly 4B-aligned, not 8B-aligned)
    ],
)
def test_4byte_aligned_routes_take_fused_stage(
    monkeypatch,
    module_path: str,
    quant_kind: str,
    sf_vec: int,
    top_k: int,
    expected_mod16: int,
) -> None:
    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "1")
    staging_mod = importlib.import_module(module_path)

    calls: list[tuple[int, int]] = []

    def _spy_fused_quant_stage(hidden_states, topk_ids, topk_weights, *args, **kwargs):
        calls.append((topk_ids.data_ptr(), topk_weights.data_ptr()))

    _patch_fused_stage(monkeypatch, _spy_fused_quant_stage)

    hidden = 256
    hidden_states = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    topk_ids, topk_weights = _sliced_routes(
        top_k, expected_mod16=expected_mod16, expected_mod4=0
    )

    x_out = torch.empty(
        (2, hidden // (2 if quant_kind == "nvfp4" else 1)),
        device="cuda",
        dtype=torch.uint8,
    )
    x_sf = torch.empty((2, hidden // sf_vec), device="cuda", dtype=torch.uint8)
    topk_idx_out = torch.empty((2, top_k), device="cuda", dtype=torch.int32)
    topk_weights_out = torch.empty((2, top_k), device="cuda", dtype=torch.float32)

    kwargs = {}
    if quant_kind in ("mxfp4_mxfp8", "mxfp8_e4m3"):
        kwargs["kind"] = quant_kind

    staging_mod.stage_mega_moe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        x_out,
        x_sf,
        topk_idx_out,
        topk_weights_out,
        **kwargs,
    )

    assert len(calls) == 1, (
        f"Expected fused_quant_stage for {module_path} top_k={top_k}"
    )
    assert calls[0] == (topk_ids.data_ptr(), topk_weights.data_ptr())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("module_path", "quant_kind", "sf_vec"), _STAGING_MODULES)
def test_2byte_aligned_bf16_weights_fall_back_to_torch_stage(
    monkeypatch,
    module_path: str,
    quant_kind: str,
    sf_vec: int,
) -> None:
    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "1")
    staging_mod = importlib.import_module(module_path)

    def _forbid_fused(*args, **kwargs):
        raise AssertionError(
            "fused_quant_stage must not be called for 2B-aligned weights"
        )

    _patch_fused_stage(monkeypatch, _forbid_fused)

    hidden = 256
    top_k = 5  # 5 * 2B = 10B stride => slice [1] has data_ptr() % 4 == 2
    hidden_states = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    topk_ids, topk_weights = _sliced_routes(
        top_k, weight_dtype=torch.bfloat16, expected_mod16=4, expected_mod4=2
    )

    x_out = torch.empty(
        (2, hidden // (2 if quant_kind == "nvfp4" else 1)),
        device="cuda",
        dtype=torch.uint8,
    )
    x_sf = torch.empty((2, hidden // sf_vec), device="cuda", dtype=torch.uint8)
    topk_idx_out = torch.empty((2, top_k), device="cuda", dtype=torch.int32)
    topk_weights_out = torch.empty((2, top_k), device="cuda", dtype=torch.float32)

    kwargs = {}
    if quant_kind in ("mxfp4_mxfp8", "mxfp8_e4m3"):
        kwargs["kind"] = quant_kind

    staging_mod.stage_mega_moe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        x_out,
        x_sf,
        topk_idx_out,
        topk_weights_out,
        **kwargs,
    )
    assert torch.equal(topk_idx_out[:1], topk_ids)
    assert torch.allclose(topk_weights_out[:1], topk_weights.to(torch.float32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "module_path",
    [
        "flashinfer.moe_ep.backends.mega.kernel.sm100.nvfp4_nvfp4_bf16_cutedsl.staging",
        "flashinfer.moe_ep.backends.mega.kernel.sm100.mxfp8_mxfp8_bf16_cutedsl.staging",
    ],
)
def test_batch_invariant_layout_accepts_4byte_and_rejects_2byte_routes(
    module_path: str,
) -> None:
    staging_mod = importlib.import_module(module_path)
    hidden_states = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)

    topk_ids_4b, topk_weights_4b = _sliced_routes(
        6, weight_dtype=torch.float32, expected_mod16=8, expected_mod4=0
    )
    staging_mod.require_batch_invariant_stage_layout(
        hidden_states, topk_ids_4b, topk_weights_4b
    )

    topk_ids_4b_k5, topk_weights_2b = _sliced_routes(
        5, weight_dtype=torch.bfloat16, expected_mod16=4, expected_mod4=2
    )
    with pytest.raises(ValueError, match="batch_invariant"):
        staging_mod.require_batch_invariant_stage_layout(
            hidden_states, topk_ids_4b_k5, topk_weights_2b
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_eplb_fused_routing_alignment(monkeypatch):
    from flashinfer.moe_ep import (
        EplbRouting,
        FleetParams,
        MoEEpConfigError,
        MoEEpTensors,
        Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )
    from flashinfer.moe_ep.backends.mega.kernel.sm100.standard_cutedsl import (
        StandardMxfp8Backend,
    )

    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "1")
    fleet = FleetParams(num_experts=32, max_tokens_per_rank=1, token_hidden_size=256)
    routing = EplbRouting(
        logical_to_physical_map=torch.arange(32, device="cuda").reshape(32, 1),
        logical_replica_count=torch.ones(32, device="cuda", dtype=torch.int32),
        expert_load=torch.zeros(32, device="cuda", dtype=torch.int32),
        should_record=torch.tensor(False, device="cuda"),
        num_unpadded_tokens=torch.tensor(1, device="cuda", dtype=torch.int32),
    )
    hidden = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)

    def validate(top_k, mod16, dtype, mod4):
        backend = StandardMxfp8Backend(
            Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=1024, top_k=top_k
            )
        )
        ids, scores = _sliced_routes(
            top_k, weight_dtype=dtype, expected_mod16=mod16, expected_mod4=mod4
        )
        backend.validate_eplb_routing(
            MoEEpTensors(hidden_states=hidden, topk_ids=ids, topk_weights=scores),
            fleet,
            routing,
            quantize_input=True,
        )

    validate(6, 8, torch.float32, 0)
    validate(5, 4, torch.float32, 0)
    with pytest.raises(MoEEpConfigError, match="fused BF16 staging layout"):
        validate(5, 4, torch.bfloat16, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("top_k", "expected_mod16"), [(6, 8), (5, 4)])
def test_fused_quant_stage_executes_with_4byte_aligned_routes(
    top_k: int, expected_mod16: int
) -> None:
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("fused NVFP4 staging requires SM10x")
    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.quant_stage import (
        fused_quant_stage,
    )

    hidden = 256
    hidden_states = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    topk_ids, topk_weights = _sliced_routes(
        top_k, expected_mod16=expected_mod16, expected_mod4=0
    )
    x_out = torch.empty((2, hidden // 2), device="cuda", dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    x_sf = torch.empty((2, hidden // 16), device="cuda", dtype=torch.float8_e4m3fn)
    topk_idx_out = torch.full((2, top_k), -1, device="cuda", dtype=torch.int32)
    topk_weights_out = torch.zeros((2, top_k), device="cuda", dtype=torch.float32)

    fused_quant_stage(
        hidden_states,
        topk_ids,
        topk_weights,
        x_out,
        x_sf,
        topk_idx_out,
        topk_weights_out,
        quant_type="nvfp4",
        norm_const=1.0,
    )
    torch.cuda.synchronize()
    assert torch.equal(topk_idx_out[:1], topk_ids)
    assert torch.equal(topk_weights_out[:1], topk_weights)
