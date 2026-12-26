"""Host-side contracts for the SM120 MXFP8 x MXFP8 Split-MegaMoE backend."""

from __future__ import annotations

import pytest
import torch

from flashinfer.moe_ep import BootstrapConfig, FleetParams, MoEWeightPack
from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp8_mxfp8_bf16_cutedsl import (
    Sm120Mxfp8CutedslMegaKernelBackend,
    Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights,
)
from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl.weights import (
    interleave_gate_up_8,
    to_blocked,
)


def test_config_uses_post_swiglu_intermediate() -> None:
    config = Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=2048,
        top_k=6,
        gate_up_clamp=7.0,
    )
    assert config.intermediate_size == 2048
    assert config.kernel_name == "sm120_mxfp8_mxfp8_bf16_cutedsl"
    assert config.gate_up_clamp == 7.0


def test_gate_up_interleave_is_grouped_in_eight_rows() -> None:
    rows = torch.arange(32, dtype=torch.int64).view(1, 32, 1)
    actual = interleave_gate_up_8(rows, full_width=32).flatten().tolist()
    assert actual == list(range(0, 8)) + list(range(16, 24)) + list(
        range(8, 16)
    ) + list(range(24, 32))


def test_scale_swizzle_preserves_all_bytes() -> None:
    scale = torch.arange(128 * 4, dtype=torch.int64).view(128, 4)
    blocked = to_blocked(scale)
    assert blocked.numel() == scale.numel()
    assert torch.equal(torch.sort(blocked).values, torch.sort(scale.flatten()).values)


def test_preprocess_bf16_weights_on_cpu() -> None:
    local_experts, hidden, intermediate = 2, 128, 64
    w13 = torch.randn(local_experts, 2 * intermediate, hidden, dtype=torch.bfloat16)
    w2 = torch.randn(local_experts, hidden, intermediate, dtype=torch.bfloat16)
    (fc1, fc1_sf), (fc2, fc2_sf) = preprocess_mega_weights(
        MoEWeightPack(w13=w13, w2=w2),
        hidden_size=hidden,
        intermediate_size=intermediate,
    )
    assert fc1.shape == (local_experts, 2 * intermediate, hidden)
    assert fc2.shape == (local_experts, hidden, intermediate)
    assert fc1.dtype == torch.float8_e4m3fn
    assert fc2.dtype == torch.float8_e4m3fn
    assert fc1.is_contiguous() and fc2.is_contiguous()
    assert fc1_sf.dtype == torch.float8_e8m0fnu
    assert fc2_sf.dtype == torch.float8_e8m0fnu
    assert fc1_sf.shape[0] == local_experts and fc2_sf.shape[0] == local_experts


def test_workspace_pool_key_covers_geometry(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    fleet = FleetParams(
        num_experts=128,
        max_tokens_per_rank=4096,
        token_hidden_size=2944,
    )

    def key(*, intermediate: int = 14592, top_k: int = 4, clamp: float | None = None):
        backend = Sm120Mxfp8CutedslMegaKernelBackend(
            Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=intermediate,
                top_k=top_k,
                gate_up_clamp=clamp,
            )
        )
        backend.bind_ep_bootstrap(
            BootstrapConfig(
                world_size=8,
                rank=1,
                auto_bootstrap=False,
            )
        )
        return backend._workspace_pool_key(fleet)

    assert key() == key()
    assert key(intermediate=2048) != key()
    assert key(top_k=8) != key()
    assert key(clamp=7.0) != key()


def test_backend_rejects_unsupported_flags() -> None:
    with pytest.raises(NotImplementedError):
        Sm120Mxfp8CutedslMegaKernelBackend(
            Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=128, top_k=2, enable_in_kernel_fc2_reduce=True
            )
        )
    with pytest.raises(NotImplementedError):
        Sm120Mxfp8CutedslMegaKernelBackend(
            Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=128, top_k=2, fast_math=False
            )
        )
