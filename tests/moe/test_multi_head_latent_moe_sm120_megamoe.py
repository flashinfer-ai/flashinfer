# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""End-to-end API unit tests for SM120 L2-resident MegaMoE backends (BF16, W8A8 FP8, W4A4 NVFP4)."""

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import (
    multi_head_latent_moe,
    prepare_multi_head_latent_moe_weights as prepare_weights,
)


def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def _reference_multi_head_latent_moe(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float = 1.0,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
) -> torch.Tensor:
    T, H, D = x.shape
    E = router_weight.shape[1]
    logits = torch.einsum("thd,hed->the", x.float(), router_weight.float())
    scores = torch.sigmoid(logits)
    _, topk_idx = torch.topk(scores + expert_bias.float().unsqueeze(0), top_k, dim=-1)
    topk_w = scores.gather(-1, topk_idx)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * route_scale
    out = torch.zeros((T, H, D), dtype=torch.float32, device=x.device)
    for h in range(H):
        for t in range(T):
            xt = x[t, h].float()
            acc = torch.zeros(D, dtype=torch.float32, device=x.device)
            for k in range(top_k):
                e = int(topk_idx[t, h, k].item())
                g_id = h * E + e
                g = (xt @ w_gate[g_id].float()).clamp(max=swiglu_limit)
                u = (xt @ w_up[g_id].float()).clamp(-swiglu_limit, swiglu_limit)
                act = g * torch.sigmoid(swiglu_alpha * g) * (u + 1.0)
                acc += topk_w[t, h, k] * (act @ w_down[g_id].float())
            out[t, h] = acc
    return out.to(torch.bfloat16)


@pytest.mark.skipif(not _is_sm120(), reason="Requires SM120 Blackwell GPU")
@pytest.mark.parametrize(
    "backend,dim,inter,top_k,min_cos,max_rel_l2",
    [
        ("sm120_bf16_l2", 256, 1280, 6, 0.9999, 0.015),
        ("sm120_bf16_l2", 128, 512, 4, 0.9999, 0.015),
        ("sm120_fp8", 256, 1280, 6, 0.997, 0.08),
        ("sm120_fp8", 128, 512, 4, 0.997, 0.08),
        ("sm120_nvfp4", 256, 1280, 6, 0.975, 0.25),
        ("sm120_bf16_l2", 512, 2048, 8, 0.9999, 0.015),
        ("sm120_fp8", 512, 2048, 8, 0.997, 0.08),
        ("sm120_nvfp4", 512, 2048, 8, 0.975, 0.25),
    ],
)
def test_sm120_megamoe_api_parity(
    backend: str, dim: int, inter: int, top_k: int, min_cos: float, max_rel_l2: float
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    T, H, E = 64, 2, 8
    G = H * E
    x = torch.randn((T, H, dim), dtype=torch.bfloat16, device=device) * 0.5
    w_gate = torch.randn((G, dim, inter), dtype=torch.bfloat16, device=device) * 0.04
    w_up = torch.randn((G, dim, inter), dtype=torch.bfloat16, device=device) * 0.04
    w_down = torch.randn((G, inter, dim), dtype=torch.bfloat16, device=device) * 0.04
    router_weight = torch.randn((H, E, dim), dtype=torch.bfloat16, device=device) * 0.1
    expert_bias = torch.zeros((H, E), dtype=torch.float32, device=device)

    ref = _reference_multi_head_latent_moe(
        x, w_gate, w_up, w_down, router_weight, expert_bias, top_k=top_k
    )
    prepared = prepare_weights(w_gate, w_up, w_down, router_weight, backend=backend)
    cand = multi_head_latent_moe(x, prepared, expert_bias, top_k=top_k)

    assert torch.isfinite(cand).all()
    a, b = ref.float().reshape(-1), cand.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel_l2 = (a - b).norm().item() / max(a.norm().item(), 1e-12)
    assert cos >= min_cos, f"{backend}: cos={cos:.6f} < {min_cos}"
    assert rel_l2 <= max_rel_l2, f"{backend}: rel_l2={rel_l2:.6f} > {max_rel_l2}"


@pytest.mark.skipif(not _is_sm120(), reason="Requires SM120 Blackwell GPU")
@pytest.mark.parametrize("backend", ["sm120_bf16_l2", "sm120_fp8", "sm120_nvfp4"])
def test_sm120_megamoe_empty_input(backend: str):
    device = torch.device("cuda")
    H, E, D, I = 2, 8, 256, 1280
    G = H * E
    w_gate = torch.randn((G, D, I), dtype=torch.bfloat16, device=device) * 0.04
    w_up = torch.randn((G, D, I), dtype=torch.bfloat16, device=device) * 0.04
    w_down = torch.randn((G, I, D), dtype=torch.bfloat16, device=device) * 0.04
    router_weight = torch.randn((H, E, D), dtype=torch.bfloat16, device=device) * 0.1
    expert_bias = torch.zeros((H, E), dtype=torch.float32, device=device)
    prepared = prepare_weights(w_gate, w_up, w_down, router_weight, backend=backend)
    out = multi_head_latent_moe(
        torch.empty((0, H, D), dtype=torch.bfloat16, device=device),
        prepared,
        expert_bias,
        top_k=6,
    )
    assert out.shape == (0, H, D)


@pytest.mark.skipif(not _is_sm120(), reason="Requires SM120 Blackwell GPU")
def test_sm120_nvfp4_small_amplitude_accuracy():
    """Verify NVFP4 preserves accuracy when SwiGLU7 hidden blocks have small amplitudes."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    T, H, E, D, I, top_k = 256, 2, 16, 512, 2048, 8
    G = H * E
    x = torch.randn((T, H, D), dtype=torch.bfloat16, device=device) * 0.02
    w_gate = torch.randn((G, D, I), dtype=torch.bfloat16, device=device) * 0.03
    w_up = torch.randn((G, D, I), dtype=torch.bfloat16, device=device) * 0.03
    w_down = torch.randn((G, I, D), dtype=torch.bfloat16, device=device) * 0.03
    router_weight = torch.randn((H, E, D), dtype=torch.bfloat16, device=device) * 0.08
    expert_bias = torch.zeros((H, E), dtype=torch.float32, device=device)

    ref = _reference_multi_head_latent_moe(
        x, w_gate, w_up, w_down, router_weight, expert_bias, top_k=top_k
    )
    prepared = prepare_weights(
        w_gate, w_up, w_down, router_weight, backend="sm120_nvfp4"
    )
    cand = multi_head_latent_moe(x, prepared, expert_bias, top_k=top_k)

    assert torch.isfinite(cand).all()
    a, b = ref.float().reshape(-1), cand.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel_l2 = (a - b).norm().item() / max(a.norm().item(), 1e-12)
    assert cos >= 0.98, f"sm120_nvfp4 small_amp: cos={cos:.6f} < 0.98"
    assert rel_l2 <= 0.21, f"sm120_nvfp4 small_amp: rel_l2={rel_l2:.6f} > 0.21"
