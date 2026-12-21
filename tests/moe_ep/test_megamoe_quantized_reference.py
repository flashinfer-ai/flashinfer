# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Independent numerical checks for the native, non-BI MegaMoE providers."""

import os

import pytest
import torch

from ._megamoe_bi_helpers import require_cuda

pytestmark = pytest.mark.gpu
_HIDDEN = 384
_MX_KINDS = ("mxfp4", "mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2")


def _problem(intermediate):
    from flashinfer.moe_ep import MoEWeightPack

    generator = torch.Generator(device="cuda").manual_seed(732)
    kwargs = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    x = torch.randn(257, _HIDDEN, **kwargs)
    scores = torch.rand(257, 3, device="cuda", generator=generator)
    scores /= scores.sum(dim=1, keepdim=True)
    scores[19].zero_()
    scores[20, 1] = 0
    ids = torch.arange(3, device="cuda").expand(33, 3).contiguous()
    weights = MoEWeightPack(
        w13=torch.randn(4, 2 * intermediate, _HIDDEN, **kwargs) * 0.05,
        w2=torch.randn(4, _HIDDEN, intermediate, **kwargs) * 0.05,
    )
    return x[:33], scores[:33], ids, weights


def _config(kind, provider, early, intermediate):
    from flashinfer import moe_ep

    rubin = torch.cuda.get_device_capability() == (10, 7)
    genphase = provider == "genphase"
    common = dict(
        intermediate_size=intermediate,
        top_k=3,
        gate_up_clamp=2.5,
        apply_routing_weights_before_fc2=early,
        kernel_variant="genphase" if genphase else "inference",
    )
    if kind == "nvfp4":
        common.update(
            input_norm_const=1.7,
            fc1_alpha=torch.tensor([0.75, 1.0, 1.25, 2.0], device="cuda"),
            fc2_alpha=torch.tensor([1.5, 0.75, 1.0, 1.25], device="cuda"),
            fc1_norm_const=torch.tensor([1.0, 1.25, 0.75, 1.5], device="cuda"),
        )
    if rubin:
        common.update(
            cluster_shape_mn=(4, 1) if genphase else (2, 1), fc2_use_bulk=genphase
        )
        if kind == "nvfp4":
            return moe_ep.Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
        if kind == "mxfp4":
            return moe_ep.Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
        if kind == "mxfp4_mxfp8":
            return moe_ep.Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
        return moe_ep.Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(kind=kind, **common)
    if kind == "nvfp4":
        if provider == "legacy":
            common["kernel_name"] = "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"
        return moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
    if kind == "mxfp4_mxfp8" and not genphase:
        return moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
    return moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(kind=kind, **common)


def _plain_quantized_weights(weights, intermediate):
    """Independent plain quantization, before any provider's weight transform."""
    import torch
    from flashinfer.moe_ep import MoEWeightPack
    from tests.moe_ep.test_nvfp4_cutedsl_kernel_vs_reference import (
        _plain_nvfp4_from_bf16,
    )

    plain = _plain_nvfp4_from_bf16(
        dict(w13=weights.w13, w2=weights.w2, intermediate=intermediate)
    )

    def canonical(tensor):
        # The oracle consumes [gate16, up16] stripes, while the public pack is
        # [all gates, all ups]. Invert only that row permutation; packed K and
        # the plain scale columns remain untouched by the provider layout.
        experts, rows, cols = tensor.shape
        raw = tensor.view(torch.uint8)
        return (
            raw.view(experts, intermediate // 16, 2, 16, cols)
            .transpose(1, 2)
            .contiguous()
            .view(experts, rows, cols)
            .view(tensor.dtype)
        )

    q1, sf1, q2, sf2 = plain
    return (
        MoEWeightPack(w13=canonical(q1), w2=q2, w13_scale=canonical(sf1), w2_scale=sf2),
        plain,
    )


def _nvfp4_reference(
    packed, scales, ids, scores, plain, config, hidden, intermediate, early
):
    import torch
    from tests.moe_ep.test_nvfp4_cutedsl_kernel_vs_reference import (
        _torch_nvfp4_mega_reference,
    )

    q1, sf1, q2, sf2 = plain
    kwargs = dict(
        act_packed=packed,
        act_sf=scales,
        fc1_weight=q1,
        fc1_sf=sf1,
        fc2_weight=q2,
        fc2_sf=sf2,
        hidden=hidden,
        intermediate=intermediate,
        gate_up_clamp=config.gate_up_clamp,
        fc1_alpha=config.fc1_alpha,
        fc2_alpha=config.fc2_alpha,
        fc1_norm_const=config.fc1_norm_const,
    )
    if early:
        return _torch_nvfp4_mega_reference(topk_idx=ids, topk_weights=scores, **kwargs)
    # The existing oracle applies weights before FC2. Run it with one unweighted
    # route at a time to obtain the BF16 wire terms, then apply late weights.
    # BF16 x FP32 products are exact in FP64; round after each ordered addition.
    acc = torch.zeros(ids.shape[0], hidden, device=packed.device, dtype=torch.float32)
    for slot in range(ids.shape[1]):
        term = _torch_nvfp4_mega_reference(
            topk_idx=ids[:, slot : slot + 1],
            topk_weights=torch.ones_like(scores[:, slot : slot + 1]),
            **kwargs,
        )
        acc = (acc.double() + term.double() * scores[:, slot, None].double()).float()
    return acc.bfloat16()


def _mx_reference(q, sf, ids, scores, packed, kind, early):
    """Canonical prepacked operands; no production weight transform or FC kernels."""
    from .sm107_test_utils import quantize
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        scale_to_f32,
        unpack_fp4_to_f32,
    )

    def dequant(data, scale, *, weight=False):
        values = (
            unpack_fp4_to_f32(data)
            if kind == "mxfp4" or (weight and kind == "mxfp4_mxfp8")
            else data.float()
        )
        return values * scale_to_f32(scale).repeat_interleave(32, dim=-1)

    x = dequant(q, sf)
    acc = torch.zeros_like(x)
    for slot in range(ids.shape[1]):
        wire = torch.zeros_like(x, dtype=torch.bfloat16)
        for expert in range(packed.w13.shape[0]):
            rows = (ids[:, slot] == expert).nonzero(as_tuple=True)[0]
            if not rows.numel():
                continue
            w13 = dequant(packed.w13[expert], packed.w13_scale[expert], weight=True)
            w2 = dequant(packed.w2[expert], packed.w2_scale[expert], weight=True)
            gate, up = (x[rows] @ w13.T).chunk(2, dim=-1)
            gate, up = gate.clamp(max=2.5), up.clamp(-2.5, 2.5)
            act = (up * gate) * torch.sigmoid(gate)
            if early:
                act *= scores[rows, slot, None]
            aq, asf = quantize(act, kind)
            wire[rows] = (dequant(aq, asf) @ w2.T).bfloat16()
        if early:
            acc = acc + wire.float()
        else:
            weight = torch.where(ids[:, slot] >= 0, scores[:, slot], 0.0)
            acc = (acc.double() + wire.double() * weight[:, None].double()).float()
    return acc.bfloat16()


@pytest.fixture
def _ieee_matmul():
    import torch

    # Use the public precision API: some Torch builds expose an allow_tf32
    # setter without a getter, which makes monkeypatch restoration invalid.
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize(
    "kind,provider",
    [
        (kind, provider)
        for kind in ("nvfp4", *_MX_KINDS)
        for provider in ("standard", "genphase")
    ]
    + [("nvfp4", "legacy")],
)
@pytest.mark.parametrize("early", (False, True))
def test_megamoe_quantized_reference(kind, provider, early, monkeypatch, _ieee_matmul):
    from flashinfer import moe_ep
    from .sm107_test_utils import quantize, weight_pack

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")
    require_cuda()
    rubin = torch.cuda.get_device_capability() == (10, 7)
    if (kind == "mxfp4" and not rubin) or (provider == "legacy" and rubin):
        pytest.skip("provider unavailable on this architecture")
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    intermediate = 192 if kind == "nvfp4" else 384
    config = _config(kind, provider, early, intermediate)
    x, scores, ids, weights = _problem(intermediate)
    if kind == "nvfp4":
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            nvfp4_quantize_per_block_16,
        )
        from .test_nvfp4_cutedsl_kernel_vs_reference import _oracle_atol

        packed, plain = _plain_quantized_weights(weights, intermediate)
        q, sf = nvfp4_quantize_per_block_16(x.float(), config.input_norm_const)
        expected = _nvfp4_reference(
            q, sf, ids, scores, plain, config, _HIDDEN, intermediate, early
        )
    else:
        packed, _, _ = weight_pack(weights.w13, weights.w2, kind)
        q, sf = quantize(x, kind)
        expected = _mx_reference(q, sf, ids, scores, packed, kind, early)

    layer = moe_ep.MoEEpMegaLayer(
        bootstrap=moe_ep.BootstrapConfig(rank=0, world_size=1, auto_bootstrap=False),
        fleet_params=moe_ep.FleetParams(
            num_experts=4, max_tokens_per_rank=33, token_hidden_size=_HIDDEN
        ),
        weights=packed,
        backend=moe_ep.MegaConfig(config, quantize_input=False),
    )
    try:
        actual = layer.forward(moe_ep.MoEEpTensors(q, ids, scores, scales=sf))
        assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
        error = (
            actual.float() - expected.float()
        ).norm() / expected.float().norm().clamp_min(1e-6)
        if kind == "nvfp4":
            torch.testing.assert_close(
                actual.float(),
                expected.float(),
                rtol=0.05,
                atol=_oracle_atol(expected.float().abs().max().item()),
            )
        assert error.item() < (0.06 if kind == "mxfp4" else 0.02)
    finally:
        layer.destroy()
