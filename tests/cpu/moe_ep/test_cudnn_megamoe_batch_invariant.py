# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the rollout adapter and real cuDNN configs without launching CUDA."""

from dataclasses import replace
import json
import sys
import weakref

import cudnn
import pytest
import torch

from flashinfer import moe_ep
from flashinfer.moe_ep.core.kernel import registry
from flashinfer.moe_ep.core.selection import Collective

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("host_only_cuda")]

_BF16 = moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig
_NVFP4 = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
_MXFP8 = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
_W8A16 = moe_ep.Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
_BOOTSTRAP = moe_ep.BootstrapConfig(rank=0, world_size=1, auto_bootstrap=False)
_FLEET = moe_ep.FleetParams(num_experts=2, token_hidden_size=128, max_tokens_per_rank=8)


@pytest.mark.parametrize(
    "cls,options,w,a",
    [
        (_BF16, {}, "bf16", "bf16"),
        (_NVFP4, {}, "nvfp4", "nvfp4"),
        (
            _NVFP4,
            {"kernel_name": "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"},
            "nvfp4",
            "nvfp4",
        ),
        (moe_ep.Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig, {}, "nvfp4", "nvfp4"),
        (moe_ep.Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, {}, "mxfp4", "mxfp4"),
        (moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, {}, "mxfp4", "mxfp8"),
        (moe_ep.Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, {}, "mxfp4", "mxfp8"),
        (_MXFP8, {"kind": "mxfp4_mxfp8"}, "mxfp4", "mxfp8"),
        (_MXFP8, {}, "mxfp8", "mxfp8"),
        (_MXFP8, {"kind": "mxfp8_e5m2"}, "mxfp8_e5m2", "mxfp8_e5m2"),
        (moe_ep.Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig, {}, "mxfp8", "mxfp8"),
        (moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig, {}, "nvfp4", "bf16"),
        (_W8A16, {}, "mxfp8", "bf16"),
        (_W8A16, {"kind": "bf16_mxfp8_e5m2"}, "mxfp8_e5m2", "bf16"),
    ],
)
def test_only_bi_routes_to_cudnn(cls, options, w, a, monkeypatch):
    config = cls(256, 2, batch_invariant=True, gate_up_clamp=-2.5, **options)
    native = registry._MEGA_KERNEL_REGISTRY[config.kernel_name]
    # Direct construction of a native backend must also fail closed.
    with pytest.raises(ValueError, match="cuDNN MoeEp"):
        native(config)
    sentinel = object()
    monkeypatch.setattr(native, "create", lambda config: sentinel)
    assert (
        registry.create_mega_kernel(replace(config, batch_invariant=False)) is sentinel
    )
    kernel = registry.create_mega_kernel(config)
    kernel.bind_ep_bootstrap(_BOOTSTRAP)
    ws = kernel.prepare_workspace(_BOOTSTRAP, _FLEET)
    try:
        assert isinstance(ws.op, cudnn.MoeEp)
        cfg = ws.op.config
        assert cfg.batch_invariant
        assert cfg.parallel.ep_group is None
        assert cfg.parallel.max_tokens_per_rank == 8
        assert cfg.model == cudnn.MoeEpModelConfig(
            num_experts=2, hidden_size=128, intermediate_size=256, top_k=2
        )
        assert cfg.data_path.operand_format == cudnn.MoeFormat(w)
        assert (
            cfg.data_path.activation_format or cfg.data_path.operand_format
        ) == cudnn.MoeFormat(a)
        assert cfg.data_path.gate_up_clamp == 2.5
        assert cfg.data_path.apply_topk_in_fc1 == getattr(
            config, "apply_routing_weights_before_fc2", True
        )
        assert (
            json.loads(kernel.batch_invariant_fingerprint(_FLEET))["provider"]
            == "cudnn.MoeEp"
        )
    finally:
        kernel.destroy(ws)


@pytest.mark.parametrize(
    "cls,options,field",
    [
        (_BF16, dict(activation="situ", situ_beta=1.0), "activation"),
        (_BF16, dict(swiglu_alpha=1.7, swiglu_beta=1.0), "swiglu_alpha"),
        (_BF16, dict(finalize_mode=moe_ep.FinalizeMode.NONE), "finalize_mode"),
        (_BF16, dict(activation_clamp=2.0, gate_up_clamp=1.0), "disagree"),
        (_BF16, dict(enable_in_kernel_fc2_reduce=True), "in_kernel_fc2_reduce"),
        (_BF16, dict(knobs={"load_balance_mode": "static"}), "knobs"),
        (_BF16, dict(batch_invariant=1), "bool"),
        (_BF16, dict(knobs="unknown"), "knobs"),
        (_BF16, dict(kernel_name=_NVFP4.kernel_name), "kernel_name"),
        (
            _NVFP4,
            dict(shared_expert=moe_ep.Sm100SharedExpertConfig(128)),
            "shared_expert",
        ),
        (
            moe_ep.Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
            dict(activation="clamped_relu2"),
            "activation",
        ),
        (_NVFP4, dict(input_norm_const=2.0), "input_norm_const"),
        (_NVFP4, dict(combine_dtype="mxfp8"), "combine_dtype"),
        (_NVFP4, dict(fc1_alpha=torch.ones(2)), "fc1_alpha"),
        (_NVFP4, dict(enable_fc1_activation_per_token_scale=True), "per_token"),
        (_MXFP8, dict(kernel_variant="genphase"), "kernel_variant"),
        (_MXFP8, dict(apply_routing_weights_before_fc2=False), "apply_routing"),
        (_MXFP8, dict(kind="nvfp4"), "kind"),
        (_MXFP8, dict(intermediate_size=384), "intermediate"),
        (_MXFP8, dict(top_k=33), "top_k"),
    ],
)
def test_unsupported_options_do_not_change_arithmetic(cls, options, field):
    with pytest.raises(ValueError, match=field):
        cls(
            **dict(
                dict(intermediate_size=256, top_k=2, batch_invariant=True), **options
            )
        )


@pytest.mark.parametrize(
    "config",
    [
        _BF16(256, 2, batch_invariant=True),
        _NVFP4(
            256,
            2,
            batch_invariant=True,
            kernel_name="sm100_nvfp4_nvfp4_bf16_cutedsl_legacy",
        ),
    ],
)
def test_unavailable_cudnn_does_not_fall_back(monkeypatch, config):
    monkeypatch.setattr(cudnn, "MoeEpDataPathConfig", None)
    with pytest.raises(ImportError, match="nvidia-cudnn-frontend>=1.36"):
        registry.create_mega_kernel(config)


def test_legacy_nvfp4_uses_cudnn_without_native_shims(monkeypatch):
    # Exercise checkpoint conversion, workspace selection and rollout. Neither
    # the retained NVFP4 shim nor its tuning cache is a dependency of BI.
    for name in (
        "sm100.cutedsl_megamoe.pre_unification",
        "sm100.cutedsl_megamoe.sources",
        "sm107.cutedsl_megamoe",
    ):
        monkeypatch.setitem(sys.modules, f"flashinfer.moe_ep.shims.{name}", None)
    config = _NVFP4(
        64, 2, kernel_name="sm100_nvfp4_nvfp4_bf16_cutedsl_legacy", batch_invariant=True
    )
    weights = moe_ep.MoEWeightPack(
        torch.ones((2, 128, 128), dtype=torch.bfloat16),
        torch.ones((2, 128, 64), dtype=torch.bfloat16),
    )
    calls = []

    def rollout(op, x, fc1, fc2, ids, scores):
        calls.append(op)
        assert op.config.batch_invariant
        assert fc1.format == fc2.format == cudnn.MoeFormat.NVFP4
        assert ids.tolist() == [[1, 0]] and scores.tolist() == [[0.75, 0.0]]
        return x.clone()

    monkeypatch.setattr(cudnn.MoeEp, "__call__", rollout)
    layer = moe_ep.MoEEpLayer(
        _BOOTSTRAP, _FLEET, weights, backend=moe_ep.MegaConfig(config)
    )
    try:
        t = _request()
        layer.forward(t)
        workspace = layer.create_workspace(4)
        layer.stage_inputs(t, workspace=workspace)
        layer.compute_staged(output=None)
        assert len(calls) == 2 and calls[0] is not calls[1]
        assert layer.batch_invariant_fingerprint == registry.create_mega_kernel(
            replace(config, kernel_name=_NVFP4.kernel_name)
        ).batch_invariant_fingerprint(_FLEET)
    finally:
        layer.destroy()


def _layer(transformed=None):
    config = _BF16(64, 2, batch_invariant=True)
    weights = None
    if transformed is None:
        weights = moe_ep.MoEWeightPack(
            torch.arange(2 * 128 * 128).view(2, 128, 128).bfloat16(),
            torch.zeros((2, 128, 64), dtype=torch.bfloat16),
        )
    return moe_ep.MoEEpLayer(
        _BOOTSTRAP,
        _FLEET,
        weights,
        backend=moe_ep.MegaConfig(
            config,
            preprocess_weights=transformed is None,
            transformed_weights=transformed,
        ),
    )


def _request():
    return moe_ep.MoEEpTensors(
        torch.ones((1, 128), dtype=torch.bfloat16),
        torch.tensor([[1, -1]], dtype=torch.int32),
        torch.tensor([[0.75, float("nan")]]),
    )


def test_staging_masks_reuse_and_close(monkeypatch):
    calls, closed = [], []

    def launch(op, x, w1, w2, ids, scores):
        calls.append((op, w1, w2))
        assert ids.tolist() == [[1, 0]]
        assert scores.tolist() == [[0.75, 0.0]]
        return x.clone()

    monkeypatch.setattr(cudnn.MoeEp, "__call__", launch)
    monkeypatch.setattr(cudnn.MoeEp, "close", lambda op: closed.append(op))
    layer = _layer()
    t = _request()
    try:
        saved = layer.get_transformed_weights()
        assert saved.fc1[0, 1, 0].item() == 1
        assert saved.fc2.shape == (2, 64, 128)
        layer.stage_inputs(t)
        t.hidden_states.zero_()
        assert layer.compute_staged(output=None).count_nonzero() == 128
        out = torch.ones((3, 128), dtype=torch.bfloat16)
        assert layer.forward(replace(t, output=out)).data_ptr() == out.data_ptr()
        assert out[0].count_nonzero() == 0 and out[1:].count_nonzero() == 256
        assert t.topk_ids.tolist() == [[1, -1]] and torch.isnan(t.topk_weights[0, 1])
        assert calls[0][0] is calls[1][0]
        # Ordinary forwards borrow activations only until the call returns.
        source = weakref.ref(t.hidden_states)
        del t
        assert source() is None
    finally:
        layer.destroy()
        layer.destroy()
    restored = _layer(saved)
    try:
        restored.forward(_request())
        assert all(w1 is saved.fc1 and w2 is saved.fc2 for _, w1, w2 in calls)
        assert calls[-1][0] is not calls[0][0]
    finally:
        restored.destroy()
    assert closed == [calls[0][0], calls[-1][0]]
    with pytest.raises(ValueError, match="original MoEWeightPack"):
        _layer(((None, None), (None, None)))


def test_retry_after_failed_launch_repeats_adapter_preflight(monkeypatch):
    layer = _layer()
    t = _request()
    gathers, launches = [], []

    def gather(self, error):
        gathers.append(error)
        return [error, None]

    def launch(op, x, *args):
        launches.append(op)
        if len(launches) == 1:
            raise RuntimeError("injected pack failure")
        return x.clone()

    monkeypatch.setattr(cudnn.MoeEp, "__call__", launch)
    monkeypatch.setattr(Collective, "gather", gather)
    try:
        # Simulate EP agreement only, leaving the real operator configuration intact.
        layer._ensure_workspace()
        monkeypatch.setattr(layer._kernel, "_ep_world_size", 2)
        with pytest.raises(RuntimeError, match="pack failure"):
            layer.forward(t)
        with pytest.raises(ValueError, match="fc1_alpha"):
            layer.forward(replace(t, fc1_alpha=torch.ones(2)))
        assert len(launches) == 1 and len(gathers) == 2 and "fc1_alpha" in gathers[-1]
        layer.forward(t)
        layer.forward(t)
        assert len(launches) == 3 and len(gathers) == 3
    finally:
        layer.destroy()


def test_quantized_weights_keep_bytes_and_scale_order():
    from flashinfer.moe_ep.backends.mega.kernel.cudnn_weights import prepare_weights

    with torch.inference_mode():
        data = torch.arange(2 * 128 * 64).view(2, 128, 64).byte()
        scale = torch.arange(2 * 128 * 8).view(2, 128, 8).byte()
        pack = moe_ep.MoEWeightPack(data, data[:, :, :32], scale, scale[:, :, :4])
        w1, w2 = prepare_weights(pack, cudnn.MoeFormat.NVFP4, 64, 128)
    assert not w1.data.is_inference() and not w2.scale.is_inference()
    assert torch.equal(w1.data.transpose(1, 2), data)
    assert torch.equal(w2.scale.transpose(1, 2).view(torch.uint8), scale[:, :, :4])
