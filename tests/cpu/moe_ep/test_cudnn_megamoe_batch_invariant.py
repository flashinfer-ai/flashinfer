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
        (_BF16, dict(activation="relu2", gate_up_clamp=2.0), "gate_up_clamp"),
        (_BF16, dict(activation="identity", activation_clamp=2.0), "gate_up_clamp"),
        (_BF16, dict(activation="relu2", tanh_clamp_scale=16.0), "tanh_clamp_scale"),
        (
            _BF16,
            dict(activation="relu2", apply_routing_weights_before_fc2=False),
            "apply_routing",
        ),
        (_BF16, dict(activation="identity", output_dtype="fp16"), "output_dtype"),
        (_BF16, dict(output_dtype="fp32"), "output_dtype"),
        (_BF16, dict(tanh_clamp_scale=16.0), "tanh_clamp_scale"),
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
    "scale", [None, True, -1, 0, 1e-50, 1e40, float("nan"), float("inf")]
)
def test_clamped_relu2_requires_positive_fp32_scale(scale):
    with pytest.raises(ValueError, match="tanh_clamp_scale"):
        _BF16(
            64,
            2,
            batch_invariant=True,
            activation="clamped_relu2",
            tanh_clamp_scale=scale,
        )


@pytest.mark.parametrize(
    "options",
    [dict(activation="relu2"), dict(output_dtype="fp32"), dict(tanh_clamp_scale=16.0)],
)
def test_native_bf16_rejects_pointwise_options(options):
    with pytest.raises(ValueError, match="SwiGLU|batch_invariant"):
        _BF16(64, 2, **options)


def test_gated_bf16_preserves_auto_config_cache_key():
    from flashinfer.moe_ep.core.selection import plain
    from flashinfer.moe_ep.modes.auto_layer import _candidate_plain

    config = moe_ep.MegaConfig(_BF16(64, 2))
    previous = plain(config)
    fields = previous["fields"]["megakernel"]["fields"]
    del fields["tanh_clamp_scale"], fields["output_dtype"]
    assert _candidate_plain(config) == previous


def test_pointwise_auto_config_requires_same_arithmetic():
    config = _BF16(
        64, 2, batch_invariant=True, activation="clamped_relu2", tanh_clamp_scale=16.0
    )
    first = moe_ep.MegaConfig(config)
    # Two host values that encode the same FP32 scale select the same operation.
    moe_ep.AutoConfig(
        (first, moe_ep.MegaConfig(replace(config, tanh_clamp_scale=16.0 + 1e-9)))
    )
    for other in (
        replace(config, tanh_clamp_scale=8.0),
        replace(config, output_dtype="fp32"),
        replace(config, activation="relu2", tanh_clamp_scale=None),
    ):
        with pytest.raises(ValueError, match="same calculation"):
            moe_ep.AutoConfig((first, moe_ep.MegaConfig(other)))


@pytest.mark.parametrize(
    "config",
    [
        _BF16(256, 2, batch_invariant=True),
        _NVFP4(256, 2, batch_invariant=True),
    ],
)
def test_unavailable_cudnn_does_not_fall_back(monkeypatch, config):
    monkeypatch.setattr(cudnn, "MoeEpDataPathConfig", None)
    with pytest.raises(ImportError, match="nvidia-cudnn-frontend>=1.36"):
        registry.create_mega_kernel(config)


def test_retired_nvfp4_selector_is_not_registered_or_aliased():
    retired = _NVFP4.kernel_name + "_legacy"
    assert retired not in registry._MEGA_KERNEL_REGISTRY
    with pytest.raises(KeyError, match="unknown mega kernel"):
        registry.create_mega_kernel(_NVFP4(64, 2, kernel_name=retired))
    with pytest.raises(ValueError, match="kernel_name"):
        _NVFP4(64, 2, kernel_name=retired, batch_invariant=True)


def test_nvfp4_uses_cudnn_without_native_shims(monkeypatch):
    # Exercise checkpoint conversion, workspace selection and rollout.
    for name in (
        "sm100.cutedsl_megamoe.pre_unification",
        "sm100.cutedsl_megamoe.sources",
        "sm107.cutedsl_megamoe",
    ):
        monkeypatch.setitem(sys.modules, f"flashinfer.moe_ep.shims.{name}", None)
    config = _NVFP4(64, 2, batch_invariant=True)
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
        assert (
            json.loads(layer.batch_invariant_fingerprint)["provider"] == "cudnn.MoeEp"
        )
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


def test_pointwise_weights_and_output_buffers(monkeypatch):
    config = _BF16(64, 2, batch_invariant=True, activation="relu2", output_dtype="fp32")
    weights = moe_ep.MoEWeightPack(
        torch.arange(2 * 64 * 128).view(2, 64, 128).bfloat16(),
        torch.zeros((2, 128, 64), dtype=torch.bfloat16),
    )
    backend = moe_ep.MegaConfig(config)
    gated = moe_ep.MoEWeightPack(weights.w13.repeat(1, 2, 1), weights.w2)
    with pytest.raises(moe_ep.MoEEpConfigError, match="w13 must have shape"):
        moe_ep.MoEEpLayer(_BOOTSTRAP, _FLEET, gated, backend=backend)

    def launch(op, x, w1, w2, ids, scores):
        path = op.config.data_path
        assert path.act_func == "srelu" and path.output_format == cudnn.MoeFormat.FP32
        assert path.combine_format == cudnn.MoeFormat.BF16
        assert path.apply_topk_in_fc1 and path.gate_up_clamp is None
        assert torch.equal(w1, weights.w13.transpose(1, 2))
        return x.float() + 0.001

    monkeypatch.setattr(cudnn.MoeEp, "__call__", launch)
    layer = moe_ep.MoEEpLayer(_BOOTSTRAP, _FLEET, weights, backend=backend)
    try:
        t = _request()
        bad = torch.empty_like(t.hidden_states)
        with pytest.raises(moe_ep.MoEEpConfigError, match="FP32 output"):
            layer.forward(replace(t, output=bad))
        layer.stage_inputs(t)
        with pytest.raises(moe_ep.MoEEpConfigError, match="FP32 output"):
            layer.compute_staged(output=bad)
        output = torch.empty_like(bad, dtype=torch.float32)
        assert layer.compute_staged(output=output).data_ptr() == output.data_ptr()
        assert torch.equal(output, t.hidden_states.float() + 0.001)
    finally:
        layer.destroy()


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


def test_compute_capture_keeps_one_staging_buffer_per_input(monkeypatch):
    def launch(op, x, w1, w2, ids, scores):
        return x.clone()

    monkeypatch.setattr(cudnn.MoeEp, "__call__", launch)
    layer = _layer()
    try:
        t = _request()
        with torch.inference_mode():
            layer.stage_inputs(t)
            layer.compute_staged(output=None)
        workspace = layer._staged_workspace
        # Ordinary forward should reclaim staging when no graph uses it.
        layer.forward(t)
        assert not workspace.staging
        with torch.inference_mode():
            layer.stage_inputs(t)
        with monkeypatch.context() as capture:
            capture.setattr(torch.cuda, "is_available", lambda: True)
            capture.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            layer.compute_staged(output=None)
        refs = [weakref.ref(buf) for buf in workspace.staging.values()]
        assert len(refs) == 3
        layer.forward(t)
        for n in (0, 8, 1):
            batch = moe_ep.MoEEpTensors(
                t.hidden_states.expand(n, -1),
                t.topk_ids.long().expand(n, -1),
                t.topk_weights.half().expand(n, -1),
            )
            layer.stage_inputs(batch)
            assert layer.compute_staged(output=None).shape == (n, 128)
            assert len(workspace.staging) == len(refs)
            assert all(ref() is not None for ref in refs)
        with pytest.raises(moe_ep.MoEEpConfigError, match="int32 or int64"):
            layer.stage_inputs(replace(t, topk_ids=t.topk_ids.float()))
        with pytest.raises(moe_ep.MoEEpConfigError, match="floating point"):
            layer.stage_inputs(replace(t, topk_weights=t.topk_weights.int()))
    finally:
        layer.destroy()
    assert all(ref() is None for ref in refs)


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


def _packed_layer(config, weights):
    return moe_ep.MoEEpLayer(
        _BOOTSTRAP,
        _FLEET,
        weights,
        backend=moe_ep.MegaConfig(config(128, 2, batch_invariant=True)),
    )


def _packed_fp4(block):
    dtype = torch.float8_e4m3fn if block == 16 else torch.float8_e8m0fnu
    return (
        torch.full((2, 256, 64), 0x22, dtype=torch.uint8),
        torch.full((2, 128, 64), 0x22, dtype=torch.uint8),
        torch.ones((2, 256, 128 // block), dtype=dtype),
        torch.full((2, 128, 128 // block), 2.0, dtype=dtype),
    )


@pytest.mark.parametrize(
    "config,block",
    [
        (moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig, 16),
        (moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig, 16),
        (moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, 32),
    ],
)
def test_accepts_fp4_with_complete_block_scales(config, block):
    layer = _packed_layer(config, moe_ep.MoEWeightPack(*_packed_fp4(block)))
    try:
        weights = layer.get_transformed_weights()
        # Both E2M1 nibbles encode 1.0, so dequantization yields the scales.
        assert (weights.fc1.dequantize() == 1.0).all()
        assert (weights.fc2.dequantize() == 2.0).all()
    finally:
        layer.destroy()


@pytest.mark.parametrize(
    "config",
    [
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    ],
)
@pytest.mark.parametrize("pack", [moe_ep.Nvfp4MoEWeights, moe_ep.Nvfp4WeightPack])
def test_rejects_separate_nvfp4_global_scales(config, pack):
    weights = pack(
        *_packed_fp4(16),
        w13_global_scale=torch.ones(2),
        w2_global_scale=torch.tensor([1.0, 2.0]),
    )
    with pytest.raises(moe_ep.MoEEpConfigError, match="global scale"):
        _packed_layer(config, weights)


def test_rejects_separate_shared_expert_weights():
    weights = moe_ep.CakePrequantizedMoEWeightsWithSharedExpert(
        *_packed_fp4(32),
        shared_w13=torch.ones((256, 128), dtype=torch.float8_e4m3fn),
        shared_w2=torch.ones((128, 128), dtype=torch.float8_e4m3fn),
        shared_w13_scale=torch.ones((256, 4), dtype=torch.float8_e8m0fnu),
        shared_w2_scale=torch.ones((128, 4), dtype=torch.float8_e8m0fnu),
    )
    with pytest.raises(moe_ep.MoEEpConfigError, match="shared expert"):
        _packed_layer(moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, weights)
