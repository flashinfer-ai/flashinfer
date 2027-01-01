# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Translate the public MegaMoE configurations without importing CUDA or cuDNN."""

from __future__ import annotations

from dataclasses import fields
import math
import struct

from ....config import FinalizeMode


# (weight, activation). cuDNN selects the BI kernel for each data path.
_FORMATS = {
    "sm100_bf16_bf16_bf16_cutedsl": ("bf16", "bf16"),
    "sm100_bf16_nvfp4_bf16_cutedsl": ("nvfp4", "bf16"),
    "sm100_nvfp4_nvfp4_bf16_cutedsl": ("nvfp4", "nvfp4"),
    "sm107_nvfp4_nvfp4_bf16_cutedsl": ("nvfp4", "nvfp4"),
    "sm107_mxfp4_mxfp4_bf16_cutedsl": ("mxfp4", "mxfp4"),
    "sm100_mxfp8_mxfp4_bf16_cutedsl": ("mxfp4", "mxfp8"),
    "sm107_mxfp8_mxfp4_bf16_cutedsl": ("mxfp4", "mxfp8"),
}
_MXFP8 = {"mxfp8_e4m3": "mxfp8", "mxfp8_e5m2": "mxfp8_e5m2"}
_BF16_POINTWISE = {
    "identity": "identity",
    "relu2": "srelu",
    "clamped_relu2": "tanh_clamp_srelu_act",
}
_ALIASES = {
    "bf16_cutedsl": "sm100_bf16_bf16_bf16_cutedsl",
}


def _formats(config):
    name = _ALIASES.get(config.kernel_name, config.kernel_name)
    if name != getattr(type(config), "kernel_name", None):
        raise ValueError(
            "batch_invariant requires a matching public MegaMoE kernel_name"
        )
    if name == "sm100_bf16_mxfp8_bf16_cutedsl":
        if config.kind in ("bf16_mxfp8_e4m3", "bf16_mxfp8_e5m2"):
            return _MXFP8[config.kind.removeprefix("bf16_")], "bf16"
    elif name in ("sm100_mxfp8_mxfp8_bf16_cutedsl", "sm107_mxfp8_mxfp8_bf16_cutedsl"):
        if config.kind in _MXFP8:
            fmt = _MXFP8[config.kind]
            return fmt, fmt
        if config.kind == "mxfp4_mxfp8" and name.startswith("sm100_"):
            return "mxfp4", "mxfp8"
    elif name in _FORMATS and getattr(config, "kind", None) == getattr(
        type(config), "kind", None
    ):
        return _FORMATS[name]
    raise ValueError(f"Unsupported cuDNN batch_invariant format or kind for {name}")


def _fp32(value, name):
    if (
        type(value) not in (float, int)
        or abs(value) > 3.4028234663852886e38
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite in float32")
    return struct.unpack("f", struct.pack("f", value))[0]


def _bf16_pointwise(config, clamp):
    if config.activation not in _BF16_POINTWISE:
        raise ValueError(
            f"Unsupported BF16 batch_invariant activation: {config.activation!r}"
        )
    if clamp is not None:
        raise ValueError("gate_up_clamp requires a gated activation")
    if not config.apply_routing_weights_before_fc2:
        raise ValueError(
            "BF16 pointwise requires apply_routing_weights_before_fc2=True"
        )
    if config.output_dtype not in ("bf16", "fp32"):
        raise ValueError("output_dtype must be 'bf16' or 'fp32'")
    scale = config.tanh_clamp_scale
    if config.activation == "clamped_relu2":
        scale = _fp32(scale, "tanh_clamp_scale")
        if scale <= 0:
            raise ValueError("tanh_clamp_scale must be positive in float32")
    elif scale is not None:
        raise ValueError("tanh_clamp_scale requires activation='clamped_relu2'")
    return dict(
        fc1_projections=1,
        act_func=_BF16_POINTWISE[config.activation],
        tanh_clamp_scale=scale,
        output_format=config.output_dtype,
    )


def cudnn_contract(config):
    """One arithmetic contract for configuration, execution and AutoConfig."""
    if type(config.batch_invariant) is not bool:
        raise ValueError("batch_invariant must be a bool")
    weight, activation = _formats(config)
    if type(getattr(config, "input_norm_const", 1.0)) not in (int, float):
        raise ValueError("input_norm_const must be a unit scalar")
    early = getattr(config, "apply_routing_weights_before_fc2", True)
    if type(early) is not bool:
        raise ValueError("apply_routing_weights_before_fc2 must be a bool")
    if not early and weight in _MXFP8.values():
        raise ValueError(
            "cuDNN MXFP8 weights require apply_routing_weights_before_fc2=True"
        )
    if type(config.top_k) is not int or not 1 <= config.top_k <= 32:
        raise ValueError("cuDNN batch_invariant requires top_k in [1, 32]")
    alignment = (
        256
        if weight in _MXFP8.values() and weight == activation
        else 128
        if weight == "mxfp4"
        else 64
    )
    if (
        type(config.intermediate_size) is not int
        or config.intermediate_size <= 0
        or config.intermediate_size % alignment
    ):
        raise ValueError(
            f"intermediate_size must be a positive multiple of {alignment}"
        )
    clamp = config.gate_up_clamp
    alias = getattr(config, "activation_clamp", None)
    if alias is not None:
        if clamp is not None and clamp != alias:
            raise ValueError("gate_up_clamp and activation_clamp disagree")
        clamp = alias
    pointwise = {}
    if weight == "bf16" and config.activation != "swiglu":
        pointwise = _bf16_pointwise(config, clamp)
    elif clamp is not None:
        clamp = abs(_fp32(clamp, "gate_up_clamp"))

    if getattr(config, "finalize_mode", None) not in (
        None,
        FinalizeMode.AUTO,
        FinalizeMode.DEFAULT,
    ):
        raise ValueError("cuDNN batch_invariant requires finalize_mode=AUTO or DEFAULT")
    if config.knobs not in (None, {}, "cache", "auto") or getattr(
        config, "kernel_variant", "inference"
    ) not in ("inference", "auto"):
        raise ValueError(
            "cuDNN batch_invariant selects its own schedule; fixed knobs and kernel_variant='genphase' are unsupported"
        )
    # Do not silently discard changes to arithmetic, scalar inputs, shared
    # experts or native launch controls that MoeEp cannot represent.
    for field in fields(config):
        if pointwise and field.name in {
            "activation",
            "tanh_clamp_scale",
            "output_dtype",
        }:
            continue
        if field.name in {
            "kernel_name",
            "batch_invariant",
            "kind",
            "top_k",
            "intermediate_size",
            "gate_up_clamp",
            "activation_clamp",
            "apply_routing_weights_before_fc2",
            "finalize_mode",
            "knobs",
            "kernel_variant",
        }:
            continue
        value = getattr(config, field.name)
        if value is not field.default and (
            field.default is None or value != field.default
        ):
            raise ValueError(
                f"cuDNN batch_invariant does not support overriding {field.name}"
            )
    return dict(
        provider="cudnn.MoeEp",
        operand_format=weight,
        activation_format=activation,
        intermediate=config.intermediate_size,
        top_k=config.top_k,
        gate_up_clamp=clamp,
        apply_routing_weights_before_fc2=early,
        **pointwise,
    )
