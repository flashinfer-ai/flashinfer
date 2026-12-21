# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Translate the public MegaMoE configurations without importing CUDA or cuDNN."""

from __future__ import annotations

from dataclasses import fields
import math
import struct

from ....config import FinalizeMode


# (weight, activation). The old kernel names remain valid configuration
# spellings, but neither architecture nor the provider selects a BI kernel.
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
_ALIASES = {
    "bf16_cutedsl": "sm100_bf16_bf16_bf16_cutedsl",
    "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy": "sm100_nvfp4_nvfp4_bf16_cutedsl",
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
    if clamp is not None:
        if (
            type(clamp) not in (float, int)
            or not math.isfinite(clamp)
            or abs(clamp) > 3.4028234663852886e38
        ):
            raise ValueError("gate_up_clamp must be finite in float32")
        clamp = struct.unpack("f", struct.pack("f", abs(clamp)))[0]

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
    )
