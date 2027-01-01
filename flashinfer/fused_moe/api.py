"""Unified MoE API — configuration dataclasses and tensor groupings.

Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Config objects are frozen (immutable). Use ``dataclasses.replace`` to derive
variants.  ``eval(repr(cfg))`` round-trips for every config type, enabling
repro-log serialization.

Tensor groupings are mutable containers — they hold runtime data, not
configuration.  They group related tensors for ergonomics (no more counting
20+ positional arguments).
"""

from __future__ import annotations

import ctypes
import dataclasses
from collections.abc import Mapping
import math
import operator
import os
from dataclasses import KW_ONLY, dataclass, field
from enum import Enum
from typing import Any, ClassVar, Dict, Literal, Optional, Tuple, Union

import torch
from torch import Tensor

from .backends.colonels.tactics import ColonelsTactic

from ..tllm_enums import (
    DEFAULT_POWLU_M,
    DEFAULT_SITU_BETA,
    DEFAULT_SITU_LINEAR_BETA,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
    ActivationType,
    RoutingInputMode,
    RoutingMethodType,
)

# ``NVFP44Over6Config`` / ``NVFP44Over6ErrMode`` are imported for their names
# alone: ``QuantConfig.__repr__`` can emit either, and the ``eval(repr(cfg))``
# round-trip this module guarantees is evaluated in *this* module's namespace.
from ..quantization.nvfp4_quantization_utils import (
    _UNSET,
    NVFP44Over6Config,  # noqa: F401
    NVFP44Over6ErrMode,  # noqa: F401
    resolve_nvfp4_4over6,
)

# ---------------------------------------------------------------------------
# Kernel ceilings
# ---------------------------------------------------------------------------
# Mirrored from MaxSupportedTopExperts and NumNemotronExperts in the
# trtllm-gen DeepSeek router. These limits apply after adding shared experts.
MAX_SUPPORTED_TOP_EXPERTS = 32
MAX_SUPPORTED_TOTAL_EXPERTS = 512

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
# Routing reuses the shared kernel-level ``RoutingMethodType`` enum directly.
# Typed ActivationConfig values retain an accessible shared ``ActivationType``
# for the kernel ABI while also carrying activation-specific scalar semantics.
#
# ``QuantFormat`` is the per-operand MMA numeric format. Axes describe the
# format consumed by the MMA, not the dtype of the tensor that crosses the
# Python API. A b12x / cuTile NVFP4 runner that takes BF16 activations and
# quantizes in-kernel is still ``(NVFP4, NVFP4)``.


class QuantFormat(Enum):
    """Numeric format of one MMA operand or of the MoE layer output.

    Axes describe the format consumed by the MMA, not the dtype of the tensor
    that crosses the Python API. A b12x / cuTile NVFP4 runner that takes BF16
    activations and quantizes in-kernel is still ``(NVFP4, NVFP4)``.
    """

    BF16 = 0
    FP16 = 1
    FP8PerTensor = 2
    DeepSeekFp8 = 3  # e4m3 + fp32 block scales (128x128 weight, 1x128 activation)
    MXFP8 = 4
    NVFP4 = 5
    MXFP4 = 6
    MXINT4 = 7
    INT4 = 8

    def __repr__(self) -> str:
        return f"{type(self).__name__}.{self.name}"


@dataclass(frozen=True)
class RoutingConfig:
    """Expert routing parameters.

    Parameters
    ----------
    num_experts : int
        Total number of experts (global, before EP sharding).
    top_k : int
        Number of experts selected per token.
    method : RoutingMethodType
        Routing strategy.
    n_group : int or None
        Expert group count for DeepSeekV3 routing.
    topk_group : int or None
        Number of groups selected in DeepSeekV3.
    routed_scaling_factor : float or None
        Fixed routing weight scaling for in-kernel ``FromLogits`` routing
        (DeepSeekV3, MiniMax2, LogitBiasSigmoid, LogitBiasSigmoidRenorm).
        Applies only to ``RoutingInputMode.FromLogits``; pre-routed modes
        (``PackedPrecomputed`` and ``UnpackedPrecomputed``) consume the
        caller's ``topk_weights`` as supplied without re-applying this factor.
    """

    num_experts: int
    top_k: int
    method: RoutingMethodType = RoutingMethodType.Default
    n_group: Optional[int] = None
    topk_group: Optional[int] = None
    routed_scaling_factor: Optional[float] = None
    # Append new fields BELOW this KW_ONLY sentinel. ``_: KW_ONLY`` is a
    # ``dataclasses`` marker, not a real field -- every field declared after it
    # becomes keyword-only. That way a field added later can never silently
    # rebind an existing positional argument at a call site that still looks
    # correct. The fields above keep their current binding, so adding this
    # changes nothing for existing callers.
    _: KW_ONLY

    def __repr__(self) -> str:
        parts = [f"num_experts={self.num_experts!r}", f"top_k={self.top_k!r}"]
        if self.method != RoutingMethodType.Default:
            parts.append(f"method={self.method!r}")
        if self.n_group is not None:
            parts.append(f"n_group={self.n_group!r}")
        if self.topk_group is not None:
            parts.append(f"topk_group={self.topk_group!r}")
        if self.routed_scaling_factor is not None:
            parts.append(f"routed_scaling_factor={self.routed_scaling_factor!r}")
        return f"RoutingConfig({', '.join(parts)})"


@dataclass(frozen=True)
class QuantConfig:
    """Quantization scheme: MMA weight/activation formats plus the result format.

    ``QuantConfig`` only checks that each axis is a :class:`QuantFormat`. Legal
    combinations are runner capabilities (``supported_quant_variants`` and
    ``supported_output_formats``), not an allow-list in this dataclass.

    Parameters
    ----------
    weight, activation : QuantFormat
        MMA weight and activation formats. An omitted axis is BF16, i.e.
        unquantized: ``QuantConfig()`` is BF16×BF16 and ``QuantConfig(weight=MXFP4)``
        is MXFP4 weights with BF16 activations (W4A16). MXFP4×MXFP8 must be
        spelled with both axes.
    output : QuantFormat
        Layer output format. Default BF16. Pass ``QuantFormat.FP16``, not
        ``torch.float16``.
    swizzled_scale_factors : bool or None
        Whether block scale factors use the swizzled (vs linear) layout.
        ``None`` → backend default.  Mirrors core's ``swizzled_input_sf``.  Finer
        ``SfLayout`` (128x4 / 8x4 / linear) selection is deferred (design doc
        C42): unlike ``RoutingMethodType`` / ``ActivationType``, ``SfLayout`` has
        no eval-safe ``__repr__``, so exposing it here would break the
        ``eval(repr(cfg))`` round-trip — a bool keeps this config serializable.
    per_token_scale : bool or None
        Whether activations carry a per-token scale (vs per-tensor / block).
        ``None`` → backend default.
    nvfp4_4over6 : NVFP44Over6Config or None
        NVFP4 "4over6" scale-candidate search for the **activation**
        quantization the kernels perform at runtime. Weights are quantized
        by the caller ahead of the call and are not affected.

        - unset (the default): read the legacy ``FLASHINFER_NVFP4_4OVER6*``
          environment variables on every call (byte-for-byte the old
          behaviour).
        - ``None``: 4over6 off. The environment is ignored.
        - ``NVFP44Over6Config(...)``: on with exactly that recipe. The
          environment is ignored, with no per-field merge.

        Only NVFP4 activations accept an explicit value (``__post_init__``
        raises otherwise). A runner that has not threaded the setting into
        its quantizer rejects an explicit value instead of dropping it; see
        ``MoERunner.supports_nvfp4_4over6``. CuteDSL and TRT-LLM FP4 honor a
        pinned recipe only with ``per_token_scale=True``, where they
        requantize the GEMM2 input themselves; CUTLASS NVFP4 honors it on its
        standard path. For CuteDSL a pinned recipe also pins the GEMM2-input
        scale of the weight pack: build it with
        ``CuteDslConfig.prepare_weights(..., nvfp4_4over6=<the same value>)``
        or the call raises ``ValueError``. An unset field is not emitted by
        ``__repr__``, so the ``eval(repr(cfg))`` round-trip still holds.

    Raises
    ------
    ValueError
        If ``nvfp4_4over6`` is set (to ``None`` or a config) when
        ``activation`` is not ``QuantFormat.NVFP4``.
    TypeError
        If ``nvfp4_4over6`` is neither ``None`` nor an
        :class:`NVFP44Over6Config`.
    """

    weight: QuantFormat = QuantFormat.BF16
    activation: QuantFormat = QuantFormat.BF16
    output: QuantFormat = QuantFormat.BF16
    # The three axes stay positional; the remaining knobs are keyword-only.
    _: KW_ONLY
    swizzled_scale_factors: Optional[bool] = None
    per_token_scale: Optional[bool] = None
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET

    def __post_init__(self) -> None:
        for name in ("weight", "activation", "output"):
            value = getattr(self, name)
            if not isinstance(value, QuantFormat):
                raise TypeError(
                    f"QuantConfig.{name} must be a QuantFormat, got {value!r}. "
                    "Pass QuantFormat.FP16 rather than torch.float16."
                )
        if self.nvfp4_4over6 is _UNSET:
            return
        # Type-check where the value is written, not at launch.
        resolve_nvfp4_4over6(self.nvfp4_4over6)
        # Checked here rather than in a runner's _check_support(): MoELayer
        # swallows those to filter candidates, which would report "no backend
        # available" instead of naming the mistake.
        if self.activation is not QuantFormat.NVFP4:
            raise ValueError(
                f"nvfp4_4over6={self.nvfp4_4over6!r} applies only to "
                f"activation=QuantFormat.NVFP4, got "
                f"activation=QuantFormat.{self.activation.name}."
            )

    @property
    def pair(self) -> Tuple[QuantFormat, QuantFormat]:
        """MMA ``(weight, activation)`` pair used for runner matching."""
        return (self.weight, self.activation)

    def __repr__(self) -> str:
        parts = [
            f"weight={self.weight!r}",
            f"activation={self.activation!r}",
            f"output={self.output!r}",
        ]
        if self.swizzled_scale_factors is not None:
            parts.append(f"swizzled_scale_factors={self.swizzled_scale_factors!r}")
        if self.per_token_scale is not None:
            parts.append(f"per_token_scale={self.per_token_scale!r}")
        # An unset field is not emitted; an explicit ``None`` is, because it
        # means "4over6 off" and eliding it would break the round-trip.
        if self.nvfp4_4over6 is not _UNSET:
            parts.append(f"nvfp4_4over6={self.nvfp4_4over6!r}")
        return f"QuantConfig({', '.join(parts)})"


@dataclass(frozen=True)
class ActivationConfig:
    """Typed fused activation value accepted by :class:`MoEConfig`.

    Concrete subclasses combine the activation identity with every scalar that
    changes its semantics. Per-expert tensor overrides remain properties of a
    backend-native weight view.
    """

    type: ClassVar[ActivationType]

    def __post_init__(self) -> None:
        if type(self) is ActivationConfig:
            raise TypeError(
                "ActivationConfig is a common base; construct a typed activation "
                "such as SwiGLU(), GeGLU(), or ReLU2()."
            )

    @property
    def is_gated(self) -> bool:
        return self.type.is_gated


def _validate_finite(name: str, value: float, *, positive: bool = False) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar, got {value!r}.")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}.")


@dataclass(frozen=True)
class SwiGLU(ActivationConfig):
    """SwiGLU/OA activation.

    The linear branch is clamped to ``[-limit, limit]`` and the gate branch to
    ``(-inf, limit]`` before evaluating
    ``gate * sigmoid(alpha * gate) * (linear + beta)``.
    """

    type: ClassVar[ActivationType] = ActivationType.Swiglu
    alpha: float = DEFAULT_SWIGLU_ALPHA
    beta: float = DEFAULT_SWIGLU_BETA
    limit: float = DEFAULT_SWIGLU_LIMIT

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_finite("alpha", self.alpha)
        _validate_finite("beta", self.beta)
        _validate_finite("limit", self.limit, positive=True)


@dataclass(frozen=True)
class SiTU(ActivationConfig):
    """SiTU v2 with canonical gate, linear, and optional clamp scales.

    ``linear_scale`` applies
    ``linear_scale * tanh(linear / linear_scale)``; ``None`` selects an
    unclamped linear branch, currently expressible only by CuTe-DSL. The
    defaults are the canonical SiTU (Kimi-K3) scales. Backend adapters must
    lower these exact values or reject unsupported semantics rather than rely
    on different native defaults.
    """

    type: ClassVar[ActivationType] = ActivationType.Situ
    gate_scale: float = DEFAULT_SITU_BETA
    linear_scale: Optional[float] = DEFAULT_SITU_LINEAR_BETA
    clamp_limit: Optional[float] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_finite("gate_scale", self.gate_scale, positive=True)
        if self.linear_scale is not None:
            _validate_finite("linear_scale", self.linear_scale, positive=True)
        if self.clamp_limit is not None:
            _validate_finite("clamp_limit", self.clamp_limit, positive=True)


@dataclass(frozen=True)
class PowLU(ActivationConfig):
    """PowLU-GLU, the power-adaptive activation.

    The gate branch is ``gate ** (m / (sqrt(gate) + 1)) * sigmoid(gate)`` where
    ``gate > 0`` and ``silu(gate)`` elsewhere; the two halves meet at ``0`` and
    at ``1``. ``limit`` then clamps the gate branch to ``(-inf, limit]`` and the
    linear branch to ``[-limit, limit]``; ``None`` leaves both unclamped.

    PowLU saturates on its own -- with the default ``m`` it peaks at ``4.02``
    and decays toward ``1`` -- so a ``limit`` above that peak clamps only the
    linear branch. Per-expert limits (a model may use one for the routed experts and
    another for the fused shared expert) go through the backend-native weight
    view, like the other gated activations.
    """

    type: ClassVar[ActivationType] = ActivationType.PowLU
    m: float = DEFAULT_POWLU_M
    limit: Optional[float] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_finite("m", self.m, positive=True)
        if self.limit is not None:
            _validate_finite("limit", self.limit, positive=True)


@dataclass(frozen=True)
class GeGLU(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.Geglu


@dataclass(frozen=True)
class ReLU2(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.Relu2


@dataclass(frozen=True)
class ClampedReLU2(ActivationConfig):
    """Squared soft-clamped ReLU: ``(limit * tanh(relu(x) / limit)) ** 2``."""

    type: ClassVar[ActivationType] = ActivationType.ClampedRelu2
    limit: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_finite("limit", self.limit, positive=True)
        value = ctypes.c_float(self.limit).value
        if not math.isfinite(value) or value <= 0:
            raise ValueError("limit must be positive and finite in float32")


@dataclass(frozen=True)
class GeGLUTanh(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.GegluTanh


@dataclass(frozen=True)
class SwiGLUStep(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.SwigluStep
    limit: float = 7.0

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_finite("limit", self.limit, positive=True)


@dataclass(frozen=True)
class Identity(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.Identity


@dataclass(frozen=True)
class GELU(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.Gelu


@dataclass(frozen=True)
class ReLU(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.Relu


@dataclass(frozen=True)
class SiLU(ActivationConfig):
    type: ClassVar[ActivationType] = ActivationType.Silu


@dataclass(frozen=True)
class ExpertConfig:
    """Expert geometry.

    Parameters
    ----------
    intermediate_size : int
        Hidden dimension of the expert FFN (the N in gemm1's MxK → MxN).
    local_expert_offset : int
        Start index for expert-parallel sharding.
    local_num_experts : int or None
        Number of experts on this rank.  ``None`` → ``num_experts`` at runtime.
    num_fused_shared_experts : int
        Number of shared experts run for every token. Their rows follow the
        routed experts, so weights have ``E + S`` rows while routing fields
        remain routed-only. Cross-field constraints are checked by
        :class:`MoEConfig`.
    hidden_size : Optional[int]
        Optional hidden dimension ``H`` (keyword-only). When provided, static
        backend support checks and runner construction validate ``H`` alignment
        and weight-shape constraints before weights or activations are seen.
        ``None`` defers hidden-size validation to weight preparation or forward.
    """

    intermediate_size: int
    local_expert_offset: int = 0
    local_num_experts: Optional[int] = None
    num_fused_shared_experts: int = 0
    # Append new fields BELOW this KW_ONLY sentinel. ``_: KW_ONLY`` is a
    # ``dataclasses`` marker, not a real field -- every field declared after it
    # becomes keyword-only. That way a field added later can never silently
    # rebind an existing positional argument at a call site that still looks
    # correct. The fields above keep their current binding, so adding this
    # changes nothing for existing callers.
    _: KW_ONLY
    hidden_size: Optional[int] = None

    def __post_init__(self) -> None:
        if self.num_fused_shared_experts < 0:
            raise ValueError(
                "num_fused_shared_experts must be >= 0, got "
                f"{self.num_fused_shared_experts}."
            )
        if self.hidden_size is not None and (
            isinstance(self.hidden_size, bool)
            or not isinstance(self.hidden_size, int)
            or self.hidden_size <= 0
        ):
            raise ValueError(
                f"hidden_size must be a positive int or None, got {self.hidden_size!r}."
            )

    def __repr__(self) -> str:
        parts = [f"intermediate_size={self.intermediate_size!r}"]
        if self.local_expert_offset != 0:
            parts.append(f"local_expert_offset={self.local_expert_offset!r}")
        if self.local_num_experts is not None:
            parts.append(f"local_num_experts={self.local_num_experts!r}")
        if self.num_fused_shared_experts != 0:
            parts.append(f"num_fused_shared_experts={self.num_fused_shared_experts!r}")
        if self.hidden_size is not None:
            parts.append(f"hidden_size={self.hidden_size!r}")
        return f"ExpertConfig({', '.join(parts)})"


@dataclass(frozen=True)
class MoEFinalizeConfig:
    """How the finalize (combine) step behaves.

    Split out of ``ExecutionConfig`` for the same reason ``RoutingConfig`` is
    its own config: finalize is a distinct architectural concern (how the
    per-expert partials are reduced back into one row per token), not a
    runtime knob like PDL or the autotuner token budget.

    Parameters
    ----------
    do_finalize : bool
        Whether to apply routing-weight scaling and accumulate the per-expert
        partial results into the output.  ``False`` returns the unreduced
        intermediates as ``[gemm2_output, expert_weights,
        expanded_idx_to_permuted_idx]``, leaving the combine to the caller:
        ``expanded_idx_to_permuted_idx[token * top_k + slot]`` is the row of
        ``gemm2_output`` holding that assignment, or ``-1`` when its expert
        is not local.
        For FromLogits routing, the routing kernel emits ``expert_weights`` in
        bfloat16 regardless of the routing-logits dtype. ``PackedPrecomputed``
        routing also yields bfloat16 weights: the caller's values are narrowed
        to bfloat16 when packed into the top-k ids. Only
        ``UnpackedPrecomputed`` routing preserves the caller-provided weights
        dtype, since it forwards ``topk_weights`` to the kernel unchanged.
        Only backends that advertise unfinalized output support this mode.
    use_fused_finalize : bool
        Whether supported backends reduce routed outputs in the GEMM2 epilogue
        (atomic accumulation) instead of running a separate reduction kernel.
        Backends that do not support it ignore the flag.
    """

    do_finalize: bool = True
    use_fused_finalize: bool = True

    def __repr__(self) -> str:
        parts = []
        if not self.do_finalize:
            parts.append(f"do_finalize={self.do_finalize!r}")
        if not self.use_fused_finalize:
            parts.append(f"use_fused_finalize={self.use_fused_finalize!r}")
        return f"MoEFinalizeConfig({', '.join(parts)})"


@dataclass(frozen=True)
class ExecutionConfig:
    """Runtime execution parameters.

    Parameters
    ----------
    enable_pdl : bool or None
        Persistent device launch.  ``None`` → auto (True for sm90+).
    tune_max_num_tokens : int or None
        Upper bound on ``num_tokens`` per call.

        - ``int`` (default ``8192``): token budget ceiling for workspace
          sizing, hybrid token bucketing, and autotuner profiles.
        - ``None``: no token-count ceiling. Accepted only by backends that do
          not require a fixed-capacity workspace
          (``MoERunner.requires_max_tokens_ceiling is False``, such as the
          batch-invariant MoE backends); backends that require a ceiling are
          skipped during ``MoELayer`` construction.
    """

    enable_pdl: Optional[bool] = None
    tune_max_num_tokens: Optional[int] = 8192

    def __post_init__(self) -> None:
        if self.tune_max_num_tokens is not None:
            if isinstance(self.tune_max_num_tokens, bool):
                raise ValueError(
                    "ExecutionConfig.tune_max_num_tokens must be a positive int or "
                    f"None, got {self.tune_max_num_tokens!r}."
                )
            try:
                val = operator.index(self.tune_max_num_tokens)
            except TypeError as exc:
                raise ValueError(
                    "ExecutionConfig.tune_max_num_tokens must be a positive int or "
                    f"None, got {self.tune_max_num_tokens!r}."
                ) from exc
            if val <= 0:
                raise ValueError(
                    "ExecutionConfig.tune_max_num_tokens must be a positive int or "
                    f"None, got {self.tune_max_num_tokens!r}."
                )
            object.__setattr__(self, "tune_max_num_tokens", val)

    def __repr__(self) -> str:
        parts = []
        if self.enable_pdl is not None:
            parts.append(f"enable_pdl={self.enable_pdl!r}")
        if self.tune_max_num_tokens != 8192:
            parts.append(f"tune_max_num_tokens={self.tune_max_num_tokens!r}")
        return f"ExecutionConfig({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Backend configs — each declares hardware preconditions
# ---------------------------------------------------------------------------

# Architectures the TRT-LLM routed-MoE cubin manifest ships kernels for.  The
# manifest is a downloaded artifact, so this cannot be derived at import time and
# has to be kept in sync with the cubin-arch compatibility rules in
# csrc/trtllm_batched_gemm_runner.cu.  SM110/120/121 need upstream cubins first;
# claiming them here makes the batched-GEMM runner abort at dispatch (#4107).
_TRTLLM_ROUTED_ARCHS = (100, 103, 107)

# The FP8 kernels are validated on the SM100 family only — the outer JIT module
# compiles for major 12 as well, but those cubins fail at runtime on SM120/121.
# SM8x entries in the tuples below run ``grouped_gemm_runners_sm8x`` where the
# native module has no kernel for the architecture.
_TRTLLM_ROUTED_FP8_ARCHS = (80, 86, 87, 89, 100, 103, 107)

# Prims-TS also requires an installed DSL that natively targets the device.
_PRIMS_TS_ARCHS = (100, 103, 107)

# Dense BF16 follows the architecture dispatch already exposed by the flat
# CUTLASS API.
_CUTLASS_BF16_ARCHS = (80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121)

# W4A16 uses Hopper-specific mixed-input weight and scale layouts.
_CUTLASS_W4A16_ARCHS = (90,)

_CUTILE_BF16_ARCHS = (89, 90, 120, 121)
_CUTILE_NVFP4_ARCHS = (120, 121)
_CUTILE_MXFP4_ARCHS = (120, 121)
_CUTILE_W4A16_ARCHS = (89, 90, 120, 121)
_CUTILE_FP8_ARCHS = (90, 120, 121)
_CUTILE_MXFP8_ARCHS = (120, 121)
_CUTILE_SUPPORTED_ACTIVATIONS = (
    ActivationType.Swiglu,
    ActivationType.SwigluStep,
    ActivationType.Geglu,
    ActivationType.GegluTanh,
    ActivationType.Situ,
    ActivationType.Relu2,
    ActivationType.Identity,
    ActivationType.Gelu,
    ActivationType.Relu,
    ActivationType.Silu,
)

# NVFP4 CUTLASS fused MoE matches the flat-API skip: SM100/SM110/SM12x.
# Major 10/11/12 covers SM100/103/107, SM110, and SM120/121.
_CUTLASS_NVFP4_ARCHS = (80, 86, 87, 89, 100, 103, 107, 110, 120, 121)

# Per-tensor FP8 follows the dense CUTLASS architecture list.
_CUTLASS_FP8_ARCHS = _CUTLASS_BF16_ARCHS

# DeepSeek-style 128x128 FP8 block scaling is Hopper-only in the flat API.
_CUTLASS_FP8_BLOCK_ARCHS = (90,)

# MXFP8 activations x MXFP4 weights matches a *wider* flat-API skip than
# MXFP8 x MXFP8: ``capability[0] not in [10, 11, 12]`` (SM100/103/107, SM110,
# SM120/121). Do not collapse this to ``_CUTLASS_MXFP8_ARCHS``.
_CUTLASS_MXFP8_MXFP4_ARCHS = (80, 86, 87, 89, 100, 103, 107, 110, 120, 121)

# MXFP8 x MXFP8 follows the narrower flat skip: ``capability[0] not in [10]``
# (SM10x only, including B300 SM103). Not claimed on SM11x/SM12x.
_CUTLASS_MXFP8_ARCHS = (80, 86, 87, 89, 100, 103, 107)

# INT4 W4A8 and Humming MXFP4 x FP8 are Hopper mixed-input paths.
_CUTLASS_W4A8_ARCHS = (90,)
_CUTLASS_HUMMING_ARCHS = (90,)

_CUDNN_GROUPED_GEMM_BF16_ARCHS = (80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121)
_CUDNN_GROUPED_GEMM_FP8_ARCHS = (80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121)
_CUDNN_GROUPED_GEMM_MXFP8_ARCHS = (80, 86, 87, 89, 100, 103, 107, 110, 120, 121)
_CUDNN_GROUPED_GEMM_FP4_ARCHS = (80, 86, 87, 89, 100, 103, 107, 110, 120, 121)


# Default MMA pair shared by the FP4 ``prepare_*`` helpers
# (TrtllmFp4Config, CakeWarpDecodeConfig, CuteDslConfig).
_NVFP4_NVFP4 = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)


@dataclass(frozen=True)
class TrtllmFp4Config:
    """TensorRT-LLM FP4 backend for NVFP4 and MXFP4 mixed-precision modes.

    ``supported(arch)`` reflects the routed-MoE cubin manifest. Variant-specific
    restrictions are applied by ``TrtllmFp4RoutedRunner.check_support()``:
    NVFP4/MXFP4 support SM100/SM103/SM107, while W4A16 supports SM100/SM107
    and remains disabled on SM103.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _TRTLLM_ROUTED_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        permute_cache=None,
        gemm1_scales_global=None,
        gemm2_scales_global=None,
        intermediate_scale_global=None,
    ):
        """Build a ``trtllm_fp4_routed`` weight view from canonical BF16 weights.

        Register the result with ``MoEWeightPack.prepare_for("trtllm_fp4_routed", ...)``.
        ``quant`` selects NVFP4×NVFP4, MXFP4×MXFP8, or MXFP4×BF16 (TRTLLM W4A16).
        Defaults to NVFP4×NVFP4.
        See :func:`flashinfer.fused_moe.prepare.prepare_trtllm_fp4_weights`.

        .. warning::
           ``num_local_experts`` is the physical row count: ``E_local + S``
           when fused shared experts are present. :class:`ExpertConfig` keeps
           ``local_num_experts`` as the routed-only count ``E_local``.
        """
        from .prepare import prepare_trtllm_fp4_weights

        return prepare_trtllm_fp4_weights(
            w1_bf16,
            w2_bf16,
            quant=quant,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            permute_cache=permute_cache,
            gemm1_scales_global=gemm1_scales_global,
            gemm2_scales_global=gemm2_scales_global,
            intermediate_scale_global=intermediate_scale_global,
        )

    @staticmethod
    def prepare_activations(
        hidden_states_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        hidden_states_scale_global=None,
    ):
        """Prepare activations for NVFP4×NVFP4, MXFP4×MXFP8, or MXFP4×BF16.

        MXFP4×BF16 (TRTLLM W4A16) returns raw BF16 activations without an
        activation scale. Defaults to NVFP4×NVFP4.
        """
        from .prepare import prepare_trtllm_fp4_activations

        return prepare_trtllm_fp4_activations(
            hidden_states_bf16,
            quant=quant,
            hidden_states_scale_global=hidden_states_scale_global,
        )

    def __repr__(self) -> str:
        return "TrtllmFp4Config()"


@dataclass(frozen=True)
class CakeWarpDecodeConfig:
    """Cake NVFP4 warp-decode backend for exact SM100 and SM103.

    This backend is intentionally narrow: it accepts only the
    activation-qualified expert geometries documented by
    :class:`CakeWarpDecodeRunner`, 1--32 tokens, BF16 routing weights, and
    unpacked precomputed routing.

    The default backend list ends with
    ``CakeWarpDecodeConfig(default_candidate=True)``. ``MoELayer`` times every
    eligible candidate on the first call for each token bucket and keeps a
    later candidate only when it is strictly faster, so this entry is selected
    only when it measures faster than every earlier eligible backend. It is
    eligible only for weight packs with a ``"cake"`` view and for activation
    packs it can serve; other calls select exactly as without it. Like the
    TRT-LLM routing kernels, this entry drops a ``topk_ids`` value outside
    ``[0, num_experts)``, such as ``-1`` padding, on the device without a host
    sync: the slot adds nothing to the output. During CUDA Graph
    capture it is eligible only for a token count it already served in an
    eager call, and while an autotune process group tunes
    (:func:`flashinfer.autotuner.set_autotune_process_group`) it is not
    eligible. Setting ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1`` before a
    ``MoELayer`` is built leaves this entry out of that layer (see
    :func:`flashinfer.api_logging.cake_auto_candidates_enabled`). The default
    entry resolves ``ExecutionConfig(enable_pdl=None)`` from the device, still
    rejects ``enable_pdl=False``, and loads its kernel module on first use; if
    that load fails, the entry is left out and the other candidates serve the
    call.

    An explicit ``CakeWarpDecodeConfig(backend="cake")`` is not affected by
    that switch, requires ``ExecutionConfig(enable_pdl=True)``, and drops a
    ``topk_ids`` value outside ``[0, num_experts)`` in the same way.

    The physical weight and activation layouts are exactly those produced by
    :class:`TrtllmFp4Config` for NVFP4×NVFP4. This keeps one quantized
    representation usable by both runners.

    A routing slot whose ``topk_ids`` value lies outside ``[0, num_experts)``,
    such as a ``-1`` padding slot, is dropped inside the kernels: it adds
    nothing to the output and its weight is ignored, even if NaN or Inf. A
    token may have several dropped slots, and a token without a valid slot
    outputs zeros. No host check reads ``topk_ids``, so CUDA Graph replays may
    change the ids freely.

    CUDA Graph capture requires a warmed workspace. Graph replays and eager
    calls that share a workspace must be ordered by the caller; captured calls
    do not insert a wait for another graph using that workspace. Use separate
    MoELayer instances for graphs that need to execute concurrently.
    """

    backend: Literal["cake"] = "cake"
    # Marks the default backend list's entry; see the class docstring.
    default_candidate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.backend != "cake":
            raise ValueError(
                f"CakeWarpDecodeConfig backend must be 'cake', got {self.backend!r}."
            )

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (100, 103)

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        permute_cache=None,
        gemm1_scales_global=None,
        gemm2_scales_global=None,
        intermediate_scale_global=None,
    ):
        """Build the shared TRTLLM NVFP4 physical weight view.

        Register the returned dictionary with
        ``MoEWeightPack.prepare_for("cake", view)``. Default SwiGLU and SiTU
        may register that dictionary for ``"trtllm_fp4_routed"`` as well.
        SwiGLU(limit=10.0) on H4096/I2048/E256 keeps raw-accumulator beta/clamp
        and shares the same prepared dictionary with the official runner. Other
        parameterized SwiGLU consumes logical beta/clamp here; the official
        runner requires each divided by ``output1_scale_gate_scalar``. For
        non-unit gate scales, prepare a separate official dictionary with those
        derived FP32 per-expert buffers, keeping alpha and physical tensors
        shared. Refresh the derived buffers outside timing/capture when logical
        beta, clamp, or gate scale changes, preserving captured addresses.
        """
        from .runners import CakeWarpDecodeRunner

        if quant.pair != (QuantFormat.NVFP4, QuantFormat.NVFP4):
            raise ValueError(
                "Cake warp decode weight preparation requires "
                f"NVFP4×NVFP4, got {quant!r}."
            )
        activation = SwiGLU() if activation is None else activation
        geometry = (hidden_size, intermediate_size, num_local_experts)
        if not any(
            activation == supported_activation
            and geometry == (hidden, intermediate, experts)
            for supported_activation, hidden, intermediate, experts, _ in (
                CakeWarpDecodeRunner._SUPPORTED_CONFIGURATIONS
            )
        ):
            raise ValueError(
                "Cake warp decode weight preparation supports only default "
                "SwiGLU() with (hidden_size, intermediate_size, num_local_experts) "
                "= (2048, 512, 512), (2048, 1536, 60), (2560, 768, 384), "
                "(2048, 768, 128), (4096, 1536, 128), (2048, 512, 256), "
                "(4096, 1024, 512), (3072, 1536, 256), (4096, 512, 512), "
                "(4096, 256, 512), (3072, 768, 256), or (3072, 384, 256), "
                "and SiLU() with "
                "(6144, 1536, 192), SwiGLU(alpha=1.702, beta=1.0, limit=7.0) "
                "with (6144, 3072, 128), or SiTU(gate_scale=4.0, linear_scale=25.0) "
                "with (3584, 3072, 896), or SwiGLU(limit=10.0) with "
                "(4096, 2048, 256) on SM100; got "
                f"activation={activation!r}, geometry={geometry}."
            )
        return TrtllmFp4Config.prepare_weights(
            w1_bf16,
            w2_bf16,
            quant=quant,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            permute_cache=permute_cache,
            gemm1_scales_global=gemm1_scales_global,
            gemm2_scales_global=gemm2_scales_global,
            intermediate_scale_global=intermediate_scale_global,
        )

    @staticmethod
    def prepare_activations(
        hidden_states_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        hidden_states_scale_global=None,
    ):
        """Build the shared TRTLLM NVFP4 packed activation view."""
        if quant.pair != (QuantFormat.NVFP4, QuantFormat.NVFP4):
            raise ValueError(
                "Cake warp decode activation preparation requires "
                f"NVFP4×NVFP4, got {quant!r}."
            )
        return TrtllmFp4Config.prepare_activations(
            hidden_states_bf16,
            quant=quant,
            hidden_states_scale_global=hidden_states_scale_global,
        )

    def __repr__(self) -> str:
        if self.default_candidate:
            return "CakeWarpDecodeConfig(backend='cake', default_candidate=True)"
        return "CakeWarpDecodeConfig(backend='cake')"


def _shuffle_deepseek_prims_ts_weights(view: dict) -> dict:
    """Shuffle DeepSeek FP8 weight payloads for the Prims-TS block-scale path.

    ``TrtllmFp8BlockConfig`` leaves DeepSeek weights unshuffled. Prims-TS
    requires ``use_shuffled_weight`` and the flat DeepSeek tests shuffle the
    E4M3 payloads with epilogue tile 64, leaving the FP32 128x128 block scales
    in the TRT-LLM layout. Activations stay on that same unshuffled layout.
    """
    from ..quantization.fp4_quantization import shuffle_matrix_a

    shuffled = dict(view)
    for name in ("gemm1_weights", "gemm2_weights"):
        weights = view[name]
        rows = [
            shuffle_matrix_a(weights[expert].view(torch.uint8), 64)
            .contiguous()
            .view(weights.dtype)
            for expert in range(weights.shape[0])
        ]
        shuffled[name] = torch.stack(rows)
    return shuffled


CAKE_STEPFUN_FULL_PATH_ENV = "FLASHINFER_CAKE_STEPFUN_FULL_PATH"
CAKE_STEPFUN_RESERVED_SMS_ENV = "FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS"
CAKE_STEPFUN_DEFAULT_RESERVED_SMS = 8
# The exported NVFP4 requantization unit bakes e4m3_max = 448 (no 4over6 recipe).
CAKE_STEPFUN_GLOBAL_SCALE_INV = 1.0 / (448.0 * 6.0)


@dataclass(frozen=True)
class CakeStepFunConfig:
    """The StepFun fused MoE on exported Cake kernels (experimental backend
    :mod:`flashinfer.experimental.cake_stepfun_moe`).

    Every stage of the forward -- Renormalize routing, FC1 with the StepFun
    activation ``clamp(up, -L, L) * min(silu(gate), L)`` and a per-expert limit
    ``L``, the NVFP4 per-token requantization, FC2 and finalize -- is an exported
    Cake kernel. It accepts four weight families, each with :class:`SwiGLUStep`
    on exact SM100 and SM103 only: NVFP4×NVFP4 (E2m1 output, or bf16 output with
    ``per_token_scale``), BF16×BF16, per-tensor FP8×FP8 and MXFP8×MXFP8. It is
    never part of the default backend list; users opt in with
    ``CakeStepFunConfig(backend="cake_stepfun")``.

    The physical weight and activation layouts are exactly those produced by
    the matching trtllm-gen config for the family (:class:`TrtllmFp4Config` for
    NVFP4, :class:`TrtllmBf16Config` for BF16, :class:`TrtllmFp8PerTensorConfig`
    for per-tensor FP8 and :class:`TrtllmFp8BlockConfig` for MXFP8); the view
    additionally carries the per-expert ``gemm1_clamp_limit`` the Cake kernels
    read.

    ``full_path`` and ``reserved_sms`` are the backend knobs; ``None`` reads
    ``FLASHINFER_CAKE_STEPFUN_FULL_PATH`` (``auto`` / ``1``; the FC1-only hybrid of
    flashinfer-ai/flashinfer#6046 was removed by the cake-build/1 migration, so
    ``0`` raises ``NotImplementedError``) and
    ``FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS`` (default 8, the SMs the
    cooperative router leaves free) once in ``check_support``. An explicit value
    wins over the environment. The package itself reads no environment variable.
    """

    backend: Literal["cake_stepfun"] = "cake_stepfun"
    full_path: Optional[bool] = None
    reserved_sms: Optional[int] = None

    def __post_init__(self) -> None:
        if self.backend != "cake_stepfun":
            raise ValueError(
                f"CakeStepFunConfig backend must be 'cake_stepfun', got {self.backend!r}."
            )
        if self.full_path is not None and not isinstance(self.full_path, bool):
            raise TypeError(
                f"CakeStepFunConfig.full_path must be a bool or None, got {self.full_path!r}."
            )
        if self.reserved_sms is not None and (
            isinstance(self.reserved_sms, bool)
            or not isinstance(self.reserved_sms, int)
            or self.reserved_sms < 0
        ):
            raise ValueError(
                "CakeStepFunConfig.reserved_sms must be a non-negative int or None, "
                f"got {self.reserved_sms!r}."
            )

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (100, 103)

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        permute_cache=None,
        step_limits: Optional[Tensor] = None,
        hidden_states_scale_global=None,
        intermediate_scale_global=None,
    ):
        """Build the TRTLLM weight view of ``quant`` plus the per-expert StepFun limits.

        Register the returned dictionary with ``MoEWeightPack.prepare_for("cake_stepfun", view)``.
        ``quant`` selects the FC1 family: NVFP4x NVFP4 (:class:`TrtllmFp4Config`), BF16xBF16
        (:class:`TrtllmBf16Config`), FP8PerTensorxFP8PerTensor (:class:`TrtllmFp8PerTensorConfig`,
        which needs ``hidden_states_scale_global`` and ``intermediate_scale_global``) or
        MXFP8xMXFP8 (:class:`TrtllmFp8BlockConfig`). ``activation`` defaults to ``SwiGLUStep()``;
        ``step_limits`` optionally gives one logical limit per physical expert row (routed experts
        followed by fused shared experts) and overrides ``activation.limit`` row by row.
        The view stores ``gemm1_clamp_limit`` in the units the kernels clamp: raw accumulator
        units (the logical limit divided by the FC1 gate dequant scale) for NVFP4 and per-tensor
        FP8, physical units for BF16 and MXFP8.
        """
        activation = SwiGLUStep() if activation is None else activation
        if not isinstance(activation, SwiGLUStep):
            raise ValueError(
                "Cake StepFun weight preparation requires a SwiGLUStep activation, "
                f"got {activation!r}."
            )
        common = dict(
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )
        pair = quant.pair
        if pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            view = TrtllmFp4Config.prepare_weights(
                w1_bf16, w2_bf16, quant=quant, permute_cache=permute_cache, **common
            )
            gate_scale = view["output1_scale_gate_scalar"]
        elif pair == (QuantFormat.BF16, QuantFormat.BF16):
            view = TrtllmBf16Config.prepare_weights(
                w1_bf16, w2_bf16, permute_cache=permute_cache, **common
            )
            gate_scale = None
        elif pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor):
            if hidden_states_scale_global is None or intermediate_scale_global is None:
                raise ValueError(
                    "Cake StepFun FP8 per-tensor weight preparation requires "
                    "hidden_states_scale_global and intermediate_scale_global."
                )
            view = TrtllmFp8PerTensorConfig.prepare_weights(
                w1_bf16,
                w2_bf16,
                hidden_states_scale_global=hidden_states_scale_global,
                intermediate_scale_global=intermediate_scale_global,
                **common,
            )
            gate_scale = view["output1_scales_gate_scalar"]
        elif pair == (QuantFormat.MXFP8, QuantFormat.MXFP8):
            view = TrtllmFp8BlockConfig.prepare_weights(
                w1_bf16, w2_bf16, quant=quant, **common
            )
            gate_scale = None
        else:
            raise ValueError(
                "Cake StepFun weight preparation supports NVFP4xNVFP4, BF16xBF16, "
                f"FP8PerTensorxFP8PerTensor and MXFP8xMXFP8, got {quant!r}."
            )
        rows = num_local_experts
        reference = (
            gate_scale
            if gate_scale is not None
            else torch.empty(
                rows, dtype=torch.float32, device=view["gemm1_weights"].device
            )
        )
        if step_limits is None:
            limits = torch.full_like(reference, activation.limit)
        else:
            limits = torch.as_tensor(
                step_limits, dtype=torch.float32, device=reference.device
            )
            if limits.shape != reference.shape:
                raise ValueError(
                    "step_limits must hold one limit per physical expert row "
                    f"{tuple(reference.shape)}, got {tuple(limits.shape)}."
                )
            if not bool(torch.isfinite(limits).all()) or not bool((limits > 0).all()):
                raise ValueError("step_limits must be finite and positive.")
        view["gemm1_clamp_limit"] = (
            (limits / gate_scale).contiguous()
            if gate_scale is not None
            else limits.contiguous()
        )
        return view

    @staticmethod
    def prepare_activations(
        hidden_states_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        hidden_states_scale_global=None,
    ):
        """Build the activation view of ``quant`` as ``(hidden_states_q, hidden_states_scale)``.

        BF16 returns the raw activations with ``None`` scales; per-tensor FP8 needs
        ``hidden_states_scale_global`` (the calibrated E4M3 multiplier) and has no block scales.
        """
        pair = quant.pair
        if pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            return TrtllmFp4Config.prepare_activations(hidden_states_bf16, quant=quant)
        if pair == (QuantFormat.BF16, QuantFormat.BF16):
            return hidden_states_bf16.to(torch.bfloat16).contiguous(), None
        if pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor):
            if hidden_states_scale_global is None:
                raise ValueError(
                    "Cake StepFun FP8 per-tensor activation preparation requires "
                    "hidden_states_scale_global."
                )
            return TrtllmFp8PerTensorConfig.prepare_activations(
                hidden_states_bf16,
                hidden_states_scale_global=hidden_states_scale_global,
            )
        if pair == (QuantFormat.MXFP8, QuantFormat.MXFP8):
            return TrtllmFp8BlockConfig.prepare_activations(
                hidden_states_bf16, quant=quant
            )
        raise ValueError(
            "Cake StepFun activation preparation supports NVFP4xNVFP4, BF16xBF16, "
            f"FP8PerTensorxFP8PerTensor and MXFP8xMXFP8, got {quant!r}."
        )

    def __repr__(self) -> str:
        parts = ["backend='cake_stepfun'"]
        if self.full_path is not None:
            parts.append(f"full_path={self.full_path!r}")
        if self.reserved_sms is not None:
            parts.append(f"reserved_sms={self.reserved_sms!r}")
        return f"CakeStepFunConfig({', '.join(parts)})"


def _resolve_cake_stepfun_full_path(explicit: Optional[bool]) -> bool:
    """``full_path`` of the Cake StepFun backend: the explicit value, else
    ``FLASHINFER_CAKE_STEPFUN_FULL_PATH`` (unset / ``""`` / ``auto`` / ``1`` / ``true`` /
    ``on`` -> ``True``; ``0`` / ``false`` / ``off`` -> ``False``; anything else raises
    ``ValueError`` naming the variable)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(CAKE_STEPFUN_FULL_PATH_ENV, "")
    token = raw.strip().lower()
    if token in ("", "auto", "1", "true", "on"):
        return True
    if token in ("0", "false", "off"):
        return False
    raise ValueError(
        f"{CAKE_STEPFUN_FULL_PATH_ENV}={raw!r} is not one of auto, 1, true, on, 0, "
        "false, off."
    )


def _resolve_cake_stepfun_reserved_sms(explicit: Optional[int]) -> int:
    if explicit is not None:
        return int(explicit)
    raw = os.environ.get(CAKE_STEPFUN_RESERVED_SMS_ENV)
    if raw is None or raw.strip() == "":
        return CAKE_STEPFUN_DEFAULT_RESERVED_SMS
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(
            f"{CAKE_STEPFUN_RESERVED_SMS_ENV}={raw!r} is not an integer."
        ) from None
    if value < 0:
        raise ValueError(f"{CAKE_STEPFUN_RESERVED_SMS_ENV}={raw!r} must be >= 0.")
    return value


def _cake_stepfun_backend_config(backend: Any) -> "CakeStepFunConfig":
    """The :class:`CakeStepFunConfig` of a ``MoEConfig.backend`` value.

    Accepts the config itself or a :class:`BackendOptions` whose only candidate is
    a :class:`CakeStepFunConfig`, the binding :class:`MoELayer` gives every runner
    (``replace(config, backend=BackendOptions(candidates=(backend_cfg,)))``).
    Raises ``TypeError`` naming the value otherwise (several candidates, or none of
    that type): the knobs of a multi-candidate option list are not resolvable here.
    """
    if isinstance(backend, CakeStepFunConfig):
        return backend
    if isinstance(backend, BackendOptions) and len(backend) == 1:
        (candidate,) = tuple(backend)
        if isinstance(candidate, CakeStepFunConfig):
            return candidate
    raise TypeError(
        "_resolve_cake_stepfun_knobs expects a CakeStepFunConfig backend or a "
        f"BackendOptions whose only candidate is one, got {backend!r}."
    )


def _resolve_cake_stepfun_knobs(config: "MoEConfig") -> Dict[str, Any]:
    """Resolve the Cake StepFun backend knobs of ``config`` once (``check_support``).

    ``config.backend`` is the :class:`CakeStepFunConfig` or the single-candidate
    :class:`BackendOptions` holding it (:func:`_cake_stepfun_backend_config`).
    Returns ``{"full_path": True, "reserved_sms": int, "global_scale_inv": float}``.
    ``full_path`` resolves through :func:`_resolve_cake_stepfun_full_path`; ``False``
    raises ``NotImplementedError``: the FC1-only hybrid of flashinfer-ai/flashinfer#6046
    was removed by the cake-build/1 migration, not migrated (the variable stays and
    ``0`` raises). ``reserved_sms`` sizes the cooperative routing grid. The NVFP4 4over6
    recipe of ``config.quant`` (explicit or from ``FLASHINFER_NVFP4_4OVER6*``)
    must resolve to ``None``: only the ``e4m3_max = 448`` requantization unit is
    exported, so ``global_scale_inv`` is always ``1 / (448 * 6)``.
    """
    backend = _cake_stepfun_backend_config(config.backend)
    full_path = _resolve_cake_stepfun_full_path(backend.full_path)
    if not full_path:  # the variable stays; 0 names the removed hybrid and raises
        raise NotImplementedError(
            "The Cake StepFun FC1-only hybrid (FLASHINFER_CAKE_STEPFUN_FULL_PATH=0 / "
            "CakeStepFunConfig(full_path=False)) of flashinfer-ai/flashinfer#6046 was "
            "removed by the cake-build/1 migration, not migrated; every stage runs on "
            "the exported Cake kernels (full_path=True)."
        )
    reserved_sms = _resolve_cake_stepfun_reserved_sms(backend.reserved_sms)
    if config.quant.activation is QuantFormat.NVFP4:
        recipe = resolve_nvfp4_4over6(config.quant.nvfp4_4over6)
        if recipe is not None:
            raise NotImplementedError(
                "The Cake StepFun backend exports only the e4m3_max = 448 NVFP4 "
                f"requantization unit; the 4over6 recipe {recipe!r} is unavailable."
            )
    return {
        "full_path": True,
        "reserved_sms": reserved_sms,
        "global_scale_inv": CAKE_STEPFUN_GLOBAL_SCALE_INV,
    }


def _block_major_k_fp4_weights(view: dict, *, block_bytes: int) -> dict:
    """Store the packed FP4 weights of ``view`` BlockMajorK.

    ``[experts, Mn, K_bytes]`` becomes ``[experts, K_bytes / block_bytes, Mn,
    block_bytes]``. The rows of a weight tile are then contiguous within each
    K block, so a GEMM pipeline stage reads a few contiguous regions instead
    of one short segment per row.
    """
    view = dict(view)
    for name in ("gemm1_weights", "gemm2_weights"):
        weights = view[name]
        num_experts, mn, k_bytes = weights.shape
        view[name] = (
            weights.view(num_experts, mn, k_bytes // block_bytes, block_bytes)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
    return view


@dataclass(frozen=True)
class PrimsTsConfig:
    """Explicit Prims-TS backend for SM100/SM103, plus NVFP4×NVFP4 on SM107.

    Opt-in only: this config is never part of the default backend list.
    NVFP4×NVFP4, MXFP4×MXFP8, and MXFP4×BF16 reuse
    :class:`TrtllmFp4Config`; MXFP4×MXFP8 then stores the weights BlockMajorK
    in 64-byte K blocks, so that whole weight tiles stream from contiguous
    memory. BF16×BF16 reuses :class:`TrtllmBf16Config`.
    MXFP8×MXFP8 and FP8PerTensor×FP8PerTensor reuse
    :class:`TrtllmFp8BlockConfig` and :class:`TrtllmFp8PerTensorConfig`.
    DeepSeekFp8×DeepSeekFp8 reuses the TRT-LLM scales and activations, then
    shuffles the weight payloads (epilogue tile 64); do not register that
    dictionary under ``"trtllm_fp8_block"``.

    GEMMs use Prims-TS and routing uses TRT-LLM Gen. Rubin NVFP4 swap-AB
    tactics use token tiles of 8, 16, 32, 64, 128, or 256 rows and follow
    the caller's PDL setting. Rubin non-swap-AB tactics use 512 or 1024 rows,
    disable PDL, and can fuse finalize into FC2 using BF16 atomic reductions. Set
    ``MoEFinalizeConfig(use_fused_finalize=False)`` for the separate FP32
    finalizer; deterministic PyTorch execution and unsupported tactics also
    use the separate path. Pass ``nvfp4_weight_layout`` to :meth:`prepare_weights`
    to choose how to pack NVFP4 weights. On SM100, SM103, and SM107, the
    runner infers ``MajorK`` from 3D weights and ``BlockMajorK`` from 4D
    weights. Both layouts share one shuffled weight set across decode and
    prefill tactics.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _PRIMS_TS_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        quant: QuantConfig,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        permute_cache=None,
        hidden_states_scale_global=None,
        intermediate_scale_global=None,
        nvfp4_weight_layout: Literal["MajorK", "BlockMajorK"] = "MajorK",
    ):
        """Build the Prims-TS weight view for one supported quant pair.

        Register the returned dictionary with
        ``MoEWeightPack.prepare_for("prims_ts", view)``. Except for
        DeepSeekFp8, MXFP4×MXFP8 and BlockMajorK NVFP4, the same dictionary
        may also be registered for the matching TRT-LLM backend key. The
        Prims-TS backend also accepts the MajorK TRT-LLM MXFP4×MXFP8 view.
        NVFP4 defaults to 3D ``MajorK`` weights. Choosing ``BlockMajorK``
        requires hidden and intermediate sizes divisible by 256. The packer
        stores the shuffled payload as ``[E, K/256, N, 128]`` packed bytes
        and keeps the existing scale layout.
        """
        pair = quant.pair
        if nvfp4_weight_layout not in ("MajorK", "BlockMajorK"):
            raise ValueError("nvfp4_weight_layout must be MajorK or BlockMajorK.")
        if nvfp4_weight_layout == "BlockMajorK":
            if pair != (QuantFormat.NVFP4, QuantFormat.NVFP4):
                raise ValueError("nvfp4_weight_layout applies only to NVFP4×NVFP4.")
            if hidden_size % 256 or intermediate_size % 256:
                raise ValueError(
                    "BlockMajorK NVFP4 requires dimensions divisible by 256."
                )
        if pair == (QuantFormat.MXFP4, QuantFormat.MXFP8):
            view = TrtllmFp4Config.prepare_weights(
                w1_bf16,
                w2_bf16,
                quant=quant,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                activation=activation,
                device=device,
                permute_cache=permute_cache,
            )
            return _block_major_k_fp4_weights(view, block_bytes=64)
        if pair in (
            (QuantFormat.NVFP4, QuantFormat.NVFP4),
            (QuantFormat.MXFP4, QuantFormat.BF16),
        ):
            view = TrtllmFp4Config.prepare_weights(
                w1_bf16,
                w2_bf16,
                quant=quant,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                activation=activation,
                device=device,
                permute_cache=permute_cache,
            )
            if nvfp4_weight_layout == "BlockMajorK":
                return _block_major_k_fp4_weights(view, block_bytes=128)
            return view
        if pair == (QuantFormat.BF16, QuantFormat.BF16):
            return TrtllmBf16Config.prepare_weights(
                w1_bf16,
                w2_bf16,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                activation=activation,
                device=device,
                permute_cache=permute_cache,
            )
        if pair in (
            (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
            (QuantFormat.MXFP8, QuantFormat.MXFP8),
        ):
            view = TrtllmFp8BlockConfig.prepare_weights(
                w1_bf16,
                w2_bf16,
                quant=quant,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                activation=activation,
                device=device,
            )
            if pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8):
                return _shuffle_deepseek_prims_ts_weights(view)
            return view
        if pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor):
            if hidden_states_scale_global is None or intermediate_scale_global is None:
                raise ValueError(
                    "FP8PerTensor×FP8PerTensor preparation requires "
                    "hidden_states_scale_global and intermediate_scale_global."
                )
            return TrtllmFp8PerTensorConfig.prepare_weights(
                w1_bf16,
                w2_bf16,
                hidden_states_scale_global=hidden_states_scale_global,
                intermediate_scale_global=intermediate_scale_global,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                activation=activation,
                device=device,
            )
        raise ValueError(f"Prims-TS weight preparation does not support {quant!r}.")

    @staticmethod
    def prepare_activations(
        hidden_states_bf16,
        *,
        quant: QuantConfig,
        hidden_states_scale_global=None,
    ):
        """Build activations for the matching physical layout.

        BF16×BF16 and MXFP4×BF16 return ``(hidden_states, None)``.
        FP8PerTensor×FP8PerTensor quantizes with ``hidden_states_scale_global``
        and returns a ``None`` pack scale. Every other supported pair returns
        ``(hidden_states_q, hidden_states_scale)``.
        """
        pair = quant.pair
        if pair in (
            (QuantFormat.NVFP4, QuantFormat.NVFP4),
            (QuantFormat.MXFP4, QuantFormat.MXFP8),
            (QuantFormat.MXFP4, QuantFormat.BF16),
        ):
            return TrtllmFp4Config.prepare_activations(
                hidden_states_bf16,
                quant=quant,
            )
        if pair == (QuantFormat.BF16, QuantFormat.BF16):
            return hidden_states_bf16, None
        if pair in (
            (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
            (QuantFormat.MXFP8, QuantFormat.MXFP8),
        ):
            return TrtllmFp8BlockConfig.prepare_activations(
                hidden_states_bf16,
                quant=quant,
            )
        if pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor):
            if hidden_states_scale_global is None:
                raise ValueError(
                    "FP8PerTensor×FP8PerTensor activation preparation requires "
                    "hidden_states_scale_global."
                )
            return TrtllmFp8PerTensorConfig.prepare_activations(
                hidden_states_bf16,
                hidden_states_scale_global=hidden_states_scale_global,
            )
        raise ValueError(f"Prims-TS activation preparation does not support {quant!r}.")

    def __repr__(self) -> str:
        return "PrimsTsConfig()"


@dataclass(frozen=True)
class TrtllmFp8BlockConfig:
    """TensorRT-LLM FP8 block-scale backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _TRTLLM_ROUTED_FP8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        quant: QuantConfig,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the ``trtllm_fp8_block`` weight view from canonical BF16.

        ``quant`` must be DeepSeekFp8×DeepSeekFp8 or MXFP8×MXFP8; their scale
        formats are intentionally prepared by separate paths. The shuffled MXFP8
        view requires both
        ``hidden_size`` and ``intermediate_size`` to be divisible by 128 so its
        scale tensors fit TRTLLM's unpadded 128x4 physical layout.

        .. warning::
           ``num_local_experts`` here is the **physical row count** of
           ``w1_bf16`` / ``w2_bf16``: ``E_local + S`` with shared experts.
           :attr:`ExpertConfig.local_num_experts` remains routed-only
           (``E_local``).
        """
        from .prepare import prepare_trtllm_fp8_block_weights

        return prepare_trtllm_fp8_block_weights(
            w1_bf16,
            w2_bf16,
            quant=quant,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    @staticmethod
    def prepare_activations(hidden_states_bf16, *, quant: QuantConfig):
        """Quantize BF16 activations for the selected block-FP8 convention."""
        from .prepare import prepare_trtllm_fp8_block_activations

        return prepare_trtllm_fp8_block_activations(hidden_states_bf16, quant=quant)

    def __repr__(self) -> str:
        return "TrtllmFp8BlockConfig()"


@dataclass(frozen=True)
class TrtllmFp8PerTensorConfig:
    """TensorRT-LLM FP8 per-tensor-scale backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _TRTLLM_ROUTED_FP8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        hidden_states_scale_global,
        intermediate_scale_global,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the ``trtllm_fp8_per_tensor`` MajorK weight view."""
        from .prepare import prepare_trtllm_fp8_per_tensor_weights

        return prepare_trtllm_fp8_per_tensor_weights(
            w1_bf16,
            w2_bf16,
            hidden_states_scale_global=hidden_states_scale_global,
            intermediate_scale_global=intermediate_scale_global,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    @staticmethod
    def prepare_activations(hidden_states_bf16, *, hidden_states_scale_global):
        """Quantize BF16 activations with one calibrated E4M3 multiplier."""
        from .prepare import prepare_trtllm_fp8_per_tensor_activations

        return prepare_trtllm_fp8_per_tensor_activations(
            hidden_states_bf16,
            hidden_states_scale_global=hidden_states_scale_global,
        )

    def __repr__(self) -> str:
        return "TrtllmFp8PerTensorConfig()"


@dataclass(frozen=True)
class TrtllmBf16Config:
    """TensorRT-LLM BF16 (unquantized) backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _TRTLLM_ROUTED_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        permute_cache=None,
    ):
        """Build the ``trtllm_bf16_routed`` weight view from canonical bf16 weights.

        Register the result with ``MoEWeightPack.prepare_for("trtllm_bf16_routed", ...)``.
        See :func:`flashinfer.fused_moe.prepare.prepare_trtllm_bf16_weights`.
        """
        from .prepare import prepare_trtllm_bf16_weights

        return prepare_trtllm_bf16_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            permute_cache=permute_cache,
        )

    def __repr__(self) -> str:
        return "TrtllmBf16Config()"


@dataclass(frozen=True)
class TrtllmMxInt4Config:
    """TensorRT-LLM MxInt4 backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        # SM100/SM103 use the forward-compatible sm100f cubins; SM107 selects
        # the dedicated Rubin artifact.
        return arch in _TRTLLM_ROUTED_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        permute_cache=None,
    ):
        """Build a ``trtllm_mxint4_routed`` view from canonical BF16 weights."""
        from .prepare import prepare_trtllm_mxint4_weights

        return prepare_trtllm_mxint4_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            permute_cache=permute_cache,
        )

    def __repr__(self) -> str:
        return "TrtllmMxInt4Config()"


@dataclass(frozen=True)
class CutlassBf16Config:
    """CUTLASS BF16 backend for the unified MoE API.

    Architecture coverage follows the dense-BF16 legacy flat API. The unified
    GPU tests currently exercise SM90.

    This backend supports packed precomputed routing with all flat CUTLASS
    activation semantics and requires ``do_finalize=True``.
    Expert parallelism and shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_BF16_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the ``cutlass_bf16`` canonical BF16 weight view.

        GEMM1 uses the public ``[up, gate]`` row convention.  Unlike TRTLLM's
        BlockMajorK path, CUTLASS BF16 kernels consume these weights directly
        and need no physical reordering.
        """
        from .prepare import prepare_cutlass_bf16_weights

        return prepare_cutlass_bf16_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    def __repr__(self) -> str:
        return "CutlassBf16Config()"


@dataclass(frozen=True)
class CuTileBf16Config:
    """cuTile BF16 backend.

    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_BF16_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the ``cutile_bf16`` weight view from canonical BF16 weights."""
        from .prepare import prepare_cutile_bf16_weights

        return prepare_cutile_bf16_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=(activation or SwiGLU()).type,
            device=device,
        )

    def __repr__(self) -> str:
        return "CuTileBf16Config()"


@dataclass(frozen=True)
class CuTileNvfp4Config:
    """cuTile NVFP4-weight x NVFP4-activation backend.

    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_NVFP4_ARCHS

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_block_scale,
        w1_global_scale,
        w2_fp4,
        w2_block_scale,
        w2_global_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        source_format: str = "modelopt",
        device=None,
    ):
        """Build the ``cutile_nvfp4`` view from checkpoint NVFP4 weights.

        Set ``device`` to the execution GPU when loading CPU checkpoint tensors.
        Prepared scale layouts are architecture-specific and must be rebuilt
        when moving between SM89/90 and SM12x.
        """
        from .prepare import prepare_cutile_nvfp4_weights

        return prepare_cutile_nvfp4_weights(
            w1_fp4,
            w1_block_scale,
            w1_global_scale,
            w2_fp4,
            w2_block_scale,
            w2_global_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=(activation or SwiGLU()).type,
            source_format=source_format,
            device=device,
        )

    def __repr__(self) -> str:
        return "CuTileNvfp4Config()"


@dataclass(frozen=True)
class CuTileNvfp4Bf16Config(CuTileNvfp4Config):
    """cuTile NVFP4-weight x BF16-activation backend.

    Uses the same prepared weight view as :class:`CuTileNvfp4Config`.
    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_W4A16_ARCHS

    def __repr__(self) -> str:
        return "CuTileNvfp4Bf16Config()"


@dataclass(frozen=True)
class CuTileMxfp4Config:
    """cuTile MXFP4-weight x MXFP4-activation backend.

    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_MXFP4_ARCHS

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_block_scale,
        w2_fp4,
        w2_block_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the shared ``cutile_mxfp4`` weight view.

        Set ``device`` to the execution GPU when loading CPU checkpoint tensors.
        Prepared scale layouts are architecture-specific and must be rebuilt
        when moving between SM89/90 and SM12x.
        """
        from .prepare import prepare_cutile_mxfp4_weights

        return prepare_cutile_mxfp4_weights(
            w1_fp4,
            w1_block_scale,
            w2_fp4,
            w2_block_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=(activation or SwiGLU()).type,
            device=device,
        )

    def __repr__(self) -> str:
        return "CuTileMxfp4Config()"


@dataclass(frozen=True)
class CuTileMxfp4Bf16Config(CuTileMxfp4Config):
    """cuTile MXFP4-weight x BF16-activation backend.

    Uses the same prepared weight view as :class:`CuTileMxfp4Config`.
    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_W4A16_ARCHS

    def __repr__(self) -> str:
        return "CuTileMxfp4Bf16Config()"


@dataclass(frozen=True)
class CuTileFp8PerTensorConfig:
    """cuTile per-tensor E4M3 weights and activations.

    Inputs are BF16; both GEMM inputs are dynamically quantized to E4M3.
    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_FP8_ARCHS

    @classmethod
    def prepare_weights(
        cls,
        w1_fp8,
        w1_scale,
        w2_fp8,
        w2_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Prepare E4M3 weights with one FP32 dequantization scale per expert.

        GEMM1 uses canonical ``[up, gate]`` rows for gated activations.
        The result is shared with :class:`CuTileFp8PerTensorBf16Config`.
        """
        from .prepare import prepare_cutile_fp8_weights

        return prepare_cutile_fp8_weights(
            w1_fp8,
            w1_scale,
            w2_fp8,
            w2_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            block_scaled=False,
            activation_type=(activation or SwiGLU()).type,
            device=device,
        )


@dataclass(frozen=True)
class CuTileFp8PerTensorBf16Config(CuTileFp8PerTensorConfig):
    """cuTile per-tensor E4M3 weights with BF16 inputs to both GEMMs.

    Shares prepared weights with :class:`CuTileFp8PerTensorConfig`.
    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_BF16_ARCHS


@dataclass(frozen=True)
class CuTileMxfp8Config:
    """cuTile MXFP8 weights and activations, with E8M0 scales per 32 values.

    Inputs are BF16; both GEMM inputs are dynamically quantized to MXFP8.
    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_MXFP8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_fp8,
        w1_scale,
        w2_fp8,
        w2_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Prepare E4M3 weights with logical ``[E, N, K/32]`` E8M0 scales.

        The result is shared with :class:`CuTileMxfp8Bf16Config`.
        """
        from .prepare import prepare_cutile_fp8_weights

        return prepare_cutile_fp8_weights(
            w1_fp8,
            w1_scale,
            w2_fp8,
            w2_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            block_scaled=True,
            activation_type=(activation or SwiGLU()).type,
            device=device,
        )


@dataclass(frozen=True)
class CuTileMxfp8Bf16Config(CuTileMxfp8Config):
    """cuTile MXFP8 weights with BF16 inputs to both GEMMs.

    Shares prepared weights with :class:`CuTileMxfp8Config`.
    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_BF16_ARCHS


@dataclass(frozen=True)
class CuTileMxfp4Mxfp8Config(CuTileMxfp4Config):
    """cuTile MXFP4 weights with MXFP8 inputs to both GEMMs.

    BF16 API inputs are dynamically quantized. Shares packed weights and scales
    with :class:`CuTileMxfp4Config` and :class:`CuTileMxfp4Bf16Config` on SM12x.
    Expert parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTILE_MXFP8_ARCHS

    def __repr__(self) -> str:
        return "CuTileMxfp4Mxfp8Config()"


@dataclass(frozen=True)
class CudnnGroupedGemmBf16Config:
    """cuDNN grouped-GEMM BF16 backend (``grouped_mm_bf16``).

    - Pipeline: sort the pre-routed assignments by expert into a contiguous
      ``m_indptr`` layout, gather the activations, GEMM1, the typed activation,
      GEMM2 and the finalize, on :func:`flashinfer.grouped_mm.grouped_mm_bf16`.
    - Activations: raw ``bfloat16 [M, H]`` (``M`` tokens of hidden size ``H``).
    - ``hidden_size`` and ``intermediate_size`` must be multiples of 8.
    - Weights: :meth:`prepare_weights` takes the canonical ``[up, gate]`` BF16
      weights as they are.
    - Permute and finalize: FlashInfer's ``moe_sort``, ``moe_permute`` and
      ``moe_unpermute`` kernels.
    - Activation functions: SwiGLU with default scalars, GeGLU, GELU, ReLU, SiLU
      and Identity, on FlashInfer's ``moe_activation`` kernel.
    - ``MoEFinalizeConfig(do_finalize=False)`` returns the unfinalized
      ``[gemm2_out, expert_weights, token_to_row]`` for the caller to combine.
    - Expert parallelism: assignments to non-local experts are masked out.
    - Routing weights: packed, or unpacked FP32 / BF16.
    - Each token's ``topk_ids`` must name distinct experts.
    - Not in the default backend list, since cuDNN builds one execution plan per
      token bucket: select it with ``BackendOptions((CudnnGroupedGemmBf16Config(),))``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUDNN_GROUPED_GEMM_BF16_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the ``cudnn_grouped_gemm_bf16`` weight view from canonical BF16 weights.

        Register the result with
        ``MoEWeightPack.prepare_for("cudnn_grouped_gemm_bf16", ...)``. See
        :func:`flashinfer.fused_moe.prepare.prepare_cudnn_grouped_gemm_bf16_weights`.
        """
        from .prepare import prepare_cudnn_grouped_gemm_bf16_weights

        return prepare_cudnn_grouped_gemm_bf16_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    def __repr__(self) -> str:
        return "CudnnGroupedGemmBf16Config()"


@dataclass(frozen=True)
class CudnnGroupedGemmFp8PerTensorConfig:
    """cuDNN grouped-GEMM FP8 per-tensor backend (``grouped_mm_fp8``).

    - Pipeline: expert-sorted permutation, GEMM1, the typed activation, GEMM2 and
      the finalize, on :func:`flashinfer.grouped_mm.grouped_mm_fp8`.
    - Activations: the canonical per-tensor FP8 pack, E4M3 quantized with the
      static ``hidden_states_scale_global`` multiplier and
      ``hidden_states_scale=None``.
    - Weights: :meth:`prepare_weights` takes both static multipliers and folds
      them into the view.
    - The BF16 intermediate is requantized to E4M3 with the static
      ``intermediate_scale_global`` multiplier before GEMM2.
    - ``hidden_size`` must be a multiple of 16 and ``intermediate_size`` a
      multiple of 8.
    - Permute and finalize: FlashInfer's ``moe_sort``, ``moe_permute`` and
      ``moe_unpermute`` kernels.
    - Activation functions: SwiGLU with default scalars, GeGLU, GELU, ReLU, SiLU
      and Identity, on FlashInfer's ``moe_activation`` kernel.
    - ``MoEFinalizeConfig(do_finalize=False)`` returns the unfinalized
      ``[gemm2_out, expert_weights, token_to_row]``.
    - Expert parallelism: assignments to non-local experts are masked out.
    - Routing weights: packed, or unpacked FP32 / BF16.
    - Each token's ``topk_ids`` must name distinct experts.
    - Not in the default backend list.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUDNN_GROUPED_GEMM_FP8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        hidden_states_scale_global,
        intermediate_scale_global,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights to per-expert E4M3 with the static
        multipliers folded in. Register the result with
        ``MoEWeightPack.prepare_for("cudnn_grouped_gemm_fp8_per_tensor", ...)``. See
        :func:`flashinfer.fused_moe.prepare.prepare_cudnn_grouped_gemm_fp8_per_tensor_weights`.
        """
        from .prepare import prepare_cudnn_grouped_gemm_fp8_per_tensor_weights

        return prepare_cudnn_grouped_gemm_fp8_per_tensor_weights(
            w1_bf16,
            w2_bf16,
            hidden_states_scale_global=hidden_states_scale_global,
            intermediate_scale_global=intermediate_scale_global,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    prepare_activations = staticmethod(TrtllmFp8PerTensorConfig.prepare_activations)

    def __repr__(self) -> str:
        return "CudnnGroupedGemmFp8PerTensorConfig()"


@dataclass(frozen=True)
class CudnnGroupedGemmMxfp8Config:
    """cuDNN grouped-GEMM MXFP8 backend (``grouped_mm_mxfp8``).

    - Pipeline: expert-sorted permutation, GEMM1, the typed activation, GEMM2 and
      the finalize, on :func:`flashinfer.grouped_mm.grouped_mm_mxfp8`.
    - Activations: the MXFP8 activation pack, E4M3 ``[M, H]`` values (``M`` tokens
      of hidden size ``H``) with token-major ``uint8 [M, H/32]`` UE8M0 block
      scales (see :meth:`prepare_activations`).
    - Rows and scale rows are permuted into expert order, each expert segment
      padded to a multiple of 128 rows; the permuted scale rows are swizzled into
      the GEMM's block-scale layout, and the BF16 intermediate is quantized
      straight into that layout before GEMM2.
    - Weights: E4M3 with UE8M0 block scales per expert (see
      :meth:`prepare_weights`).
    - ``hidden_size`` and ``intermediate_size`` must be multiples of 128.
    - Permute and finalize: FlashInfer's ``moe_sort``, ``moe_permute`` and
      ``moe_unpermute`` kernels.
    - Activation functions: SwiGLU with default scalars, GeGLU, GELU, ReLU, SiLU
      and Identity, on FlashInfer's ``moe_activation`` kernel.
    - ``MoEFinalizeConfig(do_finalize=False)`` returns the unfinalized
      ``[gemm2_out, expert_weights, token_to_row]``.
    - Expert parallelism: assignments to non-local experts are masked out.
    - Routing weights: packed, or unpacked FP32 / BF16.
    - Each token's ``topk_ids`` must name distinct experts.
    - Not in the default backend list.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUDNN_GROUPED_GEMM_MXFP8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights to per-expert MXFP8 with swizzled block scales.

        Register the result with
        ``MoEWeightPack.prepare_for("cudnn_grouped_gemm_mxfp8", ...)``. See
        :func:`flashinfer.fused_moe.prepare.prepare_cudnn_grouped_gemm_mxfp8_weights`.
        """
        from .prepare import prepare_cudnn_grouped_gemm_mxfp8_weights

        return prepare_cudnn_grouped_gemm_mxfp8_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    @staticmethod
    def prepare_activations(hidden_states_bf16):
        """Quantize BF16 activations to E4M3 plus token-major UE8M0 block scales.

        See :func:`flashinfer.fused_moe.prepare.prepare_cudnn_grouped_gemm_mxfp8_activations`.
        """
        from .prepare import prepare_cudnn_grouped_gemm_mxfp8_activations

        return prepare_cudnn_grouped_gemm_mxfp8_activations(hidden_states_bf16)

    def __repr__(self) -> str:
        return "CudnnGroupedGemmMxfp8Config()"


@dataclass(frozen=True)
class CudnnGroupedGemmNvfp4Config:
    """cuDNN grouped-GEMM NVFP4 backend (``grouped_mm_fp4`` with 16-wide blocks).

    - Pipeline: expert-sorted permutation, GEMM1, the typed activation, GEMM2 and
      the finalize, on :func:`flashinfer.grouped_mm.grouped_mm_fp4`.
    - Activations: the NVFP4 activation pack, packed E2M1 ``uint8 [M, H/2]``
      values (``M`` tokens of hidden size ``H``) with token-major
      ``float8_e4m3fn [M, H/16]`` block scales and a global scale of one (see
      :meth:`prepare_activations` for the magnitude range that encoding
      resolves).
    - Rows and scale rows are permuted into expert order, each expert segment
      padded to a multiple of 128 rows; the permuted scale rows are swizzled into
      the GEMM's block-scale layout, and the BF16 intermediate is quantized to
      NVFP4 with a global scale of one, straight into that layout, before GEMM2.
    - Weights: packed E2M1 with E4M3 block scales and one global scale per expert
      (see :meth:`prepare_weights`). GEMM1's output rows are multiplied by their
      expert's global dequant; GEMM2's is applied by the finalize, or to the
      unfinalized rows.
    - ``hidden_size`` and ``intermediate_size`` must be multiples of 128.
    - Permute and finalize: FlashInfer's ``moe_sort``, ``moe_permute`` and
      ``moe_unpermute`` kernels.
    - Activation functions: SwiGLU with default scalars, GeGLU, GELU, ReLU, SiLU
      and Identity, on FlashInfer's ``moe_activation`` kernel.
    - ``MoEFinalizeConfig(do_finalize=False)`` returns the unfinalized
      ``[gemm2_out, expert_weights, token_to_row]``.
    - Expert parallelism: assignments to non-local experts are masked out.
    - Routing weights: packed, or unpacked FP32 / BF16.
    - Each token's ``topk_ids`` must name distinct experts.
    - Not in the default backend list.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUDNN_GROUPED_GEMM_FP4_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights to per-expert NVFP4 with swizzled block scales.

        Register the result with
        ``MoEWeightPack.prepare_for("cudnn_grouped_gemm_nvfp4", ...)``. See
        :func:`flashinfer.fused_moe.prepare.prepare_cudnn_grouped_gemm_nvfp4_weights`.
        """
        from .prepare import prepare_cudnn_grouped_gemm_nvfp4_weights

        return prepare_cudnn_grouped_gemm_nvfp4_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    @staticmethod
    def prepare_activations(hidden_states_bf16):
        """Quantize BF16 activations to packed E2M1 plus token-major E4M3 block scales.

        See :func:`flashinfer.fused_moe.prepare.prepare_cudnn_grouped_gemm_nvfp4_activations`.
        """
        from .prepare import prepare_cudnn_grouped_gemm_nvfp4_activations

        return prepare_cudnn_grouped_gemm_nvfp4_activations(hidden_states_bf16)

    def __repr__(self) -> str:
        return "CudnnGroupedGemmNvfp4Config()"


@dataclass(frozen=True)
class CutlassW4A16Config:
    """CUTLASS MXFP4-weight x BF16-activation backend for SM90.

    This backend supports packed precomputed routing with all flat CUTLASS
    activation semantics and requires ``do_finalize=True``.
    Expert parallelism and shared experts are not supported. Both
    ``hidden_size`` and ``intermediate_size`` must be divisible by 128.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_W4A16_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize and interleave canonical BF16 weights for SM90 W4A16."""
        from .prepare import prepare_cutlass_w4a16_weights

        return prepare_cutlass_w4a16_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    def __repr__(self) -> str:
        return "CutlassW4A16Config()"


@dataclass(frozen=True)
class CutlassNvfp4Config:
    """CUTLASS NVFP4 backend for SM100 / SM110 / SM12x.

    Packed precomputed routing with all flat CUTLASS activation semantics and
    ``do_finalize=True``. Expert parallelism and shared experts are not
    supported. ``hidden_size`` must be divisible by 64 (the kernel reads the
    linear activation block scale with a 64-element-aligned row stride) and
    ``intermediate_size`` by 16 (the NVFP4 scale-vector size).

    Activations follow the TRTLLM canonical NVFP4 pack (packed E2M1 ``uint8
    [M, H // 2]`` plus a linear E4M3 block scale ``[M, H // 16]`` with unit
    global scale), so the same ``MoEActivationPack`` feeds this backend,
    ``TrtllmFp4Config``, ``CuteDslConfig``, and the Cake NVFP4 backends.
    ``prepare_activations`` here is the same helper as
    ``TrtllmFp4Config.prepare_activations``.

    This config is not in the default backend search list. Select it
    explicitly with ``BackendOptions((CutlassNvfp4Config(),))``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_NVFP4_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights into CUTLASS-swizzled NVFP4.

        Uses the flat CUTLASS scale layout (``fp4_quantize`` with swizzled
        scales), not the TRTLLM shuffle / BlockMajorK path.
        """
        from .prepare import prepare_cutlass_nvfp4_weights

        return prepare_cutlass_nvfp4_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    # The canonical NVFP4 pack: packed E2M1 ``uint8 [M, H // 2]`` and a linear
    # E4M3 block scale ``[M, H // 16]`` with a unit global scale.
    prepare_activations = staticmethod(TrtllmFp4Config.prepare_activations)

    def __repr__(self) -> str:
        return "CutlassNvfp4Config()"


@dataclass(frozen=True)
class CutlassFp8PerTensorConfig:
    """CUTLASS per-tensor FP8 backend.

    Activations follow the TRTLLM canonical per-tensor FP8 pack: E4M3
    quantized with the static ``hidden_states_scale_global`` multiplier and
    ``hidden_states_scale=None``. Both static multipliers are
    ``prepare_weights`` inputs (as in ``TrtllmFp8PerTensorConfig``), so one
    ``MoEActivationPack`` feeds both backends. Weights stay unshuffled; this
    is not the TRTLLM MajorK view. Packed precomputed routing with all flat
    CUTLASS activation semantics and ``do_finalize=True``. Not in the default
    backend search list; opt in through ``BackendOptions``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_FP8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        hidden_states_scale_global,
        intermediate_scale_global,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights into unshuffled per-tensor FP8.

        ``hidden_states_scale_global`` / ``intermediate_scale_global`` are the
        same static calibration multipliers ``TrtllmFp8PerTensorConfig``
        takes. The flat CUTLASS ``quant_scales`` are folded from them here;
        re-calibrating means calling ``prepare_weights`` again.
        """
        from .prepare import prepare_cutlass_fp8_per_tensor_weights

        return prepare_cutlass_fp8_per_tensor_weights(
            w1_bf16,
            w2_bf16,
            hidden_states_scale_global=hidden_states_scale_global,
            intermediate_scale_global=intermediate_scale_global,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    # Same canonical pack as TRT-LLM: ``(q, None)``, the scale lives in the view.
    prepare_activations = staticmethod(TrtllmFp8PerTensorConfig.prepare_activations)

    def __repr__(self) -> str:
        return "CutlassFp8PerTensorConfig()"


@dataclass(frozen=True)
class CutlassFp8BlockConfig:
    """CUTLASS DeepSeek-style 128x128 FP8 block-scale backend (SM90).

    Activations stay BF16; the kernel quantizes them internally. This is not
    the TRTLLM block-FP8 activation pack. Packed precomputed routing with
    all flat CUTLASS activation semantics and ``do_finalize=True``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_FP8_BLOCK_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights into 128x128 FP8 block scales."""
        from .prepare import prepare_cutlass_fp8_block_weights

        return prepare_cutlass_fp8_block_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    def __repr__(self) -> str:
        return "CutlassFp8BlockConfig()"


@dataclass(frozen=True)
class SpecializedFp8BlockSmallTConfig:
    """Specialized SM90 small/banded-batch MoE backend for the DeepSeek
    128x128 FP8 block-scale contract (an agent-generated kernel; its own
    module, :mod:`flashinfer.fused_moe.smallt_sm90` — not a CUTLASS kernel).

    Same weight and routing contract as :class:`CutlassFp8BlockConfig`:
    prepare weights once with either class and register the view under
    either backend key — the runner accepts the ``"cutlass_fp8_block"``
    view as its own, with no second weight copy. Externally prepared views
    must supply finite, strictly positive FC1 and FC2 block scales.

    Before CUDA graph capture, finish all eager calls that could donate a
    workspace on the device, not just calls on the capture stream. Capture
    can adopt a buffer from another stream without waiting for its last use.

    A DEFAULT backend candidate: ``supported()`` gates the arch (SM90) and
    the runner gates the kernel's contract (dsfp8 quant, canonical SwiGLU,
    each band's geometry) and per-call token bands (T <= 16 and
    256 <= T <= 4096, the measured won bands), so under ``backend=auto``
    the ``MoELayer`` per-token-bucket shootout times the specialized kernel
    directly on matching layers and routes to it where it wins. The runner
    serves ONLY the kernel's own domain: out-of-band calls are declined at
    eligibility time and served by whichever other configured backend wins
    them (the stock dsfp8 backend, by default never this one).
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` rejects the candidate at
    support-check time and, read per call, makes the runner decline every
    call.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch == 90

    # The specialized kernel consumes the stock CUTLASS dsfp8 weight view
    # unchanged (fc1 [up; gate] stacking, [128,128] f32 block-scale grids).
    prepare_weights = staticmethod(CutlassFp8BlockConfig.prepare_weights)

    def __repr__(self) -> str:
        return "SpecializedFp8BlockSmallTConfig()"


def _mxfp8_activation_quant(
    quant: Optional[QuantConfig],
    pair: tuple[QuantFormat, QuantFormat],
    owner: str,
) -> QuantConfig:
    """Default and validate the ``quant`` passed to a CUTLASS MXFP8 preparer.

    ``None`` means the pair's canonical linear pack. An explicit ``quant`` must
    spell the same pair, so a config prepared for another layer cannot be passed
    by accident; only ``swizzled_scale_factors`` is read from it.
    """
    if quant is None:
        return QuantConfig(weight=pair[0], activation=pair[1])
    if quant.pair != pair:
        raise ValueError(
            f"{owner}.prepare_activations requires {pair[0].name}×{pair[1].name}, "
            f"got {quant!r}."
        )
    return quant


@dataclass(frozen=True)
class CutlassMxfp8Mxfp4Config:
    """CUTLASS MXFP8-activation x MXFP4-weight backend for SM100 / SM110 / SM12x.

    Activations follow the TRTLLM canonical MXFP8 pack (E4M3 ``[M, H]`` plus a
    linear E8M0 block scale ``[M, H // 32]``), so one ``MoEActivationPack``
    feeds this backend, ``TrtllmFp4Config`` and ``CuteDslConfig`` for
    MXFP4×MXFP8. ``QuantConfig(swizzled_scale_factors=True)`` selects the flat
    CUTLASS swizzled ``input_sf`` instead. Weights are packed MXFP4 viewed as
    int64 at launch. Packed precomputed routing with all flat CUTLASS
    activation semantics and ``do_finalize=True``. Both ``hidden_size`` and
    ``intermediate_size`` must be divisible by 128.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_MXFP8_MXFP4_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights into CUTLASS MXFP4."""
        from .prepare import prepare_cutlass_mxfp8_mxfp4_weights

        return prepare_cutlass_mxfp8_mxfp4_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    @staticmethod
    def prepare_activations(hidden_states_bf16, *, quant: Optional[QuantConfig] = None):
        """Quantize BF16 activations to MXFP8 for MXFP4×MXFP8.

        Pass the layer's ``MoEConfig.quant`` so the pack layout follows the
        declaration: the default (``None`` or ``swizzled_scale_factors`` unset /
        ``False``) is the canonical linear pack shared with
        ``TrtllmFp4Config.prepare_activations``; ``swizzled_scale_factors=True``
        produces the flat CUTLASS swizzled 1-D ``input_sf``.
        """
        from .prepare import (
            prepare_cutlass_mxfp8_activations,
            prepare_trtllm_fp4_activations,
        )

        pair = (QuantFormat.MXFP4, QuantFormat.MXFP8)
        quant = _mxfp8_activation_quant(quant, pair, "CutlassMxfp8Mxfp4Config")
        if quant.swizzled_scale_factors is True:
            return prepare_cutlass_mxfp8_activations(hidden_states_bf16)
        return prepare_trtllm_fp4_activations(hidden_states_bf16, quant=quant)

    def __repr__(self) -> str:
        return "CutlassMxfp8Mxfp4Config()"


@dataclass(frozen=True)
class CutlassMxfp8Config:
    """CUTLASS MXFP8-activation x MXFP8-weight backend (SM100 / SM103 / SM107).

    Activations follow the TRTLLM canonical MXFP8 pack (E4M3 ``[M, H]`` plus a
    linear E8M0 block scale ``[M, H // 32]``) shared with
    ``TrtllmFp8BlockConfig`` for MXFP8×MXFP8;
    ``QuantConfig(swizzled_scale_factors=True)`` selects the flat CUTLASS
    swizzled ``input_sf`` instead. Weights stay E4M3 with
    packed int32 scale tiles. ``hidden_size`` and ``intermediate_size`` must be
    divisible by 128 so the gated fc1 scale layout matches the binding.
    Packed precomputed routing with all flat CUTLASS activation semantics and
    ``do_finalize=True``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_MXFP8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights into CUTLASS MXFP8."""
        from .prepare import prepare_cutlass_mxfp8_weights

        return prepare_cutlass_mxfp8_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    @staticmethod
    def prepare_activations(hidden_states_bf16, *, quant: Optional[QuantConfig] = None):
        """Quantize BF16 activations to MXFP8 for MXFP8×MXFP8.

        Pass the layer's ``MoEConfig.quant`` so the pack layout follows the
        declaration: the default (``None`` or ``swizzled_scale_factors`` unset /
        ``False``) is the canonical linear pack shared with
        ``TrtllmFp8BlockConfig.prepare_activations``;
        ``swizzled_scale_factors=True`` produces the flat CUTLASS swizzled 1-D
        ``input_sf``.
        """
        from .prepare import (
            prepare_cutlass_mxfp8_activations,
            prepare_trtllm_fp8_block_activations,
        )

        pair = (QuantFormat.MXFP8, QuantFormat.MXFP8)
        quant = _mxfp8_activation_quant(quant, pair, "CutlassMxfp8Config")
        if quant.swizzled_scale_factors is True:
            return prepare_cutlass_mxfp8_activations(hidden_states_bf16)
        return prepare_trtllm_fp8_block_activations(hidden_states_bf16, quant=quant)

    def __repr__(self) -> str:
        return "CutlassMxfp8Config()"


@dataclass(frozen=True)
class CutlassW4A8Config:
    """CUTLASS INT4-weight x FP8-activation backend for SM90.

    Activations stay BF16; the kernel quantizes them internally with the packed
    mixed-input INT4 layout. Packed precomputed routing with all flat CUTLASS
    activation semantics and
    ``do_finalize=True``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_W4A8_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights into SM90 interleaved INT4."""
        from .prepare import prepare_cutlass_w4a8_weights

        return prepare_cutlass_w4a8_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    def __repr__(self) -> str:
        return "CutlassW4A8Config()"


@dataclass(frozen=True)
class CutlassHummingConfig:
    """CUTLASS Humming MXFP4-weight x FP8-activation backend for SM90.

    Activations stay BF16; weights use Humming pre-MMA E8M0 fusion plus the
    SM90 mixed-input interleave. Packed precomputed routing with all flat
    CUTLASS activation semantics and
    ``do_finalize=True``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _CUTLASS_HUMMING_ARCHS

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Quantize canonical BF16 weights into the Humming mixed-input layout."""
        from .prepare import prepare_cutlass_humming_weights

        return prepare_cutlass_humming_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    def __repr__(self) -> str:
        return "CutlassHummingConfig()"


@dataclass(frozen=True)
class CuteDslConfig:
    """CuteDSL block-scaled backend for W4A4, W4A8, MXFP8, and W4A16.

    The underlying CuteDSL kernel throws at launch on SM120/SM121/SM130.
    ``swap_ab=True`` selects the Blackwell activations-on-B implementation and
    its 16-row gated weight layout. Prepare weights with the same option.
    ``prepare_weights`` is static: even when called through a config instance,
    pass ``swap_ab=True`` explicitly to select that layout.
    W4A16 always uses activations on B; False selects its in-kernel transpose
    for compatibility with the original 64-row layout.
    """

    swap_ab: bool = False

    @classmethod
    def supported(cls, arch: int) -> bool:
        # SM100, SM103 (Blackwell) + SM107 (Rubin) — tighten when CuteDSL adds more targets
        return arch in (100, 103, 107)

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        nvfp4_4over6: Optional[NVFP44Over6Config] = None,
        gemm1_scales_global=None,
        gemm2_scales_global=None,
        intermediate_scale_global=None,
        swap_ab: bool = False,
    ):
        """Build the ``cute_dsl`` weight view from canonical BF16 weights.

        Register the result with ``MoEWeightPack.prepare_for("cute_dsl", ...)``.
        ``quant`` selects NVFP4×NVFP4, MXFP4×MXFP8, MXFP8×MXFP8, or NVFP4×BF16
        (CuTe-DSL W4A16). Defaults to NVFP4×NVFP4.
        ``swap_ab`` must match the layer's ``CuteDslConfig.swap_ab``.

        ``nvfp4_4over6`` must equal the layer's ``QuantConfig.nvfp4_4over6``
        (see that field): it selects the NVFP4×NVFP4 pack's
        ``fc2_input_scale``. The default keeps the historical
        ``fc2_input_scale = 1.0``. Explicit ``intermediate_scale_global`` is
        for per-tensor NVFP4 GEMM2 input quantization without a pinned 4over6
        recipe.
        """
        from .prepare import prepare_cute_dsl_weights

        return prepare_cute_dsl_weights(
            w1_bf16,
            w2_bf16,
            quant=quant,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            nvfp4_4over6=nvfp4_4over6,
            gemm1_scales_global=gemm1_scales_global,
            gemm2_scales_global=gemm2_scales_global,
            intermediate_scale_global=intermediate_scale_global,
            swap_ab=swap_ab,
        )

    @staticmethod
    def prepare_activations(hidden_states_bf16, *, quant: Optional[QuantConfig] = None):
        """Quantize BF16 activations to MXFP8 for MXFP8×MXFP8.

        Returns the canonical linear pack shared with
        ``TrtllmFp8BlockConfig.prepare_activations``: E4M3 ``[M, H]`` and
        row-major E8M0 scales ``[M, H // 32]``.
        """
        from .prepare import prepare_trtllm_fp8_block_activations

        pair = (QuantFormat.MXFP8, QuantFormat.MXFP8)
        quant = _mxfp8_activation_quant(quant, pair, "CuteDslConfig")
        if quant.swizzled_scale_factors is True:
            raise ValueError(
                "CuteDslConfig consumes only the linear activation scale layout."
            )
        return prepare_trtllm_fp8_block_activations(hidden_states_bf16, quant=quant)

    def __repr__(self) -> str:
        if self.swap_ab:
            return "CuteDslConfig(swap_ab=True)"
        return "CuteDslConfig()"


@dataclass(frozen=True)
class FireflyNvfp4Config:
    """Firefly: NVFP4×NVFP4 routed MoE on SM100 / SM103 / SM107 in CuTe DSL
    (experimental backend :mod:`flashinfer.experimental.firefly`).

    Pre-routed packs only (``PackedPrecomputed`` or ``UnpackedPrecomputed``;
    ids outside this rank's experts, negative ids included, are skipped):
    ``uint8 [M, H/2]`` values and linear ``float8_e4m3fn [M, H/16]`` block
    scales, with ``float32 [M]`` per-token scales under
    ``QuantConfig(per_token_scale=True)``, or a unit global scale under
    ``per_token_scale=False`` / ``None`` (per-tensor: fold a calibrated
    activation scale into the view's ``w1_gs``, as into other backends'
    ``w1_alpha``); BF16 output, ``do_finalize=True`` (fused or not). Activations:
    SwiGLU (alpha, beta, limit), SwiGLUStep, GeGLU, GeGLUTanh, SiTU without
    ``clamp_limit``, ReLU2. Expert parallelism; no NVFP4 4over6 recipe.
    Shapes: H % 256 == 0, I % 128 == 0, 1 <= top_k <= min(E, 32), E <= 1024.
    Each token's ``topk_ids`` must name distinct experts, as a top-k selection
    does (not checked: repeated ids cause no out-of-bounds access, but their
    result is unspecified).
    The GEMM2 input is quantized with block scales only (no per-token scale),
    except on the per-token direct path, where it also gets one: M <= 4 with a
    gated activation, I = 512 or 768 and H >= 512.

    The weight view differs from ``cute_dsl``'s: build it with
    :meth:`prepare_weights` and register it under ``"firefly_nvfp4"``. Never
    part of the default backend list; opting in is listing
    ``FireflyNvfp4Config()`` among the candidates (warns once as an
    experimental backend).
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        # datacenter Blackwell and Rubin, tcgen05 (firefly.moe.SUPPORTED_ARCHS)
        return arch in (100, 103, 107)

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        quant: QuantConfig = _NVFP4_NVFP4,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
        nvfp4_4over6: Optional[NVFP44Over6Config] = None,
        localize: Union[bool, str] = False,
    ):
        """Build the ``firefly_nvfp4`` weight view from canonical BF16 weights.

        ``w1_bf16`` is ``[E, 2I, H]`` with the rows [up, gate] for a gated
        activation (``[E, I, H]`` for ReLU2), ``w2_bf16`` ``[E, H, I]``; the
        same arguments as :meth:`CuteDslConfig.prepare_weights` (``nvfp4_4over6``
        must resolve to ``None``). One global scale per expert from its amax.
        Register the result with ``MoEWeightPack.prepare_for("firefly_nvfp4", ...)``.

        ``localize`` (SM107, and SM100 / SM103 whose driver reports two
        locality domains; elsewhere ignored):
        store each expert's two halves of rows in the memory of the two dies
        (``firefly.weights.localize_weights``), so that each die's SMs read
        their own memory where the schedule runs the GEMMs by die.
        ``"split"`` (or ``True``) keeps only that layout (one copy; the
        kernels not run by die then read each weight tile from one die's
        memory), ``"copy"`` adds it next to the ordinary weights (twice the
        weight memory), ``False`` (default) neither. On SM107 it pays on the
        larger shapes at most M. On SM100 / SM103 only the long batches of
        experts of at least 4 MiB run by die: up to about 10% faster, most at
        the power limit (sustained large batches); ``"split"`` costs
        M <= 4 up to 2.5%, ``"copy"`` does not.

        With ``localize``, call it outside any CUDA graph capture on the target device:
        it first releases the memory of localized weights dropped there
        (``flashinfer.experimental.firefly.locality.release_deferred``), and
        ``localize`` probes the SM-to-die table and allocates driver memory.
        """
        from ..experimental.firefly.weights import prepare_view

        return prepare_view(
            w1_bf16,
            w2_bf16,
            quant=quant,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            nvfp4_4over6=nvfp4_4over6,
            localize=localize,
        )

    def __repr__(self) -> str:
        return "FireflyNvfp4Config()"


@dataclass(frozen=True)
class SM12xFp8Config:
    """SM120/SM121 CuTe-DSL DeepSeek FP8 backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (120, 121)

    @staticmethod
    def prepare_weights(w1_weight, w1_weight_sf, w2_weight, w2_weight_sf):
        """Build the native SM12x weight view from block-scaled FP8 tensors."""
        return {
            "w1_weight": w1_weight,
            "w1_weight_sf": w1_weight_sf,
            "w2_weight": w2_weight,
            "w2_weight_sf": w2_weight_sf,
        }

    def __repr__(self) -> str:
        return "SM12xFp8Config()"


@dataclass(frozen=True)
class SpecializedFp8BlockConfig:
    """Specialized (agent-generated) SM120 DeepSeek FP8 block-scale backend
    (its own module,
    ``flashinfer/fused_moe/specialized/fp8_blockscale_moe_sm120.py`` — not a
    CUTLASS kernel, and not reachable through ``cutlass_fused_moe``):
    fp8 e4m3 weights with fp32 ``[128, 128]`` block scales, BF16 activations
    in/out, default SwiGLU, pre-routed (``PackedPrecomputed``) inputs only.
    The kernels' shipped dispatch surface stays authoritative: the backend
    serves only its generated contract (``num_experts=256, top_k=8,
    hidden_size=2048, intermediate_size=512``), the validated SM120 device
    profile, and the shipped ``num_tokens`` allowlist; the
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` kill switch removes it from
    the candidate set at layer construction and refuses it at call time.

    A DEFAULT backend candidate: ``supported()`` gates the arch (SM120) and
    the runner gates the contract and per-call token allowlist, so under
    ``backend=auto`` the ``MoELayer`` cross-backend shootout times the
    specialized kernels directly on matching layers with no opt-in. It is a
    default candidate, not the only SM120 FP8 block-scale implementation:
    the opt-in CuTe-DSL route (:class:`SM12xFp8Config`) also serves DeepSeek
    FP8 on SM120.

    This backend does not guarantee bitwise repeatability. Some variants
    combine expert contributions with floating-point atomic adds; their
    arrival order can change the rounded result even for identical inputs,
    including on graph replay. If bitwise repeatability is required,
    exclude this candidate before capture and use only an implementation
    verified for that requirement on the deployment, or refuse the call.
    Disabling the backend does not change graphs already captured with it.

    The allowlist's largest variant (16,384 tokens) exceeds
    ``ExecutionConfig``'s default ``tune_max_num_tokens=8192``, and
    ``MoELayer`` rejects an over-limit call before backend eligibility is
    checked; layers that must serve that variant need
    ``ExecutionConfig(tune_max_num_tokens=16384)``.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        # The shipped dispatch surface pins CC 12.0 exactly (its cooperative
        # grids are sized for the validated device profile); SM121 is not
        # guard-allowed.
        return arch == 120

    @staticmethod
    def prepare_weights(w13_weight, w13_weight_sf, w2_weight, w2_weight_sf):
        """Build the native weight view in the kernels' own layout.

        ``w13_weight`` is the fp8 ``[E, 2I, H]`` fc1 stack in the canonical
        ``MoEWeightPack`` ``[up, gate]`` row order; the kernels read the
        first fc1 half as gate, so this helper swaps the halves of the
        payload and of its block scales together (``MoEWeightPack`` rule:
        backends that want ``[gate, up]`` swap inside their prepare helper).
        ``w13_weight_sf`` is fp32 ``[E, 2I/128, H/128]``; ``w2_weight`` is
        fp8 ``[E, H, I]`` with ``w2_weight_sf`` fp32 ``[E, H/128, I/128]``.
        Register the result with
        ``MoEWeightPack.prepare_for("specialized_fp8_block", ...)``.
        """
        if w13_weight.ndim != 3 or w13_weight.shape[1] % 2:
            raise ValueError(
                "w13_weight must be [E, 2I, H] with rows in canonical "
                f"[up, gate] order; got shape {tuple(w13_weight.shape)}."
            )
        if w13_weight_sf.ndim != 3 or w13_weight_sf.shape[1] % 2:
            raise ValueError(
                "w13_weight_sf must be [E, 2I/128, H/128] block scales for "
                "canonical [up, gate] rows; got shape "
                f"{tuple(w13_weight_sf.shape)}."
            )
        half = w13_weight.shape[1] // 2
        sf_half = w13_weight_sf.shape[1] // 2
        w13_native = torch.cat(
            (w13_weight[:, half:], w13_weight[:, :half]), dim=1
        ).contiguous()
        w13_sf_native = torch.cat(
            (w13_weight_sf[:, sf_half:], w13_weight_sf[:, :sf_half]), dim=1
        ).contiguous()
        return {
            "w13_weight": w13_native,
            "w13_weight_sf": w13_sf_native,
            # The launch guard refuses noncontiguous operands
            # (fc2_weights_form), so normalize storage here: a checkpoint
            # can produce the documented [E, H, I] fc2 shape by transposing
            # [E, I, H]. Already-contiguous tensors pass through unchanged.
            "w2_weight": w2_weight.contiguous(),
            "w2_weight_sf": w2_weight_sf.contiguous(),
        }

    def __repr__(self) -> str:
        return "SpecializedFp8BlockConfig()"


@dataclass(frozen=True)
class SM12xMxfp8Mxfp4Config:
    """SM120/SM121 CuTe-DSL MXFP8 x MXFP4 backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (120, 121)

    @staticmethod
    def prepare_weights(w1_weight, w1_weight_sf, w2_weight, w2_weight_sf):
        """Build the native SM12x weight view from packed checkpoint tensors."""
        return {
            "w1_weight": w1_weight,
            "w1_weight_sf": w1_weight_sf,
            "w2_weight": w2_weight,
            "w2_weight_sf": w2_weight_sf,
        }

    def __repr__(self) -> str:
        return "SM12xMxfp8Mxfp4Config()"


@dataclass(frozen=True)
class SM12xNvfp4Bf16Config:
    """SM120/SM121 CuTe-DSL NVFP4-weight x BF16-activation backend.

    Reads the prepared cuTile NVFP4 weight view in place: packed E2M1 weights,
    128x4-swizzled E4M3 block scales and per-expert FP32 global scales. The
    same view serves :class:`CuTileNvfp4Config` (W4A4) and
    :class:`CuTileNvfp4Bf16Config`, so no second weight copy is needed.
    Supports ``SwiGLU`` with default scalars and ``ReLU2``. Expert
    parallelism and fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (120, 121)

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_block_scale,
        w1_global_scale,
        w2_fp4,
        w2_block_scale,
        w2_global_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        source_format: str = "modelopt",
        device=None,
    ):
        """Build the shared cuTile NVFP4 view from checkpoint NVFP4 weights.

        Register it with ``MoEWeightPack.prepare_for("sm12x_nvfp4_bf16", ...)``,
        or reuse a view already registered for ``"cutile_nvfp4"``.
        """
        return CuTileNvfp4Config.prepare_weights(
            w1_fp4,
            w1_block_scale,
            w1_global_scale,
            w2_fp4,
            w2_block_scale,
            w2_global_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            source_format=source_format,
            device=device,
        )

    def __repr__(self) -> str:
        return "SM12xNvfp4Bf16Config()"


@dataclass(frozen=True)
class SM12xNvfp4Config:
    """SM120/SM121 CuTe-DSL NVFP4-weight x NVFP4-activation backend.

    The W4A4 peer of :class:`SM12xNvfp4Bf16Config`: it reads the same prepared
    cuTile NVFP4 weight view in place and quantizes BF16 hidden states to NVFP4
    inside the op, so one weight copy serves W4A4 and W4A16. Activation global
    scales are taken from the optional view keys ``"w1_input_global_scale"``
    and ``"w2_input_global_scale"`` (FP32 scalars, the quantization multiplier
    ``1 / input_scale``) and default to 1. Requires ``hidden_size % 128 == 0``
    and ``intermediate_size % 64 == 0``. Supports ``SwiGLU`` with default alpha
    and beta and a finite positive limit, ``SiTU`` with a finite linear
    scale and no clamp limit, and ``ReLU2``. On 188-SM devices, compatible
    calls select between the monolithic kernel and native modular operators
    by shape. Non-default SwiGLU limits, SiTU and explicit PDL requests use
    the modular operators; gated calls to those operators require
    ``intermediate_size % 128 == 0``. Default SwiGLU retains the monolithic
    path when only 64-column alignment is available. Expert parallelism and
    fused shared experts are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (120, 121)

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_block_scale,
        w1_global_scale,
        w2_fp4,
        w2_block_scale,
        w2_global_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        source_format: str = "modelopt",
        device=None,
    ):
        """Build the shared cuTile NVFP4 view from checkpoint NVFP4 weights.

        Register it with ``MoEWeightPack.prepare_for("sm12x_nvfp4", ...)``, or
        reuse a view already registered for ``"cutile_nvfp4"``.
        """
        return CuTileNvfp4Config.prepare_weights(
            w1_fp4,
            w1_block_scale,
            w1_global_scale,
            w2_fp4,
            w2_block_scale,
            w2_global_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            source_format=source_format,
            device=device,
        )

    def __repr__(self) -> str:
        return "SM12xNvfp4Config()"


@dataclass(frozen=True)
class B12xNvfp4Config:
    """SM120/SM121 CuTe-DSL b12x NVFP4/W4A4 backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (120, 121)

    @staticmethod
    def prepare_weights(
        w1_bf16,
        w2_bf16,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the ``b12x_nvfp4`` weight view from canonical bf16 weights.

        Register the result with ``MoEWeightPack.prepare_for("b12x_nvfp4", ...)``.
        See :func:`flashinfer.fused_moe.prepare.prepare_b12x_nvfp4_weights`.
        """
        from .prepare import prepare_b12x_nvfp4_weights
        from .utils import resolve_b12x_activation_name

        return prepare_b12x_nvfp4_weights(
            w1_bf16,
            w2_bf16,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=resolve_b12x_activation_name(activation),
            device=device,
        )

    def __repr__(self) -> str:
        return "B12xNvfp4Config()"


@dataclass(frozen=True)
class B12xW4A16Config:
    """SM120/SM121 CuTe-DSL b12x W4A16 backend."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (120, 121)

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_blockscale,
        w1_global_scale,
        w2_fp4,
        w2_blockscale,
        w2_global_scale,
        *,
        activation: Optional[ActivationConfig] = None,
        source_format: str = "modelopt",
    ):
        """Build the ``b12x_w4a16`` weight view from checkpoint fp4 weights.

        Register the result with ``MoEWeightPack.prepare_for("b12x_w4a16", ...)``.
        See :func:`flashinfer.fused_moe.prepare.prepare_b12x_w4a16_weights`.
        """
        from .prepare import prepare_b12x_w4a16_weights
        from .utils import resolve_b12x_activation_name

        return prepare_b12x_w4a16_weights(
            w1_fp4,
            w1_blockscale,
            w1_global_scale,
            w2_fp4,
            w2_blockscale,
            w2_global_scale,
            activation=resolve_b12x_activation_name(activation),
            source_format=source_format,
        )

    def __repr__(self) -> str:
        return "B12xW4A16Config()"


_SM80_NVFP4_ARCHS = (80, 86, 87, 89)


@dataclass(frozen=True)
class SM80Nvfp4Bf16Config:
    """SM8x NVFP4-weight x BF16-activation backend on the SM80 W4A16 kernels.

    Packed weights hold each expert's E2M1 codes and block scales in the MMA
    fragment order of the BF16 ``mma.sync`` kernels (``csrc/w4a16_moe_sm80.cu``);
    one prepared view serves this backend and :class:`SM80Nvfp4Config` (W4A4).
    Supports every NVFP4 x BF16 runner's activations (limits in output units),
    packed or unpacked precomputed routing, expert parallelism, BF16 output and
    ``do_finalize=True``. Fused shared experts, per-token scales and an explicit
    4over6 recipe are not supported.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _SM80_NVFP4_ARCHS

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_block_scale,
        w1_global_scale,
        w2_fp4,
        w2_block_scale,
        w2_global_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        source_format: str = "modelopt",
        device=None,
    ):
        """Build the packed-weight view from checkpoint NVFP4 weights.

        Register it with ``MoEWeightPack.prepare_for("sm80_nvfp4_bf16", ...)``
        or ``"sm80_nvfp4"``. See
        :func:`flashinfer.fused_moe.prepare.prepare_sm80_nvfp4_weights`. The
        view keeps ``hidden_size`` and ``intermediate_size``, which the runners
        check the inputs against.
        """
        from .prepare import _activation_param_view
        from .prepare import prepare_sm80_nvfp4_weights

        activation = activation or SwiGLU()
        view = prepare_sm80_nvfp4_weights(
            w1_fp4,
            w1_block_scale,
            w1_global_scale,
            w2_fp4,
            w2_block_scale,
            w2_global_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=activation.type,
            source_format=source_format,
            device=device,
        )
        rows, device = num_local_experts, view["w1"].device
        sizes = {"hidden_size": hidden_size, "intermediate_size": intermediate_size}
        sizes["gated"] = activation.is_gated
        return {**view, **_activation_param_view(activation, rows, device), **sizes}

    def __repr__(self) -> str:
        return "SM80Nvfp4Bf16Config()"


@dataclass(frozen=True)
class SM80Nvfp4Config(SM80Nvfp4Bf16Config):
    """SM8x NVFP4-weight x NVFP4-activation backend on the SM80 W4A16 kernels.

    The W4A4 peer of :class:`SM80Nvfp4Bf16Config` over the same view, with
    :class:`TrtllmFp4Config`'s NVFP4 x NVFP4 support (routing modes, expert
    parallelism, fused shared experts, per-token scales with 4over6,
    ``do_finalize=False``; limits in output units). It takes NVFP4 hidden states,
    or BF16 ones quantized to NVFP4 inside the op; GEMM1 quantizes its output for
    GEMM2 with the optional view keys ``"w1_input_global_scale"`` and
    ``"w2_input_global_scale"`` (FP32 scalars, ``1 / input_scale``; default 1,
    unread per token). The GEMMs run in BF16 on exactly restored NVFP4 values.
    """

    def __repr__(self) -> str:
        return "SM80Nvfp4Config()"


@dataclass(frozen=True)
class SM80Mxfp4Config:
    """SM8x MXFP4-weight backend on the SM80 W4A16 kernels.

    :class:`TrtllmFp4Config`'s MXFP4 x MXFP8 and MXFP4 x BF16 support, and
    :class:`CuTileMxfp4Config`'s MXFP4 x MXFP4 (BF16 hidden states, packed
    precomputed routing, no expert parallelism or fused shared experts,
    ``do_finalize=True``), with every runner's activations of each pair (limits
    in output units), on the packed weights of
    :func:`flashinfer.fused_moe.prepare.prepare_sm80_mxfp4_weights`.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in _SM80_NVFP4_ARCHS

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_block_scale,
        w2_fp4,
        w2_block_scale,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: Optional[ActivationConfig] = None,
        device=None,
    ):
        """Build the packed-weight view from checkpoint MXFP4 weights.

        Register it with ``MoEWeightPack.prepare_for("sm80_mxfp4", ...)``.
        The view keeps ``hidden_size`` and ``intermediate_size``, which the
        runner checks the inputs against.
        """
        from .prepare import _activation_param_view
        from .prepare import prepare_sm80_mxfp4_weights

        activation = activation or SwiGLU()
        view = prepare_sm80_mxfp4_weights(
            w1_fp4,
            w1_block_scale,
            w2_fp4,
            w2_block_scale,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=activation.type,
            device=device,
        )
        rows, device = num_local_experts, view["w1"].device
        sizes = {"hidden_size": hidden_size, "intermediate_size": intermediate_size}
        sizes["gated"] = activation.is_gated
        return {**view, **_activation_param_view(activation, rows, device), **sizes}

    def __repr__(self) -> str:
        return "SM80Mxfp4Config()"


@dataclass(frozen=True)
class SpecializedW4A16Config:
    """SM120 agent-generated shape-specialized W4A16 MoE backend (its own
    module, :mod:`flashinfer.fused_moe.specialized_moe_nvfp4_w4a16_sm120`
    — not a b12x kernel, and not reachable through ``b12x_fused_moe`` or
    ``B12xMoEWrapper``).

    Weights: its own ``specialized_w4a16`` view only, in the kernels'
    documented ROW-MAJOR group-16 scale layout at the exact unpadded
    geometry (``[E, I, H/16]`` / ``[E, H, I/16]``). This is NOT the stock
    b12x view, whose scales are stored 128-row-padded and swizzled
    (``[E, 1920, 168]`` for w1 at this geometry): the two views are not
    interchangeable, neither runner aliases the other's, and a pack that
    carries only the b12x view leaves this candidate ineligible instead of
    raising mid-shootout.

    CUDA graphs: before capture, eagerly launch each required kernel family
    on the input CUDA device, or call ``specialized_moe_nvfp4_w4a16_sm120.warmup``.
    Loading the module alone is insufficient. The runner allocates output and
    scratch per call on the launch stream; capture uses the active graph pool.
    Independent graphs with private pools and independent writable operands
    can replay concurrently. Callers sharing a graph pool must follow PyTorch's
    pool replay ordering and lifetime rules.

    Determinism: expert partials combine with BF16 atomics, so repeated
    identical calls can differ by a few BF16 ulp in accumulation order.
    Consumers that require bitwise reproducibility should route to a
    deterministic backend (e.g. the stock :class:`B12xW4A16Config`).

    A DEFAULT backend candidate: ``supported()`` gates the arch (SM120) and
    the runner gates the kernels' fixed contract (E=128, top_k=6,
    hidden=2688, intermediate=1856, ReLU^2, CUDA >= 13.2 toolkit) and
    per-call token-count allowlist, so under ``backend=auto`` the
    ``MoELayer`` per-token-bucket shootout times the specialized kernels
    directly on matching layers — including under autotune tuning mode —
    and routes to them where they win. The runner serves ONLY the kernels'
    own domain: out-of-allowlist calls are declined at eligibility time.

    Off-allowlist token counts (for example T=8, 128, 512, 2048) therefore
    need another candidate that is both configured AND has its own prepared
    view in the weight pack. The default list carries the stock
    :class:`B12xW4A16Config` for this purpose; it serves such a call only
    when the pack also holds the ``b12x_w4a16`` view, which is prepared
    separately from swizzled 128-row-padded scales
    (:meth:`B12xW4A16Config.prepare_weights`) and requires the CuTe DSL
    package. A pack that holds only the ``specialized_w4a16`` view has no
    eligible backend for an off-allowlist token count, and the call raises
    ``NotImplementedError``; nothing is served by a different kernel.
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` rejects the candidate at
    support-check time and makes the runner decline every call.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch == 120

    @staticmethod
    def prepare_weights(
        w1_fp4,
        w1_blockscale,
        w1_global_scale,
        w2_fp4,
        w2_blockscale,
        w2_global_scale,
        *,
        activation: Optional[ActivationConfig] = None,
        source_format: str = "modelopt",
    ):
        """Build the ``specialized_w4a16`` weight view from row-major
        group-16 checkpoint tensors (the kernels' documented layout; NOT
        the stock b12x swizzled storage — the two views carry different
        memory layouts and are not interchangeable).

        Register the result with
        ``MoEWeightPack.prepare_for("specialized_w4a16", ...)``.
        See :func:`flashinfer.fused_moe.prepare.prepare_specialized_w4a16_weights`.
        """
        from .prepare import prepare_specialized_w4a16_weights
        from .utils import resolve_b12x_activation_name

        return prepare_specialized_w4a16_weights(
            w1_fp4,
            w1_blockscale,
            w1_global_scale,
            w2_fp4,
            w2_blockscale,
            w2_global_scale,
            activation=resolve_b12x_activation_name(activation),
            source_format=source_format,
        )

    def __repr__(self) -> str:
        return "SpecializedW4A16Config()"


@dataclass(frozen=True)
class W4A16MxFp4LatentConfig:
    """SM90-only specialized W4A16 MXFP4-weight latent-MoE backend.

    Adapts :func:`flashinfer.fused_moe.w4a16_mxfp4_moe.w4a16_mxfp4_latent_routed_moe`
    — one rank's routed-expert block of a latent MoE with mxfp4-g32 packed
    weights (compressed-tensors convention: two e2m1 nibbles per uint8, LOW
    nibble at the even K index, ue8m0 group-32 scales) and bf16 activations —
    to :class:`MoELayer`. The kernel is a fixed-geometry specialist compiled
    for exactly ``num_experts=56``, ``top_k=16``, hidden (latent) size 3584,
    ``intermediate_size=3072``, and token counts in ``(0, 8192]``; any other
    geometry is rejected by the runner, never served by a different kernel.

    Routing is CONSUMED, not computed: only the pre-routed modes
    (``PackedPrecomputed`` / ``UnpackedPrecomputed``) are supported, with
    ``int32`` ``topk_ids`` and ``float32`` ``topk_weights`` consumed as-is
    (``FromLogits`` is not supported — the kernel has no in-kernel router).
    The only supported activation is the canonical ``SiTU()``
    (``4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25)`` with one bf16 rounding of the
    activated intermediate); non-default SiTU scalars are rejected.
    ``do_finalize=True`` is required.

    Expert parallelism (EP) is NOT supported: ``local_expert_offset`` must be
    0 and ``local_num_experts`` must equal ``num_experts``. The flat API's
    global-expert-id / rank-partial-output semantics are reachable only
    through the flat entry point, not through :class:`MoELayer`.

    A DEFAULT backend candidate: ``supported()`` gates the arch (SM90) and
    the runner gates the kernel's fixed contract, so a matching layer
    reaches the kernel through ``backend=auto`` — timed by the cross-backend
    autotune shootout as a first-class candidate — with no opt-in.

    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` (deprecated alias:
    ``FLASHINFER_W4A16_MXFP4_LATENT_MOE=0``) excludes this runner before
    winner lookup on each layer call. Another eligible runner can serve;
    without one, the layer raises ``NotImplementedError``. For the eager
    flat op, ``backend="auto"`` uses the reference implementation while
    explicit ``backend="specialized"`` raises.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (90,)

    @staticmethod
    def prepare_weights(
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
    ):
        """Build the ``w4a16_mxfp4_latent`` weight view from checkpoint tensors.

        The tensors are the flat op's own weight contract (already
        mxfp4-pack-quantized in the compressed-tensors convention; fc1 rows
        stack gate|up): ``w13_packed [E, 2I, L/2] uint8``,
        ``w13_scale [E, 2I, L/32] uint8``, ``w2_packed [E, L, I/2] uint8``,
        ``w2_scale [E, L, I/32] uint8``. No re-quantization or re-layout is
        performed; the view stores contiguous references.

        Register the result with
        ``MoEWeightPack.prepare_for("w4a16_mxfp4_latent", ...)``.
        """
        tensors = {
            "w13_packed": w13_packed,
            "w13_scale": w13_scale,
            "w2_packed": w2_packed,
            "w2_scale": w2_scale,
        }
        for name, t in tensors.items():
            if not isinstance(t, Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(t)!r}.")
            if t.dtype is not torch.uint8:
                raise TypeError(
                    f"{name} must be uint8 (mxfp4-g32 packing), got {t.dtype}."
                )
            if t.dim() != 3:
                raise ValueError(
                    f"{name} must be 3D [E_local, N, K-packed], got {t.dim()}D."
                )
        return {name: t.contiguous() for name, t in tensors.items()}

    def __repr__(self) -> str:
        return "W4A16MxFp4LatentConfig()"


@dataclass(frozen=True)
class CudnnFrostBf16Config:
    """Frost BF16 MoE on SM107 and SM120, with packed precomputed routing.

    Register prepared weights under ``cudnn_frost_bf16``. The canonical
    ``cutlass_bf16`` view is also accepted without conversion. Supported model
    geometries follow the backend's measured BF16 shortlist.
    SM8x runs the same forward on the CUTLASS BF16 runner.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (80, 86, 87, 89, 107, 120)

    prepare_weights = staticmethod(CutlassBf16Config.prepare_weights)

    @staticmethod
    def prepare_activations(hidden_states_bf16, *, quant: Optional[QuantConfig] = None):
        """Return contiguous BF16 activations and no block scales."""
        if hidden_states_bf16.dtype != torch.bfloat16:
            raise ValueError("CudnnFrostBf16Config requires BF16 activations")
        if quant is not None and quant.pair != (QuantFormat.BF16, QuantFormat.BF16):
            raise ValueError(
                "CudnnFrostBf16Config requires BF16 weights and activations"
            )
        return hidden_states_bf16.contiguous(), None


@dataclass(frozen=True)
class CudnnFrostMxfp8Config:
    """Frost MXFP8 MoE on SM107 and SM120, with packed precomputed routing.

    Register prepared weights under ``cudnn_frost_mxfp8``. The canonical
    ``cutlass_mxfp8`` view is also accepted without conversion. H/I must be
    multiples of 128. Pass the layer's quant config to prepare_activations.
    SM8x runs the same forward on the CUTLASS MXFP8 runner.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (80, 86, 87, 89, 107, 120)

    prepare_weights = staticmethod(CutlassMxfp8Config.prepare_weights)
    prepare_activations = staticmethod(CutlassMxfp8Config.prepare_activations)


@dataclass(frozen=True)
class CudnnFrostNvfp4Config:
    """Frost NVFP4 MoE on SM107 and SM120, with packed precomputed routing.

    Register prepared weights under ``cudnn_frost_nvfp4``. The canonical
    ``cutlass_nvfp4`` view is also accepted without conversion. H/I must be
    multiples of 128. Pass the layer's quant config to prepare_activations.
    SM8x runs the same forward on the CUTLASS NVFP4 runner.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (80, 86, 87, 89, 107, 120)

    prepare_weights = staticmethod(CutlassNvfp4Config.prepare_weights)
    prepare_activations = staticmethod(CutlassNvfp4Config.prepare_activations)


@dataclass(frozen=True)
class CudnnFrostMxfp8Mxfp4Config:
    """Frost MXFP8-activation / MXFP4-weight MoE on SM107 and SM120.

    Requires packed precomputed routing and H/I divisible by 128. Register
    prepared weights under ``cudnn_frost_mxfp8_mxfp4``; the canonical
    ``cutlass_mxfp8_mxfp4`` view is also accepted without conversion.
    Pass the layer's quant config to prepare_activations.
    SM8x runs the same forward on the CUTLASS MXFP8 × MXFP4 runner.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (80, 86, 87, 89, 107, 120)

    prepare_weights = staticmethod(CutlassMxfp8Mxfp4Config.prepare_weights)
    prepare_activations = staticmethod(CutlassMxfp8Mxfp4Config.prepare_activations)


@dataclass(frozen=True)
class FrostLowLatencyConfig:
    """Low-token routed MoE on SM8x/SM90/SM100/SM103/SM107/SM120.

    SM8x runs every SM120 format through the scalar FMA kernels; SM80 also
    tunes Ampere MMA tiles for BF16/FP16.

    SM90 supports BF16, FP16, ordinary per-tensor FP8, DeepSeek FP8 and
    NVFP4/MXFP4/MXINT4-weight with BF16/FP16-activation FMA.
    Explicit opt-in; omitted from the default backend list. Autotuning selects
    Tensor Core tile sizes or a scalar FMA tactic (top-k <= 32) using the same
    prepared weights and numerical contract. Both are multi-kernel pipelines,
    with precomputed routing and no EP communication. The MX Tensor Core path
    overlaps its fused GU/activation/quantizer and Down GEMM through PDL.
    Set ``max_num_tokens`` up to 8 for tuning; the default admits at most 2.
    Prepare other backend views as well to permit fallback for larger inputs.

    MXFP4/MXFP8 weights with MXFP8 inputs support the same ten typed
    activations as BF16, through TC or FMA. Non-gated weights omit gate rows.
    BF16 or FP16 weights/inputs use FMA with gated or non-gated activations and
    top-k at most 32. The activation is rounded to the input dtype and expert
    outputs to the configured BF16/FP16 output dtype. Combine uses ordered,
    separate FP32 multiplication and addition. Packed routing scores retain
    BF16 rounding regardless of the input/output dtype. This is distinct from
    the MX intermediate quantization/combine contract. SM80, SM90 and SM120 also
    offer grouped BF16/FP16 Tensor Core candidates at H=2048/I=512/top-k=10,
    T=4 or 8, with finalized matching output dtype. SM80 admits default SwiGLU
    and ReLU2; SM90/SM120 add GeGLU, and ReLU2/SiLU use T8 on SM90 and T4/T8
    on SM120. SM120 also admits GeGLUTanh and default SiTU/SwiGLUStep
    at T4/T8 with matching BF16/FP16 types. SM80 additionally admits BF16 default SwiGLU at
    H=7168/I=2048/top-k=8 and T=4 or 8. These projections share the typed
    intermediate and ordered combine contract;
    FMA remains the untuned default and a tuning candidate.

    Ordinary per-tensor E4M3 FP8 uses static calibration multipliers, with
    BF16 FC1 preactivation rounding as in the CUTLASS per-tensor backbone.
    Activation and intermediate quantization remain fused into FC1; FC2
    produces BF16 expert/final outputs with ordered FP32 multiply/add combine.
    On SM90, finalized default SwiGLU/SiTU at H=2048/I=512/top-k=10, T=4 or 8,
    and ReLU2 at T=8 also offer grouped E4M3 WGMMA with bounded-K64 FP32 partial
    promotion. SM120 adds grouped E4M3 warp MMA for the same shape, with
    default SwiGLU/SiTU/ReLU2 at T4/T8. Static scales stay live, and FMA
    remains the untuned default and tuning candidate.
    The TRT-LLM per-tensor path retains FP32 preactivations, so its rounding
    contract differs even with identical quantized weights and scales.

    E4M3 weight-only mode uses BF16/FP16 inputs and intermediates, with
    per-expert FP32 weight scales. FC1 preactivation rounds to the input dtype;
    expert outputs round to the independently configured BF16/FP16 dtype.
    No activation quantization is required.

    DeepSeek FP8 preserves FP32 preactivation and 128x128 weight block scales.
    BF16 input is quantized per 128 values; prequantized E4M3 input retains
    its supplied FP32 scales. The intermediate is dynamically quantized to
    E4M3 before FC2; expert outputs and ordered combine follow BF16 rounding.

    FP4 weight-only modes preserve canonical E2M1 payloads with BF16/FP16
    input, preactivation and intermediate rounding. Expert outputs use the
    configured BF16/FP16 output dtype. NVFP4 uses linear E4M3 K16 scales;
    MXFP4 uses E8M0 K32 scales and FP32 dequantization to retain its wider
    range. It uses software decoding on SM90 and native FP4 conversion on Blackwell/Rubin, sharing
    the BF16 FMA schedule and typed activation/combine implementation.
    H must be divisible by 128; logical I is padded to 128 from multiples of 32.

    MXINT4 weight-only mode preserves signed INT4 payloads and BF16 K32
    scales. It retains FP32 preactivation, then BF16/FP16 intermediate/expert
    rounding and ordered FP32 combine through the same two FMA kernels.

    NVFP4 weights/inputs use shared FMA with H divisible by 512, I by 128,
    and top-k at most 32. It retains BF16 activation/expert rounding and
    separate FP32 multiply/add combine; the 4over6 recipe is not supported.

    With MXFP8 activations and MXFP8/MXFP4 weights, or NVFP4 activations and
    NVFP4 weights, expert IDs outside ``[0, num_experts)`` mark unrouted slots.
    For these format pairs, finalization ignores those slots, including their
    scores, and raw output writes zero rows with the usual identity route
    mapping. Raw routing scores are returned unchanged apart from packed BF16
    rounding; a downstream reducer must also exclude unrouted slots before
    multiplying scores that may be NaN or Inf. Other format pairs require
    expert IDs in ``[0, num_experts)``.
    """

    max_num_tokens: int = 2

    def __post_init__(self):
        if not 1 <= self.max_num_tokens <= 8:
            raise ValueError("max_num_tokens must be between 1 and 8")

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (80, 86, 87, 89, 90, 100, 103, 107, 120)

    @staticmethod
    def prepare_weights(w1, w1_scale, w2, w2_scale, *, activation=None):
        """Pack canonical MX weights; pass activation for non-gated weights."""
        from .backends.frost_low_latency.prepare import prepare_weights

        return prepare_weights(
            w1,
            w1_scale,
            w2,
            w2_scale,
            activation=SwiGLU() if activation is None else activation,
        )

    @staticmethod
    def prepare_bf16_weights(w1, w2, *, activation=None):
        """Prepare BF16 [up, gate] or non-gated weights, padding I to 128."""
        from .backends.frost_low_latency.prepare import prepare_bf16_weights

        return prepare_bf16_weights(
            w1, w2, SwiGLU() if activation is None else activation
        )

    @staticmethod
    def prepare_fp16_weights(w1, w2, *, activation=None):
        """Prepare FP16 [up, gate] or non-gated weights, padding I to 128."""
        from .backends.frost_low_latency.prepare import prepare_fp16_weights

        return prepare_fp16_weights(
            w1, w2, SwiGLU() if activation is None else activation
        )

    @staticmethod
    def prepare_fp8_per_tensor_weights(
        w1_bf16,
        w2_bf16,
        *,
        hidden_states_scale_global,
        intermediate_scale_global,
        num_local_experts,
        hidden_size,
        intermediate_size,
        activation=None,
        device=None,
    ):
        """Prepare E4M3 weights with static input/intermediate calibration scales."""
        from .backends.frost_low_latency.prepare import prepare_fp8_per_tensor_weights

        return prepare_fp8_per_tensor_weights(
            w1_bf16,
            w2_bf16,
            hidden_states_scale_global=hidden_states_scale_global,
            intermediate_scale_global=intermediate_scale_global,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
        )

    @staticmethod
    def prepare_fp8_weight_only_weights(w1, w1_scale, w2, w2_scale, *, activation=None):
        """Prepare E4M3 weights for BF16/FP16 inputs without requantizing the payload.

        Canonical weights are [E, 2*I, H] in [up, gate] order, or [E, I, H]
        for non-gated activation, and [E, H, I]. Each FP32 scale is [E] and
        dequantizes that expert's weight matrix. Logical I is padded to 128.
        Configure FP8PerTensor weights with BF16/FP16 activations and BF16/FP16 output.
        Preactivation and intermediate round to the activation dtype; expert
        values round to the output dtype before ordered FP32 combine.
        """
        from .backends.frost_low_latency.prepare import prepare_fp8_weight_only_weights

        return prepare_fp8_weight_only_weights(
            w1, w1_scale, w2, w2_scale, SwiGLU() if activation is None else activation
        )

    @staticmethod
    def prepare_mxint4_weight_only_weights(
        w1, w1_block_scale, w2, w2_block_scale, *, activation=None
    ):
        """Preserve signed INT4 payloads and linear BF16 scales per 32 K values.

        Weights are uint8 [E,branches*I,H/2] in [up,gate] order and [E,H,I/2].
        Each byte stores the even K value in its low nibble, signed [-8,7].
        H is divisible by 128; logical I is divisible by 32 and padded to 128.
        Configure MXINT4 weights with BF16/FP16 inputs/output. FC1 preactivation
        remains FP32; intermediate/expert values use the input/output dtype. Preparation
        never requantizes the weights or reads values back to the host.
        """
        import torch
        from .backends.frost_low_latency.fp4_weight_only import prepare_weights

        one = torch.ones(w1.shape[0], device=w1.device, dtype=torch.float32)
        return prepare_weights(
            w1,
            w1_block_scale,
            one,
            w2,
            w2_block_scale,
            one.clone(),
            SwiGLU() if activation is None else activation,
            scale_block_size=32,
            integer_weights=True,
        )

    @staticmethod
    def prepare_mxfp4_weight_only_weights(
        w1, w1_block_scale, w2, w2_block_scale, *, activation=None
    ):
        """Preserve CUDA E2M1 weights and linear E8M0 scales per 32 K values.

        Canonical gated FC1 rows use [up,gate] order. H is divisible by128;
        logical I is divisible by32 and padded to128. Configure MXFP4 weights
        with BF16/FP16 activations and BF16/FP16 output. No activation
        quantization is performed.
        """
        import torch
        from .backends.frost_low_latency.fp4_weight_only import prepare_weights

        one = torch.ones(w1.shape[0], device=w1.device, dtype=torch.float32)
        return prepare_weights(
            w1,
            w1_block_scale,
            one,
            w2,
            w2_block_scale,
            one.clone(),
            SwiGLU() if activation is None else activation,
            scale_block_size=32,
        )

    @staticmethod
    def prepare_nvfp4_weight_only_weights(
        w1,
        w1_block_scale,
        w1_global_scale,
        w2,
        w2_block_scale,
        w2_global_scale,
        *,
        activation=None,
    ):
        """Preserve canonical E2M1 weights and linear E4M3 K16 block scales.

        Weights are uint8 [E,branches*I,H/2] in [up,gate] order and [E,H,I/2].
        E4M3 block scales use the same row dimensions with K/16 columns.
        FP32 global scales dequantize each expert; FC1 accepts [E] or
        [E,branches] and FC2 accepts [E]. H is divisible by 128; logical I
        is divisible by 32 and padded to 128. Configure NVFP4 weights with
        BF16/FP16 inputs and BF16/FP16 output; no activation quantization
        is performed.
        All tensors must reside on the same CUDA device. Payloads and scales
        from a 4over6 checkpoint are preserved without requantization.
        """
        from .backends.frost_low_latency.fp4_weight_only import prepare_weights

        return prepare_weights(
            w1,
            w1_block_scale,
            w1_global_scale,
            w2,
            w2_block_scale,
            w2_global_scale,
            SwiGLU() if activation is None else activation,
        )

    @staticmethod
    def prepare_deepseek_fp8_weights(w1, w1_scale, w2, w2_scale, *, activation=None):
        """Preserve E4M3 weights and FP32 128x128 block scales without requantizing.

        Canonical FC1 uses [up, gate] order for gated activation. H and I must
        be divisible by 128. BF16 entry quantization and the E4M3 intermediate
        use max(amax, 1e-4)/448 per 128 values; FC1 preactivation stays FP32.
        Prepared E4M3 inputs instead retain their supplied FP32 [H/128,T] scales.
        """
        from .backends.frost_low_latency.prepare import prepare_deepseek_fp8_weights

        return prepare_deepseek_fp8_weights(
            w1, w1_scale, w2, w2_scale, SwiGLU() if activation is None else activation
        )

    prepare_fp8_per_tensor_activations = staticmethod(
        TrtllmFp8PerTensorConfig.prepare_activations
    )

    @staticmethod
    def prepare_nvfp4_weights(w1, w2, *, activation=None):
        """Quantize BF16 source weights to the canonical CUTLASS NVFP4 view.

        Requires H divisible by 512 and I by 128. Global scales are one;
        activation inputs use the same linear scale pack as TRT-LLM.
        """
        from .backends.frost_low_latency.fma.activation_config import lower_activation

        activation = SwiGLU() if activation is None else activation
        lower_activation(activation)
        if w2.ndim != 3:
            raise ValueError("NVFP4 weights must be 3-D")
        e, h, i = w2.shape
        if e < 1 or h < 512 or h % 512 or i < 128 or i % 128:
            raise ValueError(
                "Frost NVFP4 requires positive E, H divisible by 512 and I by 128"
            )
        return CutlassNvfp4Config.prepare_weights(
            w1,
            w2,
            num_local_experts=e,
            hidden_size=h,
            intermediate_size=i,
            activation=activation,
        )


@dataclass(frozen=True)
class ColonelsBf16Config:
    """Colonels fused BF16 MoE on SM90/SM103.

    Empty ``tactics`` searches the complete configuration catalogue. Pass entries
    from ``get_colonels_tactics(...)`` to restrict the search explicitly.
    The default search includes GEMV only for batches of at most 16 tokens.
    Prepare weights on the target device: SM103 uses K64-blocked storage for all
    activations; SM90 retains row-major storage. On SM103, narrow GEMV-only widths
    use the largest divisor of 64 that divides the width.
    """

    tactics: Tuple[ColonelsTactic, ...] = ()

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (90, 103)

    def __post_init__(self) -> None:
        if not isinstance(self.tactics, tuple) or any(
            not isinstance(t, ColonelsTactic) for t in self.tactics
        ):
            raise TypeError("tactics must be a tuple of ColonelsTactic values")

    @staticmethod
    def prepare_weights(
        w1,
        w2,
        *,
        num_local_experts,
        hidden_size,
        intermediate_size,
        activation=None,
        device=None,
        expert_map=None,
    ):
        from .backends.colonels.prepare import prepare_weights

        return prepare_weights(
            w1,
            w2,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            expert_map=expert_map,
        )


@dataclass(frozen=True)
class ColonelsFp8BlockConfig(ColonelsBf16Config):
    """Hopper E4M3 W8A8, K128 activation and 128x128 weight scales."""

    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch == 90

    @staticmethod
    def prepare_weights(
        w1,
        w2,
        *,
        num_local_experts,
        hidden_size,
        intermediate_size,
        activation=None,
        device=None,
        w1_scale=None,
        w2_scale=None,
        expert_map=None,
    ):
        from .backends.colonels.prepare import prepare_weights

        return prepare_weights(
            w1,
            w2,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            device=device,
            fp8=True,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            expert_map=expert_map,
        )

    @staticmethod
    def prepare_activations(x):
        from .backends.colonels.prepare import prepare_activations

        return prepare_activations(x)


# Design notes: the kernels of this backend took optimisation ideas from the package's other MoE backends: the swapped-AB
# decode records and the PDL wait / trigger placement follow Prims-TS (the open counterpart of TRTLLM-Gen's MoE GEMMs)
# and TRTLLM-Gen's routing and finalize kernels; the token gather folded into GEMM1 follows the CuTe-DSL MoE kernels' and
# cuDNN Frost's GATHER variants; the slot-ordered combine follows Frost low-latency's in-kernel slot fold and the CUTLASS
# backend's unfused finalize. Each is a placement of the class's dataflow: the same bits, placed as those kernels place
# theirs.
@dataclass(frozen=True)
class BatchInvariantBf16Config:
    """The batch-invariant MoE backend: the bf16 classes of the mode documented in ``flashinfer/batch_invariant/README.md``
    (one class per typed activation and parameter set: ``SwiGLU`` with any ``alpha`` / ``beta`` / ``limit``,
    ``SwiGLUStep``, ``GeGLU``, ``GeGLUTanh``, ``SiTU``, ``PowLU``; ``ReLU2``, ``Identity``, ``GELU``, ``ReLU``, ``SiLU``),
    on SM100 / SM103 / SM107.

    Every output bit is a function of the token's own row, its ``top_k`` experts and routing weights and the expert
    weights alone: the batch size and composition, the row's position, the expert loads and the grouped-GEMM record the
    dispatcher or the autotuner picks never enter the dataflow (run-to-run determinism, batch / permutation / sub-batch
    invariance, configuration agreement; the proofs are the ``MoE`` Lean module of the mode). The combine is the
    slot-order fp32 fold of the class; ``MoEFinalizeConfig(do_finalize=False)`` leaves it to the caller and returns the
    layer's triple ``[gemm2_output, expert_weights, expanded_idx_to_permuted_idx]``: GEMM2's bf16 rows grouped by expert
    in expert order and, inside a group, in token-slot order (a function of the routing alone, so the rows are
    reproducible; rows past the valid ones are not written), the weights as the combine folds them (fp32 from logits,
    where the other backends return bf16: the fold widens a bf16 weight exactly, so a receiver that needs bf16 rounds
    them itself; fp32 for fp32 pre-routed weights; the mode's bf16 for packed and bf16 pre-routed weights) and the flat
    ``[num_tokens * top_k]`` int32 map, ``-1`` for a dropped slot. The class's slot-order fold over the triple is the
    finalized output bit for bit: ``flashinfer.fused_moe.batch_invariant.api.combine_unfinalized(*triple)`` computes it
    with the combine kernel of the finalized forward. ``use_fused_finalize`` is ignored (the combine is never an atomic
    finalize).
    All three routing input modes are taken: ``FromLogits`` runs the class's own routing (``Default``, ``Renormalize``,
    ``RenormalizeNaive``, ``Sigmoid``, ``SigmoidRenorm``, ``TopK``, ``Llama4`` (``top_k = 1``), ``TopKSigmoid`` and
    ``DeepSeekV3`` with or without expert groups), the pre-routed modes take the caller's ids and weights under any
    ``RoutingConfig``: a routing term the from-logits mode has no class for (the group shape rule, ``Llama4`` with
    ``top_k > 1``, ``MiniMax2``, ``LogitBiasSigmoid``, ``LogitBiasSigmoidRenorm``) is refused at a from-logits call, never at construction. A ``-inf`` logit (a framework's expert mask) is not an exact mask: the class's declared ``exp`` clamps
    its argument below, so a masked expert keeps a positive score of the smallest magnitudes; while ``top_k`` unmasked
    experts exist it is never selected and the weights are exactly those of the row without it, otherwise masked experts
    fill the remaining slots (in index order; by their bias for the biased methods) with such weights, and a fully masked
    row is not a defined routing. A NaN logit is never selected and contributes nothing to the normalisation: the row
    maximum skips it, its softmax term is ``+0`` (not the clamped ``exp`` of a ``-inf`` logit) and its selection score is
    NaN under every method, so the other experts' weights are the row's with the NaN experts absent; when fewer than
    ``top_k`` experts of a row have a non-NaN score, each remaining slot takes the lowest expert index the row has not
    taken, with a NaN weight: the row's output is NaN and every id stays in range. A pre-routed expert id outside
    ``[0, num_experts)`` is a dropped slot: neither gathered nor computed, it contributes ``+0`` to its token's combine
    whatever its weight (a token whose slots are all dropped gives a zero row); nothing is validated on the host.
    Unsupported inputs raise :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`; the backend never falls
    back and is not a default candidate: name it in ``BackendOptions`` (alone, it skips the shootout). The layer's own
    checks come first: ``MoELayer`` runs every candidate's support check at construction (this backend refuses
    ``top_k`` / ``num_experts`` beyond its bounds, fused shared experts and a local expert range outside the experts;
    the routing term is checked at the from-logits call) and
    reports the rejections as its ``RuntimeError`` listing each reason, and at the call its pack
    filter admits only a bf16 ``[num_tokens, H]`` activation (an fp16 one is its ``NotImplementedError``: no usable
    backend); what reaches the runner (an unimplemented method from logits, a bias or expert groups against the method,
    a weight view of another activation or configuration, the runner driven directly) raises
    ``BatchInvariantUnsupportedError``.

    Expert parallelism: a shard (``ExpertConfig(local_expert_offset=offset, local_num_experts=E_local)``, weights prepared
    for its ``E_local`` experts) routes over the ``num_experts`` global experts (from logits, or the caller's global ids)
    and computes the slots whose expert lies in ``[offset, offset + E_local)``; every other slot is dropped (the term
    ``+0`` in its token's fold, ``-1`` in the unfinalized map), so the rank's output is the dense class's fold restricted
    to its experts: within one placement of the experts over the ranks every guarantee holds per rank, and the rows of
    the unfinalized form are bit for bit the dense run's rows for those slots. The dense output is recovered bit for bit
    by folding the ranks' unfinalized rows in slot order (the class's combine); a sum of the ranks' finalized partials is
    another association and is not promised to equal it.

    Weights: ``prepare_weights`` takes the canonical ``w1 [E, 2I, H]`` (rows ``[up, gate]``) for the gated activations or
    ``w1 [E, I, H]`` for the ungated ones, and ``w2 [E, H, I]``, bf16 (``E`` the local experts of a shard); the activation
    names the chain of the view; activations are bf16 ``[num_tokens, H]`` as given.
    """

    BACKEND_KEY: ClassVar[str] = "batch_invariant_bf16"

    @classmethod
    def supported(
        cls,
        arch: int,
        config: Optional["MoEConfig"] = None,
        *,
        raise_on_unsupported: bool = False,
    ) -> bool:
        """Return ``True`` if ``arch`` (and optional ``config``) is statically supported on CPU.

        Pass ``raise_on_unsupported=True`` to raise the underlying refusal error with details.
        """
        from .batch_invariant.static_support import check_static_support

        return check_static_support(
            "batch_invariant_bf16",
            arch,
            config,
            raise_on_unsupported=raise_on_unsupported,
        )

    @staticmethod
    def prepare_weights(
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        inplace: bool = False,
        gate_first: bool = False,
        prepared: bool = False,
    ) -> Dict[str, Any]:
        """The backend's weight view: the gate / up rows interleaved for a gated activation, as given for an ungated one,
        and the activation's chain (``activation`` defaults to ``SwiGLU()``).

        * ``gate_first=False`` (default): ``w1`` rows are canonical ``[up; gate]``; ``True``: ``[gate; up]``.
        * ``inplace=True``: permutes ``w1`` in its own storage one expert at a time (preserves ``data_ptr()``).
        * ``prepared=True``: aliases already-interleaved ``w1`` and ``w2`` with no copy or permutation.
        * ``inplace=True`` and ``prepared=True`` are mutually exclusive (``ValueError``).
        """
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import prepare_bf16_weights

        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1.dim() != 3 or w2.dim() != 3:
            raise TypeError(
                "BatchInvariantBf16Config.prepare_weights takes w1 [E, N1, H] and w2 [E, H, I]"
            )
        E, N1, H = w1.shape
        for name, given, actual in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, H),
            ("intermediate_size", intermediate_size, N1 // 2 if chain.gated else N1),
        ):
            if given is not None and int(given) != actual:
                raise ValueError(
                    f"BatchInvariantBf16Config.prepare_weights: {name} {given} does not match the weights' "
                    f"{actual} (w1 {tuple(w1.shape)}, w2 {tuple(w2.shape)}, "
                    f"{'gated' if chain.gated else 'ungated'} activation)"
                )
        if not inplace and not prepared:
            w1 = w1.to(torch.bfloat16)
            w2 = w2.to(torch.bfloat16)
        return prepare_bf16_weights(
            w1,
            w2,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            device=device,
            inplace=inplace,
            gate_first=gate_first,
            prepared=prepared,
        )

    @staticmethod
    def restore_weights(
        w1: torch.Tensor,
        *,
        activation: Optional["ActivationConfig"] = None,
        inplace: bool = True,
        gate_first: bool = False,
    ) -> torch.Tensor:
        """Inverse of ``prepare_weights`` for ``w1``: restores 8-row interleaved rows back to ``[up; gate]``
        (or ``[gate; up]`` when ``gate_first=True``). ``inplace=True`` preserves ``w1.data_ptr()``."""
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import restore_bf16_weights

        chain = activation_of(activation if activation is not None else SwiGLU())
        return restore_bf16_weights(
            w1, gated=chain.gated, inplace=inplace, gate_first=gate_first
        )

    @staticmethod
    def prepare_activations(
        hidden_states: torch.Tensor, *, quant: Optional["QuantConfig"] = None
    ) -> Tuple[torch.Tensor, None]:
        """bf16 activations as given (no scale)."""
        return hidden_states.to(torch.bfloat16).contiguous(), None

    def __repr__(self) -> str:
        return "BatchInvariantBf16Config()"


# Design notes: the kernels of this backend took optimisation ideas from the package's other MoE backends: the swapped-AB
# decode records as ranked members of the dispatcher's space and the two-atom stage follow Prims-TS (the open counterpart of
# TRTLLM-Gen's MoE GEMMs: its swap-AB low-latency templates and tile-N ladder) and TRTLLM-Gen's MXFP8 decode tactics; the fused
# requantization of the intermediate in GEMM1's epilogue follows Prims-TS's fused activation and TRTLLM-Gen's block-fp8
# contract, whose surface this backend mirrors; the dense packing of the expanded rows with the scale factors at the padded atom
# positions follows TRTLLM-Gen's routed-token layouts; GEMM1 reading the token rows through the routing (the gather form)
# follows TRTLLM-Gen's in-GEMM row gather and the fp4 backend's gather record; the decode form (no plan launch and no scatter,
# the GEMM's CTAs taking the routing's ids and building the group tables themselves) follows the Frost low-latency MoE's launch
# structure; the PDL wait / trigger placement and the launch's tile bound on the persistent grid follow Prims-TS and
# TRTLLM-Gen; the scatter's placement and the swapped epilogue's warpgroup split are the fp4 backend's; the routing,
# permutation, combine and the ranking contract are the bf16 backend's. The DeepSeek pair's kernels took: the swapped-AB
# decode records with the 64-row weight tile from Prims-TS (its DeepSeek body runs 64 weight rows) and TRTLLM-Gen's block-fp8
# decode tactics; the fused activation and block requantization in GEMM1's epilogue from Prims-TS's fused activation and
# TRTLLM-Gen's block-fp8 contract, whose surface the pair mirrors; the routed gather of the rows with their scale columns in
# one launch from TRTLLM-Gen's routed-token layouts; the swapped body's gather form from the bf16 backend's TMA gather4 of the
# token rows through the plan's map. Each is a placement of the class's dataflow: the same bits, placed as those kernels place
# theirs.
@dataclass(frozen=True)
class BatchInvariantFp8BlockConfig:
    """The batch-invariant fp8-block MoE backend: the fp8 formats with block scales under one backend
    (``backend_key = "batch_invariant_fp8_block"``), grouped as :class:`TrtllmFp8BlockConfig` groups them, on SM100 / SM103 /
    SM107. The quantization pair of ``QuantConfig`` selects the class family, each pair keeping its own kernels, classes,
    fingerprints and pack conventions: ``QuantConfig(weight=MXFP8, activation=MXFP8)`` runs the classes ``moe.mxfp8.<act>``,
    ``QuantConfig(weight=DeepSeekFp8, activation=DeepSeekFp8)`` the DeepSeek-style block-scale classes ``moe.e4m3bs.<act>``
    / ``moe.e4m3bs32.<act>`` of the mode documented in ``flashinfer/batch_invariant/README.md`` (one class per typed
    activation and parameter set each, as the bf16 backend), the pairs served. Another pair is not admitted by the layer
    (``supported_quant_variants``) and is refused by :meth:`prepare_weights` / :meth:`prepare_activations` with
    :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` naming the pairs served; the weight view names its
    pair (``quant``) and a view without it is declined by the layer's candidate filter. For both pairs every output bit is
    a function of the token's own quantized row and scales, its ``top_k`` experts and routing weights and the quantized
    expert weights and scales alone. ``MoEFinalizeConfig.do_finalize`` must stay ``True`` and ``use_fused_finalize`` is
    ignored; fused shared experts and expert-parallel shards are refused by name; all three routing input modes are taken;
    unsupported inputs raise :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`; the backend never falls
    back and is not a default candidate.

    MXFP8 x MXFP8: the expert weights and the activations are MXFP8 (e4m3 values, one UE8M0 scale per 32 elements), both by
    the batch-invariant quantizer class (``mxfp8_quantize(..., batch_invariant=True)``: the experts per expert at
    preparation, the activations per token by :meth:`prepare_activations` or any producer of the canonical MXFP8 pack); the
    two GEMMs are grouped placements of the dense batch-invariant MXFP8 GEMM class of the part (the block scales are
    operands of the block-scaled step; the SM107 instruction folds 64 elements per step, the SM100 / SM103 one 32: the
    architecture is a dimension of the class, as for ``mm_mxfp8``), the activation chain is the bf16 classes' on the
    dequantised fp32 accumulators, the intermediate is requantized by the same quantizer class from the chain's bf16 value
    (fused into GEMM1's epilogue by default, the row never materialised; the standalone pass on the materialised row gives
    the same bytes), the combine is the slot-order fp32 fold. The arithmetic is exact (every step of the chain correctly
    rounded, no SFU table enters the bits; the instruction class of the part is the one architecture dimension). Weights:
    ``prepare_weights`` takes the canonical ``w1 [E, 2I, H]`` (rows ``[up, gate]``) or ``w1 [E, I, H]`` for the ungated
    activations, and ``w2 [E, H, I]`` -- bf16 or a wider floating dtype, CPU-resident or on the device -- and quantizes
    the experts one at a time into the pack on ``device`` (the weights' by default; a CUDA device), each expert's slice
    moved and cast right before its quantization; ``num_local_experts`` / ``hidden_size`` / ``intermediate_size``, when
    given, must be the weights' own; ``hidden_size`` and ``intermediate_size`` are multiples of 32. Activations: the
    canonical MXFP8 pack, e4m3 ``[num_tokens, H]`` with the token-major UE8M0 scales ``[num_tokens, H / 32]`` (the pack
    ``TrtllmFp8BlockConfig`` and ``CutlassMxfp8Config`` prepare) in that linear layout alone, taken as given: a swizzled
    or flattened scale buffer, ``QuantConfig(swizzled_scale_factors=True)`` and a ``per_token_scale`` are refused, rows
    and scale bytes are 16-byte aligned, and ``num_tokens = 0`` gives the empty output. The 128x4 scale buffers the
    kernels read carry zero pad columns.

    DeepSeekFp8 x DeepSeekFp8: :class:`TrtllmFp8BlockConfig`'s DeepSeek surface: ``prepare_weights`` from the canonical
    experts (e4m3 payloads with one fp32 scale per 128x128 block, quantized here by the class's own chain one expert at a
    time into the pack on ``device`` -- the weights' by default, a CUDA device, each expert's slice moved and cast right
    before its quantization, so the peak memory beyond the inputs is the pack plus one expert's temporaries; a weight
    whose block scale is not finite is refused naming the expert; FlashInfer's DeepSeek weight view is taken as given
    through :meth:`from_trtllm_view`, its scales copied and refused unless finite, positive and normal), the view naming
    its pair (``quant``) and its block; ``prepare_activations`` quantizing the bf16 activations per 1x128 block into the
    DeepSeek pair (an e4m3 ``[num_tokens, H]`` and fp32 scales ``[H / 128, num_tokens]``: the one layout the layer takes,
    as given and never transposed -- a token-major tensor is refused by its shape, so at ``num_tokens = H / 128``, where the
    two shapes are one, the tensor is read as this layout; rows and scales 16-byte aligned; ``num_tokens = 0`` gives the
    empty output; the raw bf16 rows with no scale are taken too and quantized by the class, in one launch with its
    permutation plan where the plan is the call's own and small (a pre-routed pack below the plan's multi-CTA threshold),
    else by the standalone quantizer launch;
    ``QuantConfig(swizzled_scale_factors=True)`` is refused at construction). ``deepseek_fp8_block_size`` (128 by default,
    or 32: prims-TS's vocabulary for the re-blocked TP shards)
    selects the block of both quantizations and with it the class: ``prepare_weights(..., deepseek_fp8_block_size=32)``
    writes 32x32 weight blocks (fp32 scales ``[E, N / 32, K / 32]``) into the view, ``prepare_activations(...,
    deepseek_fp8_block_size=32)`` the 1x32 activation blocks (fp32 scales ``[H / 32, num_tokens]``: prims-TS's layout), and
    the runner reads the block off the prepared weights' scale shape at every call and checks the activation scales
    against it -- the classes ``moe.e4m3bs32.<act>`` on the GEMM core ``gemm.e4m3.kblock32`` (one fp8 instruction step per
    block, promoted per step: four times the 128-wide class's promotion work per K, the recipe's cost), their own
    fingerprints (``fingerprint("fused_moe_fp8bs", ..., deepseek_fp8_block_size=32)``), the same chains, routing and
    combine; H and I stay multiples of 128. The class declares every rounding: both quantizations are the ``fp8bs.quant``
    chain (the block amax, ``s = fmax(amax / 448, 1e-12)``, the correctly rounded reciprocal, one saturating RNE conversion
    per element), the two grouped GEMMs are placements of the dense block-scale class ``gemm.e4m3.kblock128`` (the fp8
    instruction's fold per 128-element K block promoted in block order with the row's and the weight block's scales),
    GEMM1's activation runs on the promoted accumulators and rounds to bf16 once, the intermediate is requantized by the
    same chain (in GEMM1's epilogue or by a standalone pass: one term, two placements), GEMM2 converts to bf16 once, the
    combine is the slot-order fp32 fold. ``H`` and ``I`` are multiples of 128 (whole scale blocks of every operand).
    """

    BACKEND_KEY: ClassVar[str] = "batch_invariant_fp8_block"

    @classmethod
    def supported(
        cls,
        arch: int,
        config: Optional["MoEConfig"] = None,
        *,
        raise_on_unsupported: bool = False,
    ) -> bool:
        """Return ``True`` if ``arch`` (and optional ``config``) is statically supported on CPU.

        Pass ``raise_on_unsupported=True`` to raise the underlying refusal error with details.
        """
        from .batch_invariant.static_support import check_static_support

        return check_static_support(
            "batch_invariant_fp8_block",
            arch,
            config,
            raise_on_unsupported=raise_on_unsupported,
        )

    @staticmethod
    def prepare_weights(
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        quant: "QuantConfig",
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        deepseek_fp8_block_size: int = 128,
        gate_first: bool = False,
    ) -> Dict[str, Any]:
        """The weight view of the pair ``quant`` selects: the experts quantized one at a time into the pack on ``device``
        (the weights' by default; a CUDA device), the gate / up rows interleaved for a gated activation, the pair tag and
        the activation's chain (``activation`` defaults to ``SwiGLU()``). MXFP8 x MXFP8: the batch-invariant MXFP8 quantizer,
        the swizzled scale buffers. DeepSeekFp8 x DeepSeekFp8: the class's chain per ``deepseek_fp8_block_size`` x
        ``deepseek_fp8_block_size`` block (128, or 32: the ``moe.e4m3bs32`` classes; the block scales stay the canonical
        rows'), the block written into the view and read back at every call. A supplied ``num_local_experts`` /
        ``hidden_size`` / ``intermediate_size`` must be the weights' own (the mode's error names the dimension before any
        view is built). ``gate_first=True`` accepts ``[gate; up]`` row order instead of canonical ``[up; gate]``."""
        from ..batch_invariant.support import unsupported
        from .batch_invariant.runner_fp8_block import (
            PAIR_DEEPSEEK_FP8,
            PAIR_MXFP8,
            unsupported_pair,
        )
        from .batch_invariant.spec import activation_of

        # one branch per served pair, here and at the return: a pair without a branch is refused, never read as another's
        if quant.pair == PAIR_MXFP8:
            from .batch_invariant.api_mxfp8 import CLASS as cls_name

            if deepseek_fp8_block_size != 128:
                raise ValueError(
                    "deepseek_fp8_block_size is a dimension of the DeepSeekFp8 pair only"
                )
        elif quant.pair == PAIR_DEEPSEEK_FP8:
            from .batch_invariant.api_fp8bs import CLASS_OF, check_block_size

            block = check_block_size(deepseek_fp8_block_size)
            cls_name = CLASS_OF[block]
        else:
            raise unsupported_pair(quant)
        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1.dim() != 3 or w2.dim() != 3:
            raise TypeError(
                f"the {cls_name} classes take expert weights w1 [E, N1, H], w2 [E, H, I]"
            )
        E, n1, H = w1.shape
        I = n1 // 2 if chain.gated else n1
        for name, given, own in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, H),
            ("intermediate_size", intermediate_size, I),
        ):
            if given is not None and given != own:
                raise unsupported(
                    cls_name,
                    f"{name} {given} with weights of {own} (w1 {tuple(w1.shape)}, {'gated' if chain.gated else 'ungated'})",
                    "the weights' own geometry (or no dimension arguments)",
                )
        if quant.pair == PAIR_MXFP8:
            from .batch_invariant.api_mxfp8 import MoEWeightsMXFP8

            return MoEWeightsMXFP8.prepare(
                w1,
                w2,
                gated=chain.gated,
                act=chain.act,
                params=chain.params,
                device=device,
                gate_first=gate_first,
            ).view()
        if quant.pair == PAIR_DEEPSEEK_FP8:
            from .batch_invariant.api_fp8bs import MoEWeightsE4M3BS

            return MoEWeightsE4M3BS.prepare(
                w1,
                w2,
                gated=chain.gated,
                act=chain.act,
                params=chain.params,
                block=block,
                device=device,
                gate_first=gate_first,
            ).view()
        raise unsupported_pair(quant)

    @staticmethod
    def prepare_quantized_weights(
        w1: torch.Tensor,
        w1_block_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_block_scale: torch.Tensor,
        *,
        quant: "QuantConfig",
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        deepseek_fp8_block_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        inplace: bool = False,
        gate_first: bool = False,
        prepared: bool = False,
        out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Weight view from pre-quantized DeepSeekFp8 or MXFP8 checkpoint tensors.

        * ``gate_first=True``: accepts ``[gate; up]`` row order instead of canonical ``[up; gate]``.
        * ``inplace=True``: interleaves ``w1`` in its own storage (preserving ``data_ptr()``; for DeepSeekFp8
          with ``gate_first=True``, also swaps ``w1_block_scale`` halves in place when contiguous on ``device``).
        * ``prepared=True``: aliases already-interleaved weights and backend-layout scales (128x4 swizzled for
          MXFP8) with zero copies and no host-sync scale checks.
        * ``out``: optional previous view dict whose scale buffers are refreshed in place via ``.copy_()`` to
          preserve buffer addresses across reloads and CUDA graphs.
        """
        from ..batch_invariant.support import unsupported
        from .batch_invariant.runner_fp8_block import (
            PAIR_DEEPSEEK_FP8,
            PAIR_MXFP8,
            unsupported_pair,
        )
        from .batch_invariant.spec import activation_of
        from .batch_invariant.spec_fp8bs import CLASS as FP8BS_CLASS
        from .batch_invariant.spec_fp8bs import VIEW_PAIR as FP8BS_VIEW_PAIR
        from .batch_invariant.spec_mxfp8 import CLASS as MXFP8_CLASS
        from .batch_invariant.spec_mxfp8 import VIEW_PAIR as MXFP8_VIEW_PAIR
        from .batch_invariant.weight_layout import prepare_fp8_block_quantized_weights

        if quant.pair == PAIR_MXFP8:
            pair_name, cls_name = MXFP8_VIEW_PAIR, MXFP8_CLASS
        elif quant.pair == PAIR_DEEPSEEK_FP8:
            pair_name, cls_name = FP8BS_VIEW_PAIR, FP8BS_CLASS
        else:
            raise unsupported_pair(quant)
        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1.dim() != 3 or w2.dim() != 3:
            raise TypeError(
                "BatchInvariantFp8BlockConfig.prepare_quantized_weights takes w1 [E, N1, H] and w2 [E, H, I]"
            )
        E, n1, H = w1.shape
        I = n1 // 2 if chain.gated else n1
        for name, given, own in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, H),
            ("intermediate_size", intermediate_size, I),
        ):
            if given is not None and int(given) != own:
                raise unsupported(
                    cls_name,
                    f"{name} {given} with weights of {own} (w1 {tuple(w1.shape)}, {'gated' if chain.gated else 'ungated'})",
                    "the weights' own geometry (or no dimension arguments)",
                )
        return prepare_fp8_block_quantized_weights(
            pair_name,
            w1,
            w1_block_scale,
            w2,
            w2_block_scale,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            deepseek_fp8_block_size=deepseek_fp8_block_size,
            device=device,
            inplace=inplace,
            gate_first=gate_first,
            prepared=prepared,
            out=out,
        )

    @staticmethod
    def restore_weights(
        w1: torch.Tensor,
        *,
        quant: "QuantConfig",
        w1_block_scale: Optional[torch.Tensor] = None,
        w2_block_scale: Optional[torch.Tensor] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        inplace: bool = True,
        gate_first: bool = False,
    ) -> Any:
        """Inverse of ``prepare_quantized_weights``: restores interleaved ``w1`` (and optional block scales,
        unswizzling 128x4 padded MXFP8 scales back to linear ``[E, rows, K // 32]``) to canonical layout.

        * When ``inplace=True``, ``w1`` is restored in place (and DeepSeekFp8 block scales keep their storage).
        * For MXFP8, 2-D 128x4 swizzled ``w1_block_scale`` / ``w2_block_scale`` change shape to 3-D linear tensors
          and are returned as newly allocated tensors; callers passing block scales must capture and rebind the
          returned tensors rather than discarding the return value.
        """
        from .batch_invariant.runner_fp8_block import (
            PAIR_DEEPSEEK_FP8,
            PAIR_MXFP8,
            unsupported_pair,
        )
        from .batch_invariant.spec import activation_of
        from .batch_invariant.spec_fp8bs import VIEW_PAIR as FP8BS_VIEW_PAIR
        from .batch_invariant.spec_mxfp8 import VIEW_PAIR as MXFP8_VIEW_PAIR
        from .batch_invariant.weight_layout import restore_fp8_block_weights

        if quant.pair == PAIR_MXFP8:
            pair_name = MXFP8_VIEW_PAIR
        elif quant.pair == PAIR_DEEPSEEK_FP8:
            pair_name = FP8BS_VIEW_PAIR
        else:
            raise unsupported_pair(quant)
        chain = activation_of(activation if activation is not None else SwiGLU())
        return restore_fp8_block_weights(
            pair_name,
            w1,
            w1_block_scale=w1_block_scale,
            w2_block_scale=w2_block_scale,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gated=chain.gated,
            inplace=inplace,
            gate_first=gate_first,
        )

    @staticmethod
    def from_trtllm_view(
        view: Dict[str, Any],
        *,
        quant: "QuantConfig",
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """The DeepSeekFp8 x DeepSeekFp8 weight view from FlashInfer's DeepSeek block-fp8 weight view
        (``TrtllmFp8BlockConfig.prepare_weights`` under ``QuantConfig(DeepSeekFp8, DeepSeekFp8)``: ``gemm1_weights`` /
        ``gemm1_weights_scale`` / ``gemm2_weights`` / ``gemm2_weights_scale`` of the canonical rows): the caller's block
        quantization taken as given into the pack on ``device`` (the view's by default; a CUDA device) one expert at a
        time, the gated weight's quantized rows interleaved here, the scales copied and refused unless finite, positive
        and normal; the block (128, or 32) is read off the scales' shape. The MXFP8 pair has no such view (TRTLLM-Gen's
        MXFP8 view is shuffled): it is prepared from the experts by :meth:`prepare_weights`."""
        from .batch_invariant.api_fp8bs import MoEWeightsE4M3BS
        from .batch_invariant.runner_fp8_block import (
            PAIR_DEEPSEEK_FP8,
            unsupported_pair,
        )
        from .batch_invariant.spec import activation_of

        if quant.pair != PAIR_DEEPSEEK_FP8:
            raise unsupported_pair(
                quant,
                served=(PAIR_DEEPSEEK_FP8,),
                of="`from_trtllm_view` of the fp8-block MoE backend",
            )
        chain = activation_of(activation if activation is not None else SwiGLU())
        return MoEWeightsE4M3BS.prepare(
            view["gemm1_weights"],
            view["gemm2_weights"],
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            quantized=(
                view["gemm1_weights"],
                view["gemm1_weights_scale"],
                view["gemm2_weights"],
                view["gemm2_weights_scale"],
            ),
            block=MoEWeightsE4M3BS.block_of(
                view["gemm1_weights"], view["gemm1_weights_scale"]
            ),
            device=device,
        ).view()

    @staticmethod
    def prepare_activations(
        hidden_states: torch.Tensor,
        *,
        quant: "QuantConfig",
        deepseek_fp8_block_size: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The activation pack of the pair ``quant`` selects, from bf16 ``[T, H]``. MXFP8 x MXFP8: the canonical MXFP8 pack
        by the batch-invariant quantizer, e4m3 ``[T, H]`` and the token-major UE8M0 scales ``[T, H / 32]`` (uint8). DeepSeekFp8
        x DeepSeekFp8: the class's quantization per 1x``deepseek_fp8_block_size`` block (the ``fp8bs.quant`` kernel:
        graph-capturable, no host sync), e4m3 ``[T, H]`` and fp32 scales ``[H / block, T]`` (the DeepSeek pair; the block must
        be the prepared weights')."""
        from .batch_invariant.runner_fp8_block import (
            PAIR_DEEPSEEK_FP8,
            PAIR_MXFP8,
            unsupported_pair,
        )

        if quant.pair == PAIR_MXFP8:
            from .batch_invariant.api_mxfp8 import quantize_activations_mxfp8

            if deepseek_fp8_block_size != 128:
                raise ValueError(
                    "deepseek_fp8_block_size is a dimension of the DeepSeekFp8 pair only"
                )
            return quantize_activations_mxfp8(
                hidden_states.to(torch.bfloat16).contiguous()
            )
        if quant.pair == PAIR_DEEPSEEK_FP8:
            from .batch_invariant.api_fp8bs import fp8_block_quantize

            return fp8_block_quantize(
                hidden_states.to(torch.bfloat16).contiguous(),
                "MN",
                block=deepseek_fp8_block_size,
            )
        raise unsupported_pair(quant)

    def __repr__(self) -> str:
        return "BatchInvariantFp8BlockConfig()"


# Design notes: the kernels of this backend took optimisation ideas from the package's other MoE backends: the swapped-AB
# decode records as ranked members of the dispatcher's space follow Prims-TS (the open counterpart of TRTLLM-Gen's MoE
# GEMMs: its swap-AB low-latency templates and tile-N ladder) and TRTLLM-Gen's fp8 per-tensor decode tactics; the fused
# activation and e4m3 requantisation at the static per-tensor multiplier in GEMM1's epilogue follows Prims-TS's fused
# activation and TRTLLM-Gen's fp8 per-tensor contract, whose surface this backend mirrors; the PDL wait / trigger
# placement and the launch's tile bound on the persistent grid follow Prims-TS and TRTLLM-Gen; the routing, permutation,
# combine and the ranking contract are the bf16 backend's. Each is a placement of the class's dataflow: the same bits,
# placed as those kernels place theirs.
@dataclass(frozen=True)
class BatchInvariantFp8PerTensorConfig:
    """The batch-invariant fp8 per-tensor MoE backend: the W8A8 classes ``moe.e4m3.<act>`` of the mode documented in
    ``flashinfer/batch_invariant/README.md`` (one class per typed activation and parameter set, as the bf16 backend), on
    SM100 / SM103 / SM107.

    The surface is :class:`TrtllmFp8PerTensorConfig`'s: ``QuantConfig(weight=QuantFormat.FP8PerTensor,
    activation=QuantFormat.FP8PerTensor)``, ``prepare_weights`` from the bf16 experts with the two calibrated E4M3
    multipliers (``hidden_states_scale_global``, ``intermediate_scale_global``: ``q = x * s``), or
    ``prepare_quantized_weights`` from experts that are already e4m3 (a checkpoint's bytes and dequantization scales, kept
    as given), ``prepare_activations`` quantizing the bf16 activations with the input multiplier (an e4m3
    ``[num_tokens, H]`` and no scale tensor), all three routing input modes. The class declares every rounding: the
    experts quantized with one multiplier per expert and GEMM (``448 / amax``), the dequantization scales the correctly
    rounded reciprocals of the multipliers (for pre-quantized experts, the scales as given and the multipliers their
    correctly rounded reciprocals), GEMM1's activation on the alpha-scaled fp32 accumulators followed by the ``mul.rn``
    by the intermediate multiplier and one saturating RNE
    conversion to e4m3, GEMM2's ``cvt_bf16(mul(acc, alpha2))``, the slot-order fp32 combine. Every output bit is a function of
    the token's own e4m3 row, its ``top_k`` experts and routing weights, the expert bytes and the scales; ``do_finalize=True``
    only (the unfinalized triple is refused) and the dense expert set only (an expert-parallel shard,
    ``local_expert_offset`` / ``local_num_experts``, is refused); unsupported inputs raise
    :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`; never a default candidate (name it in
    ``BackendOptions``). ``H`` and ``I`` are multiples of 16 (16-byte e4m3 rows).
    """

    BACKEND_KEY: ClassVar[str] = "batch_invariant_fp8_per_tensor"

    @classmethod
    def supported(
        cls,
        arch: int,
        config: Optional["MoEConfig"] = None,
        *,
        raise_on_unsupported: bool = False,
    ) -> bool:
        """Return ``True`` if ``arch`` (and optional ``config``) is statically supported on CPU.

        Pass ``raise_on_unsupported=True`` to raise the underlying refusal error with details.
        """
        from .batch_invariant.static_support import check_static_support

        return check_static_support(
            "batch_invariant_fp8_per_tensor",
            arch,
            config,
            raise_on_unsupported=raise_on_unsupported,
        )

    @staticmethod
    def prepare_weights(
        w1_bf16: torch.Tensor,
        w2_bf16: torch.Tensor,
        *,
        hidden_states_scale_global,
        intermediate_scale_global,
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        gate_first: bool = False,
    ) -> Dict[str, Any]:
        """The backend's weight view: the experts quantized to e4m3 per expert, the gate / up rows interleaved for a gated
        activation, the dequantization scales of the two multipliers and of the experts, the activation's chain
        (``activation`` defaults to ``SwiGLU()``). ``gate_first=True`` accepts ``[gate; up]`` row order."""
        from .batch_invariant.api_fp8 import MoEWeightsE4M3
        from .batch_invariant.spec import activation_of

        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1_bf16.dim() != 3 or w2_bf16.dim() != 3:
            raise TypeError(
                "BatchInvariantFp8PerTensorConfig.prepare_weights takes w1 [E, N1, H] and w2 [E, H, I]"
            )
        E, N1, H = w1_bf16.shape
        for name, given, actual in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, H),
            ("intermediate_size", intermediate_size, N1 // 2 if chain.gated else N1),
        ):
            if given is not None and int(given) != actual:
                raise ValueError(
                    f"BatchInvariantFp8PerTensorConfig.prepare_weights: {name} {given} does not match the weights' "
                    f"{actual} (w1 {tuple(w1_bf16.shape)}, w2 {tuple(w2_bf16.shape)}, "
                    f"{'gated' if chain.gated else 'ungated'} activation)"
                )
        w1 = w1_bf16.to(device=device) if device is not None else w1_bf16
        w2 = w2_bf16.to(device=device) if device is not None else w2_bf16
        return MoEWeightsE4M3.prepare(
            w1.to(torch.bfloat16),
            w2.to(torch.bfloat16),
            hidden_states_scale_global,
            intermediate_scale_global,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            gate_first=gate_first,
        ).view()

    @staticmethod
    def prepare_quantized_weights(
        w1: torch.Tensor,
        w1_scale,
        w2: torch.Tensor,
        w2_scale,
        *,
        w1_input_scale,
        w2_input_scale,
        w1_input_scale_inv: Optional[Any] = None,
        w2_input_scale_inv: Optional[Any] = None,
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        inplace: bool = False,
        gate_first: bool = False,
        prepared: bool = False,
        out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The backend's weight view from pre-quantized e4m3 experts.

        * ``gate_first=True``: accepts ``[gate; up]`` row order instead of canonical ``[up; gate]``.
        * ``inplace=True``: permutes ``w1`` in its own storage (preserving ``data_ptr()``).
        * ``prepared=True``: aliases already-interleaved ``w1``, ``w2``, contiguous fp32 ``[E]`` expert scales,
          and 1-element fp32 activation scales with no copy and no host-sync checks. Pass precomputed
          ``w1_input_scale_inv`` and ``w2_input_scale_inv`` to alias ``m_x`` / ``m_inter`` zero-copy without
          recomputing reciprocals.
        * ``out``: optional previous view dict whose derived scale tensors (``s_w1``, ``s_w2``, ``s_x``, ``s_inter``,
          ``m_x``, ``m_inter``) are updated in place via ``.copy_()`` to preserve buffer addresses across reloads.
        """
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import (
            prepare_fp8_per_tensor_quantized_weights,
        )

        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1.dim() != 3 or w2.dim() != 3:
            raise TypeError(
                "BatchInvariantFp8PerTensorConfig.prepare_quantized_weights takes w1 [E, N1, H] and w2 [E, H, I]"
            )
        E, N1, H = w1.shape
        for name, given, actual in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, H),
            ("intermediate_size", intermediate_size, N1 // 2 if chain.gated else N1),
        ):
            if given is not None and int(given) != actual:
                raise ValueError(
                    f"BatchInvariantFp8PerTensorConfig.prepare_quantized_weights: {name} {given} does not match the "
                    f"weights' {actual} (w1 {tuple(w1.shape)}, w2 {tuple(w2.shape)}, "
                    f"{'gated' if chain.gated else 'ungated'} activation)"
                )
        return prepare_fp8_per_tensor_quantized_weights(
            w1,
            w1_scale,
            w2,
            w2_scale,
            w1_input_scale,
            w2_input_scale,
            w1_input_scale_inv=w1_input_scale_inv,
            w2_input_scale_inv=w2_input_scale_inv,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            device=device,
            inplace=inplace,
            gate_first=gate_first,
            prepared=prepared,
            out=out,
        )

    @staticmethod
    def restore_weights(
        w1: torch.Tensor,
        *,
        activation: Optional["ActivationConfig"] = None,
        inplace: bool = True,
        gate_first: bool = False,
    ) -> torch.Tensor:
        """Inverse of ``prepare_quantized_weights`` for ``w1``: restores 8-row interleaved e4m3 rows back to
        ``[up; gate]`` (or ``[gate; up]`` when ``gate_first=True``). ``inplace=True`` preserves ``w1.data_ptr()``."""
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import restore_fp8_per_tensor_weights

        chain = activation_of(activation if activation is not None else SwiGLU())
        return restore_fp8_per_tensor_weights(
            w1, gated=chain.gated, inplace=inplace, gate_first=gate_first
        )

    @staticmethod
    def prepare_activations(
        hidden_states_bf16: torch.Tensor, *, hidden_states_scale_global
    ) -> Tuple[torch.Tensor, None]:
        """The static input quantization ``cvt.rn.satfinite.e4m3(mul(x, hidden_states_scale_global))`` (the class's declared
        chain as torch ops; graph-capturable with a device scale)."""
        from .batch_invariant.reference_fp8 import quantize_e4m3_static

        x = hidden_states_bf16.to(torch.bfloat16).contiguous()
        m = torch.as_tensor(
            hidden_states_scale_global, dtype=torch.float32, device=x.device
        )
        if m.numel() != 1:
            raise ValueError(
                "BatchInvariantFp8PerTensorConfig.prepare_activations: hidden_states_scale_global must be one fp32 value, "
                f"got shape {tuple(m.shape)}"
            )
        # a 0-d multiplier: a one-element tensor of any rank must not broadcast the activations to its rank
        return quantize_e4m3_static(x, m.reshape(())), None

    def __repr__(self) -> str:
        return "BatchInvariantFp8PerTensorConfig()"


class _ClassOrInstanceMethod:
    """Descriptor binding to the instance when accessed on an instance, or to the class otherwise."""

    def __init__(self, fn):
        self._fn = fn

    def __get__(self, obj, owner):
        target = owner if obj is None else obj
        return self._fn.__get__(target, owner)


def _fp4_pair(quant: Optional["QuantConfig"]) -> Tuple[QuantFormat, QuantFormat]:
    """The quantization pair of the fp4 backend a ``quant`` selects (``None``: NVFP4 x NVFP4); an unserved pair is refused."""
    if quant is None:
        return (QuantFormat.NVFP4, QuantFormat.NVFP4)
    from .batch_invariant.runner_fp4 import BatchInvariantFp4Runner, unsupported_pair

    if quant.pair not in BatchInvariantFp4Runner.supported_quant_variants:
        raise unsupported_pair(quant)
    return quant.pair


# Design notes: the kernels of this backend took optimisation ideas from the package's other MoE backends: the swapped-AB
# decode records as ranked members of the dispatcher's space follow Prims-TS (the open counterpart of TRTLLM-Gen's MoE
# GEMMs: its swap-AB low-latency templates and tile-N ladder) and TRTLLM-Gen's fp4 decode tactics; the static-intermediate
# class (GEMM1's epilogue quantizing the fp32 gated value per 16-column block with a per-expert static scale) follows the
# fp4-intermediate recipe of the CuTe-DSL, TRTLLM-Gen, CUTLASS and Frost backends, with every op correctly rounded; the
# dense packing of the expanded rows with the scale factors at the padded atom positions and the token tile's scale rows
# gathered by one cp.async warp follow CuTe-DSL's gathered-operand pipeline; the PDL wait / trigger placement and the
# launch's tile bound on the persistent grid follow Prims-TS and TRTLLM-Gen; the routing, permutation, combine and the
# ranking contract are the bf16 backend's. The MXFP4 x MXFP8 pair's fused requantization of the intermediate to MXFP8
# inside GEMM1's epilogue (the block amax, the UE8M0 scale and the e4m3 codes of each 32-element block of the rounded
# activation) follows the MXFP8-intermediate recipe of TRTLLM-Gen's MXFP4 x MXFP8 path and of the CUTLASS and cuDNN Frost
# MXFP8 x MXFP4 backends, with every op the quantizer class's; its swapped decode records on the twin instruction (the e2m1
# weight as the MMA's A operand) follow Prims-TS's swap-AB templates as the NVFP4 pair's do. Each is a placement of the
# class's dataflow: the same bits, placed as those kernels place theirs.
@dataclass(frozen=True)
class BatchInvariantFp4Config:
    """The batch-invariant fp4 MoE backend of the unified layer: one backend for the 4-bit-weight quantization pairs, grouped
    as :class:`TrtllmFp4Config` groups them, ``QuantConfig(weight=..., activation=...)`` selecting the pair: ``quant``
    defaults to the NVFP4 x NVFP4 pair in ``prepare_weights`` / ``prepare_activations`` (``quant=None``), and the MXFP4 x
    MXFP4 and MXFP4 x MXFP8 pairs must be named (``QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)`` /
    ``QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)``). The pairs served, on SM100 / SM103 / SM107, one class
    per typed activation and parameter set as the bf16 backend, documented in ``flashinfer/batch_invariant/README.md``:
    NVFP4 x NVFP4, the W4A4 classes ``moe.nvfp4.<act>`` (NVFP4 experts with one per-tensor global scale per expert and GEMM,
    per-token NVFP4 activations), MXFP4 x MXFP4, the classes ``moe.mxfp4.<act>`` (MXFP4 experts and MXFP4 activations,
    one UE8M0 scale per 32 elements on both operands, no global and no per-token scale), and MXFP4 x MXFP8, the mixed
    classes ``moe.mxfp4w8a.<act>`` (MXFP4 experts, MXFP8 activations, UE8M0 scales per 32 elements on both). A pair the
    backend does not serve is skipped by the layer's candidate filter and refused by ``prepare_weights`` /
    ``prepare_activations`` and by the runner with :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`, naming
    the served pairs. The kernel classes keep their registry names (``fingerprint("fused_moe_nvfp4", ...)``,
    ``fingerprint("fused_moe_mxfp4", ...)``, ``fingerprint("fused_moe_mxfp4w8a", ...)``); the weight view carries its pair,
    and a pack prepared for one pair is refused by a layer configured for another.

    The guarantee, the routing input modes and the error contract are the bf16 backend's (:class:`BatchInvariantBf16Config`):
    a token's output bits depend on its own row, its ``top_k`` experts and routing weights and the expert weights only; the
    backend never falls back and is not a default candidate. Unlike the bf16 backend it serves the finalized output alone
    (``do_finalize=True``: the slot-order combine is part of the class; ``do_finalize=False`` is refused) and the full expert
    set (no expert-parallel shards: ``local_expert_offset`` / ``local_num_experts`` naming a shard are refused). The
    dataflow of the NVFP4 pair
    (the proofs are the ``MoENvfp4`` Lean module of the mode): the input row quantized per token by the mode's NVFP4
    quantizer (TransformerEngine's recipe), GEMM1 as the dense NVFP4 GEMM class per expert with the chain
    ``cvt_bf16(act(mul(g, s)) * mul(u, s))``, ``s = mul(alpha1[e], pts[token])``, the bf16 intermediate quantized per token
    by the same class, GEMM2 with ``cvt_bf16(mul(acc, mul(alpha2[e], pts2)))``, the slot-order combine. The instruction
    class of each expert weight shape is the dense 4-bit class rule's (the sm_107 K = 128 step on SM107, the K = 64 step
    elsewhere), so the architecture family is a dimension of ``fingerprint("fused_moe_nvfp4", ...)`` (SM100 and SM103 are one family). The fp4 classes' bits are a
    property of the architecture family: the fold's instruction class and, for the activation chains with an exponential or a
    division, the part's SFU primitives (``ex2.approx.ftz`` / ``rcp.approx.ftz``, measured into tables the tests pin per
    part), so the output is deterministic and batch-invariant within a family and not, in general, equal across families
    (``flashinfer/batch_invariant/README.md``: the hardware hypothesis and the pinned digests); the ReLU family and PowLU
    have no SFU step and are the declared sequences, as is the whole chain of the MXFP4 x MXFP8 pair (its exponential and
    divisions are the correctly rounded sequences of the bf16 classes, so its bits are a property of the instruction class
    alone).

    Weights (NVFP4 x NVFP4): ``prepare_weights`` takes the canonical bf16 ``w1 [E, 2I, H]`` (rows ``[up, gate]``) or
    ``[E, I, H]`` for the ungated activations, and ``w2 [E, H, I]``, and quantizes every expert with the mode's per-tensor
    NVFP4 quantizer (global scale ``448 * 6 / amax``, 128x4 swizzled scales); ``H`` and ``I`` multiples of 32, the expert
    weight shapes unsplit by the dense class's chunk rule. Experts already in the pair's format (a checkpoint's packed codes,
    its linear block scales and, for NVFP4, its per-expert dequantization global scales ``amax / (448 * 6)``, the
    reciprocal of the global scale above) go through ``prepare_quantized_weights`` instead, which keeps them as given.
    Activations: bf16 ``[num_tokens, H]`` as given
    (``prepare_activations``: the class quantizes them per token itself), or packed fp4 ``uint8 [num_tokens, H / 2]`` with
    ``hidden_states_scale`` (the 128x4 swizzled scales of ``nvfp4_quantize(..., per_token_activation=True,
    batch_invariant=True)``, their pad columns zero as every FlashInfer quantizer writes them, or the linear
    ``[num_tokens, H / 16]`` layout) and ``per_token_scale`` (unit scales when absent: the per-tensor pack of
    :class:`TrtllmFp4Config`).

    ``intermediate`` selects the intermediate's quantization, two classes of the NVFP4 pair: ``"per_token"`` (the default,
    ``moe.nvfp4.<act>``: the bf16 intermediate quantized per token by the mode's quantizer) or ``"static"``
    (``moe.nvfp4.<act>.static``: GEMM1's epilogue quantizes the fp32 gated value per 16-column block with the expert's static
    global scale -- the recipe of the TRTLLM-Gen, CuTe-DSL, CUTLASS and Frost backends, with every op correctly rounded -- and
    GEMM2 carries the per-expert constant ``1 / scale``; no bf16 intermediate, one launch less). The static scales are
    ``prepare_weights(..., intermediate="static", intermediate_scales=[E] f32 multipliers)``, default ones (the open backends'
    unified-layer value, FlashInfer's ``fc2_input_scale`` convention); the weight view carries the class, and a pack prepared for
    the other class is refused.

    MXFP4 x MXFP4 (the proofs are the ``MoEMxfp4`` Lean module): the input row quantized by the mode's MXFP4 quantizer
    (``mxfp4.quant``), GEMM1 as the dense MXFP4 GEMM class per expert with the bf16 class's chain on the raw accumulators (the
    block scales are applied inside the instruction), the bf16 intermediate quantized by the same class, GEMM2 with
    ``cvt_bf16(acc)``, the slot-order combine; the instruction class is the part's (the sm_107 K = 128 step on SM107), so the
    architecture family is a dimension of ``fingerprint("fused_moe_mxfp4", ...)`` (SM100 and SM103 are one family). Weights: the canonical bf16 layouts above,
    quantized per expert by the MXFP4 quantizer (128x4 swizzled UE8M0 scales), ``H`` and ``I`` multiples of 32. Activations:
    bf16 rows as given, or packed fp4 ``uint8 [num_tokens, H / 2]`` with ``hidden_states_scale`` (the 128x4 swizzled scales of
    ``mxfp4_quantize(..., batch_invariant=True)`` or the linear ``[num_tokens, H / 32]`` layout) and no ``per_token_scale``
    (``QuantConfig(per_token_scale=True)`` is refused for this pair). ``intermediate`` and ``intermediate_scales`` are the NVFP4
    pair's and are refused for MXFP4.

    MXFP4 x MXFP8 (the proofs are the ``MoEMxfp4w8a`` Lean module): the expert weights MXFP4 by the mode's MXFP4 quantizer
    (``mxfp4_quantize(..., batch_invariant=True)``, per expert at preparation), the activations MXFP8 by the mode's
    ``mxfp8_quantize`` per token (``prepare_activations``, or any producer of the canonical MXFP8 pack); the two GEMMs are
    grouped placements of the dense batch-invariant mixed GEMM class of the part (both operands' block scales are operands
    of the mixed-format block-scaled step; the SM107 instruction folds 64 elements per step, the SM100 / SM103 one 32 and
    reads the e2m1 weight through the TMA's unpacking format: the architecture is a dimension of the class, as for
    ``mm_mxfp8_mxfp4``), the activation chain is the bf16 classes' exact sequence on the dequantised fp32 accumulators, the intermediate
    is quantized by the MXFP8 quantizer class inside GEMM1's epilogue, the combine is the slot-order fp32 fold. Weights:
    the canonical ``w1`` / ``w2`` layouts above, quantized per expert by the MXFP4 quantizer as for MXFP4 x MXFP4 (the same
    preparation: a CUDA pack device, the experts moved and cast one at a time), ``hidden_size`` and ``intermediate_size``
    multiples of 32 on SM107 and of 128 on SM100 / SM103 (the unpacking format's 128-element runs). Activations: the
    canonical MXFP8 pack, e4m3 ``[num_tokens, H]`` with token-major UE8M0 scales ``[num_tokens, H / 32]`` (uint8,
    ``float8_e8m0fnu`` or the e4m3-typed carrier of the pack ``TrtllmFp4Config`` prepares for this pair; the linear layout
    alone, taken as given); no ``per_token_scale``; ``intermediate`` and ``intermediate_scales`` are refused as for MXFP4 x
    MXFP4. The layer's forward captures in a CUDA graph and replays the eager bits (the constants are host-built outside
    a capture).
    """

    BACKEND_KEY: ClassVar[str] = "batch_invariant_fp4"

    intermediate: str = "per_token"

    def __post_init__(self) -> None:
        if self.intermediate not in ("per_token", "static"):
            raise ValueError(
                f"BatchInvariantFp4Config.intermediate must be 'per_token' or 'static', got {self.intermediate!r}."
            )

    @_ClassOrInstanceMethod
    def supported(
        cls_or_self,
        arch: int,
        config: Optional["MoEConfig"] = None,
        *,
        intermediate: Optional[str] = None,
        raise_on_unsupported: bool = False,
    ) -> bool:
        """Return ``True`` if ``arch`` (and optional ``config``) is statically supported on CPU.

        * When called on an instance (e.g. ``BatchInvariantFp4Config(intermediate="static").supported(...)``),
          defaults ``intermediate`` to ``self.intermediate``.
        * Pass ``raise_on_unsupported=True`` to raise the underlying refusal error with details.
        """
        from .batch_invariant.static_support import check_static_support

        if intermediate is None and isinstance(cls_or_self, BatchInvariantFp4Config):
            intermediate = cls_or_self.intermediate
        return check_static_support(
            "batch_invariant_fp4",
            arch,
            config,
            intermediate=intermediate,
            raise_on_unsupported=raise_on_unsupported,
        )

    @staticmethod
    def prepare_weights(
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        quant: Optional["QuantConfig"] = None,
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        intermediate: str = "per_token",
        intermediate_scales: Optional[torch.Tensor] = None,
        gate_first: bool = False,
    ) -> Dict[str, Any]:
        """The backend's weight view for the pair ``quant`` selects, to register under
        ``BatchInvariantFp4Config.BACKEND_KEY``: ``quant`` defaults to the NVFP4 x NVFP4 pair (``None``), and the MXFP4 x
        MXFP4 and MXFP4 x MXFP8 pairs must be named (``QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)`` /
        ``QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)``). ``gate_first=True`` accepts ``[gate; up]``
        row order instead of canonical ``[up; gate]``."""
        from ..batch_invariant.support import unsupported
        from .batch_invariant.api_fp4 import MoEWeightsFp4
        from .batch_invariant.runner_fp4 import PAIRS
        from .batch_invariant.spec import activation_of

        pair = _fp4_pair(quant)
        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1.dim() != 3 or w2.dim() != 3:
            raise TypeError(
                "BatchInvariantFp4Config.prepare_weights takes w1 [E, N1, H] and w2 [E, H, I]"
            )
        cls = PAIRS[pair].cls
        E, N1, H = w1.shape
        for name, given, actual in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, H),
            ("intermediate_size", intermediate_size, N1 // 2 if chain.gated else N1),
        ):
            if given is not None and int(given) != actual:
                raise unsupported(
                    cls,
                    f"{name} {given} with weights of {name} {actual} (w1 {tuple(w1.shape)}, w2 {tuple(w2.shape)}, "
                    f"{'gated' if chain.gated else 'ungated'} activation)",
                    "dimensions that agree with the weights' geometry (or none)",
                )
        if intermediate_scales is not None and intermediate != "static":
            raise unsupported(
                cls,
                f"intermediate_scales with intermediate={intermediate!r}",
                "intermediate scales with intermediate='static' alone (the per-token class derives its scales from the rows)",
            )
        # the move to the device and the cast to bf16 are per expert inside the preparation (no full-size copy here)
        return MoEWeightsFp4.prepare(
            PAIRS[pair],
            w1,
            w2,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            intermediate=intermediate,
            intermediate_scales=intermediate_scales,
            device=device,
            gate_first=gate_first,
        ).view()

    @staticmethod
    def prepare_quantized_weights(
        w1: torch.Tensor,
        w1_block_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_block_scale: torch.Tensor,
        *,
        quant: Optional["QuantConfig"] = None,
        w1_global_scale: Optional[torch.Tensor] = None,
        w2_global_scale: Optional[torch.Tensor] = None,
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        intermediate: str = "per_token",
        intermediate_scales: Optional[torch.Tensor] = None,
        intermediate_scales_inv: Optional[torch.Tensor] = None,
        inplace: bool = False,
        gate_first: bool = False,
        prepared: bool = False,
        out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The backend's weight view from pre-quantized FP4 experts (NVFP4, MXFP4, or MXFP4 x MXFP8).

        * ``gate_first=True``: accepts ``[gate; up]`` row order instead of canonical ``[up; gate]``.
        * ``inplace=True``: interleaves ``w1`` in its own storage (preserving ``data_ptr()``; note 128x4 swizzled
          block scales may be larger than linear scales when rows or K/block are not multiples of 128 / 4).
        * ``prepared=True``: aliases already-interleaved weights, 128x4 swizzled block scales, and contiguous fp32
          ``[E]`` global/intermediate scales with zero copies and no host-sync checks. For ``intermediate='static'``,
          pass precomputed ``intermediate_scales_inv`` to alias ``intermediate_inv_scale`` zero-copy without
          recomputing reciprocals.
        * ``out``: optional previous view dict whose swizzled scale buffers and NVFP4 derived scales
          (``gemm1_alpha``, ``gemm2_alpha``, ``intermediate_scale``, ``intermediate_inv_scale``) are updated in
          place to preserve buffer addresses across reloads and CUDA graphs.
        """
        from ..batch_invariant.support import unsupported
        from .batch_invariant.runner_fp4 import PAIRS
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import prepare_fp4_quantized_weights

        pair = _fp4_pair(quant)
        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1.dim() != 3 or w2.dim() != 3:
            raise TypeError(
                "BatchInvariantFp4Config.prepare_quantized_weights takes packed w1 [E, N1, H/2] and w2 [E, H, I/2]"
            )
        E, N1, H2 = w1.shape
        for name, given, actual in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, 2 * H2),
            ("intermediate_size", intermediate_size, N1 // 2 if chain.gated else N1),
        ):
            if given is not None and int(given) != actual:
                raise unsupported(
                    PAIRS[pair].cls,
                    f"{name} {given} with weights of {name} {actual} (packed w1 {tuple(w1.shape)}, w2 "
                    f"{tuple(w2.shape)}, {'gated' if chain.gated else 'ungated'} activation)",
                    "dimensions that agree with the weights' geometry (or none)",
                )
        if (w1_global_scale is None) != (w2_global_scale is None):
            raise unsupported(
                PAIRS[pair].cls,
                "one global scale without the other",
                "both w1_global_scale and w2_global_scale (NVFP4) or neither (the MX pairs)",
            )
        return prepare_fp4_quantized_weights(
            PAIRS[pair],
            w1,
            w1_block_scale,
            w2,
            w2_block_scale,
            global_scales=None
            if w1_global_scale is None
            else (w1_global_scale, w2_global_scale),
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            intermediate=intermediate,
            intermediate_scales=intermediate_scales,
            intermediate_scales_inv=intermediate_scales_inv,
            device=device,
            inplace=inplace,
            gate_first=gate_first,
            prepared=prepared,
            out=out,
        )

    @staticmethod
    def restore_weights(
        w1: torch.Tensor,
        *,
        quant: Optional["QuantConfig"] = None,
        w1_block_scale: Optional[torch.Tensor] = None,
        w2_block_scale: Optional[torch.Tensor] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        inplace: bool = True,
        gate_first: bool = False,
    ) -> Any:
        """Inverse of ``prepare_quantized_weights``: restores interleaved packed ``w1`` (and optional 128x4
        swizzled block scales back to linear ``[E, rows, K // block]``) to canonical layout.

        * When ``inplace=True``, ``w1`` is restored in place.
        * 2-D 128x4 swizzled ``w1_block_scale`` / ``w2_block_scale`` change shape to 3-D linear tensors and are
          returned as newly allocated tensors; callers passing block scales must capture and rebind the returned
          tensors rather than discarding the return value.
        """
        from .batch_invariant.runner_fp4 import PAIRS
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import restore_fp4_weights

        pair = _fp4_pair(quant)
        chain = activation_of(activation if activation is not None else SwiGLU())
        return restore_fp4_weights(
            PAIRS[pair],
            w1,
            w1_block_scale=w1_block_scale,
            w2_block_scale=w2_block_scale,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gated=chain.gated,
            inplace=inplace,
            gate_first=gate_first,
        )

    @staticmethod
    def prepare_activations(
        hidden_states: torch.Tensor, *, quant: Optional["QuantConfig"] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The activation pack of the pair ``quant`` selects, the pair's own form
        (:meth:`~flashinfer.fused_moe.batch_invariant.api_fp4.Fp4Pair.prepare_activations`): ``quant`` defaults to the
        NVFP4 x NVFP4 pair (``None``), and the MXFP4 x MXFP4 and MXFP4 x MXFP8 pairs must be named. The fp4 pairs: bf16
        activations as given (no scale): the class's quantization (per token for NVFP4, per 32-element block for MXFP4) is
        part of the op. MXFP4 x MXFP8: the canonical MXFP8 pack by the batch-invariant quantizer, e4m3 ``[T, H]`` and the
        token-major UE8M0 scales ``[T, H / 32]`` (uint8)."""
        from .batch_invariant.runner_fp4 import PAIRS

        # the served pairs' table drives the form: an unserved pair was refused by _fp4_pair, a served one names its form
        return PAIRS[_fp4_pair(quant)].prepare_activations(hidden_states)

    def __repr__(self) -> str:
        return (
            "BatchInvariantFp4Config()"
            if self.intermediate == "per_token"
            else f"BatchInvariantFp4Config(intermediate={self.intermediate!r})"
        )


@dataclass(frozen=True)
class BatchInvariantW4A16Config:
    """The batch-invariant W4A16 MoE backend: MXFP4 expert weights (e2m1 codes, one UE8M0 scale per 32 elements of a row) x
    bf16 activations (``QuantConfig(weight=QuantFormat.MXFP4)``), the classes ``moe.w4a16.<act>``, on SM100 / SM103 / SM107.
    Named explicitly in ``BackendOptions``; never a default candidate.

    The class is the bf16 class on the exactly decoded weights (``e2m1 * 2^(s - 127)`` is a bf16 value for every scale
    byte up to 252; at 253 / 254 the codes whose product reaches ``2^128`` decode to +-inf, as one ``mul.rn`` does; the NaN
    scale byte 255, which ``mxfp4.quant`` writes only for an all-NaN block, is outside the class): every guarantee, routing input mode, typed activation, the expert-parallel shard
    and the error contract are :class:`BatchInvariantBf16Config`'s, and the output equals that backend's on the decoded
    weights bit for bit (``fingerprint("fused_moe_w4a16", ...)`` names the class). The weights stay at 4.25 bits per
    element (the codes and one copy of the scales, in the kernel's k-tile-major layout): both GEMMs run the W4A16 swapped
    body at every token count, whose transform warpgroups decode the weight tile into the tensor memory the MMA reads (a
    placement; no bf16 copy of the experts).

    Weights: ``prepare_weights`` quantizes bf16 experts (``w1 [E, 2I, H]`` rows ``[up, gate]`` or ``[E, I, H]`` ungated,
    ``w2 [E, H, I]``) with the batch-invariant ``mxfp4.quant`` class; ``prepare_quantized_weights`` takes an MXFP4
    checkpoint's bytes as given (``w1 [E, N1, H / 2]`` / ``w2 [E, H, I / 2]`` uint8 packed codes, low nibble first, ``w1``'s
    rows ``[up, gate]``: a checkpoint storing the gate rows first permutes its code and scale rows together;
    ``w1_block_scale [E, N1, H / 32]`` / ``w2_block_scale [E, H, I / 32]`` uint8 UE8M0, row-major). ``H`` and ``I``
    multiples of 128.
    """

    BACKEND_KEY: ClassVar[str] = "batch_invariant_w4a16"

    @classmethod
    def supported(
        cls,
        arch: int,
        config: Optional["MoEConfig"] = None,
        *,
        raise_on_unsupported: bool = False,
    ) -> bool:
        """Return ``True`` if ``arch`` (and optional ``config``) is statically supported on CPU.

        Pass ``raise_on_unsupported=True`` to raise the underlying refusal error with details.
        """
        from .batch_invariant.static_support import check_static_support

        return check_static_support(
            "batch_invariant_w4a16",
            arch,
            config,
            raise_on_unsupported=raise_on_unsupported,
        )

    @staticmethod
    def prepare_weights(
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        gate_first: bool = False,
    ) -> Dict[str, Any]:
        """bf16 experts (CPU-resident or on the device) -> the backend's weight view, quantized by the ``mxfp4.quant``
        class one expert at a time on ``device`` (the weights' CUDA device by default). ``gate_first=True`` accepts
        ``[gate; up]`` row order."""
        from .batch_invariant.api_w4a16 import MoEWeightsW4A16
        from .batch_invariant.spec import activation_of

        chain = activation_of(activation if activation is not None else SwiGLU())
        if w1.dim() != 3 or w2.dim() != 3:
            raise TypeError(
                "BatchInvariantW4A16Config.prepare_weights takes w1 [E, N1, H] and w2 [E, H, I]"
            )
        E, N1, H = w1.shape
        for name, given, actual in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, H),
            ("intermediate_size", intermediate_size, N1 // 2 if chain.gated else N1),
        ):
            if given is not None and int(given) != actual:
                raise ValueError(
                    f"BatchInvariantW4A16Config.prepare_weights: {name} {given} != {actual}"
                )
        return MoEWeightsW4A16.prepare(
            w1,
            w2,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            device=device,
            gate_first=gate_first,
        ).view()

    @staticmethod
    def prepare_quantized_weights(
        w1: torch.Tensor,
        w1_block_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_block_scale: torch.Tensor,
        *,
        num_local_experts: Optional[int] = None,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        activation: Optional["ActivationConfig"] = None,
        device: Optional[torch.device] = None,
        inplace: bool = False,
        gate_first: bool = False,
        prepared: bool = False,
        out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Weight view from pre-quantized MXFP4 checkpoint bytes (W4A16).

        * ``gate_first=True``: accepts ``[gate; up]`` row order instead of canonical ``[up; gate]``.
        * ``inplace=True``: interleaves ``w1`` in its own storage (preserving ``data_ptr()``).
        * ``prepared=True``: aliases already-interleaved ``w1`` / ``w2`` and k-tile-major ``int32`` scales.
        * ``out``: optional previous view dict whose ``s1t`` / ``s2t`` buffers are updated in place via ``.copy_()``.
        """
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import prepare_w4a16_quantized_weights

        chain = activation_of(activation if activation is not None else SwiGLU())
        if any(t.dim() != 3 for t in (w1, w1_block_scale, w2, w2_block_scale)):
            raise TypeError(
                "BatchInvariantW4A16Config.prepare_quantized_weights takes w1 [E, N1, H / 2], w1_block_scale [E, N1, H / 32], "
                "w2 [E, H, I / 2] and w2_block_scale [E, H, I / 32]"
            )
        E, N1, HB = w1.shape
        for name, given, actual in (
            ("num_local_experts", num_local_experts, E),
            ("hidden_size", hidden_size, 2 * HB),
            ("intermediate_size", intermediate_size, N1 // 2 if chain.gated else N1),
        ):
            if given is not None and int(given) != actual:
                raise ValueError(
                    f"BatchInvariantW4A16Config.prepare_quantized_weights: {name} {given} != {actual}"
                )
        return prepare_w4a16_quantized_weights(
            w1,
            w1_block_scale,
            w2,
            w2_block_scale,
            gated=chain.gated,
            act=chain.act,
            params=chain.params,
            device=device,
            inplace=inplace,
            gate_first=gate_first,
            prepared=prepared,
            out=out,
        )

    @staticmethod
    def restore_weights(
        w1: torch.Tensor,
        *,
        w1_block_scale: Optional[torch.Tensor] = None,
        w2_block_scale: Optional[torch.Tensor] = None,
        activation: Optional["ActivationConfig"] = None,
        inplace: bool = True,
        gate_first: bool = False,
    ) -> Any:
        """Inverse of ``prepare_quantized_weights``: restores interleaved packed ``w1`` (and optional k-tile-major
        ``int32`` or row-major ``uint8`` scales back to row-major ``uint8``) to canonical layout.

        * When ``inplace=True``, ``w1`` is restored in place.
        * Packed ``int32`` ``w1_block_scale`` / ``w2_block_scale`` change dtype and shape back to ``uint8`` and are
          returned as newly allocated tensors; callers passing block scales must capture and rebind the returned
          tensors rather than discarding the return value.
        """
        from .batch_invariant.spec import activation_of
        from .batch_invariant.weight_layout import restore_w4a16_weights

        chain = activation_of(activation if activation is not None else SwiGLU())
        return restore_w4a16_weights(
            w1,
            w1_block_scale=w1_block_scale,
            w2_block_scale=w2_block_scale,
            gated=chain.gated,
            inplace=inplace,
            gate_first=gate_first,
        )

    @staticmethod
    def prepare_activations(
        hidden_states: torch.Tensor, *, quant: Optional["QuantConfig"] = None
    ) -> Tuple[torch.Tensor, None]:
        """bf16 activations as given (no scale)."""
        return hidden_states.to(torch.bfloat16).contiguous(), None

    def __repr__(self) -> str:
        return "BatchInvariantW4A16Config()"


@dataclass(frozen=True)
class SpecializedMoEConfig:
    """Specialized backend: MoE kernels generated for one served configuration each.

    Each kernel serves exactly one configuration (a model's expert geometry,
    routing, quantization and token counts on one GPU architecture) and computes
    the data path of an existing backend, whose prepared weight view it reads.
    The kernels are registered automatically, one subpackage of
    ``flashinfer/fused_moe/backends/specialized/kernels/`` each, and
    ``flashinfer.fused_moe.backends.specialized.registered_kernels()`` lists them
    with their declarations. A layer binds the kernels whose guard admits its
    configuration; for any other configuration the layer skips this backend.

    It is the first entry of the default backend list, so a default
    ``MoELayer`` needs no extra preparation: any call that no bound kernel admits
    (token count, tensor layout, the first call of a token count under CUDA-graph
    capture, a kernel not yet built) runs on the other candidates. A kernel
    admits only the calls where it was measured faster than the other backends,
    so the backend prefers itself where it admits a call
    (``prefer_when_accepted``): outside ``flashinfer.autotune(True)``,
    ``MoELayer`` takes it there without timing it against the other candidates;
    under ``autotune(True)`` it is timed against them like any candidate. A
    kernel is built for a device by the first eager call it admits, never inside
    a capture. ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` keeps every call on
    the other candidates.
    """

    @classmethod
    def supported(cls, arch: int) -> bool:
        from .backends.specialized.registry import supports_arch

        return supports_arch(arch)

    def __repr__(self) -> str:
        return "SpecializedMoEConfig()"


# Union type for backend config
BackendConfigType = Union[
    ColonelsBf16Config,
    ColonelsFp8BlockConfig,
    SpecializedW4A16Config,
    W4A16MxFp4LatentConfig,
    BatchInvariantBf16Config,
    FrostLowLatencyConfig,
    CudnnFrostBf16Config,
    CudnnFrostMxfp8Config,
    CudnnFrostNvfp4Config,
    CudnnFrostMxfp8Mxfp4Config,
    CakeWarpDecodeConfig,
    PrimsTsConfig,
    TrtllmFp4Config,
    TrtllmFp8BlockConfig,
    TrtllmFp8PerTensorConfig,
    TrtllmBf16Config,
    TrtllmMxInt4Config,
    CutlassBf16Config,
    CuTileBf16Config,
    CuTileFp8PerTensorBf16Config,
    CuTileFp8PerTensorConfig,
    CuTileMxfp4Bf16Config,
    CuTileMxfp4Config,
    CuTileMxfp4Mxfp8Config,
    CuTileMxfp8Bf16Config,
    CuTileMxfp8Config,
    CuTileNvfp4Bf16Config,
    CuTileNvfp4Config,
    CudnnGroupedGemmBf16Config,
    CudnnGroupedGemmFp8PerTensorConfig,
    CudnnGroupedGemmMxfp8Config,
    CudnnGroupedGemmNvfp4Config,
    CutlassW4A16Config,
    CutlassNvfp4Config,
    CutlassFp8PerTensorConfig,
    CutlassFp8BlockConfig,
    SpecializedFp8BlockSmallTConfig,
    CutlassMxfp8Mxfp4Config,
    CutlassMxfp8Config,
    CutlassW4A8Config,
    CutlassHummingConfig,
    CuteDslConfig,
    FireflyNvfp4Config,
    SM12xFp8Config,
    SpecializedFp8BlockConfig,
    SM12xMxfp8Mxfp4Config,
    SM12xNvfp4Bf16Config,
    SM12xNvfp4Config,
    B12xNvfp4Config,
    B12xW4A16Config,
    SM80Nvfp4Bf16Config,
    SM80Nvfp4Config,
    SM80Mxfp4Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
    BatchInvariantFp4Config,
    BatchInvariantW4A16Config,
    SpecializedMoEConfig,
]

ALL_BACKEND_CONFIGS = (
    ColonelsBf16Config,
    ColonelsFp8BlockConfig,
    SpecializedW4A16Config,
    W4A16MxFp4LatentConfig,
    BatchInvariantBf16Config,
    FrostLowLatencyConfig,
    CudnnFrostBf16Config,
    CudnnFrostMxfp8Config,
    CudnnFrostNvfp4Config,
    CudnnFrostMxfp8Mxfp4Config,
    CakeWarpDecodeConfig,
    PrimsTsConfig,
    TrtllmFp4Config,
    TrtllmFp8BlockConfig,
    TrtllmFp8PerTensorConfig,
    TrtllmBf16Config,
    TrtllmMxInt4Config,
    CutlassBf16Config,
    CuTileBf16Config,
    CuTileFp8PerTensorBf16Config,
    CuTileFp8PerTensorConfig,
    CuTileMxfp4Bf16Config,
    CuTileMxfp4Config,
    CuTileMxfp4Mxfp8Config,
    CuTileMxfp8Bf16Config,
    CuTileMxfp8Config,
    CuTileNvfp4Bf16Config,
    CuTileNvfp4Config,
    CudnnGroupedGemmBf16Config,
    CudnnGroupedGemmFp8PerTensorConfig,
    CudnnGroupedGemmMxfp8Config,
    CudnnGroupedGemmNvfp4Config,
    CutlassW4A16Config,
    CutlassNvfp4Config,
    CutlassFp8PerTensorConfig,
    CutlassFp8BlockConfig,
    SpecializedFp8BlockSmallTConfig,
    CutlassMxfp8Mxfp4Config,
    CutlassMxfp8Config,
    CutlassW4A8Config,
    CutlassHummingConfig,
    CuteDslConfig,
    FireflyNvfp4Config,
    SM12xFp8Config,
    SpecializedFp8BlockConfig,
    SM12xMxfp8Mxfp4Config,
    SM12xNvfp4Bf16Config,
    SM12xNvfp4Config,
    B12xNvfp4Config,
    B12xW4A16Config,
    SM80Nvfp4Bf16Config,
    SM80Nvfp4Config,
    SM80Mxfp4Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
    BatchInvariantFp4Config,
    BatchInvariantW4A16Config,
    SpecializedMoEConfig,
)


# ---------------------------------------------------------------------------
# BackendOptions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackendOptions:
    """Ordered list of backend candidates for dispatch and autotuning.

    Each backend config implements ``supported(arch)``, where ``arch`` uses the
    CUDA compute-capability encoding documented by :meth:`valid_for`.
    """

    candidates: Tuple[BackendConfigType, ...] = ()  # type: ignore[type-arg]

    def valid_for(self, arch: int) -> list:
        """Return candidates whose hardware preconditions are met.

        Parameters
        ----------
        arch : int
            CUDA compute capability encoded as ``major * 10 + minor``. For
            example, SM90 is ``90``, SM100 is ``100``, and SM103 is ``103``.
            :class:`MoELayer` derives it from its selected CUDA device via
            ``get_compute_capability(self.device)``. This is not a CUDA device
            ordinal or CUDA toolkit version.
        """
        return [c for c in self.candidates if c.__class__.supported(arch)]

    def __len__(self) -> int:
        return len(self.candidates)

    def __iter__(self):
        return iter(self.candidates)


# ---------------------------------------------------------------------------
# MoEConfig — top-level container
# ---------------------------------------------------------------------------

# Default backend search order
_DEFAULT_BACKEND = BackendOptions(
    candidates=(
        # Kernels specialized for one served configuration, taken first where
        # they admit a call (see SpecializedMoEConfig).
        SpecializedMoEConfig(),
        TrtllmFp4Config(),
        TrtllmFp8BlockConfig(),
        TrtllmFp8PerTensorConfig(),
        TrtllmBf16Config(),
        TrtllmMxInt4Config(),
        CutlassBf16Config(),
        CutlassW4A16Config(),
        # Specialized agent-generated kernels: first-class auto/autotune
        # candidates on the layers they were optimized for (supported() and
        # the runner gate arch + contract; out-of-domain calls are declined
        # and served by another configured candidate, or refused when none
        # exists).
        SpecializedFp8BlockConfig(),
        SpecializedW4A16Config(),
        # Stock SM120/SM121 NVFP4xBF16 candidate. It is eligible only for
        # packs that carry its own ``b12x_w4a16`` view, and is what serves
        # token counts off the specialized allowlist for such packs.
        B12xW4A16Config(),
        # SM90 W4A16 MXFP4 latent kernel: out-of-domain configurations are
        # rejected at layer construction and served by the other candidates.
        W4A16MxFp4LatentConfig(),
        # Stock DeepSeek-fp8 block-scale backend (SM90): the incumbent that
        # serves every dsfp8 call the specialized small-T candidate below
        # declines (the 17..255 token gap and off-contract geometry) — with
        # neither of these in the default list, SM90 dsfp8 layers would have
        # no default backend at all (TrtllmFp8BlockConfig is SM100+).
        CutlassFp8BlockConfig(),
        # Specialized agent-generated kernels: first-class auto/autotune
        # candidates on the layers they were optimized for (supported() and
        # the runners gate arch + contract; out-of-domain calls are declined
        # and served by the other candidates).
        SpecializedFp8BlockSmallTConfig(),
        CuteDslConfig(),
        CuTileMxfp4Bf16Config(),
        CuTileFp8PerTensorBf16Config(),
        CuTileFp8PerTensorConfig(),
        CuTileMxfp4Mxfp8Config(),
        CuTileMxfp8Bf16Config(),
        CuTileMxfp8Config(),
        CuTileNvfp4Bf16Config(),
        # Last of the backends that run on SM8x.
        SM80Nvfp4Bf16Config(),
        SM80Nvfp4Config(),
        SM80Mxfp4Config(),
        CudnnFrostBf16Config(),
        CudnnFrostMxfp8Config(),
        CudnnFrostNvfp4Config(),
        CudnnFrostMxfp8Mxfp4Config(),
        # Last, so it never displaces an earlier backend on a timing tie.
        CakeWarpDecodeConfig(default_candidate=True),
    )
)


@dataclass(frozen=True)
class MoEConfig:
    """Top-level MoE configuration.

    Combines all sub-configs into a single hashable, serializable object.
    Supports ``**config`` unpacking via the dict protocol.

    Example
    -------
    >>> config = MoEConfig(
    ...     routing=RoutingConfig(num_experts=64, top_k=8,
    ...                           method=RoutingMethodType.DeepSeekV3),
    ...     quant=QuantConfig(weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8),
    ...     experts=ExpertConfig(intermediate_size=2048),
    ... )
    >>> output = fused_moe(tensors, **config)
    """

    routing: RoutingConfig
    quant: QuantConfig
    experts: ExpertConfig
    activation: ActivationConfig = field(default_factory=SwiGLU)
    backend: BackendOptions = field(default_factory=lambda: _DEFAULT_BACKEND)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    # Appended last so existing positional construction keeps working.
    finalize: MoEFinalizeConfig = field(default_factory=MoEFinalizeConfig)

    def __post_init__(self) -> None:
        # Not in check_support(): MoELayer swallows its exceptions to filter
        # backends, so errors raised there surface as "no backend available".
        self._validate_fused_shared_experts()
        if (
            len({c.swap_ab for c in self.backend if isinstance(c, CuteDslConfig)}) > 1
            and self.activation.is_gated
        ):
            raise ValueError(
                "Mixed CuteDslConfig swap_ab modes need separate gated weight "
                "views; use a separate MoELayer for each mode."
            )

    def _validate_fused_shared_experts(self) -> None:
        s = self.experts.num_fused_shared_experts
        if s == 0:
            return

        if self.backend.candidates and any(
            isinstance(b, ColonelsBf16Config) for b in self.backend
        ):
            return

        # Only DeepSeekV3 routing emits shared-expert slots.
        if self.routing.method is not RoutingMethodType.DeepSeekV3:
            raise ValueError(
                "num_fused_shared_experts > 0 requires DeepSeekV3 routing, got "
                f"method={self.routing.method!r}."
            )

        # Kernel limits apply to the fused totals.
        total_top_k = self.routing.top_k + s
        if total_top_k > MAX_SUPPORTED_TOP_EXPERTS:
            raise ValueError(
                f"top_k + num_fused_shared_experts must be <= "
                f"{MAX_SUPPORTED_TOP_EXPERTS}, got {self.routing.top_k} + {s} = "
                f"{total_top_k}."
            )
        total_experts = self.routing.num_experts + s
        if total_experts > MAX_SUPPORTED_TOTAL_EXPERTS:
            raise ValueError(
                f"num_experts + num_fused_shared_experts must be <= "
                f"{MAX_SUPPORTED_TOTAL_EXPERTS}, got {self.routing.num_experts} "
                f"+ {s} = {total_experts}."
            )

        # The kernel maps a shared id to a weight row as
        # (global_id - local_expert_offset), so all routed experts must be local.
        local_num_experts = (
            self.experts.local_num_experts
            if self.experts.local_num_experts is not None
            else self.routing.num_experts
        )
        if self.experts.local_expert_offset != 0 or (
            local_num_experts != self.routing.num_experts
        ):
            raise ValueError(
                "num_fused_shared_experts > 0 does not support expert "
                "parallelism: require local_expert_offset == 0 and "
                "local_num_experts == num_experts. Got "
                f"num_fused_shared_experts={s}, "
                f"local_expert_offset={self.experts.local_expert_offset}, "
                f"local_num_experts={local_num_experts}, "
                f"num_experts={self.routing.num_experts}."
            )

    # --- Dict-unpacking protocol: enables ``**config`` at call sites ---

    def keys(self):
        return (f.name for f in dataclasses.fields(self))

    def __getitem__(self, key: str):
        return getattr(self, key)

    # --- Serialization ---
    #
    # ``repr(config)`` already round-trips to valid constructor syntax (frozen
    # dataclasses + qualified enum repr), which is all the MVP needs for logging.
    # A deserializer (``from_repr``/``from_dict``) is intentionally *not* shipped
    # here: eval-based parsing is a security smell, and the repro/serialization
    # design (versioned schema vs. same-version-only) is a documented post-MVP
    # item — see docs/design_docs/flashinfer_moe_api.md (C4-C5/C39, Post-MVP
    # Carryover). It will land with the repro tooling, not before.


# ---------------------------------------------------------------------------
# Activation / weight packs for autotuned pre-routed and FromLogits paths
# ---------------------------------------------------------------------------
# These are the runner-level inputs used by MoELayer (plan §1).
#
# Why two packs instead of one tensor bundle (PR #3093 review G5): the grouping
# axis is *lifetime/role*, which is invariant across backends —
#   * MoEActivationPack: per-call transient activation/routing data,
#     rebuilt every forward;
#   * MoEWeightPack:     long-lived weights, materialized once at load and read
#     every call, holding one native view *per backend* (the price of
#     cross-backend autotune) keyed by backend_key.
# A single per-call bundle cannot model a load-time, multi-backend weight cache
# without conflating the two lifetimes.  We deliberately do *not* group tensors
# by compute-graph stage (e.g. gemm1/gemm2): that mirrors the unfused two-GEMM
# implementation and would overfit it — a fused/megakernel backend has no such
# boundary, so a graph-shaped public API would leak one backend's internals.
# Each pack presents itself to a backend via prepare_for / get_view, keeping
# backend-specific layout logic out of the dispatch hot-path.


def _tensor_summary(value: Any) -> str:
    """Shape/dtype/device summary of a tensor; ``repr`` for anything else.

    The packs define ``__repr__`` in terms of this rather than inheriting the
    dataclass default, which would call ``repr()`` on each tensor field and so
    read device memory. That matters because the packs are the arguments of
    ``MoELayer.__call__``, which is decorated with ``@flashinfer_api``; see
    ``_serialize_value`` in ``flashinfer/api_logging.py`` for why tensor-bearing
    containers must not be stringified, and the Release Gates section of
    ``docs/design_docs/flashinfer_moe_api.md`` for the decision to fix it here
    rather than special-case the pack types inside the shared logger.

    Non-tensor values are rendered with ``repr`` rather than assumed to have
    ``.shape``: a ``__repr__`` that raises turns an unrelated pytest assertion
    or debugger inspection into a confusing ``AttributeError``.
    """
    if value is None:
        return "None"
    if not isinstance(value, Tensor):
        return repr(value)
    return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"


@dataclass
class MoEActivationPack:
    """Per-call backend-native activations plus routing inputs.

    Activation encoding depends on the MMA pair on ``QuantConfig``:

    * NVFP4×NVFP4 (``TrtllmFp4Config``, ``CuteDslConfig``, ``CutlassNvfp4Config``,
      ``CudnnGroupedGemmNvfp4Config``, Cake): packed ``uint8 [M, H/2]`` values
      with linear ``float8_e4m3fn [M, H/16]`` block scales and unit global
      scale. b12x / cuTile NVFP4 take raw ``bfloat16 [M, H]`` and quantize
      in-kernel.
    * MXFP4×MXFP8 (W4A8; ``TrtllmFp4Config``, ``CuteDslConfig``,
      ``CutlassMxfp8Mxfp4Config``): ``float8_e4m3fn [M, H]`` MXFP8 values with
      token-major ``float8_e4m3fn [M, H/32]`` tensors carrying UE8M0 scale
      bytes, matching the TRTLLM FP4 launcher ABI.
    * MXFP4 x MXFP8 with ``SM12xMxfp8Mxfp4Config``: raw ``bfloat16 [M, H]``
      values without an activation scale; K128 MXFP8 quantization runs internally.
    * DeepSeek FP8 with ``SM12xFp8Config``: raw ``bfloat16 [M, H]`` values
      without an activation scale; K128 FP8 quantization runs internally.
    * MXFP4×BF16 (TRTLLM W4A16): raw ``bfloat16 [M, H]`` values with no
      activation scale; weights use the MXFP4 preparation contract.
    * NVFP4×BF16 (CuTe-DSL / b12x W4A16): raw ``bfloat16 [M, H]`` values with no
      activation scale; weights use the NVFP4 preparation contract.
    * BF16: raw ``bfloat16 [M, H]`` values with no scale tensor.
    * MxInt4: raw ``bfloat16 [M, H]`` values with no scale tensor; weights are
      packed signed INT4 with BF16 block scales.
    * DeepSeek FP8: ``float8_e4m3fn [M, H]`` values with transposed
      ``float32 [H/128, M]`` block scales.
    * MXFP8 (``TrtllmFp8BlockConfig``, ``CutlassMxfp8Config``,
      ``CudnnGroupedGemmMxfp8Config``): ``float8_e4m3fn [M, H]`` values with
      token-major ``uint8 [M, H/32]`` UE8M0 scales. CUTLASS MXFP8 runners
      accept the flat swizzled 1-D ``input_sf`` instead when
      ``QuantConfig(swizzled_scale_factors=True)``.
    * FP8 per-tensor (``TrtllmFp8PerTensorConfig``, ``CutlassFp8PerTensorConfig``,
      ``CudnnGroupedGemmFp8PerTensorConfig``): ``float8_e4m3fn [M, H]`` values
      with no activation scale; the static calibration multipliers live in
      each backend's weight view.

    ``routing_input_mode`` selects how routing reaches the kernel (the runner reads it directly):

    * ``PackedPrecomputed`` (default) — **pre-routed**: the caller computes expert
      selection on the host and passes ``topk_ids`` + ``topk_weights`` (already
      carrying any scaling; ``RoutingConfig.routed_scaling_factor`` is not
      applied). The TRTLLM runners normally combine both fields into one packed
      ``int32`` tensor before launch.
    * ``UnpackedPrecomputed`` — **pre-routed, separate kernel inputs**: supported
      by the TRTLLM, cuDNN grouped-GEMM, and batch-invariant runners. The caller
      supplies ``int32`` ids and BF16 or FP32 weights directly (already carrying
      any scaling; ``RoutingConfig.routed_scaling_factor`` is not applied),
      avoiding packed-id construction. The launcher consumes the weights in
      their native dtype.
    * ``FromLogits`` — **in-kernel**: the caller passes raw ``routing_logits`` (and, for bias-aware
      methods like DeepSeekV3/MiniMax2/LogitBiasSigmoid, ``routing_bias``); the kernel computes the top-k selection
      itself per ``RoutingConfig.method``.  ``topk_ids`` / ``topk_weights`` stay ``None`` — the
      runner allocates internal kernel-filled buffers, and the routing result is not surfaced
      back through the pack (routing replay is a separate, future capability). TRTLLM FP4,
      BF16, block-FP8, per-tensor-FP8, and MxInt4 runners support this mode;
      ``MoELayer`` dispatches a logits pack only to capable backends (see each runner's
      ``supported_routing_modes``).

    ``topk_ids`` / ``topk_weights`` follow the routed-MoE naming convention (gh #2425); they
    keep the field positions of the former ``selected_experts`` / ``final_scales``, so
    positional construction of pre-routed packs is unchanged. Additional activation metadata
    and the in-kernel routing fields are keyword-only.
    """

    # Backend-native activation payload; layouts documented above.
    hidden_states_q: Tensor
    # Pair-specific scales documented above; None for BF16 and per-tensor FP8.
    hidden_states_scale: Optional[Tensor]
    # Pre-routed top-k selection (Packed/Unpacked modes); None under FromLogits.
    # Runners that route through the TRT-LLM-Gen routing kernels (TRTLLM,
    # Prims-TS, and CuteDSL via moe_sort) skip every id outside this rank's
    # [local_expert_offset, local_expert_offset + local_num_experts), negative
    # ids included. b12x treats a negative id as an unrouted slot (e.g.
    # CUDA-graph padding). frost_low_latency accepts IDs outside [0, num_experts)
    # as unrouted for its MXFP8 and NVFP4 activation paths; see
    # FrostLowLatencyConfig for exact format pairs and finalized/raw semantics.
    # Other backends define no behavior for negative IDs.
    topk_ids: Optional[Tensor] = None  # [M, top_k] int32 (expert indices)
    # [M, top_k] routing weights: float32 for PackedPrecomputed; bfloat16 or
    # float32 for TRTLLM UnpackedPrecomputed.
    topk_weights: Optional[Tensor] = None
    # Per-token NVFP4 row scale, shape [M].
    per_token_scale: Optional[Tensor] = field(default=None, kw_only=True)
    # Scalar used to globally scale NVFP4 activations before block quantization.
    # Runners fold its reciprocal into GEMM1 dequantization (gh #3548).
    hidden_states_scale_global: Optional[Tensor] = field(default=None, kw_only=True)
    # In-kernel routing inputs (FromLogits) — keyword-only so a stale positional
    # call site fails loudly instead of silently binding a tensor to the mode.
    routing_input_mode: RoutingInputMode = field(
        default=RoutingInputMode.PackedPrecomputed, kw_only=True
    )
    routing_logits: Optional[Tensor] = field(
        default=None, kw_only=True
    )  # [M, num_experts] float32 or bfloat16
    routing_bias: Optional[Tensor] = field(
        default=None, kw_only=True
    )  # [num_experts] bfloat16 or float32 (independent of logits dtype)
    # Optional contiguous, 16-byte aligned [M, H] bfloat16 buffer on the
    # device of the activations (disjoint from the pack's input tensors), for
    # the finalized output.
    # Runners that write it in place (Prims-TS, batch-invariant) write it here
    # and return it; the others allocate their own. Callers use the returned tensor.
    output: Optional[Tensor] = field(default=None, kw_only=True)
    # Whether the output rows of tokens without a local expert (no top-k id in
    # this rank's local expert range) are written as zeros. False is for
    # callers that never read those rows, such as an all-to-all combine that
    # reads only rows with a local expert: the runners that honor it
    # (Prims-TS) then leave them as they are, the others still write zeros.
    zero_rows_without_local_expert: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        """Fail fast on mode/field mismatches at construction time.

        Raises (not asserts) so the checks survive ``python -O``; catching the
        mismatch here names the offending field instead of a later failure deep
        in ``pack_inputs`` or a C++ ICHECK.
        """
        mode = self.routing_input_mode
        if mode == RoutingInputMode.FromLogits:
            if self.routing_logits is None:
                raise ValueError(
                    "routing_input_mode=FromLogits requires routing_logits."
                )
            if self.topk_ids is not None or self.topk_weights is not None:
                raise ValueError(
                    "FromLogits computes topk_ids/topk_weights in-kernel; "
                    "leave them None."
                )
        elif mode == RoutingInputMode.PackedPrecomputed:
            if self.topk_ids is None or self.topk_weights is None:
                raise ValueError(
                    "routing_input_mode=PackedPrecomputed requires "
                    "topk_ids + topk_weights."
                )
            if self.routing_logits is not None or self.routing_bias is not None:
                raise ValueError(
                    "routing_logits/routing_bias are only consumed by "
                    "in-kernel (FromLogits) routing."
                )
            if self.topk_ids.dtype != torch.int32:
                raise TypeError(
                    f"topk_ids must be torch.int32 (got {self.topk_ids.dtype}); "
                    "torch.topk returns int64 — cast before constructing the pack."
                )
        elif mode == RoutingInputMode.UnpackedPrecomputed:
            if self.topk_ids is None or self.topk_weights is None:
                raise ValueError(
                    "routing_input_mode=UnpackedPrecomputed requires "
                    "topk_ids + topk_weights."
                )
            if self.routing_logits is not None or self.routing_bias is not None:
                raise ValueError(
                    "routing_logits/routing_bias are only consumed by "
                    "in-kernel (FromLogits) routing."
                )
            if self.topk_ids.dtype != torch.int32:
                raise TypeError(
                    f"topk_ids must be torch.int32 (got {self.topk_ids.dtype}); "
                    "torch.topk returns int64 — cast before constructing the pack."
                )
            if self.topk_weights.dtype not in (torch.bfloat16, torch.float32):
                raise TypeError(
                    "UnpackedPrecomputed topk_weights must be torch.bfloat16 "
                    "or torch.float32 "
                    f"(got {self.topk_weights.dtype})."
                )
            expected = (self.hidden_states_q.shape[0],)
            if self.topk_ids.ndim != 2 or self.topk_weights.ndim != 2:
                raise ValueError(
                    "UnpackedPrecomputed topk_ids/topk_weights must both be 2-D "
                    f"[num_tokens, top_k], got {tuple(self.topk_ids.shape)} and "
                    f"{tuple(self.topk_weights.shape)}."
                )
            if (
                self.topk_ids.shape != self.topk_weights.shape
                or self.topk_ids.shape[:1] != expected
            ):
                raise ValueError(
                    "UnpackedPrecomputed topk_ids/topk_weights must have matching "
                    f"[num_tokens, top_k] shapes, got {tuple(self.topk_ids.shape)} "
                    f"and {tuple(self.topk_weights.shape)} for "
                    f"num_tokens={expected[0]}."
                )
            if (
                not self.topk_ids.is_contiguous()
                or not self.topk_weights.is_contiguous()
            ):
                raise ValueError(
                    "UnpackedPrecomputed topk_ids/topk_weights must be contiguous."
                )
        else:
            raise ValueError(f"Unsupported routing_input_mode={mode!r}.")

        # All routing tensors must live with the activations; a stray CPU
        # tensor otherwise surfaces as a cryptic launch/ICHECK failure.
        dev = self.hidden_states_q.device
        for name in (
            "hidden_states_scale",
            "topk_ids",
            "topk_weights",
            "per_token_scale",
            "hidden_states_scale_global",
            "routing_logits",
            "routing_bias",
        ):
            t = getattr(self, name)
            if t is not None and t.device != dev:
                raise ValueError(
                    f"{name} is on {t.device} but hidden_states_q is on {dev}; "
                    "all pack tensors must be on the same device."
                )
        if self.hidden_states_scale_global is not None:
            scale = self.hidden_states_scale_global
            if scale.dtype != torch.float32 or scale.numel() != 1:
                raise ValueError(
                    "hidden_states_scale_global must be a scalar float32 tensor."
                )
            if not bool(torch.isfinite(scale).all().item()) or not bool(
                (scale > 0).all().item()
            ):
                raise ValueError(
                    "hidden_states_scale_global must be finite and positive."
                )

    @property
    def num_tokens(self) -> int:
        return self.hidden_states_q.shape[0]

    def __repr__(self) -> str:
        """Metadata-only repr -- never reads device memory.

        Driven off ``dataclasses.fields`` rather than a hand-written field list
        so a tensor field added later is summarized automatically instead of
        silently vanishing from the log. The two required fields are always
        shown (``hidden_states_scale=None`` is meaningful -- it is how BF16 and
        TRT-LLM FP8 packs are distinguished); optional fields left at ``None``
        are omitted to keep the line readable.
        """
        required = ("hidden_states_q", "hidden_states_scale")
        parts = []
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value is None and f.name not in required:
                continue
            parts.append(f"{f.name}={_tensor_summary(value)}")
        return f"MoEActivationPack({', '.join(parts)})"


@dataclass
class MoEWeightPack:
    """Long-lived weight container with per-backend native materializations.

    Each backend's native weight layout (quantized, swizzled, MMA-ordered, etc.)
    is stored under its ``backend_key``.  Populated once at model-load /
    layer-init via ``prepare_for(key, view)``; read on every call via
    ``get_view(key)``.

    Holding multiple materializations is intentional — that's the memory cost
    the user pays for cross-backend autotune.  Each view contains the weight
    tensors and layout metadata consumed by its runner.

    Every ``XxxConfig.prepare_weights`` takes the same canonical source
    layout: ``w1`` is ``[E, 2I, H]`` for gated activations with rows in
    ``[up, gate]`` order (``act(x @ w1[I:].T) * (x @ w1[:I].T)``), or
    ``[E, I, H]`` for non-gated ones; ``w2`` is ``[E, H, I]``.  Backends that
    want ``[gate, up]`` swap halves inside their prepare helper.
    """

    native_views: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def prepare_for(self, backend_key: str, view: Dict[str, Any]) -> None:
        """Register a backend-native weight view.  Caller owns the quantization
        / swizzle / layout conversion — this method just stores the result."""
        self.native_views[backend_key] = view

    def get_view(self, backend_key: str) -> Dict[str, Any]:
        if backend_key not in self.native_views:
            raise KeyError(
                f"Weights not prepared for backend {backend_key!r}. "
                f"Available: {list(self.native_views)}"
            )
        return self.native_views[backend_key]

    def __repr__(self) -> str:
        def _view_summary(view: Any) -> str:
            # ``prepare_for`` stores whatever it is handed and ``native_views``
            # is public, so a view is not guaranteed to be a mapping. Fall back
            # rather than raise: a ``__repr__`` that throws turns an unrelated
            # debugger inspection or pytest assertion into an AttributeError.
            if not isinstance(view, Mapping):
                return _tensor_summary(view)
            inner = ", ".join(f"{n}: {_tensor_summary(t)}" for n, t in view.items())
            return "{" + inner + "}"

        views = ", ".join(
            f"{key!r}: {_view_summary(view)}" for key, view in self.native_views.items()
        )
        return f"MoEWeightPack(native_views={{{views}}})"
