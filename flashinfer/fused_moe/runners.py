"""Unified MoE runner adapters for autotuned pre-routed and FromLogits paths.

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

Each runner wraps one backend and translates (MoEActivationPack, MoEWeightPack)
into the backend's native calling convention. The adapters reuse existing
canonical inner runners (CuteDSL's
``CuteDslFusedMoERunner`` and trtllm-gen's ``core.MoERunner``) so the
fragile backend-specific kernel-launch code lives in exactly one place.
"""

from __future__ import annotations

import functools
import os
import warnings
import weakref
from collections import OrderedDict
from contextlib import suppress
import dataclasses
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    ClassVar,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    cast,
)

import torch

from ..autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    TunableRunner,
    TuningConfig,
    cake_group_tuning,
)
from ..jit.core import logger
from ..quantization.nvfp4_quantization_utils import (
    _UNSET,
    NVFP4_4OVER6_CODE_FROM_ENV,
    NVFP44Over6Config,
    nvfp4_4over6_cache_key,
    nvfp4_4over6_code,
    resolve_nvfp4_4over6,
)
from ..tllm_enums import DEFAULT_SWIGLU_LIMIT
from ..utils import get_compute_capability, next_positive_power_of_2, round_up
from .api import (
    _CUDNN_GROUPED_GEMM_BF16_ARCHS,
    _CUDNN_GROUPED_GEMM_FP4_ARCHS,
    _CUDNN_GROUPED_GEMM_FP8_ARCHS,
    _CUDNN_GROUPED_GEMM_MXFP8_ARCHS,
    _CUTILE_SUPPORTED_ACTIVATIONS,
    _CUTLASS_BF16_ARCHS,
    _CUTLASS_FP8_ARCHS,
    _CUTLASS_FP8_BLOCK_ARCHS,
    _CUTLASS_HUMMING_ARCHS,
    _CUTLASS_MXFP8_ARCHS,
    _CUTLASS_MXFP8_MXFP4_ARCHS,
    _CUTLASS_NVFP4_ARCHS,
    _CUTLASS_W4A16_ARCHS,
    _CUTLASS_W4A8_ARCHS,
    _CUTILE_BF16_ARCHS,
    _CUTILE_FP8_ARCHS,
    _CUTILE_MXFP4_ARCHS,
    _CUTILE_MXFP8_ARCHS,
    _CUTILE_NVFP4_ARCHS,
    _CUTILE_W4A16_ARCHS,
    _PRIMS_TS_ARCHS,
    _SM80_NVFP4_ARCHS,
    # Typed activation values
    ActivationConfig,
    GELU,
    GeGLU,
    GeGLUTanh,
    Identity,
    PowLU,
    ReLU,
    ReLU2,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
    # Unified config and pack types
    ActivationType,
    CakeWarpDecodeConfig,
    CuteDslConfig,
    MoEActivationPack,
    MoEConfig,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingInputMode,
)
from .prepare import W4A16_SM80_TACTICS, _sm80_wide_scales, _w4a16_sm80_geometry
from .utils import (
    _CUTILE_PERMUTE_SMALL_MAX_ASSIGNMENTS,
    _cutile_max_permuted_rows,
    _cutile_permute_shape,
    make_hybrid_bucket_mapper,
    map_to_hybrid_bucket,
)


_CUTLASS_SEMANTIC_ACTIVATIONS: tuple[type[ActivationConfig], ...] = (
    SwiGLU,
    SwiGLUStep,
    GeGLU,
    GeGLUTanh,
    ReLU2,
    SiTU,
    PowLU,
    Identity,
    GELU,
    ReLU,
    SiLU,
)

# The CuTile backends borrowed the CUTLASS list while both supported the same
# activations; PowLU (CUTLASS-adaptor-only) is where they diverge. Derive the
# class tuple from the enum allowlist that cutile/activation.py and prepare.py
# actually enforce, so a future CUTLASS-only activation cannot leak into the
# CuTile runners' claimed support.
_CUTILE_SEMANTIC_ACTIVATIONS: tuple[type[ActivationConfig], ...] = tuple(
    activation
    for activation in _CUTLASS_SEMANTIC_ACTIVATIONS
    if activation.type in _CUTILE_SUPPORTED_ACTIVATIONS
)

_CUTILE_INT32_INDEX_LIMIT = 1 << 31


def _cutile_bucket_compile_token_counts(
    bucket: int,
    *,
    tune_max_num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    block_size: int,
) -> tuple[int, ...]:
    """Return the cuTile dispatch-shape representatives for one tune bucket.

    cuTile specializes array arguments by a small set of alignment and shape
    divisibility facts.  The MoE host code also has a few routing, padding, and
    quantization regimes. Group token counts by those facts so autotuning also
    compiles one representative per binary variant, rather than one binary per
    possible token count.

    This is intentionally independent of precision and activation: it is the
    conservative union of the BF16, FP4, and FP8 host-side regimes.  New cuTile
    MoE precisions therefore inherit the same serving behavior by default.
    """
    if bucket < 1 or tune_max_num_tokens < bucket:
        raise ValueError("bucket must be positive and within tune_max_num_tokens.")
    if map_to_hybrid_bucket(bucket, tune_max_num_tokens) != bucket:
        raise ValueError(f"{bucket} is not a hybrid token bucket.")
    if num_experts < 1 or top_k < 1:
        raise ValueError("num_experts and top_k must be positive.")

    representatives: dict[tuple[Any, ...], int] = {}
    for num_tokens in range(1, bucket + 1):
        if map_to_hybrid_bucket(num_tokens, tune_max_num_tokens) != bucket:
            continue
        assignments = num_tokens * top_k
        rows_per_expert = (assignments + num_experts - 1) // num_experts

        padded_rows = _cutile_max_permuted_rows(assignments, num_experts, block_size)
        num_blocks = (padded_rows + block_size - 1) // block_size
        block_shape = (
            padded_rows % 16 == 0,
            num_blocks % 16 == 0,
            next_positive_power_of_2(num_blocks),
            padded_rows * intermediate_size >= 1 << 20,
        )

        if assignments <= _CUTILE_PERMUTE_SMALL_MAX_ASSIGNMENTS:
            routing_regime: tuple[Any, ...] = (
                "small",
                next_positive_power_of_2(assignments),
            )
        else:
            routing_regime = (
                "chunked",
                *_cutile_permute_shape(assignments, num_experts),
            )

        # Thresholds below are the conservative union used by the cuTile BF16,
        # FP4, and FP8 host launchers.  They affect a compile-time tile, fusion
        # mode, or persistent-grid choice, so both sides must be warmed.
        regime_flags = (
            num_tokens <= 64,
            num_tokens <= 256,
            assignments < 64,
            assignments >= 4096,
            assignments >= 65536,
            rows_per_expert <= 8,
            rows_per_expert <= 16,
            rows_per_expert < 32,
            rows_per_expert <= 32,
            rows_per_expert < 64,
            rows_per_expert <= 64,
            rows_per_expert <= 128,
            rows_per_expert >= 192,
            rows_per_expert >= 256,
            rows_per_expert < 512,
            num_tokens * hidden_size >= 1 << 20,
        )
        fingerprint = (
            bucket,
            num_tokens % 16 == 0,
            assignments % 16 == 0,
            routing_regime,
            block_shape,
            regime_flags,
        )
        representatives.setdefault(fingerprint, num_tokens)

    # The capacity is the autotuner's profiling shape. Remaining values only
    # populate finite cuTile JIT variants for the already-selected tactic.
    return tuple(dict.fromkeys((bucket, *representatives.values())))


def _validate_cutile_int32_routing(
    runner: str, num_assignments: int, max_padded_assignments: int
) -> None:
    """Keep routing IDs and positions within their intentional int32 storage."""
    if max(num_assignments, max_padded_assignments) >= _CUTILE_INT32_INDEX_LIMIT:
        raise NotImplementedError(
            f"{runner} requires fewer than 2^31 routed and padded assignments; "
            f"got assignments={num_assignments}, padded={max_padded_assignments}."
        )


_CAKE_QUARANTINED_WORKSPACES: dict[tuple[int, int], tuple[Any, torch.Tensor, str]] = {}


def _retire_cake_workspace_receipt(
    module: Any, workspace: torch.Tensor, receipt: int
) -> None:
    """Strictly retire one receipt, retaining unsafe storage on failure."""
    try:
        module.cake_fused_moe_warp_decode_release_workspace(receipt)
    except Exception as error:
        # A failed release can mean accepted GPU work has no trustworthy
        # completion event. Keep the storage alive for process lifetime so the
        # caching allocator cannot recycle it beneath in-flight work.
        _CAKE_QUARANTINED_WORKSPACES[(id(module), receipt)] = (
            module,
            workspace,
            f"{type(error).__name__}: {error}",
        )
        raise


def _finalize_cake_workspace_receipt(
    module: Any, workspace: torch.Tensor, receipt: int
) -> None:
    """Retire at runner teardown; quarantine storage instead of freeing it."""

    with suppress(Exception):
        _retire_cake_workspace_receipt(module, workspace, receipt)
        # The strict helper has retained the allocation. Finalizers cannot
        # surface an exception usefully, but they must never permit reuse.


def _validate_pack_devices(act: MoEActivationPack, runner: str) -> None:
    """Recheck pack tensor placement at the mutable runner boundary."""
    expected = act.hidden_states_q.device
    for name in (
        "hidden_states_scale",
        "topk_ids",
        "topk_weights",
        "per_token_scale",
        "routing_logits",
        "routing_bias",
    ):
        tensor = getattr(act, name)
        if tensor is not None and tensor.device != expected:
            raise ValueError(
                f"{runner}: {name} is on {tensor.device}, expected {expected} "
                "(hidden_states_q device)."
            )


def _validate_prerouted_inputs(
    act: MoEActivationPack,
    num_tokens: int,
    top_k: int,
    runner: str,
    *,
    allowed_weights_dtypes: tuple[torch.dtype, ...] | None = None,
    require_contiguous: bool = False,
) -> None:
    """Runner-boundary validation for pre-routed packs.

    Raises (never asserts — these must survive ``python -O``): a shape or
    presence mismatch here silently mis-packs against the kernel's
    ``top_k``-sized buffers or reads out of bounds in C++.  Duplicates the
    construction-time ``MoEActivationPack.__post_init__`` checks on purpose —
    the pack is mutable, so the launch boundary is the airtight layer.
    """
    if act.topk_ids is None or act.topk_weights is None:
        raise ValueError(
            f"{runner}: precomputed routing requires topk_ids + topk_weights."
        )
    if act.routing_logits is not None or act.routing_bias is not None:
        raise ValueError(
            f"{runner}: routing_logits/routing_bias are only consumed by "
            "in-kernel (FromLogits) routing."
        )
    _validate_pack_devices(act, runner)
    expected = (num_tokens, top_k)
    for name in ("topk_ids", "topk_weights"):
        shape = tuple(getattr(act, name).shape)
        if shape != expected:
            raise ValueError(
                f"{runner}: {name} shape {shape} != {expected} "
                "(num_tokens, RoutingConfig.top_k) — a column mismatch "
                "mis-packs against the kernel's top_k-sized buffers."
            )
    if act.topk_ids.dtype != torch.int32:
        # The launcher casts data_ptr without a dtype ICHECK, so an int64
        # tensor here is read as int32 bytes — silent garbage routing.
        raise TypeError(
            f"{runner}: topk_ids must be torch.int32, got {act.topk_ids.dtype} "
            "(torch.topk returns int64 — cast before constructing the pack)."
        )
    if (
        allowed_weights_dtypes is not None
        and act.topk_weights.dtype not in allowed_weights_dtypes
    ):
        allowed = " or ".join(str(dtype) for dtype in allowed_weights_dtypes)
        raise TypeError(
            f"{runner}: topk_weights must be {allowed}, got {act.topk_weights.dtype}."
        )
    if require_contiguous and (
        not act.topk_ids.is_contiguous() or not act.topk_weights.is_contiguous()
    ):
        raise ValueError(
            f"{runner}: unpacked topk_ids/topk_weights must be contiguous."
        )


def _pack_prerouted_topk_ids(act: MoEActivationPack) -> torch.Tensor:
    """Pack global expert IDs and BF16 weight bits for TRTLLM routed APIs."""
    if act.topk_ids is None or act.topk_weights is None:
        raise ValueError("Packed routing requires topk_ids + topk_weights.")
    weight_bits = act.topk_weights.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    return ((act.topk_ids << 16) | (weight_bits & 0xFFFF)).contiguous()


def _validate_logits_inputs(
    act: MoEActivationPack, num_tokens: int, num_experts: int, runner: str
) -> None:
    """Runner-boundary validation for FromLogits packs (raises, see above).

    The dtype checks guard against SILENT corruption: the launcher maps
    bf16 -> Bfloat16 and anything else -> Fp32 with no dtype ICHECK, so an
    fp16 bias/logits tensor would be reinterpreted as fp32 bits.  Bias dtype
    is independent of logits dtype (mixed fp32 logits + bf16 bias is the
    standard DeepSeek-V3 shape — see test_routing_dtype_flexibility).
    """
    if act.routing_logits is None:
        raise ValueError(
            f"{runner}: routing_input_mode=FromLogits requires routing_logits."
        )
    if act.topk_ids is not None or act.topk_weights is not None:
        raise ValueError(
            f"{runner}: FromLogits computes topk_ids/topk_weights in-kernel; "
            "leave them None."
        )
    _validate_pack_devices(act, runner)
    logits = act.routing_logits
    if logits.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(
            f"{runner}: routing_logits must be float32 or bfloat16, got {logits.dtype}."
        )
    if tuple(logits.shape) != (num_tokens, num_experts):
        raise ValueError(
            f"{runner}: routing_logits shape {tuple(logits.shape)} != "
            f"({num_tokens}, {num_experts}) (num_tokens, num_experts) — "
            "routing scores are over the GLOBAL expert set."
        )
    if not logits.is_contiguous():
        raise ValueError(f"{runner}: routing_logits must be contiguous.")
    if act.routing_bias is not None:
        if act.routing_bias.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                f"{runner}: routing_bias must be bfloat16 or float32, "
                f"got {act.routing_bias.dtype}."
            )
        if tuple(act.routing_bias.shape) != (num_experts,):
            raise ValueError(
                f"{runner}: routing_bias shape {tuple(act.routing_bias.shape)} "
                f"!= ({num_experts},) (num_experts,)."
            )
        if not act.routing_bias.is_contiguous():
            raise ValueError(f"{runner}: routing_bias must be contiguous.")


def _validate_optional_gemm1_activation_params(
    view: dict,
    num_expert_rows: int,
    device: torch.device,
    runner: str,
) -> None:
    """Runner-boundary validation for the optional SwiGLU OA weight-side params.

    ``gemm1_alpha`` / ``gemm1_beta`` / ``gemm1_clamp_limit`` are independent: any
    subset may be absent, and absent means the neutral value (alpha=1, beta=0, no
    clamp).  The launcher re-checks all of this, but failing here names the runner
    and the offending key instead of surfacing a bare TVM-FFI ICHECK.
    """
    for key in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"):
        tensor = view.get(key)
        if tensor is None:
            continue
        if tensor.device != device:
            raise ValueError(
                f"{runner}: {key} is on {tensor.device}, expected {device}."
            )
        if tensor.dtype != torch.float32:
            raise TypeError(f"{runner}: {key} must be float32, got {tensor.dtype}.")
        if tuple(tensor.shape) != (num_expert_rows,):
            raise ValueError(
                f"{runner}: {key} shape {tuple(tensor.shape)} "
                f"!= expected ({num_expert_rows},)."
            )
        if not tensor.is_contiguous():
            raise ValueError(f"{runner}: {key} must be contiguous.")


def _cute_dsl_activation_kwargs(activation: ActivationConfig) -> dict[str, Any]:
    """Translate typed activation values to the existing CuTe-DSL scalar ABI."""
    if isinstance(activation, SwiGLU):
        return {
            "activation_type": int(activation.type),
            "swiglu_alpha": activation.alpha,
            "swiglu_beta": activation.beta,
            "swiglu_limit": activation.limit,
        }
    if isinstance(activation, SiTU):
        return {
            # CuTeDSL encodes SiTU as SwiGLU with a non-null situ_beta.
            "activation_type": int(ActivationType.Swiglu),
            "situ_beta": activation.gate_scale,
            # None means an unclamped linear branch.
            "situ_linear_beta": activation.linear_scale,
        }
    return {"activation_type": int(activation.type)}


def _validate_prepared_activation_params(
    view: dict[str, Optional[torch.Tensor]],
    activation: ActivationConfig,
    runner: str,
) -> None:
    """Validate activation scalars in a backend-prepared weight view."""
    required: tuple[str, ...] = ()
    if isinstance(activation, SwiGLU):
        # Omitted fields use neutral launcher defaults, so require only values
        # that differ from the typed default.
        default = SwiGLU()
        if activation.alpha != default.alpha:
            required += ("gemm1_alpha",)
        if activation.beta != default.beta:
            required += ("gemm1_beta",)
        if activation.limit != default.limit:
            required += ("gemm1_clamp_limit",)
    elif isinstance(activation, SwiGLUStep):
        if view.get("gemm1_alpha") is not None or view.get("gemm1_beta") is not None:
            raise ValueError(f"{runner}: SwiGLUStep consumes gemm1_clamp_limit only.")
        if activation.limit != SwiGLUStep().limit:
            required = ("gemm1_clamp_limit",)
    elif isinstance(activation, SiTU):
        # TRTLLM reuses gemm1_alpha/beta, whose null SiTU defaults are 1/1
        # rather than the typed 4/25. Require explicit tensors even at default.
        # linear_scale=None is rejected earlier because this ABI cannot encode it.
        required = ("gemm1_alpha",)
        if activation.linear_scale is not None:
            required += ("gemm1_beta",)
        if activation.clamp_limit is not None:
            required += ("gemm1_clamp_limit",)
    elif not activation.is_gated:
        # Non-gated kernels ignore these tensors; reject them rather than
        # silently accepting ineffective overrides. Whether a *gated*
        # activation accepts them is per-backend (FP4 GeGLU does, FP8 block and
        # BF16 restrict to Swiglu), so that stays a runner-level decision.
        supplied = [
            name
            for name in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")
            if view.get(name) is not None
        ]
        if supplied:
            raise ValueError(
                f"{runner}: {type(activation).__name__} does not consume "
                f"{supplied}; these per-expert overrides apply to gated "
                "activations only and would be ignored."
            )
    # None is equivalent to an absent launcher tensor.
    missing = [name for name in required if view.get(name) is None]
    if missing:
        raise ValueError(
            f"{runner}: prepared weights are missing activation parameters {missing}; "
            "prepare the backend view with the same typed activation or provide "
            "explicit per-expert overrides."
        )


@functools.lru_cache(maxsize=None)
def _cutlass_activation_required_keys(activation: ActivationConfig) -> frozenset[str]:
    """Return non-null CUTLASS scalar keys required by ``activation``."""
    # A zero-expert probe keeps this in sync with the materializer without
    # depending on expert count or device.
    probe = _cutlass_activation_params(activation, 0, torch.device("cpu"))
    return frozenset(name for name, value in probe.items() if value is not None)


def _cutlass_activation_params(
    activation: ActivationConfig,
    num_experts: int,
    device: torch.device,
) -> dict[str, torch.Tensor | None]:
    """Materialize CUTLASS's optional per-expert activation tensors."""
    params: dict[str, torch.Tensor | None] = {
        "swiglu_alpha": None,
        "swiglu_beta": None,
        "swiglu_limit": None,
        "situ_beta": None,
        "situ_linear_beta": None,
    }
    if isinstance(activation, SiTU):
        if activation.linear_scale is None:
            # Normal runner lifecycle rejects this in check_support; keep
            # direct helper calls explicit as well.
            raise NotImplementedError(
                "CUTLASS cannot express SiTU(linear_scale=None); its ABI "
                "has no unclamped linear-branch encoding."
            )
        # CUTLASS native defaults match SiTU(), so only custom values need tensors.
        if activation != SiTU():
            params["situ_beta"] = torch.full(
                (num_experts,),
                activation.gate_scale,
                dtype=torch.float32,
                device=device,
            )
            params["situ_linear_beta"] = torch.full(
                (num_experts,),
                activation.linear_scale,
                dtype=torch.float32,
                device=device,
            )
        return params
    if isinstance(activation, SwiGLU) and activation != SwiGLU():
        params = {
            "swiglu_alpha": torch.full(
                (num_experts,), activation.alpha, dtype=torch.float32, device=device
            ),
            "swiglu_beta": torch.full(
                (num_experts,), activation.beta, dtype=torch.float32, device=device
            ),
            "swiglu_limit": torch.full(
                (num_experts,), activation.limit, dtype=torch.float32, device=device
            ),
        }
    elif isinstance(activation, SwiGLUStep):
        params["swiglu_limit"] = torch.full(
            (num_experts,), activation.limit, dtype=torch.float32, device=device
        )
    elif isinstance(activation, PowLU):
        # PowLUAdaptor reads ``m`` from the generic swiglu_alpha slot and the
        # clamp from swiglu_limit (see cutlass_fused_moe_kernels.cuh). Its
        # compile-time default matches PowLU()'s, so a default ``m`` needs no
        # tensor; an absent limit leaves the branches unclamped.
        if activation.m != PowLU().m:
            params["swiglu_alpha"] = torch.full(
                (num_experts,), activation.m, dtype=torch.float32, device=device
            )
        if activation.limit is not None:
            params["swiglu_limit"] = torch.full(
                (num_experts,), activation.limit, dtype=torch.float32, device=device
            )
    return params


class MoERunner(TunableRunner):
    """Unified MoE runner lifecycle: validate, build once, then execute.

    Concrete runners implement ``_check_support()`` and ``_build()``. Keeping
    the public methods here ensures a failed support check cannot authorize a
    build and execution cannot silently initialize backend resources.

    Preserve the exact object returned by ``pack_inputs()`` until ``forward()``:
    a runner may attach per-call tuning and launch metadata to a ``list``
    subclass. Direct ``forward(packed_inputs)`` recovers that metadata from the
    object. Callers invoking ``AutoTuner.choose_one()`` directly must pass
    ``tuning_config_for(packed_inputs)`` and
    ``**launch_kwargs_for(packed_inputs)`` because profiling synthesizes plain
    tensor lists without the attached Python attributes.
    """

    backend_key: ClassVar[str] = ""
    weight_view_aliases: ClassVar[tuple[str, ...]] = ()
    supported_routing_modes: tuple[RoutingInputMode, ...] = ()
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = ()
    supported_output_formats: ClassVar[tuple[QuantFormat, ...]] = (QuantFormat.BF16,)
    # Default to no activations; each concrete runner must declare its support.
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = ()
    supported_activation_classes_by_quant: ClassVar[
        dict[tuple[QuantFormat, QuantFormat], tuple[type[ActivationConfig], ...]]
    ] = {}
    # Set to True only after S is wired through validation and launch.
    supports_fused_shared_experts: ClassVar[bool] = False
    # Whether the kernel consumes ``MoEActivationPack.per_token_scale``. Runners
    # that leave this False reject ``QuantConfig(per_token_scale=True)`` and a
    # non-None pack scale instead of silently dropping them.
    supports_per_token_scale: ClassVar[bool] = False
    # Cleared by backends whose kernels cannot map global expert ids onto a
    # local shard (local_expert_offset / local_num_experts != num_experts).
    supports_expert_parallelism: ClassVar[bool] = True
    # Set to True only by runners that thread QuantConfig.nvfp4_4over6 into
    # their activation quantizer instead of letting it read the environment.
    supports_nvfp4_4over6: ClassVar[bool] = False
    # Set to True only by a backend whose ``accepts`` admits exactly the calls
    # where it was measured faster than every other backend, such as a backend
    # of kernels specialized for one served configuration. Outside
    # ``flashinfer.autotune(True)``, ``MoELayer`` then takes it, when it
    # accepts a call, without timing it against the other eligible backends;
    # under autotune it is timed like any candidate.
    prefer_when_accepted: ClassVar[bool] = False
    # Cleared by backends whose kernels allocate no fixed-capacity
    # token-ceiling workspace and can run with
    # ``ExecutionConfig(tune_max_num_tokens=None)``.
    requires_max_tokens_ceiling: ClassVar[bool] = True

    config: MoEConfig

    def __init__(self) -> None:
        self._support_checked = False
        self._built = False

    def tuning_config_for(self, inputs: List[torch.Tensor]) -> TuningConfig:
        """Return the tuning config paired with ``inputs`` when one is present."""
        packed_config = getattr(inputs, "tuning_config", None)
        if packed_config is not None:
            return packed_config
        runner_config = getattr(self, "tuning_config", None)
        if runner_config is None:
            raise RuntimeError(
                f"{type(self).__name__}: pack_inputs must return a per-call "
                "tuning config or the runner must initialize tuning_config."
            )
        return runner_config

    def launch_state_for(self, inputs: List[torch.Tensor]) -> Any:
        """Return immutable per-call launch metadata paired with ``inputs``."""
        return getattr(inputs, "launch_state", None)

    def launch_kwargs_for(self, inputs: List[torch.Tensor]) -> dict[str, Any]:
        """Return only the launch kwargs required by this packed call."""
        launch_state = self.launch_state_for(inputs)
        return {"launch_state": launch_state} if launch_state is not None else {}

    @classmethod
    def supports_quant(cls, quant: QuantConfig) -> bool:
        """Return whether this runner can execute ``quant``'s three format axes."""
        return (
            quant.pair in cls.supported_quant_variants
            and quant.output in cls.supported_output_formats
        )

    def check_support(self) -> None:
        self._support_checked = False
        self._check_support()
        self._support_checked = True

    def accepts(self, act: MoEActivationPack, weights: MoEWeightPack) -> bool:
        """Select candidates with prepared weights and supported input geometry."""
        if self.backend_key not in weights.native_views and not any(
            key in weights.native_views for key in self.weight_view_aliases
        ):
            return False
        return self._accepts_shape(act)

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        """Check cheap input-dependent limits before packing and kernel preparation."""
        return True

    def _check_support(self) -> None:
        """Raise if the initialized runner cannot execute its configuration."""
        quant = self.config.quant
        pair = quant.pair
        if pair not in self.supported_quant_variants:
            raise NotImplementedError(
                f"{type(self).__name__} does not support weight={quant.weight.name}, "
                f"activation={quant.activation.name}."
            )
        if quant.output not in self.supported_output_formats:
            names = ", ".join(fmt.name for fmt in self.supported_output_formats)
            raise NotImplementedError(
                f"{type(self).__name__} does not support output={quant.output.name}; "
                f"supported outputs are {names}."
            )
        if self.supported_activation_classes_by_quant:
            # Strict lookup: a runner that declares per-quant capabilities must
            # declare them for every MMA pair it accepts. Falling back to the
            # permissive class default would silently admit every activation on
            # a newly added pair.
            try:
                supported_activations = self.supported_activation_classes_by_quant[pair]
            except KeyError:
                raise NotImplementedError(
                    f"{type(self).__name__} declares per-quantization activation "
                    f"support but has no entry for weight={quant.weight.name}, "
                    f"activation={quant.activation.name}; "
                    "add one to supported_activation_classes_by_quant."
                ) from None
        else:
            supported_activations = self.supported_activation_classes
        if not supported_activations:
            raise NotImplementedError(
                f"{type(self).__name__} declares no supported activation classes."
            )
        if not isinstance(self.config.activation, supported_activations):
            names = ", ".join(cls.__name__ for cls in supported_activations)
            raise NotImplementedError(
                f"{type(self).__name__} does not support "
                f"{type(self.config.activation).__name__} for weight="
                f"{quant.weight.name}, activation={quant.activation.name}; "
                f"supported activations are {names}."
            )
        self._assert_shared_experts_supported()
        self._assert_expert_parallelism_supported()
        self._assert_nvfp4_4over6_supported()
        self._assert_per_token_scale_supported()
        self._assert_max_tokens_ceiling_supported()
        self._check_activation_parameters()

    def _check_activation_parameters(self) -> None:
        """Reject typed scalar values a backend would otherwise silently drop."""

    def _assert_shared_experts_supported(self) -> None:
        """Reject S > 0 for backends that have not opted in."""
        s = self.config.experts.num_fused_shared_experts
        if s > 0 and not self.supports_fused_shared_experts:
            raise NotImplementedError(
                f"{type(self).__name__} does not support fused shared experts "
                f"(num_fused_shared_experts={s})."
            )

    def _assert_nvfp4_4over6_supported(self) -> None:
        """Reject an explicit 4over6 recipe on a backend that has not opted in.

        Only an unset field may pass silently: a pinned recipe the backend
        would ignore is the failure the field exists to prevent.
        """
        setting = self.config.quant.nvfp4_4over6
        if setting is _UNSET or self.supports_nvfp4_4over6:
            return
        raise NotImplementedError(
            f"{type(self).__name__} cannot honor an explicit "
            f"QuantConfig.nvfp4_4over6={setting!r}: its activation quantizer "
            "reads the FLASHINFER_NVFP4_4OVER6* environment variables "
            "directly. Leave the field unset to use them, or "
            "select a backend that implements it."
        )

    def _assert_per_token_scale_supported(self) -> None:
        """Reject a declared per-token scale the kernel would ignore."""
        if self.config.quant.per_token_scale and not self.supports_per_token_scale:
            raise NotImplementedError(
                f"{type(self).__name__} does not support per_token_scale=True."
            )

    def _assert_max_tokens_ceiling_supported(self) -> None:
        """Reject ``tune_max_num_tokens=None`` on backends that need a ceiling."""
        if (
            self.config.execution.tune_max_num_tokens is None
            and self.requires_max_tokens_ceiling
        ):
            raise ValueError(
                f"{type(self).__name__} requires ExecutionConfig.tune_max_num_tokens "
                "to be a positive int, got None."
            )

    def _validate_pack_contract(self, act: MoEActivationPack) -> None:
        """Reject a pack this runner cannot execute; call first in ``pack_inputs``.

        ``MoELayer`` already filters runners by routing mode, so this guards
        the direct-runner path. The per-token check is here rather than in
        ``check_support`` because it is a per-call tensor: a pack scale is
        accepted only when the runner was built with
        ``QuantConfig(per_token_scale=True)``, since the TRT-LLM and Prims-TS
        launchers switch kernels on the tensor's presence while tactics were
        enumerated for the configured mode.
        """
        if act.routing_input_mode not in self.supported_routing_modes:
            names = ", ".join(mode.name for mode in self.supported_routing_modes)
            raise NotImplementedError(
                f"{type(self).__name__} does not support "
                f"routing_input_mode={act.routing_input_mode!r}; supported: {names}."
            )
        if act.per_token_scale is not None and not self.config.quant.per_token_scale:
            raise ValueError(
                f"{type(self).__name__} was configured without "
                "QuantConfig(per_token_scale=True) and does not consume "
                "MoEActivationPack.per_token_scale."
            )

    def _assert_expert_parallelism_supported(self) -> None:
        """Reject EP shards for backends that cannot compute a local expert subset."""
        if self.supports_expert_parallelism:
            return
        experts = self.config.experts
        local_num_experts = experts.local_num_experts or self.config.routing.num_experts
        if experts.local_expert_offset != 0 or (
            local_num_experts != self.config.routing.num_experts
        ):
            raise NotImplementedError(
                f"{type(self).__name__} does not support expert parallelism "
                f"(local_expert_offset={experts.local_expert_offset}, "
                f"local_num_experts={local_num_experts} of "
                f"{self.config.routing.num_experts})."
            )

    def build(self) -> None:
        if getattr(self, "_built", False):
            return
        if not getattr(self, "_support_checked", False):
            raise RuntimeError(
                f"{type(self).__name__}.check_support() must succeed before build()."
            )
        self._build()
        self._built = True

    def _build(self) -> None:
        """Prepare shape-independent resources for a supported runner."""

    def _require_built(self) -> None:
        if not getattr(self, "_built", False):
            raise RuntimeError(
                f"{type(self).__name__}.build() must be called before execution."
            )

    @functools.cached_property
    def _nvfp4_4over6_key(self) -> str:
        """The *resolved* 4over6 recipe as a cache-key token.

        Resolved, because ``ProfilingCacheKey.file_key`` stringifies the extras:
        an unset field would key identically in two processes with opposite
        ``FLASHINFER_NVFP4_4OVER6`` settings. Cached because ``__hash__`` runs
        on every autotuner lookup; flipping the environment mid-process does
        not re-key. ``"n/a"`` for non-NVFP4 activations, so the environment
        does not leak into BF16 / FP8 tactic keys.
        """
        if self.config.quant.activation is not QuantFormat.NVFP4:
            return "n/a"
        return nvfp4_4over6_cache_key(
            resolve_nvfp4_4over6(self.config.quant.nvfp4_4over6)
        )

    # Persisted key (no runner_hash), so rank-invariant; __hash__ adds the EP offset.
    def _cache_key_extras(self) -> tuple:
        """Return stable tactic inputs absent from profiled tensor shapes."""
        routing = self.config.routing
        experts = self.config.experts
        local_num_experts = (
            experts.local_num_experts
            if experts.local_num_experts is not None
            else routing.num_experts
        )
        return (
            self.backend_key,
            # The persistent key uses str(), so prefer stable scalar values.
            self.config.quant.weight.name,
            self.config.quant.activation.name,
            self.config.quant.output.name,
            int(routing.top_k),
            int(routing.num_experts),
            int(local_num_experts),
            int(experts.intermediate_size),
            # S changes tactic enumeration but not profiled tensor shapes.
            int(experts.num_fused_shared_experts),
            int(self.config.activation.type),
            repr(self.config.activation),
            bool(self.config.finalize.do_finalize),
            # Routing shape affects expert-token distribution and tactic ranking.
            int(routing.method),
            routing.n_group,
            routing.topk_group,
            # Declared quant flags are keyed before runners begin consuming them.
            self.config.quant.per_token_scale,
            self.config.quant.swizzled_scale_factors,
            # The 4over6 recipe changes the values a tactic is timed on and
            # nothing else in this tuple reflects it.
            self._nvfp4_4over6_key,
        )

    def __hash__(self) -> int:
        # In-memory only: EP ranks must share persisted entries (#6082).
        return hash(
            (self._cache_key_extras(), int(self.config.experts.local_expert_offset))
        )

    def _input_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        """Optional tactic-pool identity, stable for packed and profiling inputs."""
        return ()

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        # Keep the runner hash configuration-only. Backends with input-specific
        # tactic pools can additionally distinguish their persisted tuning keys.
        return self._cache_key_extras() + self._input_cache_key_extras(inputs)


# ---------------------------------------------------------------------------
# Cake exact-SM100/SM103 NVFP4 warp-decode runner
# ---------------------------------------------------------------------------


# Module-load failures of the default Cake warp-decode entry, by SM architecture.
_DEFAULT_CAKE_LOAD_ERRORS: dict[int, Exception] = {}


class CakeWarpDecodeRunner(MoERunner):
    """Exact-SM100/SM103 Cake runner for calibrated NVFP4 decode geometries.

    The runner consumes the physical tensor view produced by
    :class:`TrtllmFp4Config`: packed E2M1 weights and activations, E4M3 block
    scales, and per-expert FP32 epilogue scales. Default SwiGLU geometries fix
    ``alpha=1`` and ``beta=0``. Parameterized SwiGLU and SiTU use an extended
    launch entry point that consumes the prepared per-expert activation tensors.
    Activation is identified by the exact geometry.
    The SM100 H4096/I2048/E256/top-k6 route keeps its dedicated clamped
    entry and raw-accumulator parameter units. Its weights require matched
    NVFP4 shuffled MajorK data and R128c4 E4M3 block scales, not merely an
    FP4 dtype label; checkpoint conversion precedes weight-pack preparation.
    """

    backend_key = "cake"
    supported_routing_modes = (RoutingInputMode.UnpackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
    supported_activation_classes = (SwiGLU, SiLU, SiTU)
    supports_expert_parallelism = False

    _SUPPORTED_CONFIGURATIONS: ClassVar[
        set[tuple[ActivationConfig, int, int, int, int]]
    ] = {
        # activation, hidden_size, intermediate_size, num_experts, top_k
        (SwiGLU(), 2048, 512, 512, 10),
        (SwiGLU(), 2048, 1536, 60, 4),
        (SwiGLU(), 2560, 768, 384, 4),
        (SiLU(), 6144, 1536, 192, 4),
        (SwiGLU(limit=10.0), 4096, 2048, 256, 6),
        (SwiGLU(), 2048, 768, 128, 8),
        (SwiGLU(), 4096, 1536, 128, 8),
        (SwiGLU(), 2048, 512, 256, 8),
        (SwiGLU(), 4096, 1024, 512, 10),
        (SwiGLU(), 3072, 1536, 256, 8),
        (SwiGLU(alpha=1.702, beta=1.0, limit=7.0), 6144, 3072, 128, 4),
        (SiTU(gate_scale=4.0, linear_scale=25.0), 3584, 3072, 896, 16),
        # Sharded per-partition slices (tensor-parallel expert shards).
        (SwiGLU(), 4096, 512, 512, 10),
        (SwiGLU(), 4096, 256, 512, 10),
        (SwiGLU(), 3072, 768, 256, 8),
        (SwiGLU(), 3072, 384, 256, 8),
    }
    _REQUIRED_WEIGHT_KEYS: ClassVar[tuple[str, ...]] = (
        "gemm1_weights",
        "gemm1_weights_scale",
        "gemm2_weights",
        "gemm2_weights_scale",
        "output1_scale_scalar",
        "output1_scale_gate_scalar",
        "output2_scale_scalar",
    )
    _GATED_WEIGHT_KEYS: ClassVar[tuple[str, ...]] = ("gemm1_alpha",)
    _ACTIVATION_PARAMETER_KEYS: ClassVar[dict[ActivationConfig, tuple[str, ...]]] = {
        SwiGLU(limit=10.0): ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"),
        SwiGLU(alpha=1.702, beta=1.0, limit=7.0): (
            "gemm1_alpha",
            "gemm1_beta",
            "gemm1_clamp_limit",
        ),
        SiTU(gate_scale=4.0, linear_scale=25.0): ("gemm1_alpha", "gemm1_beta"),
    }
    _MAX_STREAM_WORKSPACES: ClassVar[int] = 64

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..utils import get_compute_capability

        self.config = config
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"CakeWarpDecodeRunner requires CUDA, got {device}.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        major, minor = get_compute_capability(self.device)
        self._device_arch = major * 10 + minor
        self._module: Any = None
        # The default entry's first-use load failure; the entry then stays out.
        self._load_error: Exception | None = None
        self._workspace_cache: OrderedDict[
            tuple[int, tuple[int, int, int, int, int]],
            tuple[Any, torch.Tensor],
        ] = OrderedDict()
        self._prepared_workspaces: dict[
            tuple[int, int, tuple[int, int, int, int, int]],
            tuple[torch.Tensor, int],
        ] = {}
        self._workspace_receipt_finalizers: dict[
            tuple[int, int, tuple[int, int, int, int, int]], weakref.finalize
        ] = {}
        self._workspace_stream_claims: dict[
            tuple[int, int, tuple[int, int, int, int, int]],
            tuple[torch.Tensor, int],
        ] = {}
        # There is exactly one adaptive schedule. Exact runtime shapes are
        # profiled as-is, so the autotuner never synthesizes invalid expert ids.
        self.tuning_config = TuningConfig(use_cuda_graph=True)

    def _uses_clamped_swiglu(self) -> bool:
        return self.config.activation == SwiGLU(limit=10.0)

    def _is_default_candidate(self) -> bool:
        """Whether this runner serves the default backend list's Cake entry."""
        return any(
            isinstance(candidate, CakeWarpDecodeConfig) and candidate.default_candidate
            for candidate in self.config.backend
        )

    def _check_support(self) -> None:
        super()._check_support()
        default_candidate = self._is_default_candidate()
        if default_candidate:
            from ..api_logging import cake_auto_candidates_enabled

            # Read when MoELayer builds its runners: layers built while the
            # switch is set have no automatic Cake candidate.
            if not cake_auto_candidates_enabled():
                raise NotImplementedError(
                    "Automatic Cake candidates are disabled by "
                    "FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1."
                )
        if self._device_arch not in (100, 103):
            raise NotImplementedError(
                "CakeWarpDecodeRunner requires exact SM100 or SM103, "
                f"got SM{self._device_arch}."
            )
        if self._uses_clamped_swiglu() and self._device_arch != 100:
            raise NotImplementedError("Clamped E256 warp decode requires exact SM100.")
        if not self.config.finalize.do_finalize:
            raise NotImplementedError("CakeWarpDecodeRunner requires do_finalize=True.")
        enable_pdl = self.config.execution.enable_pdl
        if enable_pdl is None and default_candidate:
            # The default entry keeps ExecutionConfig's automatic PDL meaning.
            # An explicit Cake config still requires enable_pdl=True.
            from ..utils import device_support_pdl

            enable_pdl = device_support_pdl(self.device)
        if enable_pdl is not True:
            raise NotImplementedError(
                "CakeWarpDecodeRunner requires ExecutionConfig(enable_pdl=True)."
            )
        if self.config.quant.swizzled_scale_factors is True:
            raise NotImplementedError(
                "CakeWarpDecodeRunner requires the linear NVFP4 scale layout."
            )

        routing = self.config.routing
        experts = self.config.experts
        local_num_experts = (
            routing.num_experts
            if experts.local_num_experts is None
            else experts.local_num_experts
        )
        if experts.local_expert_offset != 0 or local_num_experts != routing.num_experts:
            raise NotImplementedError(
                "CakeWarpDecodeRunner requires local_expert_offset=0 and "
                "local_num_experts=num_experts."
            )
        configuration_without_hidden = (
            self.config.activation,
            experts.intermediate_size,
            local_num_experts,
            routing.top_k,
        )
        supported_without_hidden = {
            (activation, intermediate_size, num_experts, top_k)
            for activation, _, intermediate_size, num_experts, top_k in (
                self._SUPPORTED_CONFIGURATIONS
            )
        }
        if configuration_without_hidden not in supported_without_hidden:
            raise NotImplementedError(
                "CakeWarpDecodeRunner supports only default SwiGLU() with "
                "(intermediate_size, num_experts, top_k) = (512, 512, 10), "
                "(1536, 60, 4), (768, 384, 4), (768, 128, 8), "
                "(1536, 128, 8), (512, 256, 8), (1024, 512, 10), or "
                "(1536, 256, 8), and SiLU() with "
                "(1536, 192, 4), SwiGLU(alpha=1.702, beta=1.0, limit=7.0) "
                "with (3072, 128, 4), or SiTU(gate_scale=4.0, linear_scale=25.0) "
                "with (3072, 896, 16), or SwiGLU(limit=10.0) with "
                "(2048, 256, 6) on SM100; got "
                f"{configuration_without_hidden}."
            )

    def _build(self) -> None:
        if self._is_default_candidate():
            # Load on first use instead (see _require_built). A default-list
            # layer whose weight pack has no "cake" view then never compiles or
            # loads the Cake module.
            return
        self._module = self._load_module()

    def _require_built(self) -> None:
        super()._require_built()
        if self._module is None:
            self._module = self._load_module()

    def _load_module(self) -> Any:
        from ..jit.cake_fused_moe_warp_decode import (
            get_cake_fused_moe_warp_decode_module,
        )

        target: Literal["sm100a", "sm103a"]
        if self._device_arch == 100:
            target = "sm100a"
        elif self._device_arch == 103:
            target = "sm103a"
        else:
            raise RuntimeError(
                "CakeWarpDecodeRunner build requires exact SM100 or SM103, "
                f"got SM{self._device_arch}."
            )
        return get_cake_fused_moe_warp_decode_module(target, device=self.device)

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        if not self._is_default_candidate():
            # An explicit Cake config keeps reporting unsupported inputs from
            # pack_inputs.
            return super()._accepts_shape(act)
        # Repeat the cheap pack_inputs checks, so MoELayer skips the default
        # entry for inputs it cannot serve instead of failing the whole call.
        hidden_states = act.hidden_states_q
        hidden_states_scale = act.hidden_states_scale
        if (
            hidden_states.ndim != 2
            or hidden_states.dtype != torch.uint8
            or not hidden_states.is_contiguous()
            or not 1 <= hidden_states.shape[0] <= 32
        ):
            return False
        num_tokens = int(hidden_states.shape[0])
        hidden_size = int(hidden_states.shape[1]) * 2
        routing = self.config.routing
        intermediate_size = self.config.experts.intermediate_size
        configuration = (
            self.config.activation,
            hidden_size,
            intermediate_size,
            routing.num_experts,
            routing.top_k,
        )
        if configuration not in self._SUPPORTED_CONFIGURATIONS:
            return False
        if (
            hidden_states_scale is None
            or hidden_states_scale.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or tuple(hidden_states_scale.shape) != (num_tokens, hidden_size // 16)
            or not hidden_states_scale.is_contiguous()
            or act.topk_ids is None
            or act.topk_weights is None
            or act.topk_weights.dtype != torch.bfloat16
            or not act.topk_ids.is_contiguous()
            or not act.topk_weights.is_contiguous()
        ):
            return False
        # Group tuning requires every rank to tune the same runners, and this
        # entry's eligibility depends on the rank-local token count.
        if cake_group_tuning():
            return False
        geometry = (
            num_tokens,
            hidden_size,
            intermediate_size,
            routing.num_experts,
            routing.top_k,
        )
        # Stream workspaces are never evicted. Leave the default entry out
        # before that limit is reached instead of failing the call. One winner
        # selection can add two stream workspaces: the caller stream and the
        # timing warmup stream. A stream that already holds a workspace for
        # this geometry adds at most the warmup stream's, so it stays eligible
        # while one more workspace fits.
        cached = len(self._workspace_cache)
        if cached > self._MAX_STREAM_WORKSPACES - 2 and (
            cached >= self._MAX_STREAM_WORKSPACES
            or (self._stream_token(self._current_stream()), geometry)
            not in self._workspace_cache
        ):
            return False
        if self._is_current_stream_capturing() and not self._capture_ready(geometry):
            return False
        # The default entry loads its module on first use. A failed load leaves
        # the entry out, so another eligible runner serves the call.
        return self._module is not None or self._load_default_module()

    def _load_default_module(self) -> bool:
        """Load the default entry's module once; return whether it is loaded."""
        if getattr(self, "_load_error", None) is not None:
            return False
        # One failed load per architecture leaves every layer's default entry
        # out, so a model does not rebuild the failing module once per layer.
        failed = _DEFAULT_CAKE_LOAD_ERRORS.get(self._device_arch)
        if failed is not None:
            self._load_error = failed
            return False
        try:
            self._module = self._load_module()
        except Exception as error:  # noqa: BLE001 - any load failure leaves the entry out
            self._load_error = error
            _DEFAULT_CAKE_LOAD_ERRORS[self._device_arch] = error
            logger.warning(
                "The default Cake warp-decode MoE entry is left out: its module "
                "failed to load (%s: %s).",
                type(error).__name__,
                error,
            )
            return False
        return True

    def _capture_ready(self, geometry: tuple[int, int, int, int, int]) -> bool:
        """Whether pack_inputs can serve this geometry during CUDA Graph capture.

        Capture cannot allocate or prepare a workspace, so a prepared workspace
        for this exact geometry must exist from an eager call.
        """
        cached = self._workspace_cache.get(
            (self._stream_token(self._current_stream()), geometry)
        )
        candidates = (
            [cached]
            if cached is not None
            else [
                entry
                for cached_key, entry in self._workspace_cache.items()
                if cached_key[1] == geometry
            ]
        )
        for _, workspace in candidates:
            prepared = self._prepared_workspaces.get(
                self._workspace_identity(workspace, geometry)
            )
            if prepared is not None and prepared[0] is workspace:
                return True
        return False

    @staticmethod
    def _workspace_identity(
        workspace: torch.Tensor,
        geometry: tuple[int, int, int, int, int],
    ) -> tuple[int, int, tuple[int, int, int, int, int]]:
        return (workspace.data_ptr(), workspace.numel(), geometry)

    def _ensure_workspace_prepared(
        self,
        workspace: torch.Tensor,
        geometry: tuple[int, int, int, int, int],
        *,
        force: bool = False,
    ) -> int:
        identity = self._workspace_identity(workspace, geometry)
        prepared = self._prepared_workspaces.get(identity)
        if not force and prepared is not None and prepared[0] is workspace:
            return prepared[1]
        if self._is_current_stream_capturing():
            raise RuntimeError(
                "Cake warp decode workspace must be prepared before CUDA Graph "
                "capture; warm up this exact token/geometry shape first."
            )
        if prepared is not None:
            # Explicitly retire the previous generation before replacement.
            # This prevents repeated autotuner preparation from accumulating
            # dormant finalizers for receipts the binding has already revoked.
            finalizer = self._workspace_receipt_finalizers.pop(identity, None)
            if finalizer is not None and finalizer.alive:
                finalizer.detach()
            _retire_cake_workspace_receipt(self._module, prepared[0], prepared[1])
            self._prepared_workspaces.pop(identity, None)
            self._workspace_stream_claims.pop(identity, None)
        receipt = int(
            self._module.cake_fused_moe_warp_decode_prepare_workspace(
                workspace, *geometry
            )
        )
        if receipt <= 0:
            raise RuntimeError(
                "cake_fused_moe_warp_decode_prepare_workspace returned an "
                "invalid preparation receipt."
            )
        # Hold the tensor itself, not just its address. This prevents a stale
        # receipt from matching a later allocator reuse of the same address.
        self._prepared_workspaces[identity] = (workspace, receipt)
        self._workspace_stream_claims.pop(identity, None)
        finalizer = weakref.finalize(
            self,
            _finalize_cake_workspace_receipt,
            self._module,
            workspace,
            receipt,
        )
        finalizer.atexit = False
        self._workspace_receipt_finalizers[identity] = finalizer
        return receipt

    def _is_current_stream_capturing(self) -> bool:
        if self.device.type != "cuda":
            return False
        with torch.cuda.device(self.device):
            return torch.cuda.is_current_stream_capturing()

    def _current_stream(self) -> Any:
        if self.device.type != "cuda":
            return None
        with torch.cuda.device(self.device):
            return torch.cuda.current_stream(self.device)

    @staticmethod
    def _stream_token(stream: Any) -> int:
        return 0 if stream is None else int(stream.cuda_stream)

    def _cache_workspace_for_stream(
        self,
        stream: Any,
        geometry: tuple[int, int, int, int, int],
        workspace: torch.Tensor,
    ) -> None:
        key = (self._stream_token(stream), geometry)
        existing = self._workspace_cache.get(key)
        if existing is not None and existing[1] is not workspace:
            raise RuntimeError(
                "Cake warp decode already has a different workspace for this "
                "stream and geometry."
            )
        removable_keys = [
            cached_key
            for cached_key, (_, cached_workspace) in self._workspace_cache.items()
            if cached_workspace is workspace
        ]
        projected_size = len(self._workspace_cache) - len(removable_keys) + 1
        if projected_size > self._MAX_STREAM_WORKSPACES:
            raise RuntimeError(
                "Cake warp decode supports at most 64 cached stream workspaces; "
                "construct a new runner before using another stream."
            )
        for cached_key in removable_keys:
            self._workspace_cache.pop(cached_key)
        self._workspace_cache[key] = (stream, workspace)
        self._workspace_cache.move_to_end(key)

    def _allocate_workspace_for_stream(
        self,
        stream: Any,
        geometry: tuple[int, int, int, int, int],
        *,
        prepare: bool = True,
    ) -> torch.Tensor:
        if self._is_current_stream_capturing():
            raise RuntimeError(
                "Cake warp decode workspace must be allocated and prepared "
                "before CUDA Graph capture; warm up this exact token/geometry "
                "shape first."
            )
        if len(self._workspace_cache) >= self._MAX_STREAM_WORKSPACES:
            raise RuntimeError(
                "Cake warp decode supports at most 64 cached stream workspaces; "
                "construct a new runner before using another stream."
            )
        workspace_size = int(
            self._module.cake_fused_moe_warp_decode_workspace_size(*geometry)
        )
        if workspace_size <= 0:
            raise RuntimeError(
                "cake_fused_moe_warp_decode_workspace_size returned a "
                "non-positive size."
            )
        workspace = torch.empty(workspace_size, dtype=torch.uint8, device=self.device)
        if prepare:
            self._ensure_workspace_prepared(workspace, geometry)
        self._cache_workspace_for_stream(stream, geometry, workspace)
        return workspace

    def _prepared_workspace_for_capture(
        self,
        stream: Any,
        geometry: tuple[int, int, int, int, int],
    ) -> torch.Tensor:
        # pack_inputs runs before forward on every MoELayer call. During graph
        # capture it cannot allocate, so transfer the most recently used,
        # already-prepared workspace for this exact geometry to the capture
        # stream. forward records the stream claim. The caller must order uses
        # of shared scratch: captured calls do not wait on a prior submission.
        for cached_key, (_, workspace) in reversed(self._workspace_cache.items()):
            if cached_key[1] != geometry:
                continue
            identity = self._workspace_identity(workspace, geometry)
            prepared = self._prepared_workspaces.get(identity)
            if prepared is not None and prepared[0] is workspace:
                self._cache_workspace_for_stream(stream, geometry, workspace)
                return workspace
        raise RuntimeError(
            "Cake warp decode has no prepared workspace for this geometry "
            "during CUDA Graph capture; warm up this exact token/geometry "
            "shape first."
        )

    def _workspace_for_forward(
        self,
        packed_workspace: torch.Tensor,
        geometry: tuple[int, int, int, int, int],
        stream: Any,
        *,
        prepare_new: bool = True,
    ) -> torch.Tensor:
        stream_token = self._stream_token(stream)
        key = (stream_token, geometry)
        cached = self._workspace_cache.get(key)
        if cached is not None:
            self._workspace_cache.move_to_end(key)
            return cached[1]

        identity = self._workspace_identity(packed_workspace, geometry)
        prepared = self._prepared_workspaces.get(identity)
        claimed = self._workspace_stream_claims.get(identity)
        capturing = self._is_current_stream_capturing()
        if (
            prepared is not None
            and prepared[0] is packed_workspace
            and (
                capturing
                or claimed is None
                or (claimed[0] is packed_workspace and claimed[1] == stream_token)
            )
        ):
            # A framework may pack on its caller stream and perform the first
            # real launch on an internal side stream. Capture can transfer the
            # prepared workspace without allocation; the caller must order any
            # graph replay or eager call sharing it. Captured launches do not
            # insert a wait. Eager cross-stream calls allocate independently.
            self._cache_workspace_for_stream(stream, geometry, packed_workspace)
            return packed_workspace

        if capturing:
            raise RuntimeError(
                "Cake warp decode has no prepared workspace for the current "
                "CUDA stream during capture; warm up that stream first."
            )
        return self._allocate_workspace_for_stream(
            stream, geometry, prepare=prepare_new
        )

    @staticmethod
    def _geometry_from_inputs(
        inputs: List[torch.Tensor],
    ) -> tuple[int, int, int, int, int]:
        num_tokens = int(inputs[2].shape[0])
        hidden_size = int(inputs[2].shape[1]) * 2
        intermediate_size = int(inputs[8].shape[2]) * 2
        num_experts = int(inputs[6].shape[0])
        top_k = int(inputs[4].shape[1])
        return num_tokens, hidden_size, intermediate_size, num_experts, top_k

    @staticmethod
    def _require_tensor(
        tensor: torch.Tensor,
        *,
        name: str,
        dtype: torch.dtype,
        shape: tuple[int, ...],
        device: torch.device,
    ) -> None:
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}.")
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"{name} must have shape {shape}, got {tuple(tensor.shape)}."
            )
        if tensor.device != device:
            raise ValueError(f"{name} is on {tensor.device}, expected {device}.")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous.")

    @staticmethod
    def _require_e4m3_storage(
        tensor: torch.Tensor,
        *,
        name: str,
        shape: tuple[int, ...],
        device: torch.device,
    ) -> None:
        if tensor.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise TypeError(
                f"{name} must use uint8 or float8_e4m3fn byte storage, "
                f"got {tensor.dtype}."
            )
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"{name} must have shape {shape}, got {tuple(tensor.shape)}."
            )
        if tensor.device != device:
            raise ValueError(f"{name} is on {tensor.device}, expected {device}.")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous.")

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """Validate and flatten the exact warp-decode TVM-FFI input ABI."""
        self._require_built()
        self._validate_pack_contract(act)

        num_tokens = int(act.hidden_states_q.shape[0])
        if not 1 <= num_tokens <= 32:
            raise ValueError(
                "CakeWarpDecodeRunner requires 1 <= num_tokens <= 32, "
                f"got {num_tokens}."
            )
        if act.hidden_states_q.ndim != 2:
            raise ValueError(
                "hidden_states_q must be 2-D [num_tokens, hidden_size / 2]."
            )
        hidden_size = int(act.hidden_states_q.shape[1]) * 2
        routing = self.config.routing
        intermediate_size = self.config.experts.intermediate_size
        configuration = (
            self.config.activation,
            hidden_size,
            intermediate_size,
            routing.num_experts,
            routing.top_k,
        )
        if configuration not in self._SUPPORTED_CONFIGURATIONS:
            raise ValueError(
                "CakeWarpDecodeRunner supports only default SwiGLU() with "
                "(hidden_size, intermediate_size, num_experts, top_k) = "
                "(2048, 512, 512, 10), (2048, 1536, 60, 4), "
                "(2560, 768, 384, 4), (2048, 768, 128, 8), "
                "(4096, 1536, 128, 8), (2048, 512, 256, 8), "
                "(4096, 1024, 512, 10), or (3072, 1536, 256, 8), and SiLU() "
                "with (6144, 1536, 192, 4), "
                "SwiGLU(alpha=1.702, beta=1.0, limit=7.0) with (6144, 3072, 128, 4), "
                "or SiTU(gate_scale=4.0, linear_scale=25.0) "
                "with (3584, 3072, 896, 16), or SwiGLU(limit=10.0) with "
                "(4096, 2048, 256, 6) on SM100; got "
                f"{configuration}."
            )

        _validate_prerouted_inputs(
            act,
            num_tokens,
            routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.bfloat16,),
            require_contiguous=True,
        )
        # Expert ids outside [0, num_experts) are dropped inside the kernels;
        # the host never reads topk_ids, so capture and replay need no receipt.
        topk_ids, topk_weights = act.topk_ids, act.topk_weights
        device = act.hidden_states_q.device
        if device != self.device:
            raise ValueError(
                f"hidden_states_q is on {device}, expected runner device {self.device}."
            )
        self._require_tensor(
            act.hidden_states_q,
            name="hidden_states_q",
            dtype=torch.uint8,
            shape=(num_tokens, hidden_size // 2),
            device=device,
        )
        if act.hidden_states_scale is None:
            raise ValueError("CakeWarpDecodeRunner requires hidden_states_scale.")
        self._require_e4m3_storage(
            act.hidden_states_scale,
            name="hidden_states_scale",
            shape=(num_tokens, hidden_size // 16),
            device=device,
        )
        view = weights.get_view(self.backend_key)
        activation = self.config.activation
        if self._uses_clamped_swiglu() and self._device_arch != 100:
            raise NotImplementedError("Clamped E256 warp decode requires exact SM100.")
        activation_parameter_keys = self._ACTIVATION_PARAMETER_KEYS.get(activation, ())
        gated_weight_keys = (
            activation_parameter_keys or self._GATED_WEIGHT_KEYS
            if activation.is_gated
            else ()
        )
        required_weight_keys = self._REQUIRED_WEIGHT_KEYS + gated_weight_keys
        missing = [key for key in required_weight_keys if key not in view]
        if missing:
            raise KeyError(f"Cake warp decode weight view is missing {missing}.")
        if not activation.is_gated and "gemm1_alpha" in view:
            raise ValueError(
                "Cake warp decode standalone SiLU weights must not provide gemm1_alpha."
            )
        allowed = set(required_weight_keys)
        unexpected = sorted(
            key
            for key, value in view.items()
            if key not in allowed and value is not None
        )
        if unexpected:
            raise ValueError(
                "Cake warp decode does not accept bias, LoRA, custom activation, "
                f"or other extra weight fields: {unexpected}."
            )

        num_experts = routing.num_experts
        gemm1_rows = intermediate_size * (2 if activation.is_gated else 1)
        self._require_tensor(
            view["gemm1_weights"],
            name="gemm1_weights",
            dtype=torch.uint8,
            shape=(num_experts, gemm1_rows, hidden_size // 2),
            device=device,
        )
        self._require_e4m3_storage(
            view["gemm1_weights_scale"],
            name="gemm1_weights_scale",
            shape=(num_experts, gemm1_rows, hidden_size // 16),
            device=device,
        )
        for name in gated_weight_keys:
            self._require_tensor(
                view[name],
                name=name,
                dtype=torch.float32,
                shape=(num_experts,),
                device=device,
            )
        self._require_tensor(
            view["gemm2_weights"],
            name="gemm2_weights",
            dtype=torch.uint8,
            shape=(num_experts, hidden_size, intermediate_size // 2),
            device=device,
        )
        self._require_e4m3_storage(
            view["gemm2_weights_scale"],
            name="gemm2_weights_scale",
            shape=(num_experts, hidden_size, intermediate_size // 16),
            device=device,
        )
        for name in (
            "output1_scale_scalar",
            "output1_scale_gate_scalar",
            "output2_scale_scalar",
        ):
            self._require_tensor(
                view[name],
                name=name,
                dtype=torch.float32,
                shape=(num_experts,),
                device=device,
            )

        workspace_geometry = (
            num_tokens,
            hidden_size,
            intermediate_size,
            num_experts,
            routing.top_k,
        )
        stream = self._current_stream()
        workspace_key = (self._stream_token(stream), workspace_geometry)
        cached_workspace = self._workspace_cache.get(workspace_key)
        if cached_workspace is None:
            if self._is_current_stream_capturing():
                workspace = self._prepared_workspace_for_capture(
                    stream, workspace_geometry
                )
            else:
                workspace = self._allocate_workspace_for_stream(
                    stream, workspace_geometry
                )
        else:
            self._workspace_cache.move_to_end(workspace_key)
            workspace = cached_workspace[1]
            self._ensure_workspace_prepared(workspace, workspace_geometry)
        output = torch.empty(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
        )
        inputs = [
            output,
            workspace,
            act.hidden_states_q,
            act.hidden_states_scale,
            topk_ids,
            topk_weights,
            view["gemm1_weights"],
            view["gemm1_weights_scale"],
            view["gemm2_weights"],
            view["gemm2_weights_scale"],
            view["output1_scale_scalar"],
            view["output1_scale_gate_scalar"],
            view["output2_scale_scalar"],
        ]
        if activation_parameter_keys:
            inputs.extend(
                view.get(name)
                for name in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")
            )
        return inputs

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError("CakeWarpDecodeRunner supports only tactic -1.")
        parameterized = self.config.activation in self._ACTIVATION_PARAMETER_KEYS
        expected_inputs = 16 if parameterized else 13
        if len(inputs) != expected_inputs:
            raise ValueError(
                f"CakeWarpDecodeRunner expects {expected_inputs} flattened tensor inputs, "
                f"got {len(inputs)}."
            )
        geometry = self._geometry_from_inputs(inputs)
        stream = self._current_stream()
        workspace = self._workspace_for_forward(
            inputs[1], geometry, stream, prepare_new=not do_preparation
        )
        if do_preparation:
            self._ensure_workspace_prepared(workspace, geometry, force=True)
            return inputs[0]
        identity = self._workspace_identity(workspace, geometry)
        prepared = self._prepared_workspaces.get(identity)
        if prepared is None or prepared[0] is not workspace:
            raise RuntimeError(
                "Cake warp decode workspace is not prepared for this identity "
                "and shape; call pack_inputs outside the timed/capture region."
            )
        launch_inputs = inputs
        if workspace is not inputs[1]:
            launch_inputs = list(inputs)
            launch_inputs[1] = workspace
        # Record ownership conservatively before crossing the FFI boundary. If
        # the extension raises after claiming the workspace, the strong stream
        # reference must still survive for receipt cleanup.
        self._workspace_stream_claims[identity] = (
            workspace,
            self._stream_token(stream),
        )
        try:
            if self._uses_clamped_swiglu():
                self._module.cake_fused_moe_warp_decode_clamped_swiglu(
                    *launch_inputs, prepared[1], True
                )
            elif parameterized:
                self._module.cake_fused_moe_warp_decode_with_activation_params(
                    *launch_inputs, prepared[1], True
                )
            else:
                self._module.cake_fused_moe_warp_decode(
                    *launch_inputs, prepared[1], True
                )
        except Exception:
            finalizer = self._workspace_receipt_finalizers.pop(identity, None)
            if finalizer is not None and finalizer.alive:
                finalizer.detach()
            try:
                _retire_cake_workspace_receipt(self._module, workspace, prepared[1])
            except Exception:
                # Preserve the launch diagnostic. The strict retirement helper
                # has already retained unsafe storage in the quarantine.
                pass
            else:
                self._prepared_workspaces.pop(identity, None)
                self._workspace_stream_claims.pop(identity, None)
            raise
        return inputs[0]


def _mxfp8_swizzled_act_sf_numel(num_tokens: int, hidden_size: int) -> int:
    """Byte count of a 128x4-swizzled MXFP8 activation scale buffer."""
    return round_up(num_tokens, 128) * round_up(hidden_size // 32, 4)


def _infer_mxfp8_swizzled_act_sf_numel(shapes: list) -> int:
    """ConstraintSpec callback: ``input_sf`` numel from hidden_states ``[M, H]``."""
    return _mxfp8_swizzled_act_sf_numel(shapes[1][0], shapes[1][1])


def _require_cutlass_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
) -> None:
    if tensor.dtype is not dtype:
        raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}.")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} shape {tuple(tensor.shape)} != expected {shape}.")


# ---------------------------------------------------------------------------
# CUTLASS runners — dense BF16 and mixed-input W4A16
# ---------------------------------------------------------------------------


class _CutlassRunnerBase(MoERunner):
    """Shared launch, tuning, and workspace mechanics for CUTLASS MoE.

    Direct callers must invoke ``check_support()`` followed by ``build()``
    before ``pack_inputs()``, ``get_valid_tactics()``, or ``forward()``.
    ``MoELayer`` enforces this lifecycle when constructing its runners.

    A runner is a single-stream resource. Concurrent use or CUDA-graph replay
    on multiple streams requires one runner (or ``MoELayer``) per stream.
    """

    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    # Fail closed like MoERunner: every concrete CUTLASS runner declares its own
    # activations after proving the matching preparation geometry and numerical
    # coverage. A SwiGLU default would let a runner added later inherit support
    # it never validated instead of failing at check_support().
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = ()
    supports_expert_parallelism = False
    _supported_archs: ClassVar[tuple[int, ...]]
    _x_dtype: ClassVar[torch.dtype] = torch.bfloat16
    _weight_dtype: ClassVar[torch.dtype]
    _use_w4_group_scaling: ClassVar[bool] = False
    _use_deepseek_fp8_block_scale: ClassVar[bool] = False
    _use_mxfp8_act_scaling: ClassVar[bool] = False
    _use_packed_weights: ClassVar[bool] = False
    _use_wfp4afp8_humming: ClassVar[bool] = False
    # Pre-quantized activations arrive with a per-token block-scale tensor
    # ``hidden_states_scale`` of shape ``[M, H // _act_sf_vec_size]`` in the
    # TRTLLM linear layout. ``None`` means the pair carries no block scale.
    # MXFP8 pairs may instead opt into the flat CUTLASS swizzled 1-D buffer
    # with ``QuantConfig(swizzled_scale_factors=True)``.
    _act_sf_vec_size: ClassVar[int | None] = None
    # Logical hidden elements per storage column of ``hidden_states_q`` (2 for
    # packed NVFP4 uint8, 1 otherwise). Every hidden_size derivation from the
    # activation tensor must go through ``_hidden_size_of``.
    _act_elems_per_column: ClassVar[int] = 1
    _required_weight_keys: ClassVar[tuple[str, ...]]
    _expected_num_inputs: ClassVar[int]
    # Keep the best N tactics per GEMM stage, then return their Cartesian
    # product as compound candidates for the outer end-to-end autotuner. N=1
    # preserves the legacy independent-winner behavior.
    _num_top_tactics_per_stage: ClassVar[int] = 2
    _sm8x: Any = None  # set by check_support; replaces _inner

    def _check_support(self) -> None:
        super()._check_support()
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )
        activation = self.config.activation
        if isinstance(activation, SiTU):
            # The CUTLASS SiTU ABI carries situ_beta and situ_linear_beta only:
            # there is no unclamped-linear encoding and no clamp channel.
            if activation.linear_scale is None:
                raise NotImplementedError(
                    f"{type(self).__name__} cannot express "
                    "SiTU(linear_scale=None); the CUTLASS ABI has no unclamped "
                    "linear-branch encoding."
                )
            if activation.clamp_limit is not None:
                raise NotImplementedError(
                    f"{type(self).__name__} cannot express a SiTU clamp_limit; "
                    "the CUTLASS ABI exposes no clamp channel."
                )
        if self._device_arch not in self._supported_archs:
            raise RuntimeError(
                f"{type(self).__name__} does not support "
                f"SM{self._device_arch}; supported architectures are "
                f"{self._supported_archs}."
            )
        if self.config.quant.swizzled_scale_factors is True and self._linear_act_sf:
            # Only the MXFP8 runners have a swizzled input_sf path; silently
            # reading a swizzled pack as linear would corrupt the scales.
            raise NotImplementedError(
                f"{type(self).__name__} consumes only the linear activation "
                "block-scale layout; swizzled_scale_factors=True is supported "
                "by the CUTLASS MXFP8 runners only."
            )
        if self._use_deepseek_fp8_block_scale:
            from ..jit.cpp_ext import is_cuda_version_at_least

            if not is_cuda_version_at_least("12.8"):
                raise NotImplementedError(
                    "FP8 block scaling requires CUDA 12.8 or newer."
                )
        body = self._sm8x_body_class()
        if body is not None and self._device_arch in body._supported_archs:
            # Keep a built pipeline across repeated check_support calls.
            if type(self._sm8x) is not body:
                self._sm8x = body(self.config, self.device)
            self._sm8x.check_support()

    # ``grouped_gemm_runners_sm8x`` pipeline class for archs without CUTLASS kernels.
    _sm8x_body: ClassVar[Optional[str]] = None

    @classmethod
    def _sm8x_body_class(cls) -> Any:
        if cls._sm8x_body is None:
            return None
        from . import grouped_gemm_runners_sm8x

        return getattr(grouped_gemm_runners_sm8x, cls._sm8x_body)

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..utils import device_support_pdl, get_compute_capability

        self.config = config
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires CUDA, got {device}.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        major, minor = get_compute_capability(self.device)
        self._device_arch = major * 10 + minor

        enable_pdl = config.execution.enable_pdl
        if enable_pdl is None:
            enable_pdl = device_support_pdl(self.device)
        self._enable_pdl = enable_pdl
        self._use_fused_finalize = True
        self._inner: Any = None

        # pack_inputs replaces this with the current MoELayer token bucket.
        self.tuning_config = TuningConfig()
        # Retain geometrically sized buffers because captured CUDA graphs keep
        # their raw pointers. Deterministic capacities make a request shape
        # select the same pointer regardless of allocation history.
        # The SM8x pipeline (``_sm8x``) shares its stage buffers through these.
        self._workspace_cache: dict[tuple[int, int], Any] = {}
        self._workspace: Any = None
        self._workspace_num_tokens = 0
        self._workspace_hidden_size: int | None = None

    def _build(self) -> None:
        """Load the CUTLASS module and create the inner runner."""
        from .core import get_cutlass_fused_moe_module

        with torch.cuda.device(self.device):
            activation = self.config.activation
            num_experts = self.config.routing.num_experts
            self._activation_params = _cutlass_activation_params(
                activation, num_experts, self.device
            )
            self._config_activation_params = dict(self._activation_params)
            if self._sm8x is not None:
                self._sm8x.build()
                return
            module = get_cutlass_fused_moe_module(str(self._device_arch))
            self._inner = module.MoERunner(
                x_dtype=self._x_dtype,
                weight_dtype=self._weight_dtype,
                output_dtype=torch.bfloat16,
                top_k=self.config.routing.top_k,
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                cluster_size=1,
                cluster_rank=0,
                enable_alltoall=False,
                use_deepseek_fp8_block_scale=self._use_deepseek_fp8_block_scale,
                use_w4_group_scaling=self._use_w4_group_scaling,
                use_mxfp8_act_scaling=self._use_mxfp8_act_scaling,
                min_latency_mode=False,
                enable_pdl=self._enable_pdl,
                activation_type=self.config.activation.type,
                use_packed_weights=self._use_packed_weights,
                use_fused_finalize=self._use_fused_finalize,
                use_wfp4afp8_humming=self._use_wfp4afp8_humming,
            )

    def _resolve_activation_params(
        self, view: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | None]:
        """Apply optional per-expert weight-view overrides to typed scalars."""
        # Rebuild an incomplete cache, then retain its tensors so CUDA graphs
        # keep stable pointers across repeated packing.
        config_params = getattr(self, "_config_activation_params", None)
        required = _cutlass_activation_required_keys(self.config.activation)
        if config_params is None or any(
            config_params.get(name) is None for name in required
        ):
            config_params = _cutlass_activation_params(
                self.config.activation,
                self.config.routing.num_experts,
                self.device,
            )
            self._config_activation_params = config_params
        params = dict(config_params)
        activation = self.config.activation
        # SiTU carries its own native CUTLASS keys rather than the gemm1_*
        # spelling, so the accepted override names depend on the activation.
        # Reading only the gemm1_* set would drop a supplied situ_beta on the
        # floor while rejecting the gemm1_* names the caller does not have.
        if isinstance(activation, SiTU):
            aliases = {
                "situ_beta": "situ_beta",
                "situ_linear_beta": "situ_linear_beta",
            }
        else:
            aliases = {
                "gemm1_alpha": "swiglu_alpha",
                "gemm1_beta": "swiglu_beta",
                "gemm1_clamp_limit": "swiglu_limit",
            }
        present = [name for name in aliases if name in view]
        if isinstance(activation, SwiGLUStep):
            ignored = [name for name in ("gemm1_alpha", "gemm1_beta") if name in view]
            if ignored:
                raise ValueError(
                    f"{type(self).__name__}: SwiGLUStep does not consume "
                    f"per-expert overrides {ignored}; only gemm1_clamp_limit is valid."
                )
        # PowLU reads m from gemm1_alpha and its clamp from gemm1_clamp_limit;
        # gemm1_beta has no PowLU meaning.
        if isinstance(activation, PowLU) and "gemm1_beta" in view:
            raise ValueError(
                f"{type(self).__name__}: PowLU does not consume the per-expert "
                "override gemm1_beta; only gemm1_alpha (the exponent m) and "
                "gemm1_clamp_limit are valid."
            )
        if present and not isinstance(activation, (SwiGLU, SwiGLUStep, SiTU, PowLU)):
            raise ValueError(
                f"{type(self).__name__}: per-expert activation overrides {present} "
                f"are invalid for {type(activation).__name__}."
            )
        # An override spelled for a different activation is a mistake worth
        # naming, not something to ignore -- in either direction.
        foreign: tuple[str, ...]
        correct: str
        if isinstance(activation, SiTU):
            foreign, correct = (
                ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"),
                "situ_beta / situ_linear_beta",
            )
        else:
            foreign, correct = (
                ("situ_beta", "situ_linear_beta"),
                "gemm1_alpha / gemm1_beta / gemm1_clamp_limit",
            )
        supplied = [name for name in foreign if name in view]
        if supplied:
            raise ValueError(
                f"{type(self).__name__}: {type(activation).__name__} takes "
                f"per-expert overrides as {correct}, not {supplied}."
            )
        expected_shape = (self.config.routing.num_experts,)
        for source, destination in aliases.items():
            if source not in view:
                continue
            tensor = view[source]
            if tensor.dtype is not torch.float32:
                raise TypeError(f"{source} must use torch.float32, got {tensor.dtype}.")
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"{source} must have shape {expected_shape}, got {tuple(tensor.shape)}."
                )
            if tensor.device != self.device:
                raise ValueError(
                    f"{source} is on {tensor.device}, expected {self.device}."
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{source} must be contiguous.")
            params[destination] = tensor
        return params

    def _hidden_size_of(self, hidden_states: torch.Tensor) -> int:
        return hidden_states.shape[1] * self._act_elems_per_column

    @property
    def _act_sf_unit_byte(self) -> int:
        """Byte encoding of a unit block scale: E8M0 1.0 for MXFP8, E4M3 1.0
        otherwise. Autotune fills synthesized scale buffers with it."""
        return 127 if self._use_mxfp8_act_scaling else 0x38

    @property
    def _swizzled_act_sf(self) -> bool:
        """Activation block scale factor (flat ``input_sf``) is the CUTLASS
        128x4-swizzled 1-D buffer: MXFP8 with ``swizzled_scale_factors=True``."""
        return (
            self._use_mxfp8_act_scaling
            and self.config.quant.swizzled_scale_factors is True
        )

    @property
    def _linear_act_sf(self) -> bool:
        """Activation block scale factor (flat ``input_sf``) is the canonical
        row-major ``[M, H // vec]`` tensor: NVFP4 (E4M3, vec 16) always, MXFP8
        (E8M0, vec 32) unless swizzled. False for pairs without a block scale."""
        return self._act_sf_vec_size is not None and not self._swizzled_act_sf

    def _prepare_tuning_inputs(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Populate synthesized routing inputs with a valid balanced pattern."""
        num_tokens = inputs[1].shape[0]
        self._ensure_workspace(num_tokens, self._hidden_size_of(inputs[1]))
        top_k = self.config.routing.top_k
        num_experts = self.config.routing.num_experts
        token_offsets = torch.arange(
            num_tokens, dtype=torch.int32, device=inputs[2].device
        ).unsqueeze(1)
        slots = torch.arange(
            top_k, dtype=torch.int32, device=inputs[2].device
        ).unsqueeze(0)
        inputs[2].copy_((token_offsets * top_k + slots) % num_experts)
        inputs[3].fill_(1.0 / top_k)
        if self._swizzled_act_sf:
            hidden_states = inputs[1]
            inputs[-1] = torch.full(
                (
                    _mxfp8_swizzled_act_sf_numel(
                        hidden_states.shape[0], self._hidden_size_of(hidden_states)
                    ),
                ),
                self._act_sf_unit_byte,
                dtype=torch.uint8,
                device=hidden_states.device,
            )
        elif self._linear_act_sf:
            # Autotune buffers hold random bytes; time on unit scales, not NaN.
            inputs[-1].view(torch.uint8).fill_(self._act_sf_unit_byte)
        return inputs

    def get_valid_tactics(self, inputs: List[torch.Tensor], _profile: Any) -> List[Any]:
        self._require_built()
        self._validate_input_count(inputs)
        if self._sm8x is not None:
            return [(0, 0)]  # one kernel per GEMM stage
        # The two GEMMs have independent tactic spaces. Preserve the legacy
        # O(n1+n2) stage search, keep the best N tactics per stage, then let the
        # outer unified tuner profile only the N² compound pairs end-to-end.
        # FIXME: Prefer a first-class factorized/multi-stage autotuner API so
        # runners do not need to nest stage ranking inside get_valid_tactics().
        tuner = AutoTuner.get()
        profile_inputs = [inputs[1], inputs[4], None, inputs[5], None]
        stage_tuning_config = TuningConfig()
        num_top_tactics = self._num_top_tactics_per_stage
        try:
            self._inner.gemm_idx_for_tuning = 1
            gemm1_tactics = tuner.rank_tactics(
                f"moe_{self.backend_key}_sm{self._device_arch}_gemm1",
                [self._inner],
                stage_tuning_config,
                profile_inputs,
                k=num_top_tactics,
                gemm_idx=1,
            )
            self._inner.gemm_idx_for_tuning = 2
            gemm2_tactics = tuner.rank_tactics(
                f"moe_{self.backend_key}_sm{self._device_arch}_gemm2",
                [self._inner],
                stage_tuning_config,
                profile_inputs,
                k=num_top_tactics,
                gemm_idx=2,
            )
        finally:
            self._inner.gemm_idx_for_tuning = None
        pairs: List[Any] = [
            (int(gemm1), int(gemm2))
            for gemm1 in gemm1_tactics
            for gemm2 in gemm2_tactics
        ]
        return pairs if pairs else [-1]

    def _ensure_workspace(self, num_tokens: int, hidden_size: int) -> None:
        if self._sm8x is not None:
            self._workspace = self._sm8x._ensure_workspace(num_tokens, hidden_size)
            self._workspace_cache = self._sm8x._workspace_cache
            return
        max_num_tokens = self.config.execution.tune_max_num_tokens
        if num_tokens > max_num_tokens:
            raise ValueError(
                f"workspace num_tokens={num_tokens} exceeds tune_max_num_tokens="
                f"{max_num_tokens}."
            )
        if (
            self._workspace_hidden_size is not None
            and hidden_size != self._workspace_hidden_size
        ):
            raise ValueError(
                "CUTLASS runner hidden_size changed after workspace allocation: "
                f"{self._workspace_hidden_size} -> {hidden_size}."
            )

        capacity = min(next_positive_power_of_2(num_tokens), max_num_tokens)
        key = (capacity, hidden_size)
        workspace = self._workspace_cache.get(key)
        if workspace is not None:
            self._workspace = workspace
            self._workspace_num_tokens = capacity
            return
        from .core import cutlass_fused_moe_workspace_size

        size = cutlass_fused_moe_workspace_size(
            capacity,
            hidden_size,
            self.config.experts.intermediate_size,
            self.config.routing.num_experts,
            self.config.routing.top_k,
            x_dtype=self._x_dtype,
            weight_dtype=self._weight_dtype,
            output_dtype=torch.bfloat16,
            activation_type=self.config.activation.type,
            use_deepseek_fp8_block_scale=self._use_deepseek_fp8_block_scale,
            use_w4_group_scaling=self._use_w4_group_scaling,
            use_mxfp8_act_scaling=self._use_mxfp8_act_scaling,
            use_fused_finalize=self._use_fused_finalize,
            use_packed_weights=self._use_packed_weights,
            use_wfp4afp8_humming=self._use_wfp4afp8_humming,
            device=self.device,
        )
        workspace = torch.empty(size, dtype=torch.uint8, device=self.device)
        self._workspace_cache[key] = workspace
        self._workspace = workspace
        self._workspace_num_tokens = capacity
        self._workspace_hidden_size = hidden_size

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        hidden_states = act.hidden_states_q
        if hidden_states.ndim != 2 or hidden_states.dtype is not self._x_dtype:
            raise TypeError(
                f"{type(self).__name__} requires 2D {self._x_dtype} hidden_states_q, "
                f"got shape={tuple(hidden_states.shape)}, dtype={hidden_states.dtype}."
            )
        if hidden_states.device != self.device:
            raise ValueError(
                f"hidden_states_q is on {hidden_states.device}, expected {self.device}."
            )
        self._validate_activation_scale(act)

        num_tokens = hidden_states.shape[0]
        hidden_size = self._hidden_size_of(hidden_states)
        ceiling = self.config.execution.tune_max_num_tokens
        if num_tokens > ceiling:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds tune_max_num_tokens={ceiling}. "
                "Reconstruct the runner with a larger ceiling."
            )
        _validate_prerouted_inputs(
            act,
            num_tokens,
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32,),
            require_contiguous=True,
        )

        view = weights.get_view(self.backend_key)
        missing = [key for key in self._required_weight_keys if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        weight_inputs = self._pack_weight_inputs(view, hidden_size)
        scale_inputs = self._pack_activation_scale_inputs(act)
        self._activation_params = self._resolve_activation_params(view)

        # Token-dynamic dims are the packed prerouted buffers (output, hidden,
        # topk_ids, topk_weights) plus a linear ``[M, H // vec]`` block scale
        # when the pair carries one. Weight-view entries are static, even 0-dim
        # per-tensor scales; swizzled MXFP8 input_sf is a 1-D buffer resized by
        # ConstraintSpec.
        input_idxs: tuple[int, ...] = (0, 1, 2, 3)
        dim_idxs: tuple[int, ...] = (0, 0, 0, 0)
        if self._linear_act_sf:
            input_idxs += (4 + len(weight_inputs),)
            dim_idxs += (0,)

        bucket = map_to_hybrid_bucket(
            num_tokens, self.config.execution.tune_max_num_tokens
        )
        constraint_specs: tuple[ConstraintSpec, ...] = ()
        if self._swizzled_act_sf:
            constraint_specs = (
                ConstraintSpec(
                    4 + len(weight_inputs),
                    0,
                    _infer_mxfp8_swizzled_act_sf_numel,
                ),
            )
        self.tuning_config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=input_idxs,
                    dim_idx=dim_idxs,
                    gen_tuning_buckets=(bucket,),
                    map_to_tuning_buckets=make_hybrid_bucket_mapper(
                        self.config.execution.tune_max_num_tokens
                    ),
                ),
            ),
            constraint_specs=constraint_specs,
            use_cuda_graph=True,
            inputs_pre_hook=self._prepare_tuning_inputs,
        )
        self._ensure_workspace(bucket, hidden_size)
        output = torch.empty(
            (num_tokens, hidden_size),
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
        return [
            output,
            hidden_states,
            act.topk_ids,
            act.topk_weights,
            *weight_inputs,
            *scale_inputs,
        ]

    def _validate_activation_scale(self, act: MoEActivationPack) -> None:
        if self._linear_act_sf:
            scale = act.hidden_states_scale
            num_tokens = act.hidden_states_q.shape[0]
            hidden_size = self._hidden_size_of(act.hidden_states_q)
            expected_shape = (num_tokens, hidden_size // self._act_sf_vec_size)
            if (
                scale is None
                or scale.dtype not in (torch.float8_e4m3fn, torch.uint8)
                or tuple(scale.shape) != expected_shape
                or not scale.is_contiguous()
            ):
                got = (
                    None
                    if scale is None
                    else (scale.dtype, tuple(scale.shape), scale.is_contiguous())
                )
                raise ValueError(
                    f"{type(self).__name__} requires a contiguous E4M3 (or uint8) "
                    f"linear hidden_states_scale of shape {expected_shape}; got {got}."
                )
            return
        if self._swizzled_act_sf:
            scale = act.hidden_states_scale
            num_tokens = act.hidden_states_q.shape[0]
            hidden_size = self._hidden_size_of(act.hidden_states_q)
            expected = _mxfp8_swizzled_act_sf_numel(num_tokens, hidden_size)
            # ndim == 1 distinguishes the flat swizzled buffer from the
            # canonical 2-D [M, H // 32] pack, whose numel coincides whenever
            # M % 128 == 0 and (H // 32) % 4 == 0.
            if (
                scale is None
                or scale.ndim != 1
                or scale.dtype is not torch.uint8
                or scale.numel() != expected
                or not scale.is_contiguous()
            ):
                got = (
                    None
                    if scale is None
                    else (scale.dtype, tuple(scale.shape), scale.is_contiguous())
                )
                raise ValueError(
                    f"{type(self).__name__} with swizzled_scale_factors=True "
                    f"requires a contiguous 1-D uint8 swizzled input_sf with "
                    f"{expected} elements for M={num_tokens}, H={hidden_size}; "
                    f"got {got}."
                )
            return
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} activations do not use hidden_states_scale."
            )

    def _pack_activation_scale_inputs(
        self, act: MoEActivationPack
    ) -> List[torch.Tensor]:
        if self._act_sf_vec_size is not None:
            assert act.hidden_states_scale is not None
            scale = act.hidden_states_scale
            if self._swizzled_act_sf:
                scale = scale.reshape(-1)
            return [scale]
        return []

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        raise NotImplementedError

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return []

    def _input_sf(self, inputs: List[torch.Tensor]) -> torch.Tensor | None:
        if self._act_sf_vec_size is not None:
            return inputs[-1]
        return None

    def _validate_weight_storage(self, tensors: tuple[torch.Tensor, ...]) -> None:
        if any(t.device != self.device for t in tensors):
            raise ValueError("CUTLASS prepared weights must match the runner device.")
        if any(not t.is_contiguous() for t in tensors):
            raise ValueError("CUTLASS prepared weights must be contiguous.")

    def _validate_input_count(self, inputs: List[torch.Tensor]) -> None:
        if len(inputs) != self._expected_num_inputs:
            raise ValueError(
                f"{type(self).__name__} expects {self._expected_num_inputs} inputs, "
                f"got {len(inputs)}."
            )

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        self._validate_input_count(inputs)
        if self._sm8x is not None:
            # One pipeline, no tactics or preparation launch.
            if not do_preparation:
                self._sm8x.run(inputs, self._activation_params)
            return inputs[0]
        if self._workspace is None:
            raise RuntimeError("pack_inputs must allocate the CUTLASS workspace first.")
        if tactic == -1:
            profile_ids = [-1, -1]
        elif isinstance(tactic, (tuple, list)) and len(tactic) == 2:
            profile_ids = [int(tactic[0]), int(tactic[1])]
        else:
            raise ValueError(
                f"{type(self).__name__} tactic must be -1 or a (gemm1, gemm2) pair."
            )

        # CUTLASS tactics require a stage-specific preparation launch before
        # they can be selected by run_moe.  The legacy flat API gets this from
        # its two internal autotuner passes; the unified compound tactic must
        # preserve the same contract when the outer autotuner requests setup.
        if do_preparation:
            profile_inputs = [inputs[1], inputs[4], None, inputs[5], None]
            self._inner.forward(
                profile_inputs,
                tactic=profile_ids[0],
                do_preparation=True,
                gemm_idx=1,
            )
            self._inner.forward(
                profile_inputs,
                tactic=profile_ids[1],
                do_preparation=True,
                gemm_idx=2,
            )
            return inputs[0]

        # Select the deterministic geometric-capacity workspace for this
        # launch; older cached buffers remain alive for captured graphs.
        num_tokens = inputs[1].shape[0]
        bucket = map_to_hybrid_bucket(
            num_tokens, self.config.execution.tune_max_num_tokens
        )
        self._ensure_workspace(bucket, self._hidden_size_of(inputs[1]))

        from .core import cutlass_fused_moe

        cutlass_fused_moe(
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            inputs[5],
            output_dtype=torch.bfloat16,
            quant_scales=self._quant_scales(inputs),
            input_sf=self._input_sf(inputs),
            output=inputs[0],
            tune_max_num_tokens=self.config.execution.tune_max_num_tokens,
            enable_pdl=self._enable_pdl,
            activation_type=self.config.activation.type,
            use_deepseek_fp8_block_scale=self._use_deepseek_fp8_block_scale,
            use_w4_group_scaling=self._use_w4_group_scaling,
            use_mxfp8_act_scaling=self._use_mxfp8_act_scaling,
            use_packed_weights=self._use_packed_weights,
            use_wfp4afp8_humming=self._use_wfp4afp8_humming,
            use_fused_finalize=self._use_fused_finalize,
            swizzled_input_sf=self._swizzled_act_sf,
            profile_ids=profile_ids,
            workspace_buffer=self._workspace,
            **self._activation_params,
            # Unset everywhere except on CutlassNvfp4Runner (QuantConfig
            # rejects an explicit value for other activations).
            nvfp4_4over6=self.config.quant.nvfp4_4over6,
        )
        return inputs[0]

    def _cache_key_extras(self) -> tuple:
        return super()._cache_key_extras() + (
            self._device_arch,
            self._enable_pdl,
        )


class CutlassBf16Runner(_CutlassRunnerBase):
    """Unified adapter for dense BF16 CUTLASS fused MoE."""

    backend_key = "cutlass_bf16"
    supported_quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_BF16_ARCHS
    _sm8x_body = "Sm8xCutlassGroupedGemmBf16Runner"
    _weight_dtype = torch.bfloat16
    _use_w4_group_scaling = False
    _required_weight_keys = ("fc1_expert_weights", "fc2_expert_weights")
    _expected_num_inputs = 6

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        w1, w2 = (view[key] for key in self._required_weight_keys)
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size)
        expected_w2 = (num_experts, hidden_size, intermediate_size)
        if w1.dtype is not torch.bfloat16 or w2.dtype is not torch.bfloat16:
            raise TypeError("Cutlass BF16 prepared weights must use torch.bfloat16.")
        if tuple(w1.shape) != expected_w1 or tuple(w2.shape) != expected_w2:
            raise ValueError(
                f"Cutlass BF16 weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        self._validate_weight_storage((w1, w2))
        return [w1, w2]


class CutlassW4A16Runner(_CutlassRunnerBase):
    """Unified adapter for MXFP4-weight x BF16-activation fused MoE."""

    backend_key = "cutlass_w4a16"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.BF16),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_W4A16_ARCHS
    _weight_dtype = torch.uint8
    _use_w4_group_scaling = True
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_expert_scales",
        "fc2_expert_scales",
    )
    _expected_num_inputs = 8

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        w1, w2, w1_scale, w2_scale = (view[key] for key in self._required_weight_keys)
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size // 2)
        expected_w2 = (num_experts, hidden_size, intermediate_size // 2)
        expected_s1 = (
            num_experts,
            gemm1_rows // 64,
            hidden_size // 128,
            16,
            16,
        )
        expected_s2 = (
            num_experts,
            hidden_size // 64,
            intermediate_size // 128,
            16,
            16,
        )
        if any(t.dtype is not torch.uint8 for t in (w1, w2, w1_scale, w2_scale)):
            raise TypeError("Cutlass W4A16 prepared weights and scales must be uint8.")
        if (tuple(w1.shape), tuple(w2.shape)) != (expected_w1, expected_w2):
            raise ValueError(
                f"Cutlass W4A16 weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        if (tuple(w1_scale.shape), tuple(w2_scale.shape)) != (
            expected_s1,
            expected_s2,
        ):
            raise ValueError(
                "Cutlass W4A16 scale shapes "
                f"{tuple(w1_scale.shape)}/{tuple(w2_scale.shape)} != expected "
                f"{expected_s1}/{expected_s2}."
            )
        self._validate_weight_storage((w1, w2, w1_scale, w2_scale))
        return [w1, w2, w1_scale, w2_scale]

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return [inputs[6].view(torch.int32), inputs[7].view(torch.int32)]


class CutlassNvfp4Runner(_CutlassRunnerBase):
    """Unified adapter for CUTLASS NVFP4 fused MoE.

    Weights stay packed uint8 in the ``MoEWeightPack`` view. At launch they are
    viewed as ``int64``, matching the flat ``cutlass_fused_moe`` NVFP4 ABI; the
    inner ``MoERunner`` selects the NVFP4 kernel from that dtype.

    Activations use the TRTLLM canonical NVFP4 pack so one
    ``MoEActivationPack`` serves every NVFP4 backend: ``hidden_states_q`` is
    packed E2M1 ``uint8 [M, H // 2]`` and ``hidden_states_scale`` is the linear
    (row-major, unswizzled) E4M3 block scale ``[M, H // 16]`` produced with a
    unit global scale. The weight view fixes ``fc1_act_global_scale`` and the
    dequant epilogue scalars at one to match that global scale.
    """

    backend_key = "cutlass_nvfp4"
    # Threaded as QuantParams::FP4 nvfp4_4over6_code; both of CUTLASS's NVFP4
    # activation quantizations have 4over6 variants, so no per-token rule.
    supports_nvfp4_4over6 = True
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_NVFP4_ARCHS
    _sm8x_body = "Sm8xCutlassGroupedGemmNvfp4Runner"
    _x_dtype = torch.uint8
    _weight_dtype = torch.int64
    _act_sf_vec_size = 16
    _act_elems_per_column = 2
    _use_w4_group_scaling = False
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_act_global_scale",
        "fc1_weight_block_scale",
        "fc1_dequant_scale",
        "fc2_act_global_scale",
        "fc2_weight_block_scale",
        "fc2_dequant_scale",
    )
    _expected_num_inputs = 13

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        (
            w1,
            w2,
            a1_gs,
            w1_scale,
            fc1_dequant,
            a2_gs,
            w2_scale,
            fc2_dequant,
        ) = (view[key] for key in self._required_weight_keys)
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        # Same alignment prepare_cutlass_nvfp4_weights enforces at load time
        # (see _CUTLASS_NVFP4_HIDDEN_ALIGNMENT there); re-checked because the
        # view may not have come from that helper.
        if hidden_size % 64 != 0 or intermediate_size % 16 != 0:
            raise ValueError(
                "Cutlass NVFP4 requires hidden_size divisible by 64 and "
                f"intermediate_size divisible by 16, got H={hidden_size}, "
                f"I={intermediate_size}."
            )
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size // 2)
        expected_w2 = (num_experts, hidden_size, intermediate_size // 2)
        expected_s1 = (
            num_experts,
            round_up(gemm1_rows, 128),
            round_up(hidden_size // 16, 4),
        )
        expected_s2 = (
            num_experts,
            round_up(hidden_size, 128),
            round_up(intermediate_size // 16, 4),
        )
        if w1.dtype is not torch.uint8 or w2.dtype is not torch.uint8:
            raise TypeError("Cutlass NVFP4 packed weights must be uint8.")
        if w1_scale.dtype is not torch.uint8 or w2_scale.dtype is not torch.uint8:
            raise TypeError("Cutlass NVFP4 block scales must be uint8.")
        if any(
            t.dtype is not torch.float32
            for t in (a1_gs, a2_gs, fc1_dequant, fc2_dequant)
        ):
            raise TypeError("Cutlass NVFP4 global and dequant scales must be float32.")
        if (tuple(w1.shape), tuple(w2.shape)) != (expected_w1, expected_w2):
            raise ValueError(
                f"Cutlass NVFP4 weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        if (tuple(w1_scale.shape), tuple(w2_scale.shape)) != (
            expected_s1,
            expected_s2,
        ):
            raise ValueError(
                "Cutlass NVFP4 scale shapes "
                f"{tuple(w1_scale.shape)}/{tuple(w2_scale.shape)} != expected "
                f"{expected_s1}/{expected_s2}."
            )
        expected_dequant = (num_experts,)
        if (
            tuple(fc1_dequant.shape) != expected_dequant
            or tuple(fc2_dequant.shape) != expected_dequant
        ):
            raise ValueError(
                "Cutlass NVFP4 dequant scale shapes "
                f"{tuple(fc1_dequant.shape)}/{tuple(fc2_dequant.shape)} != "
                f"expected {expected_dequant}."
            )
        self._validate_weight_storage(
            (w1, w2, a1_gs, w1_scale, fc1_dequant, a2_gs, w2_scale, fc2_dequant)
        )
        # Flat NVFP4 CUTLASS selects the kernel from weight dtype int64.
        return [
            w1.view(torch.int64),
            w2.view(torch.int64),
            a1_gs,
            w1_scale,
            fc1_dequant,
            a2_gs,
            w2_scale,
            fc2_dequant,
        ]

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return [
            inputs[6],
            inputs[7].view(torch.int32),
            inputs[8],
            inputs[9],
            inputs[10].view(torch.int32),
            inputs[11],
        ]


class CutlassFp8PerTensorRunner(_CutlassRunnerBase):
    """Unified adapter for CUTLASS per-tensor FP8 fused MoE.

    Activations use the TRTLLM canonical per-tensor FP8 pack: E4M3
    ``[M, H]`` quantized with the static calibration multiplier
    ``hidden_states_scale_global`` and no ``hidden_states_scale``. The view
    carries the flat CUTLASS ``quant_scales`` already folded by
    ``prepare_cutlass_fp8_per_tensor_weights`` (``[fc1_dequant_scale,
    fc2_act_quant_scale, fc2_dequant_scale, fc1_act_dequant_scale]``); the
    runner validates and passes them through.
    """

    backend_key = "cutlass_fp8_per_tensor"
    supported_quant_variants = ((QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_FP8_ARCHS
    _sm8x_body = "Sm8xCutlassGroupedGemmFp8PerTensorRunner"
    _x_dtype = torch.float8_e4m3fn
    _weight_dtype = torch.float8_e4m3fn
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_dequant_scale",
        "fc2_act_quant_scale",
        "fc2_dequant_scale",
        "fc1_act_dequant_scale",
    )
    _expected_num_inputs = 10

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        w1, w2, fc1_dequant, fc2_act_quant, fc2_dequant, fc1_act_dequant = (
            view[key] for key in self._required_weight_keys
        )
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size)
        expected_w2 = (num_experts, hidden_size, intermediate_size)
        if w1.dtype is not torch.float8_e4m3fn or w2.dtype is not torch.float8_e4m3fn:
            raise TypeError("Cutlass FP8 prepared weights must be float8_e4m3fn.")
        if tuple(w1.shape) != expected_w1 or tuple(w2.shape) != expected_w2:
            raise ValueError(
                f"Cutlass FP8 weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        for name, scale, shape in (
            ("fc1_dequant_scale", fc1_dequant, (num_experts,)),
            ("fc2_act_quant_scale", fc2_act_quant, ()),
            ("fc2_dequant_scale", fc2_dequant, (num_experts,)),
            ("fc1_act_dequant_scale", fc1_act_dequant, ()),
        ):
            _require_cutlass_tensor(scale, name=name, dtype=torch.float32, shape=shape)
        self._validate_weight_storage(
            (w1, w2, fc1_dequant, fc2_act_quant, fc2_dequant, fc1_act_dequant)
        )
        return [w1, w2, fc1_dequant, fc2_act_quant, fc2_dequant, fc1_act_dequant]

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return list(inputs[6:10])


class CutlassFp8BlockRunner(_CutlassRunnerBase):
    """Unified adapter for CUTLASS DeepSeek 128x128 FP8 block-scale MoE."""

    backend_key = "cutlass_fp8_block"
    supported_quant_variants = ((QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_FP8_BLOCK_ARCHS
    _weight_dtype = torch.float8_e4m3fn
    _use_deepseek_fp8_block_scale = True
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_block_scale",
        "fc2_block_scale",
    )
    _expected_num_inputs = 8

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        from math import ceil

        w1, w2, w1_scale, w2_scale = (view[key] for key in self._required_weight_keys)
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size)
        expected_w2 = (num_experts, hidden_size, intermediate_size)
        expected_s1 = (
            num_experts,
            ceil(gemm1_rows / 128),
            ceil(hidden_size / 128),
        )
        expected_s2 = (
            num_experts,
            ceil(hidden_size / 128),
            ceil(intermediate_size / 128),
        )
        if w1.dtype is not torch.float8_e4m3fn or w2.dtype is not torch.float8_e4m3fn:
            raise TypeError("Cutlass FP8-block prepared weights must be float8_e4m3fn.")
        if w1_scale.dtype is not torch.float32 or w2_scale.dtype is not torch.float32:
            raise TypeError("Cutlass FP8-block scales must be float32.")
        if (tuple(w1.shape), tuple(w2.shape)) != (expected_w1, expected_w2):
            raise ValueError(
                f"Cutlass FP8-block weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        if (tuple(w1_scale.shape), tuple(w2_scale.shape)) != (expected_s1, expected_s2):
            raise ValueError(
                "Cutlass FP8-block scale shapes "
                f"{tuple(w1_scale.shape)}/{tuple(w2_scale.shape)} != expected "
                f"{expected_s1}/{expected_s2}."
            )
        self._validate_weight_storage((w1, w2, w1_scale, w2_scale))
        return [w1, w2, w1_scale, w2_scale]

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return [inputs[6], inputs[7]]


class SpecializedFp8BlockSmallTRunner(CutlassFp8BlockRunner):
    """Unified adapter for the specialized SM90 small-T dsfp8 MoE kernel
    (:mod:`flashinfer.fused_moe.smallt_sm90`; an agent-generated kernel).

    ``forward`` calls the kernel's own module directly
    (:func:`~flashinfer.fused_moe.smallt_sm90._moe_smallt_sm90_dispatch`) —
    the kernel is not a CUTLASS kernel and does not route through
    ``cutlass_fused_moe``. The runner serves EXACTLY the kernel's measured
    domain: ``_accepts_shape`` admits only the won token bands (T <= 16 and
    256 <= T <= 4096) with each band's geometry, so ``MoELayer``'s
    ``backend=auto`` per-token-bucket shootout times the specialized kernel
    on in-band buckets — as a first-class named candidate — and never routes
    an out-of-band call here. A declined dispatch after acceptance raises
    rather than silently serving the call with another kernel (a backend
    carries only its own behavior).

    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` rejects the runner at
    support-check time (layer construction) and, read per call, makes
    ``_accepts_shape`` decline every call, so auto selects among the
    remaining backends. The support check also rejects the runner when JIT
    compilation is disabled and the module is not in the prebuilt cache.
    Nothing is compiled by the support check; the module is compiled in
    ``build()``, where a failure propagates and fails layer construction,
    as for every other backend. The cross-backend shootout times this runner
    under a CUDA graph like every other candidate.

    The specialized kernel has no tactic space, so ``get_valid_tactics``
    returns the single sentinel tactic and tactic preparation is a no-op.
    Reuses ``CutlassFp8BlockRunner``'s packing and support checks (same
    quant family, archs and prepared-weight view); the kernel manages its
    own fp16 intermediate workspace, so no CUTLASS workspace is allocated.
    """

    backend_key = "specialized_fp8_block_smallt"
    # The specialized kernel consumes the stock CUTLASS dsfp8 weight view
    # unchanged, so a pack prepared for that backend serves this one too.
    weight_view_aliases = ("cutlass_fp8_block",)
    # Weight-view keys that request per-expert activation overrides — a
    # stock-kernel feature the specialized kernel does not implement, so a
    # view carrying any of them is declined at eligibility time.
    _ACTIVATION_OVERRIDE_KEYS: ClassVar[tuple[str, ...]] = (
        "gemm1_alpha",
        "gemm1_beta",
        "gemm1_clamp_limit",
    )
    # The kernel implements the canonical gated-SiLU epilogue only.
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLU,
    )

    def _check_support(self) -> None:
        # Fused shared experts are rejected first, so the shared-experts
        # reason is reported before this kernel's own contract reasons.
        self._assert_shared_experts_supported()
        super()._check_support()
        from .smallt_sm90 import _disabled

        if _disabled():
            raise NotImplementedError(
                "the specialized small-T dsfp8 backend is disabled by "
                "FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 (or its deprecated "
                "alias)."
            )
        # The config-static slice of the kernel's allowlist; the per-call
        # slice (token bands and each band's geometry, contiguity, kill
        # switch) is gated by _accepts_shape and re-validated by the
        # dispatch itself.
        if self.config.experts.intermediate_size % 128:
            raise NotImplementedError(
                f"{type(self).__name__} requires 128-aligned intermediate_size "
                f"(the [128,128] block-scale grid), got "
                f"{self.config.experts.intermediate_size}."
            )
        if self.config.activation != SwiGLU():
            raise NotImplementedError(
                f"{type(self).__name__} implements only the canonical "
                f"SwiGLU() epilogue; got {self.config.activation!r}."
            )
        # With JIT compilation disabled, a module absent from the prebuilt
        # cache cannot exist in this deployment: that is "unsupported here",
        # reported like the other rejections. Nothing is compiled by this
        # probe; with JIT enabled the module is compiled in build(), where a
        # failure propagates.
        if os.environ.get("FLASHINFER_DISABLE_JIT"):
            from ..jit.core import MissingJITCacheError
            from .smallt_sm90 import _load_module

            try:
                _load_module()
            except MissingJITCacheError as exc:
                raise NotImplementedError(
                    f"{type(self).__name__}: FLASHINFER_DISABLE_JIT is set and "
                    "the specialized module is not in the prebuilt JIT cache."
                ) from exc

    def _build(self) -> None:
        # No CUTLASS inner runner: this backend launches only its own
        # module. Build it at layer init, so no call compiles it later (the
        # dispatch refuses to compile under a CUDA graph capture). A failed
        # JIT build propagates and fails layer construction, as for every
        # other backend: it is never converted into a candidate rejection.
        from .smallt_sm90 import _load_module

        _load_module()

    def _ensure_workspace(self, num_tokens: int, hidden_size: int) -> None:
        # The specialized kernel manages its own plan-sized scratch inside
        # smallt_sm90; the CUTLASS workspace the base class sizes here is
        # never consumed by this runner's forward. Sizing it anyway would
        # load (and on first use, build) the stock CUTLASS module and retain
        # a large per-(bucket, hidden) allocation on BOTH packing paths
        # (pack_inputs and the tuning-input hook), so this override keeps
        # only the token-ceiling check and binds no CUTLASS resource.
        max_num_tokens = self.config.execution.tune_max_num_tokens
        if num_tokens > max_num_tokens:
            raise ValueError(
                f"workspace num_tokens={num_tokens} exceeds tune_max_num_tokens="
                f"{max_num_tokens}."
            )

    def _band_geometry_ok(self, num_tokens: int, hidden_size: int) -> bool:
        from .smallt_sm90 import _BAND2_LO, _BAND2_HI, _MAX_TOKENS

        routing = self.config.routing
        intermediate = self.config.experts.intermediate_size
        if 1 <= num_tokens <= _MAX_TOKENS:
            if num_tokens == 1 and not (
                hidden_size % 512 == 0 and intermediate == 256 and routing.top_k == 9
            ):
                return False
            if hidden_size % 128:
                return False
            # The dispatch's shared-memory predicate, verbatim: without it the
            # runner accepts small-band geometries (e.g. H=4096, I=14336,
            # top_k=2 at T=4) whose dispatch declines, and forward then raises
            # out of the auto shootout instead of letting the stock backend
            # serve the call.
            from .smallt_sm90 import _smallt_smem_reason

            return (
                _smallt_smem_reason(
                    num_tokens, hidden_size, intermediate, routing.top_k
                )
                is None
            )
        if _BAND2_LO <= num_tokens <= _BAND2_HI:
            return (
                routing.top_k == 9
                and routing.num_experts <= 288
                and hidden_size % 256 == 0
                and intermediate == 256
            )
        return False

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        from .smallt_sm90 import _VEC_ALIGN, _disabled

        if _disabled():
            return False
        hidden = act.hidden_states_q
        if hidden.ndim != 2 or hidden.data_ptr() % _VEC_ALIGN:
            return False
        return self._band_geometry_ok(act.num_tokens, hidden.shape[1])

    def accepts(self, act: MoEActivationPack, weights: MoEWeightPack) -> bool:
        if not super().accepts(act, weights):
            return False
        # A stock dsfp8 view may carry per-expert activation overrides
        # (gemm1_alpha / gemm1_beta / gemm1_clamp_limit). Declining such
        # views here lets MoELayer skip this candidate and serve the call
        # with a backend that implements them; the pack_inputs raise below
        # stays as a defensive check for callers that bypass eligibility.
        for key in (self.backend_key, *self.weight_view_aliases):
            view = weights.native_views.get(key)
            if view is not None and any(
                name in view for name in self._ACTIVATION_OVERRIDE_KEYS
            ):
                return False
        # Validate vector-load addresses on every pack, including warm calls.
        # These pointer checks do not repack inputs or allocate an output.
        from .smallt_sm90 import _VEC_ALIGN

        for key in (self.backend_key, *self.weight_view_aliases):
            view = weights.native_views.get(key)
            if view is not None:
                if any(
                    view[name].data_ptr() % _VEC_ALIGN
                    for name in ("fc1_expert_weights", "fc2_expert_weights")
                ):
                    return False
                break
        return True

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        # The shared pack contract is checked first, before the alias view is
        # registered on the caller's weight pack.
        self._validate_pack_contract(act)
        # Accept a pack prepared for the stock dsfp8 backend: the view is the
        # same tensors, registered under this key on first use so the base
        # class's exact-key lookup finds it.
        if self.backend_key not in weights.native_views:
            for alias in self.weight_view_aliases:
                if alias in weights.native_views:
                    weights.prepare_for(self.backend_key, weights.get_view(alias))
                    break
        inputs = super().pack_inputs(act, weights)
        # Per-expert activation-scalar overrides are a stock-kernel feature
        # the specialized kernel does not implement; never drop them.
        overridden = [
            name for name, t in self._activation_params.items() if t is not None
        ]
        if overridden:
            raise NotImplementedError(
                f"{type(self).__name__} does not consume per-expert "
                f"activation overrides {overridden}."
            )
        return inputs

    def get_valid_tactics(self, inputs: List[torch.Tensor], _profile: Any) -> List[Any]:
        self._require_built()
        self._validate_input_count(inputs)
        # No tactic space: the specialized kernel's launch is fully
        # determined by the call shape.
        return [-1]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        self._validate_input_count(inputs)
        if do_preparation:
            return inputs[0]  # no tactics to prepare

        from .smallt_sm90 import _fallback_reasons, _moe_smallt_sm90_dispatch

        before = dict(_fallback_reasons)
        out = _moe_smallt_sm90_dispatch(
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            inputs[5],
            torch.bfloat16,
            self._quant_scales(inputs),
            inputs[0],
            flags={},
        )
        if out is None:
            # _accepts_shape admitted the call, so a decline here is a
            # call-time state change (kill switch flipped, uncompiled under
            # capture, guard mismatch). Raising keeps the backend
            # honest: it never serves a call with a different kernel.
            new_reasons = [
                reason
                for reason, count in _fallback_reasons.items()
                if count > before.get(reason, 0)
            ]
            raise RuntimeError(
                f"{type(self).__name__}: the specialized kernel declined an "
                f"accepted call ({'; '.join(new_reasons) or 'unknown reason'})."
            )
        return inputs[0]


class CutlassMxfp8Mxfp4Runner(_CutlassRunnerBase):
    """Unified adapter for CUTLASS MXFP8 x MXFP4 fused MoE.

    Activations use the TRTLLM canonical MXFP8 pack: E4M3 ``[M, H]`` plus a
    linear E8M0 block scale ``[M, H // 32]`` (uint8 or E4M3-typed storage),
    the same pack ``TrtllmFp4Config`` / ``CuteDslConfig`` consume for
    MXFP4×MXFP8. ``QuantConfig(swizzled_scale_factors=True)`` instead selects
    the flat CUTLASS 128x4-swizzled 1-D ``input_sf``.
    """

    backend_key = "cutlass_mxfp8_mxfp4"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP8),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_MXFP8_MXFP4_ARCHS
    _sm8x_body = "Sm8xCutlassGroupedGemmMxfp8Mxfp4Runner"
    _x_dtype = torch.float8_e4m3fn
    _weight_dtype = torch.int64
    _use_mxfp8_act_scaling = True
    _act_sf_vec_size = 32
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_expert_scales",
        "fc2_expert_scales",
        "fc1_input_scale",
        "fc2_input_scale",
    )
    _expected_num_inputs = 11

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        w1, w2, w1_scale, w2_scale, a1_scale, a2_scale = (
            view[key] for key in self._required_weight_keys
        )
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            raise ValueError(
                "Cutlass MXFP8xMXFP4 requires hidden_size and intermediate_size "
                f"divisible by 128, got H={hidden_size}, I={intermediate_size}."
            )
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size // 2)
        expected_w2 = (num_experts, hidden_size, intermediate_size // 2)
        if w1.dtype is not torch.uint8 or w2.dtype is not torch.uint8:
            raise TypeError("Cutlass MXFP8xMXFP4 packed weights must be uint8.")
        if (tuple(w1.shape), tuple(w2.shape)) != (expected_w1, expected_w2):
            raise ValueError(
                "Cutlass MXFP8xMXFP4 weight shapes "
                f"{tuple(w1.shape)}/{tuple(w2.shape)} != expected "
                f"{expected_w1}/{expected_w2}."
            )
        self._validate_weight_storage((w1, w2, w1_scale, w2_scale, a1_scale, a2_scale))
        expected_s1 = num_experts * _mxfp8_swizzled_act_sf_numel(
            gemm1_rows, hidden_size
        )
        expected_s2 = num_experts * _mxfp8_swizzled_act_sf_numel(
            hidden_size, intermediate_size
        )
        if w1_scale.dtype is not torch.uint8 or w2_scale.dtype is not torch.uint8:
            raise TypeError("Cutlass MXFP8xMXFP4 weight scales must be uint8.")
        if w1_scale.numel() != expected_s1 or w2_scale.numel() != expected_s2:
            raise ValueError(
                "Cutlass MXFP8xMXFP4 weight scale sizes "
                f"{w1_scale.numel()}/{w2_scale.numel()} != expected "
                f"{expected_s1}/{expected_s2}."
            )
        _require_cutlass_tensor(
            a1_scale,
            name="fc1_input_scale",
            dtype=torch.float32,
            shape=(num_experts,),
        )
        _require_cutlass_tensor(
            a2_scale,
            name="fc2_input_scale",
            dtype=torch.float32,
            shape=(num_experts,),
        )
        return [
            w1.view(torch.int64),
            w2.view(torch.int64),
            w1_scale,
            w2_scale,
            a1_scale,
            a2_scale,
        ]

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return [
            inputs[6].view(torch.int32),
            inputs[8],
            inputs[7].view(torch.int32),
            inputs[9],
        ]


class CutlassMxfp8Runner(_CutlassRunnerBase):
    """Unified adapter for CUTLASS MXFP8 x MXFP8 fused MoE.

    Activations use the TRTLLM canonical MXFP8 pack: E4M3 ``[M, H]`` plus a
    linear E8M0 block scale ``[M, H // 32]`` (uint8 or E4M3-typed storage),
    the same pack ``TrtllmFp8BlockConfig`` consumes for MXFP8×MXFP8.
    ``QuantConfig(swizzled_scale_factors=True)`` instead selects the flat
    CUTLASS 128x4-swizzled 1-D ``input_sf``.
    """

    backend_key = "cutlass_mxfp8"
    supported_quant_variants = ((QuantFormat.MXFP8, QuantFormat.MXFP8),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_MXFP8_ARCHS
    _sm8x_body = "Sm8xCutlassGroupedGemmMxfp8Runner"
    _x_dtype = torch.float8_e4m3fn
    _weight_dtype = torch.float8_e4m3fn
    _use_mxfp8_act_scaling = True
    _act_sf_vec_size = 32
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_expert_scales",
        "fc2_expert_scales",
        "fc1_input_scale",
        "fc2_input_scale",
    )
    _expected_num_inputs = 11

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        w1, w2, w1_scale, w2_scale, a1_scale, a2_scale = (
            view[key] for key in self._required_weight_keys
        )
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            raise ValueError(
                "Cutlass MXFP8 requires hidden_size and intermediate_size "
                f"divisible by 128, got H={hidden_size}, I={intermediate_size}."
            )
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size)
        expected_w2 = (num_experts, hidden_size, intermediate_size)
        if w1.dtype is not torch.float8_e4m3fn or w2.dtype is not torch.float8_e4m3fn:
            raise TypeError("Cutlass MXFP8 prepared weights must be float8_e4m3fn.")
        if (tuple(w1.shape), tuple(w2.shape)) != (expected_w1, expected_w2):
            raise ValueError(
                f"Cutlass MXFP8 weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        # Binding aligns the semantic GEMM1 row count to the scale-factor tile.
        expected_s1 = (
            num_experts,
            round_up(gemm1_rows, 128),
            round_up(hidden_size // 32, 4) // 4,
        )
        expected_s2 = (
            num_experts,
            round_up(hidden_size, 128),
            round_up(intermediate_size // 32, 4) // 4,
        )
        _require_cutlass_tensor(
            w1_scale, name="fc1_expert_scales", dtype=torch.int32, shape=expected_s1
        )
        _require_cutlass_tensor(
            w2_scale, name="fc2_expert_scales", dtype=torch.int32, shape=expected_s2
        )
        _require_cutlass_tensor(
            a1_scale,
            name="fc1_input_scale",
            dtype=torch.float32,
            shape=(num_experts,),
        )
        _require_cutlass_tensor(
            a2_scale,
            name="fc2_input_scale",
            dtype=torch.float32,
            shape=(num_experts,),
        )
        self._validate_weight_storage((w1, w2, w1_scale, w2_scale, a1_scale, a2_scale))
        return [w1, w2, w1_scale, w2_scale, a1_scale, a2_scale]

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return [inputs[6], inputs[8], inputs[7], inputs[9]]


class CutlassW4A8Runner(_CutlassRunnerBase):
    """Unified adapter for CUTLASS INT4-weight x FP8-activation fused MoE."""

    backend_key = "cutlass_w4a8"
    supported_quant_variants = ((QuantFormat.INT4, QuantFormat.FP8PerTensor),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_W4A8_ARCHS
    _weight_dtype = torch.uint8
    _use_w4_group_scaling = True
    _use_packed_weights = True
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_expert_scales",
        "fc2_expert_scales",
        "fc1_act_scale",
        "fc2_act_scale",
        "fc1_zero",
        "fc2_zero",
        "fc1_alpha",
        "fc2_alpha",
    )
    _expected_num_inputs = 14

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        tensors = tuple(view[key] for key in self._required_weight_keys)
        w1, w2 = tensors[0], tensors[1]
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size // 2)
        expected_w2 = (num_experts, hidden_size, intermediate_size // 2)
        if w1.dtype is not torch.uint8 or w2.dtype is not torch.uint8:
            raise TypeError("Cutlass W4A8 packed weights must be uint8.")
        if (tuple(w1.shape), tuple(w2.shape)) != (expected_w1, expected_w2):
            raise ValueError(
                f"Cutlass W4A8 weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        expected_s1 = (
            num_experts,
            gemm1_rows // 64,
            hidden_size // 128,
            8,
            8,
        )
        expected_s2 = (
            num_experts,
            hidden_size // 64,
            intermediate_size // 128,
            8,
            8,
        )
        w1_scale, w2_scale = tensors[2], tensors[3]
        act1, act2, zero1, zero2, alpha1, alpha2 = tensors[4:]
        _require_cutlass_tensor(
            w1_scale,
            name="fc1_expert_scales",
            dtype=torch.bfloat16,
            shape=expected_s1,
        )
        _require_cutlass_tensor(
            w2_scale,
            name="fc2_expert_scales",
            dtype=torch.bfloat16,
            shape=expected_s2,
        )
        _require_cutlass_tensor(
            act1, name="fc1_act_scale", dtype=torch.bfloat16, shape=(hidden_size,)
        )
        _require_cutlass_tensor(
            act2,
            name="fc2_act_scale",
            dtype=torch.bfloat16,
            shape=(intermediate_size,),
        )
        _require_cutlass_tensor(
            zero1, name="fc1_zero", dtype=torch.bfloat16, shape=(0,)
        )
        _require_cutlass_tensor(
            zero2, name="fc2_zero", dtype=torch.bfloat16, shape=(0,)
        )
        _require_cutlass_tensor(
            alpha1, name="fc1_alpha", dtype=torch.float32, shape=(num_experts,)
        )
        _require_cutlass_tensor(
            alpha2, name="fc2_alpha", dtype=torch.float32, shape=(num_experts,)
        )
        self._validate_weight_storage(tensors)
        return list(tensors)

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return list(inputs[6:14])


class CutlassHummingRunner(_CutlassRunnerBase):
    """Unified adapter for CUTLASS Humming MXFP4 x FP8 fused MoE."""

    backend_key = "cutlass_humming"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.FP8PerTensor),)
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    _supported_archs = _CUTLASS_HUMMING_ARCHS
    _weight_dtype = torch.uint8
    _use_w4_group_scaling = True
    _use_wfp4afp8_humming = True
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_expert_scales",
        "fc2_expert_scales",
        "fc1_residual_scale",
        "fc2_residual_scale",
        "fc2_act_global",
    )
    _expected_num_inputs = 11

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        w1, w2, w1_scale, w2_scale, r1, r2, a2 = (
            view[key] for key in self._required_weight_keys
        )
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        gemm1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, gemm1_rows, hidden_size // 2)
        expected_w2 = (num_experts, hidden_size, intermediate_size // 2)
        if w1.dtype is not torch.uint8 or w2.dtype is not torch.uint8:
            raise TypeError("Cutlass Humming packed weights must be uint8.")
        if (tuple(w1.shape), tuple(w2.shape)) != (expected_w1, expected_w2):
            raise ValueError(
                "Cutlass Humming weight shapes "
                f"{tuple(w1.shape)}/{tuple(w2.shape)} != expected "
                f"{expected_w1}/{expected_w2}."
            )
        expected_s1 = (
            num_experts,
            gemm1_rows // 64,
            hidden_size // 128,
            16,
            16,
        )
        expected_s2 = (
            num_experts,
            hidden_size // 64,
            intermediate_size // 128,
            16,
            16,
        )
        _require_cutlass_tensor(
            w1_scale, name="fc1_expert_scales", dtype=torch.uint8, shape=expected_s1
        )
        _require_cutlass_tensor(
            w2_scale, name="fc2_expert_scales", dtype=torch.uint8, shape=expected_s2
        )
        _require_cutlass_tensor(
            r1, name="fc1_residual_scale", dtype=torch.float32, shape=(num_experts,)
        )
        _require_cutlass_tensor(
            r2, name="fc2_residual_scale", dtype=torch.float32, shape=(num_experts,)
        )
        _require_cutlass_tensor(
            a2, name="fc2_act_global", dtype=torch.float32, shape=()
        )
        self._validate_weight_storage((w1, w2, w1_scale, w2_scale, r1, r2, a2))
        return [w1, w2, w1_scale, w2_scale, r1, r2, a2]

    def _quant_scales(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        return [
            inputs[6].view(torch.int32),
            inputs[8],
            inputs[10],
            inputs[7].view(torch.int32),
            inputs[9],
        ]


# ---------------------------------------------------------------------------
# cuTile BF16 runner
# ---------------------------------------------------------------------------


_CUTILE_BF16_DEFAULT_GEMM_CONFIGS = {
    89: (128, 32, 4),
    90: (128, 64, 1),
    120: (128, 32, 4),
    121: (128, 32, 4),
}
# The sorted GEMM2 input only pays off when GEMM2's K (the intermediate size) is
# long enough for TMA tiles to beat the per-row gather and the routing batch is
# large enough for the tuner to land on narrow-K tiles: on SM120 it won 19% at
# K=1856 with 49k assignments, was neutral at 25k, and lost 6% at K=512.
_CUTILE_BF16_SORTED_IO_MIN_ASSIGNMENTS = 32768
_CUTILE_BF16_SORTED_IO_MIN_INTERMEDIATE = 1024
_CUTILE_BF16_GEMM_CONFIGS = (
    (128, 32, 4),
    (128, 64, 1),
    (128, 128, 1),
    (128, 64, 2),
    (64, 128, 2),
    (64, 32, 4),
    (64, 64, 4),
    (128, 128, 2),
    (256, 32, 2),
    (256, 32, 1),
    (256, 64, 2),
    (256, 64, 1),
    (256, 128, 1),
)


@dataclass(frozen=True)
class _CuTileGemmProblem:
    stage: int
    arch: int
    block_size: int
    n: int
    k: int
    fused_epilogue: bool = False
    is_gated: bool = False
    input_sorted: bool = False


def _cutile_bf16_config_rejection_reason(
    problem: _CuTileGemmProblem, config: tuple[int, int, int]
) -> str | None:
    if config not in _CUTILE_BF16_GEMM_CONFIGS:
        return f"config={config} is outside the supported cuTile BF16 tile set"
    tile_n, tile_k, _ = config
    if tile_n > 2 * problem.n:
        return f"tile_n={tile_n} exceeds 2*N={2 * problem.n}"
    if tile_k > 2 * problem.k:
        return f"tile_k={tile_k} exceeds 2*K={2 * problem.k}"
    return None


def _valid_cutile_gemm_configs(
    problem: _CuTileGemmProblem,
    configs: tuple[tuple[int, int, int], ...],
    rejection_reason: Any,
    runner_name: str,
) -> list[tuple[int, int, int]]:
    valid = [config for config in configs if rejection_reason(problem, config) is None]
    if not valid:
        raise NotImplementedError(
            f"{runner_name}: no supported grouped GEMM configuration for "
            f"stage={problem.stage}, SM{problem.arch}, block_size={problem.block_size}, "
            f"N={problem.n}, K={problem.k}."
        )
    return valid


def _cutile_bf16_gemm_configs(
    problem: _CuTileGemmProblem,
) -> list[tuple[int, int, int]]:
    default = _CUTILE_BF16_DEFAULT_GEMM_CONFIGS[problem.arch]
    ordered = (default,) + tuple(
        config for config in _CUTILE_BF16_GEMM_CONFIGS if config != default
    )
    return _valid_cutile_gemm_configs(
        problem,
        ordered,
        _cutile_bf16_config_rejection_reason,
        "CuTileBf16Runner",
    )


def _resolve_cutile_stage_tactics(
    tactics: list[Any],
    fallback: tuple[int, ...],
    *,
    arity: int,
    name: str,
) -> list[tuple[int, ...]]:
    resolved: list[tuple[int, ...]] = []
    for tactic in tactics:
        values = fallback if tactic == -1 else tuple(map(int, tactic))
        if len(values) != arity:
            raise ValueError(f"{name} tactics must contain {arity} integers.")
        resolved.append(values)
    return list(dict.fromkeys(resolved))


def _factorized_cutile_tactics(
    parent: Any,
    inputs: list[torch.Tensor],
    block_size: int,
    gemm1_runner: TunableRunner,
    gemm2_runner: TunableRunner,
    gemm1_fallback: tuple[int, ...],
    gemm2_fallback: tuple[int, ...],
    *,
    name_suffix: str = "",
) -> list[tuple[int, ...]]:
    tuner = AutoTuner.get()
    tuning_config = TuningConfig(
        use_cuda_graph=True,
        inputs_pre_hook=parent._prepare_tuning_inputs,
    )
    prefix = f"moe_{parent.backend_key}_sm{parent._device_arch}_b{block_size}"
    top_k = parent._num_top_tactics_per_stage
    gemm1_tactics = tuner.rank_tactics(
        f"{prefix}_gemm1{name_suffix}",
        [gemm1_runner],
        tuning_config,
        inputs,
        k=top_k,
    )
    gemm1 = _resolve_cutile_stage_tactics(
        gemm1_tactics,
        gemm1_fallback,
        arity=len(gemm1_fallback),
        name=f"{parent.backend_key} GEMM1",
    )
    if isinstance(gemm2_runner, _CuTileStageRunner):
        gemm2_runner.fallback = (block_size, *gemm1[0], *gemm2_fallback)
    gemm2_tactics = tuner.rank_tactics(
        f"{prefix}_gemm2{name_suffix}",
        [gemm2_runner],
        tuning_config,
        inputs,
        k=top_k,
    )
    gemm2 = _resolve_cutile_stage_tactics(
        gemm2_tactics,
        gemm2_fallback,
        arity=len(gemm2_fallback),
        name=f"{parent.backend_key} GEMM2",
    )
    pairs = list(
        dict.fromkeys(
            (block_size, *gemm1_config, *gemm2_config)
            for gemm1_config in gemm1
            for gemm2_config in gemm2
        )
    )
    fallback = (block_size, *gemm1_fallback, *gemm2_fallback)
    if fallback not in pairs:
        pairs[-1] = fallback
    return pairs


class _CuTileStageRunner(TunableRunner):
    def __init__(
        self,
        parent: Any,
        stage: int,
        block_size: int,
        fallback: tuple[int, ...],
    ):
        self.parent = parent
        self.stage = stage
        self.block_size = block_size
        self.fallback = fallback

    def get_valid_tactics(self, inputs: list[torch.Tensor], _profile: Any) -> list[Any]:
        return self.parent._stage_tactics(
            inputs,
            stage=self.stage,
            block_size=self.block_size,
        )

    def forward(
        self,
        inputs: list[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        stage_slice = self.parent._stage_tactic_slice(self.stage)
        values = self.fallback[stage_slice] if tactic == -1 else tuple(map(int, tactic))
        if len(values) != stage_slice.stop - stage_slice.start:
            raise ValueError(
                f"{self.parent.backend_key} GEMM{self.stage} tactic has "
                f"{len(values)} values."
            )
        compound = list(self.fallback)
        compound[stage_slice] = values
        return self.parent.forward(
            inputs,
            tactic=tuple(compound),
            do_preparation=do_preparation,
            **kwargs,
        )

    def get_cache_key_extras(self, inputs: list[torch.Tensor]) -> tuple[Any, ...]:
        return self.parent._stage_cache_key(
            inputs,
            stage=self.stage,
            block_size=self.block_size,
        )


class CuTileBf16Runner(MoERunner):
    """Unified adapter for the cuTile BF16 MoE pipeline."""

    backend_key = "cutile_bf16"
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)
    supported_activation_classes = _CUTILE_SEMANTIC_ACTIVATIONS
    supports_expert_parallelism = False
    _block_sizes: ClassVar[tuple[int, ...]] = (32, 64, 128)
    _num_top_tactics_per_stage: ClassVar[int] = 2
    _supported_archs: ClassVar[tuple[int, ...]] = _CUTILE_BF16_ARCHS
    _precision_name: ClassVar[str] = "BF16"

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..utils import get_compute_capability

        self.config = config
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires CUDA, got {device}.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        major, minor = get_compute_capability(self.device)
        self._device_arch = major * 10 + minor
        self._num_sms = torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        self._kernel_module: Any = None
        self._workspace_cache: dict[tuple[int, int], Any] = {}
        self._workspace: Any = None
        self.tuning_config = TuningConfig()

    def _is_current_stream_capturing(self) -> bool:
        if self.device.type != "cuda":
            return False
        with torch.cuda.device(self.device):
            return torch.cuda.is_current_stream_capturing()

    def _check_support(self) -> None:
        super()._check_support()
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )
        if self.config.execution.enable_pdl is True:
            raise NotImplementedError(
                f"{type(self).__name__} does not support PDL launches."
            )
        if self._device_arch not in self._supported_archs:
            raise RuntimeError(
                f"{type(self).__name__} does not support SM{self._device_arch}; "
                f"supported architectures are {self._supported_archs}."
            )
        from ..cutile import is_cuda_tile_available

        with torch.cuda.device(self.device):
            available = is_cuda_tile_available()
        if not available:
            raise RuntimeError(
                f"cuTile {self._precision_name} requires cuda-tile and a "
                "tileiras/NVRTC toolchain "
                f"that supports SM{self._device_arch}."
            )

    def _build(self) -> None:
        from .cutile import moe

        self._kernel_module = moe

    def _prepare_tuning_inputs(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Give synthesized profiles valid, deterministic balanced routing."""
        num_tokens, hidden_size = inputs[1].shape
        self._ensure_workspace(num_tokens, hidden_size)
        top_k = self.config.routing.top_k
        num_experts = self.config.routing.num_experts
        assignments = torch.arange(
            num_tokens * top_k, dtype=torch.int32, device=inputs[2].device
        ).reshape(num_tokens, top_k)
        inputs[2].copy_(assignments % num_experts)
        inputs[3].fill_(1.0 / top_k)
        return inputs

    def _compilation_block_size(self, tactic: Any) -> int:
        if not isinstance(tactic, (tuple, list)) or not tactic:
            raise ValueError(f"invalid cuTile tactic: {tactic!r}.")
        return int(tactic[0])

    def _precompile_bucket_variants(
        self, inputs: List[torch.Tensor], tactic: Any
    ) -> None:
        """Compile the finite request-shape variants of one autotune bucket."""
        # An untuned fallback is intentionally shape-dependent and may choose
        # different blocks inside one bucket. Preserve its lightweight lazy
        # behavior; serving preparation applies to selected or persisted
        # autotuned tactics, which are stable for the whole bucket.
        if tactic == -1:
            return
        num_tokens, hidden_size = inputs[1].shape
        ceiling = self.config.execution.tune_max_num_tokens
        bucket = map_to_hybrid_bucket(num_tokens, ceiling)
        counts = _cutile_bucket_compile_token_counts(
            bucket,
            tune_max_num_tokens=ceiling,
            num_experts=self.config.routing.num_experts,
            top_k=self.config.routing.top_k,
            hidden_size=hidden_size,
            intermediate_size=self.config.experts.intermediate_size,
            block_size=self._compilation_block_size(tactic),
        )

        # Every cuTile MoE pack keeps output, activation, routing IDs, and
        # routing weights in the first four positions. Build one capacity pack
        # and take leading views so representatives do not retain allocations.
        # The capacity is capped by the user-provided tune_max_num_tokens; an
        # allocation failure propagates before capture so callers can lower it.
        compile_inputs = list(inputs)
        compile_inputs[0] = inputs[0].new_empty((bucket, *inputs[0].shape[1:]))
        compile_inputs[1] = inputs[1].new_zeros((bucket, *inputs[1].shape[1:]))
        compile_inputs[2] = inputs[2].new_empty((bucket, *inputs[2].shape[1:]))
        compile_inputs[3] = inputs[3].new_empty((bucket, *inputs[3].shape[1:]))
        self._prepare_tuning_inputs(compile_inputs)

        for count in counts:
            representative = list(compile_inputs)
            for index in range(4):
                representative[index] = compile_inputs[index][:count]
            self.forward(representative, tactic=tactic)
        torch.cuda.current_stream(self.device).synchronize()

    def _ensure_workspace(self, num_tokens: int, hidden_size: int) -> None:
        self._require_built()
        ceiling = self.config.execution.tune_max_num_tokens
        if num_tokens > ceiling:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds tune_max_num_tokens={ceiling}."
            )
        capacity = map_to_hybrid_bucket(num_tokens, ceiling)
        key = (capacity, hidden_size)
        workspace = self._workspace_cache.get(key)
        if workspace is None:
            if self._is_current_stream_capturing():
                raise RuntimeError(
                    f"{type(self).__name__} workspace for token bucket "
                    f"{capacity} must be allocated before CUDA Graph capture; "
                    "warm this bucket first."
                )
            workspace = self._kernel_module.allocate_workspace(
                num_tokens=capacity,
                hidden_size=hidden_size,
                intermediate_size=self.config.experts.intermediate_size,
                num_experts=self.config.routing.num_experts,
                top_k=self.config.routing.top_k,
                is_gated=self.config.activation.is_gated,
                block_sizes=self._block_sizes,
                device=self.device,
                **self._workspace_kwargs(capacity * self.config.routing.top_k),
            )
            self._workspace_cache[key] = workspace
        self._workspace = workspace

    def _use_sorted_io(self, num_assignments: int) -> bool:
        return (
            num_assignments >= _CUTILE_BF16_SORTED_IO_MIN_ASSIGNMENTS
            and self.config.experts.intermediate_size
            >= _CUTILE_BF16_SORTED_IO_MIN_INTERMEDIATE
        )

    def _workspace_kwargs(self, max_num_assignments: int) -> dict[str, Any]:
        return {"sorted_io": self._use_sorted_io(max_num_assignments)}

    def _validate_inputs(self, act: MoEActivationPack) -> tuple[torch.Tensor, int, int]:
        self._require_built()
        self._validate_pack_contract(act)
        hidden_states = act.hidden_states_q
        if hidden_states.ndim != 2 or hidden_states.dtype is not torch.bfloat16:
            raise TypeError(
                f"{type(self).__name__} requires 2D BF16 hidden_states_q, got "
                f"shape={tuple(hidden_states.shape)}, dtype={hidden_states.dtype}."
            )
        if hidden_states.device != self.device or not hidden_states.is_contiguous():
            raise ValueError(
                f"{type(self).__name__} requires contiguous hidden states on "
                f"{self.device}."
            )
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} requires hidden_states_scale=None."
            )
        num_tokens, hidden_size = hidden_states.shape
        if num_tokens == 0:
            raise NotImplementedError(
                f"{type(self).__name__} does not support zero tokens."
            )
        _validate_prerouted_inputs(
            act,
            num_tokens,
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32,),
            require_contiguous=True,
        )
        return hidden_states, num_tokens, hidden_size

    def _configure_tuning(self, num_tokens: int, hidden_size: int) -> None:
        bucket = map_to_hybrid_bucket(
            num_tokens, self.config.execution.tune_max_num_tokens
        )
        self.tuning_config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=(0, 1, 2, 3),
                    dim_idx=(0, 0, 0, 0),
                    gen_tuning_buckets=(bucket,),
                    map_to_tuning_buckets=make_hybrid_bucket_mapper(
                        self.config.execution.tune_max_num_tokens
                    ),
                ),
            ),
            use_cuda_graph=True,
            inputs_pre_hook=self._prepare_tuning_inputs,
        )
        self._ensure_workspace(num_tokens, hidden_size)

    def _gemm_problem(
        self,
        inputs: List[torch.Tensor],
        *,
        stage: int,
        block_size: int,
    ) -> _CuTileGemmProblem:
        hidden_size = inputs[1].shape[1]
        intermediate_size = self.config.experts.intermediate_size
        if stage == 1:
            n = intermediate_size * (2 if self.config.activation.is_gated else 1)
            k = hidden_size
        elif stage == 2:
            n, k = hidden_size, intermediate_size
        else:
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        return _CuTileGemmProblem(
            stage=stage,
            arch=self._device_arch,
            block_size=block_size,
            n=n,
            k=k,
        )

    def _stage_tactics(
        self,
        inputs: List[torch.Tensor],
        *,
        stage: int,
        block_size: int,
    ) -> List[Any]:
        return _cutile_bf16_gemm_configs(
            self._gemm_problem(inputs, stage=stage, block_size=block_size)
        )

    def _stage_tactic_slice(self, stage: int) -> slice:
        return slice(1, 4) if stage == 1 else slice(4, 7)

    def _stage_cache_key(
        self,
        inputs: List[torch.Tensor],
        *,
        stage: int,
        block_size: int,
    ) -> tuple[Any, ...]:
        del inputs
        return (
            "cutile_bf16_stage",
            self._device_arch,
            self._num_sms,
            stage,
            block_size,
            int(self.config.activation.type),
            repr(self.config.activation),
            self.config.routing.num_experts,
            self.config.routing.top_k,
            self.config.experts.intermediate_size,
        )

    def _fallback_tactic(
        self, inputs: List[torch.Tensor]
    ) -> tuple[int, int, int, int, int, int, int]:
        block_size = self._factorized_block_sizes(inputs[2].numel())[0]
        gemm1 = _cutile_bf16_gemm_configs(
            self._gemm_problem(inputs, stage=1, block_size=block_size)
        )[0]
        gemm2 = _cutile_bf16_gemm_configs(
            self._gemm_problem(inputs, stage=2, block_size=block_size)
        )[0]
        return (block_size, *gemm1, *gemm2)

    def _factorized_tactics(self, inputs: List[torch.Tensor]) -> list[tuple[int, ...]]:
        fallback = self._fallback_tactic(inputs)
        block_size = fallback[0]
        gemm1_runner = _CuTileStageRunner(self, 1, block_size, fallback)
        gemm2_runner = _CuTileStageRunner(self, 2, block_size, fallback)
        return _factorized_cutile_tactics(
            self,
            inputs,
            block_size,
            gemm1_runner,
            gemm2_runner,
            fallback[1:4],
            fallback[4:7],
        )

    def _candidate_non_gated_block_sizes(self, num_assignments: int) -> tuple[int, ...]:
        num_experts = self.config.routing.num_experts
        rows_per_expert = (num_assignments + num_experts - 1) // num_experts
        prefill_threshold = {89: 256, 90: 32, 120: 128, 121: 128}[self._device_arch]
        return (32,) if rows_per_expert < prefill_threshold else (64,)

    def _gated_block_size(self, num_assignments: int) -> int:
        num_experts = self.config.routing.num_experts
        rows_per_expert = (num_assignments + num_experts - 1) // num_experts
        if rows_per_expert < 64:
            return 32
        return 64 if rows_per_expert < 512 else 128

    def _factorized_block_sizes(self, num_assignments: int) -> tuple[int, ...]:
        if self.config.activation.is_gated:
            return (self._gated_block_size(num_assignments),)
        return self._candidate_non_gated_block_sizes(num_assignments)

    def get_valid_tactics(self, inputs: List[torch.Tensor], _profile: Any) -> List[Any]:
        self._require_built()
        if len(inputs) != 6:
            raise ValueError(
                f"{type(self).__name__} expects 6 inputs, got {len(inputs)}."
            )
        return self._factorized_tactics(inputs)

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        hidden_states, num_tokens, hidden_size = self._validate_inputs(act)
        view = weights.get_view(self.backend_key)
        missing = [key for key in ("w1", "w2") if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        w1, w2 = view["w1"], view["w2"]
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        expected_w1 = (
            num_experts,
            hidden_size,
            intermediate_size * (2 if self.config.activation.is_gated else 1),
        )
        expected_w2 = (num_experts, intermediate_size, hidden_size)
        if w1.dtype is not torch.bfloat16 or w2.dtype is not torch.bfloat16:
            raise TypeError("cuTile BF16 prepared weights must use torch.bfloat16.")
        if tuple(w1.shape) != expected_w1 or tuple(w2.shape) != expected_w2:
            raise ValueError(
                f"cuTile BF16 weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        if any(t.device != self.device for t in (w1, w2)):
            raise ValueError(
                "cuTile BF16 prepared weights must match the runner device."
            )
        if not w1.is_contiguous() or not w2.is_contiguous():
            raise ValueError("cuTile BF16 prepared weights must be contiguous.")

        capacity = map_to_hybrid_bucket(
            num_tokens, self.config.execution.tune_max_num_tokens
        )
        num_assignments = capacity * self.config.routing.top_k
        max_padded_assignments = num_assignments + num_experts * (
            max(self._block_sizes) - 1
        )
        _validate_cutile_int32_routing(
            type(self).__name__, num_assignments, max_padded_assignments
        )
        self._configure_tuning(num_tokens, hidden_size)
        return [
            hidden_states.new_empty((num_tokens, hidden_size)),
            hidden_states,
            act.topk_ids,
            act.topk_weights,
            w1,
            w2,
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if len(inputs) != 6:
            raise ValueError(
                f"{type(self).__name__} expects 6 inputs, got {len(inputs)}."
            )
        hidden_size = inputs[1].shape[1]
        if tactic == -1:
            tactic = self._fallback_tactic(inputs)
        if not isinstance(tactic, (tuple, list)) or len(tactic) != 7:
            raise ValueError(
                f"{type(self).__name__} tactic must be -1 or "
                "(block, g1_tile_n, g1_tile_k, g1_occ, "
                "g2_tile_n, g2_tile_k, g2_occ)."
            )
        block_size, g1_n, g1_k, g1_occ, g2_n, g2_k, g2_occ = map(int, tactic)
        if block_size not in self._block_sizes:
            raise ValueError(
                f"cuTile BF16 block size must be one of {self._block_sizes}, "
                f"got {block_size}."
            )
        for stage, config in (
            (1, (g1_n, g1_k, g1_occ)),
            (2, (g2_n, g2_k, g2_occ)),
        ):
            problem = self._gemm_problem(inputs, stage=stage, block_size=block_size)
            reason = _cutile_bf16_config_rejection_reason(problem, config)
            if reason is not None:
                raise NotImplementedError(
                    f"CuTileBf16Runner GEMM{stage} tactic is unsupported: {reason}."
                )
        self._ensure_workspace(inputs[1].shape[0], hidden_size)
        gemm1_config = self._kernel_module.GemmConfig(g1_n, g1_k, g1_occ)
        gemm2_config = self._kernel_module.GemmConfig(g2_n, g2_k, g2_occ)
        return self._kernel_module.run_moe(
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            inputs[5],
            inputs[0],
            self._workspace,
            activation=self.config.activation,
            block_size=block_size,
            gemm1_config=gemm1_config,
            gemm2_config=gemm2_config,
            sorted_io=self._use_sorted_io(inputs[2].numel()),
        )

    def _cache_key_extras(self) -> tuple:
        return super()._cache_key_extras() + (
            self._device_arch,
            self._num_sms,
            self._block_sizes,
        )


# ---------------------------------------------------------------------------
# cuTile FP4-weight runners
# ---------------------------------------------------------------------------


_CUTILE_FP4_GATED_FUSION_MIN_ASSIGNMENTS = 64
_CUTILE_FP4_GEMM_CONFIGS = (
    (128, 128, 2),
    (256, 64, 2),
    (256, 128, 1),
    (128, 64, 2),
    (128, 64, 4),
    (128, 256, 2),
    (256, 64, 1),
    (256, 128, 2),
    (256, 256, 1),
)
_CUTILE_NVFP4_W4A16_SM12X_EXTRA_GEMM_CONFIGS = (
    (128, 128, 1),
    (128, 256, 1),
)


def _cutile_fp8_gemm_candidates(
    problem: _CuTileGemmProblem,
) -> tuple[tuple[int, int, int], ...]:
    """Return the compact FP8 stage-tuning set for a GEMM problem."""
    common = (
        (64, 128, 2),
        (128, 128, 2),
        (64, 128, 4),
        (128, 128, 1),
        (128, 256, 2),
        (256, 128, 2),
    )
    if problem.stage == 2:
        return (*common, (128, 64, 4))
    # Full-model SM89/SM90/SM120 sweeps found 256x128x1 useful only in GEMM1.
    # The wider-K variant replaces a never-selected sparse tile for Hopper's
    # 64-row GEMM1 schedule. Persisted tactics outside this shortlist remain
    # valid; this only limits configurations compiled during fresh tuning.
    if problem.arch == 90 and problem.block_size == 64:
        return (*common[1:], (256, 128, 1), (256, 256, 1))
    return (*common, (256, 128, 1))


def _cutile_fp4_config_rejection_reason(
    problem: _CuTileGemmProblem, config: tuple[int, int, int]
) -> str | None:
    tile_n, tile_k, _ = config
    if tile_n % 128 != 0:
        return "FP4 grouped GEMM requires tile_n divisible by 128"
    effective_tile_n = (
        tile_n // 2
        if problem.stage == 1 and problem.fused_epilogue and problem.is_gated
        else tile_n
    )
    if effective_tile_n > 2 * problem.n:
        return f"effective tile_n={effective_tile_n} exceeds 2*N={2 * problem.n}"
    if tile_k > 2 * problem.k:
        return f"tile_k={tile_k} exceeds 2*K={2 * problem.k}"
    if problem.fused_epilogue:
        if problem.stage != 1:
            return "only GEMM1 supports a fused activation epilogue"
        if effective_tile_n < 128:
            return (
                "fused GEMM1 requires an effective tile_n of at least 128, "
                f"got {effective_tile_n}"
            )
        if problem.is_gated and problem.n % effective_tile_n != 0:
            return (
                f"gated fused GEMM1 requires N={problem.n} to be divisible by "
                f"effective tile_n={effective_tile_n}"
            )
    return None


class _CuTileFp8StageRunner(TunableRunner):
    def __init__(
        self,
        parent: Any,
        stage: int,
        fallback: tuple[int, ...],
    ):
        self.parent = parent
        self.stage = stage
        self.fallback = fallback

    def get_valid_tactics(self, inputs: list[torch.Tensor], _profile: Any) -> list[Any]:
        return self.parent._stage_tactics(
            inputs, stage=self.stage, block_size=self.fallback[1]
        )

    def forward(
        self,
        inputs: list[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        stage_slice = slice(2, 5) if self.stage == 1 else slice(5, 8)
        values = self.fallback[stage_slice] if tactic == -1 else tuple(map(int, tactic))
        if len(values) != 3:
            raise ValueError(
                f"{self.parent.backend_key} sorted GEMM{self.stage} tactics "
                "must contain three integers."
            )
        compound = list(self.fallback)
        compound[stage_slice] = values
        return self.parent.forward(
            inputs,
            tactic=tuple(compound),
            do_preparation=do_preparation,
            **kwargs,
        )

    def get_cache_key_extras(self, inputs: list[torch.Tensor]) -> tuple[Any, ...]:
        return (
            "cutile_fp8_sorted_stage_v1",
            self.fallback[0],
            *self.parent._stage_cache_key(
                inputs,
                stage=self.stage,
                block_size=self.fallback[1],
            ),
        )


class _CuTileFp8Runner(CuTileBf16Runner):
    """Shared FP8/MXFP8 adapter; routing and staged tuning follow BF16."""

    _block_sizes: ClassVar[tuple[int, ...]] = (16, 32, 64, 128)
    _activation_fp8: ClassVar[bool] = True
    _block_scaled: ClassVar[bool] = False
    _weight_fp4: ClassVar[bool] = False
    _supported_archs: ClassVar[tuple[int, ...]] = _CUTILE_FP8_ARCHS
    _precision_name = "FP8"

    @staticmethod
    def _fp8_mode(*, fused: bool, persistent: bool) -> int:
        return 1 + int(fused) + 2 * int(persistent)

    def _compilation_block_size(self, tactic: Any) -> int:
        """Return the block size after the sorted-execution mode field."""
        if not isinstance(tactic, (tuple, list)) or len(tactic) not in (7, 8):
            raise ValueError(f"invalid cuTile FP8 tactic: {tactic!r}.")
        return int(tactic[1] if len(tactic) == 8 else tactic[0])

    def _fp8_sorted_modes(self, inputs: List[torch.Tensor]) -> tuple[int, ...]:
        num_assignments = inputs[2].numel()
        fused = (
            (True,)
            if self._activation_fp8
            and self.config.activation.is_gated
            and inputs[1].shape[0] <= 2
            else (
                (False, True)
                if self._activation_fp8
                and self.config.activation.is_gated
                and inputs[1].shape[0] <= 4
                else (False,)
            )
        )
        rows_per_expert = (
            num_assignments + self.config.routing.num_experts - 1
        ) // self.config.routing.num_experts
        persistent = (
            (False, True)
            if self._device_arch in (90, 120, 121)
            and rows_per_expert >= 64
            and not (self._activation_fp8 and self._block_scaled)
            else (False,)
        )
        modes = tuple(
            self._fp8_mode(fused=fuse, persistent=keep_resident)
            for keep_resident in persistent
            for fuse in fused
        )
        return modes

    def _fused_gemm1_quant_rejection_reason(
        self, gemm1_config: tuple[int, int, int]
    ) -> str | None:
        if not (self._activation_fp8 and self._block_scaled):
            return "fused GEMM1 quantization requires MXFP8 activations"
        if self.config.activation.is_gated != self._weight_fp4:
            return (
                "fused GEMM1 quantization supports gated MXFP4 weights or "
                "ungated FP8/MXFP8 weights"
            )
        tile_n = gemm1_config[0]
        intermediate_size = self.config.experts.intermediate_size
        if self.config.activation.is_gated and intermediate_size % tile_n:
            return (
                f"gated fused GEMM1 quantization requires intermediate_size="
                f"{intermediate_size} to be divisible by tile_n={tile_n}"
            )
        return None

    def _persistent_factors(self) -> tuple[int, int]:
        # Cold-L2 model-shape sweeps favor different resident grids by MMA path.
        if self._device_arch == 90:
            return (2, 2) if self._activation_fp8 else (1, 2)
        if not self._activation_fp8:
            return (2, 2) if self._block_scaled else (4, 4)
        return (2, 1) if self.config.activation.is_gated else (1, 2)

    def _check_support(self) -> None:
        super()._check_support()

    def _build(self) -> None:
        from .cutile import fp8

        self._kernel_module = fp8

    def _workspace_kwargs(self, max_num_assignments: int) -> dict[str, Any]:
        del max_num_assignments
        return dict(
            activation_fp8=self._activation_fp8, block_scaled=self._block_scaled
        )

    def _factorized_block_sizes(self, num_assignments: int) -> tuple[int, ...]:
        rows_per_expert = (
            num_assignments + self.config.routing.num_experts - 1
        ) // self.config.routing.num_experts
        # A 16-row block avoids severe expert padding at sparse H100 loads and
        # on the SM12x mixed FP4/FP8 path. Smaller blocks are legal but slow.
        if rows_per_expert <= 16 and (
            self._device_arch == 90
            or (self._device_arch in (120, 121) and self._weight_fp4)
        ):
            return (16,)
        if not self.config.activation.is_gated:
            return super()._factorized_block_sizes(num_assignments)
        # Balance expert padding against weight reuse for each MMA path.
        if self._device_arch == 90 and not self._activation_fp8:
            if rows_per_expert < 64:
                return (32,)
            use_wide_block = rows_per_expert >= 128 or (
                rows_per_expert >= 64 and self.config.experts.intermediate_size > 1024
            )
            return (128 if use_wide_block else 64,)
        if self._device_arch in (120, 121):
            if not self._activation_fp8:
                use_wide_block = (
                    self._block_scaled
                    and rows_per_expert >= 256
                    and self.config.experts.intermediate_size <= 512
                )
                return (64 if use_wide_block else 32,)
            if self._block_scaled and not self._weight_fp4:
                use_wide_block = (
                    rows_per_expert >= 192
                    and self.config.experts.intermediate_size > 512
                )
                return (64 if use_wide_block else 32,)
            return (64 if rows_per_expert >= 192 else 32,)
        return super()._factorized_block_sizes(num_assignments)

    def _stage_tactics(
        self, inputs: List[torch.Tensor], *, stage: int, block_size: int
    ) -> List[Any]:
        problem = self._gemm_problem(inputs, stage=stage, block_size=block_size)
        # Keep K tiles aligned to four scale groups; the MXFP4 scale loader
        # additionally needs 128-wide N tiles. Tails are masked in the kernels.
        candidates = _cutile_fp8_gemm_candidates(problem)
        if stage == 1 and not self._activation_fp8 and inputs[1].shape[0] <= 2:
            # Cold-L2 sweeps consistently favor occupancy 2 for sparse A16;
            # occupancy 4 first becomes useful from four tokens onward.
            candidates = tuple(
                config for config in candidates if config != (64, 128, 4)
            )
        return _valid_cutile_gemm_configs(
            problem, candidates, self._fp8_rejection_reason, type(self).__name__
        )

    def _fp8_rejection_reason(
        self, problem: _CuTileGemmProblem, config: tuple[int, int, int]
    ) -> str | None:
        n, k, _ = config
        if config not in _CUTILE_FP4_GEMM_CONFIGS + (
            (64, 128, 2),
            (64, 128, 4),
            (128, 128, 1),
        ):
            return "unknown FP8 GEMM config"
        allow_k64 = (
            self._device_arch == 90
            and problem.stage == 2
            and problem.block_size == 16
            and not self._weight_fp4
            and config == (128, 64, 4)
        ) or (
            self._device_arch in (120, 121)
            and problem.stage == 2
            and not self._weight_fp4
            and not self._activation_fp8
            and self._block_scaled
            and problem.k % 128 != 0
        )
        tile_k_alignment = 64 if allow_k64 else 128
        if allow_k64 and k == 64 and n != 128:
            return "64-wide K tiles are supported only with tile_n=128"
        if k % tile_k_alignment or (self._weight_fp4 and n % 128):
            return (
                f"FP8 requires tile_k divisible by {tile_k_alignment}; "
                "MXFP4 requires tile_n divisible by 128"
            )
        # Retain at least the smallest legal padded tile for tiny dimensions.
        if n > max(128 if self._weight_fp4 else 64, 2 * problem.n) or k > max(
            128, 2 * problem.k
        ):
            return f"tile {config} is oversized for N={problem.n}, K={problem.k}"
        return None

    def _stage_cache_key(
        self, inputs: List[torch.Tensor], *, stage: int, block_size: int
    ) -> tuple[Any, ...]:
        return (self.backend_key, self.config.quant.pair) + super()._stage_cache_key(
            inputs, stage=stage, block_size=block_size
        )

    def _fallback_tactic(
        self, inputs: List[torch.Tensor]
    ) -> tuple[int, int, int, int, int, int, int]:
        block = self._factorized_block_sizes(inputs[2].numel())[0]
        return (
            block,
            *self._stage_tactics(inputs, stage=1, block_size=block)[0],
            *self._stage_tactics(inputs, stage=2, block_size=block)[0],
        )

    def _factorized_sorted_tactics(
        self, inputs: List[torch.Tensor], mode: int
    ) -> list[tuple[int, ...]]:
        gather_fallback = self._fallback_tactic(inputs)
        block_size = gather_fallback[0]
        fallback = (mode, *gather_fallback)
        gemm1_runner = _CuTileFp8StageRunner(self, 1, fallback)
        gemm2_runner = _CuTileFp8StageRunner(self, 2, fallback)
        tuner = AutoTuner.get()
        tuning_config = TuningConfig(
            use_cuda_graph=True,
            inputs_pre_hook=self._prepare_tuning_inputs,
        )
        prefix = (
            f"moe_{self.backend_key}_sorted_v1_sm{self._device_arch}_"
            f"b{block_size}_m{mode}"
        )
        top_k = self._num_top_tactics_per_stage
        gemm1 = _resolve_cutile_stage_tactics(
            tuner.rank_tactics(
                f"{prefix}_gemm1",
                [gemm1_runner],
                tuning_config,
                inputs,
                k=top_k,
            ),
            gather_fallback[1:4],
            arity=3,
            name=f"{self.backend_key} sorted GEMM1",
        )
        if gather_fallback[1:4] not in gemm1:
            gemm1[-1] = gather_fallback[1:4]
        gemm2_runner.fallback = (
            mode,
            block_size,
            *gemm1[0],
            *gather_fallback[4:7],
        )
        gemm2 = _resolve_cutile_stage_tactics(
            tuner.rank_tactics(
                f"{prefix}_gemm2",
                [gemm2_runner],
                tuning_config,
                inputs,
                k=top_k,
            ),
            gather_fallback[4:7],
            arity=3,
            name=f"{self.backend_key} sorted GEMM2",
        )
        if gather_fallback[4:7] not in gemm2:
            gemm2[-1] = gather_fallback[4:7]
        return [
            (mode, block_size, *gemm1_config, *gemm2_config)
            for gemm1_config in gemm1
            for gemm2_config in gemm2
        ]

    def _include_gather_tactics(self, num_assignments: int) -> bool:
        # Full-model cold-L2 sweeps found sorted input universally faster on
        # SM89/SM90, and on SM12x for MXFP8xBF16 and MXFP4xMXFP8. Avoid tuning
        # the two gather GEMMs where that path never wins.
        if (
            self._device_arch not in (120, 121)
            or self._weight_fp4
            or (self._block_scaled and not self._activation_fp8)
        ):
            return False
        num_tokens = num_assignments // self.config.routing.top_k
        gather_min_tokens = 16 if self._activation_fp8 else 32
        rows_per_expert = (
            num_assignments + self.config.routing.num_experts - 1
        ) // self.config.routing.num_experts
        # SM12x sweeps found no gather winner once each expert averages at
        # least one 64-row block.
        return num_tokens >= gather_min_tokens and rows_per_expert < 64

    def get_valid_tactics(self, inputs: List[torch.Tensor], _profile: Any) -> List[Any]:
        self._require_built()
        gather = (
            [(0, *tactic) for tactic in self._factorized_tactics(inputs)]
            if self._include_gather_tactics(inputs[2].numel())
            else []
        )
        modes = self._fp8_sorted_modes(inputs)
        # GEMM rankings are independent of the exact quantization fusion mode.
        # Rank one sorted schedule, then let the end-to-end tuner compare the
        # small set of applicable fusion/persistence variants.
        ranked = self._factorized_sorted_tactics(inputs, modes[0])
        sorted_tactics = [(mode, *tactic[1:]) for mode in modes for tactic in ranked]
        rows_per_expert = (
            inputs[2].numel() + self.config.routing.num_experts - 1
        ) // self.config.routing.num_experts
        if self._activation_fp8 and self._block_scaled and rows_per_expert >= 64:
            # Gated fusion uses the measured register-safe GEMM1 tile; ungated
            # fusion reuses the independently ranked GEMM1 winner. Pair either
            # with two ranked GEMM2 winners for the end-to-end decision.
            fused_gemm1: tuple[int, int, int] = (
                (128, 128, 2)
                if self.config.activation.is_gated
                else (ranked[0][2], ranked[0][3], ranked[0][4])
            )
            if self._fused_gemm1_quant_rejection_reason(fused_gemm1) is None:
                gemm2 = list(dict.fromkeys(tactic[5:8] for tactic in ranked))[:2]
                sorted_tactics.extend(
                    (5, ranked[0][1], *fused_gemm1, *gemm2_config)
                    for gemm2_config in gemm2
                )
        return list(dict.fromkeys((*gather, *sorted_tactics)))

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        hidden_states, tokens, hidden = self._validate_inputs(act)
        inter = self.config.experts.intermediate_size
        if min(hidden, inter) <= 0 or hidden % 32 or inter % 32:
            raise ValueError(
                "cuTile FP8 requires positive hidden/intermediate sizes divisible by 32."
            )
        view = weights.get_view(self.backend_key)
        tensors = [view[key] for key in ("w1", "w1_scale", "w2", "w2_scale")]
        experts = self.config.routing.num_experts
        n1 = inter * (2 if self.config.activation.is_gated else 1)
        for name, w, s, n, k in (
            ("w1", *tensors[:2], n1, hidden),
            ("w2", *tensors[2:], hidden, inter),
        ):
            shape = (experts, n, k // 2 if self._weight_fp4 else k)
            if tuple(w.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}.")
            dtype = torch.uint8 if self._weight_fp4 else torch.float8_e4m3fn
            if w.dtype != dtype:
                raise TypeError(f"{name} must use {dtype}.")
            scale_shape: tuple[int, ...]
            if self._weight_fp4:
                scale_shape = (experts, (n + 127) // 128, (k // 32 + 3) // 4, 32, 16)
            else:
                scale_shape = (
                    (experts, n, k // 32) if self._block_scaled else (experts,)
                )
            if tuple(s.shape) != scale_shape:
                raise ValueError(f"{name}_scale must have shape {scale_shape}.")
            scale_dtype = torch.float8_e8m0fnu if self._block_scaled else torch.float32
            if s.dtype != scale_dtype:
                raise TypeError(f"{name}_scale must use {scale_dtype}.")
        if any(t.device != self.device or not t.is_contiguous() for t in tensors):
            raise ValueError(
                "cuTile FP8 prepared weights/scales must be contiguous on the runner device."
            )
        capacity = map_to_hybrid_bucket(
            tokens, self.config.execution.tune_max_num_tokens
        )
        assignments = capacity * self.config.routing.top_k
        _validate_cutile_int32_routing(
            type(self).__name__,
            assignments,
            assignments + experts * (max(self._block_sizes) - 1),
        )
        self._configure_tuning(tokens, hidden)
        return [
            hidden_states.new_empty((tokens, hidden)),
            hidden_states,
            act.topk_ids,
            act.topk_weights,
            *tensors,
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if len(inputs) != 8:
            raise ValueError(f"{type(self).__name__} expects 8 inputs.")
        if tactic == -1:
            tactic = self._fallback_tactic(inputs)
        if not isinstance(tactic, (tuple, list)) or len(tactic) not in (7, 8):
            raise ValueError(
                "cuTile FP8 tactic must be -1, a legacy seven-integer tuple, "
                "or (mode, block, GEMM1 config, GEMM2 config)."
            )
        if len(tactic) == 7:
            mode = 0
            values = tuple(map(int, tactic))
        else:
            mode, *rest = map(int, tactic)
            values = tuple(rest)
        if mode not in range(6):
            raise ValueError(f"unsupported cuTile FP8 execution mode {mode}.")
        block, g1_n, g1_k, g1_occ, g2_n, g2_k, g2_occ = values
        configs = ((g1_n, g1_k, g1_occ), (g2_n, g2_k, g2_occ))
        if mode == 5:
            reason = self._fused_gemm1_quant_rejection_reason(configs[0])
            if reason is not None:
                raise ValueError(f"cuTile {reason}.")
        if block not in self._block_sizes:
            raise ValueError(f"unsupported cuTile FP8 block size {block}.")
        for stage, tile in enumerate(configs, start=1):
            problem = self._gemm_problem(inputs, stage=stage, block_size=block)
            reason = self._fp8_rejection_reason(problem, tile)
            if reason is not None:
                raise NotImplementedError(
                    f"{type(self).__name__} GEMM{stage}: {reason}."
                )
        self._ensure_workspace(*inputs[1].shape)
        return self._kernel_module.run_moe(
            *inputs[1:4],
            *inputs[4:],
            inputs[0],
            self._workspace,
            activation=self.config.activation,
            activation_fp8=self._activation_fp8,
            block_scaled=self._block_scaled,
            weight_fp4=self._weight_fp4,
            block_size=block,
            gemm1_config=self._kernel_module.GemmConfig(*configs[0]),
            gemm2_config=self._kernel_module.GemmConfig(*configs[1]),
            sorted_input=mode != 0,
            fuse_quantization=mode in (2, 4),
            num_sms=self._num_sms,
            persistent_factors=(
                self._persistent_factors()
                if mode in (3, 4)
                else ((0, self._persistent_factors()[1]) if mode == 5 else (0, 0))
            ),
            fuse_gemm1_quant=mode == 5,
        )


class CuTileFp8PerTensorRunner(_CuTileFp8Runner):
    backend_key = "cutile_fp8_per_tensor"
    supported_quant_variants = ((QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),)


class CuTileFp8PerTensorBf16Runner(CuTileFp8PerTensorRunner):
    supported_quant_variants = ((QuantFormat.FP8PerTensor, QuantFormat.BF16),)
    _activation_fp8 = False
    _supported_archs = _CUTILE_BF16_ARCHS


class CuTileMxfp8Runner(_CuTileFp8Runner):
    backend_key = "cutile_mxfp8"
    supported_quant_variants = ((QuantFormat.MXFP8, QuantFormat.MXFP8),)
    _block_scaled = True
    _supported_archs: ClassVar[tuple[int, ...]] = _CUTILE_MXFP8_ARCHS
    _precision_name = "MXFP8"


class CuTileMxfp8Bf16Runner(CuTileMxfp8Runner):
    supported_quant_variants = ((QuantFormat.MXFP8, QuantFormat.BF16),)
    _activation_fp8 = False
    _supported_archs = _CUTILE_BF16_ARCHS


class CuTileMxfp4Mxfp8Runner(CuTileMxfp8Runner):
    backend_key = "cutile_mxfp4"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP8),)
    _weight_fp4 = True
    _precision_name = "MXFP4 x MXFP8"


class _CuTileFp4Runner(CuTileBf16Runner):
    """Shared adapter for cuTile FP4-weight MoE pipelines."""

    _activation_fp4: ClassVar[bool]
    _scale_block_size: ClassVar[int]
    _scale_dtype: ClassVar[torch.dtype]

    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    _block_sizes = (16, 32, 64, 128)

    def _build(self) -> None:
        from .cutile import fp4

        self._kernel_module = fp4

    def _ensure_workspace(self, num_tokens: int, hidden_size: int) -> None:
        self._require_built()
        ceiling = self.config.execution.tune_max_num_tokens
        if num_tokens > ceiling:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds tune_max_num_tokens={ceiling}."
            )
        capacity = map_to_hybrid_bucket(num_tokens, ceiling)
        key = (capacity, hidden_size)
        workspace = self._workspace_cache.get(key)
        if workspace is None:
            workspace = self._kernel_module.allocate_workspace(
                num_tokens=capacity,
                hidden_size=hidden_size,
                intermediate_size=self.config.experts.intermediate_size,
                num_experts=self.config.routing.num_experts,
                top_k=self.config.routing.top_k,
                is_gated=self.config.activation.is_gated,
                block_sizes=self._block_sizes,
                activation_fp4=self._activation_fp4,
                scale_block_size=self._scale_block_size,
                scale_dtype=self._scale_dtype,
                device=self.device,
            )
            self._workspace_cache[key] = workspace
        self._workspace = workspace

    def _fp4_config_rejection_reason(
        self, problem: _CuTileGemmProblem, config: tuple[int, int, int]
    ) -> str | None:
        if config not in self._fp4_gemm_candidates():
            return f"config={config} is outside the supported cuTile FP4 tile set"
        reason = _cutile_fp4_config_rejection_reason(problem, config)
        if reason is not None:
            return reason
        tile_k = config[1]
        alignment = 4 * self._scale_block_size
        if tile_k % alignment != 0:
            return (
                f"{self._precision_name} requires tile_k divisible by {alignment}, "
                f"got {tile_k}"
            )
        return None

    def _fp4_gemm_candidates(self) -> tuple[tuple[int, int, int], ...]:
        return _CUTILE_FP4_GEMM_CONFIGS

    def _fp4_gemm_configs(
        self, problem: _CuTileGemmProblem
    ) -> list[tuple[int, int, int]]:
        return _valid_cutile_gemm_configs(
            problem,
            self._fp4_gemm_candidates(),
            self._fp4_config_rejection_reason,
            type(self).__name__,
        )

    def _candidate_block_sizes(self, num_assignments: int) -> tuple[int, ...]:
        num_experts = self.config.routing.num_experts
        rows_per_expert = (num_assignments + num_experts - 1) // num_experts
        if rows_per_expert <= 8:
            return (16, 32)
        intermediate_size = self.config.experts.intermediate_size
        if num_assignments >= 4096 and (
            intermediate_size >= 1024 or num_assignments >= 65536
        ):
            return (32, 64)
        return (32, 64, 128)

    def _fp4_gemm_problem(
        self,
        inputs: List[torch.Tensor],
        *,
        stage: int,
        block_size: int,
        fuse_gemm1: bool | None = None,
    ) -> _CuTileGemmProblem:
        hidden_size = inputs[1].shape[1]
        intermediate_size = self.config.experts.intermediate_size
        if stage == 1:
            if fuse_gemm1 is None:
                fuse_gemm1 = True
            n = intermediate_size * (
                2 if self.config.activation.is_gated and not fuse_gemm1 else 1
            )
            k = hidden_size
        elif stage == 2:
            fuse_gemm1 = False
            n, k = hidden_size, intermediate_size
        else:
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        num_assignments = inputs[2].numel()
        from .cutile.fp4 import _use_row_major_scale_layout

        input_sorted = self._activation_fp4 and _use_row_major_scale_layout(
            num_assignments, intermediate_size
        )
        return _CuTileGemmProblem(
            stage=stage,
            arch=self._device_arch,
            block_size=block_size,
            n=n,
            k=k,
            fused_epilogue=bool(fuse_gemm1),
            is_gated=self.config.activation.is_gated,
            input_sorted=input_sorted,
        )

    def _fp4_fused_gemm1_supported(
        self, inputs: List[torch.Tensor], block_size: int
    ) -> bool:
        problem = self._fp4_gemm_problem(
            inputs, stage=1, block_size=block_size, fuse_gemm1=True
        )
        return any(
            self._fp4_config_rejection_reason(problem, config) is None
            for config in self._fp4_gemm_candidates()
        )

    def _fp4_fusion_modes(
        self, inputs: List[torch.Tensor], block_size: int
    ) -> tuple[bool, ...]:
        if not self.config.activation.is_gated:
            return (True,)
        if not self._activation_fp4:
            return (False,)
        fallback = self._fp4_fallback_fuse_gemm1(inputs, block_size)
        if (
            inputs[2].numel() < _CUTILE_FP4_GATED_FUSION_MIN_ASSIGNMENTS
            or not self._fp4_fused_gemm1_supported(inputs, block_size)
        ):
            return (False,)
        return (fallback, not fallback)

    def _stage_tactics(
        self,
        inputs: List[torch.Tensor],
        *,
        stage: int,
        block_size: int,
    ) -> List[Any]:
        if stage == 2:
            return self._fp4_gemm_configs(
                self._fp4_gemm_problem(inputs, stage=2, block_size=block_size)
            )
        return list(
            dict.fromkeys(
                (int(fuse_gemm1), *config)
                for fuse_gemm1 in self._fp4_fusion_modes(inputs, block_size)
                for config in self._fp4_gemm_configs(
                    self._fp4_gemm_problem(
                        inputs,
                        stage=1,
                        block_size=block_size,
                        fuse_gemm1=fuse_gemm1,
                    )
                )
            )
        )

    def _stage_tactic_slice(self, stage: int) -> slice:
        return slice(1, 5) if stage == 1 else slice(5, 8)

    def _stage_cache_key(
        self,
        inputs: List[torch.Tensor],
        *,
        stage: int,
        block_size: int,
    ) -> tuple[Any, ...]:
        problem = self._fp4_gemm_problem(
            inputs,
            stage=stage,
            block_size=block_size,
            fuse_gemm1=False,
        )
        # Preserve existing NVFP4 W4A4 stage-cache entries.
        precision_key = (
            ("cutile_w4a4_stage",)
            if self._precision_name == "NVFP4" and self._activation_fp4
            else (
                "cutile_fp4_stage",
                self._precision_name,
                "a4" if self._activation_fp4 else "a16",
            )
        )
        return (
            *precision_key,
            self._device_arch,
            self._num_sms,
            stage,
            block_size,
            self._fp4_fusion_modes(inputs, block_size) if stage == 1 else (False,),
            problem.input_sorted,
            int(self.config.activation.type),
            repr(self.config.activation),
            self.config.routing.num_experts,
            self.config.routing.top_k,
            self.config.experts.intermediate_size,
        )

    def _fp4_fallback_fuse_gemm1(
        self, inputs: List[torch.Tensor], block_size: int
    ) -> bool:
        if not self.config.activation.is_gated:
            return True
        if not self._activation_fp4:
            return False
        num_assignments = inputs[2].numel()
        rows_per_expert = (
            num_assignments + self.config.routing.num_experts - 1
        ) // self.config.routing.num_experts
        return (
            num_assignments >= _CUTILE_FP4_GATED_FUSION_MIN_ASSIGNMENTS
            and block_size < 128
            and not (rows_per_expert >= 16 and rows_per_expert < block_size)
            and self._fp4_fused_gemm1_supported(inputs, block_size)
        )

    def _fp4_gated_block_size(self, num_assignments: int) -> int:
        rows_per_expert = (
            num_assignments + self.config.routing.num_experts - 1
        ) // self.config.routing.num_experts
        if rows_per_expert <= 8:
            return 16
        if rows_per_expert <= 32:
            return 32
        if rows_per_expert <= 64:
            return 64
        return 128 if rows_per_expert <= 128 else 64

    def _fp4_block_size(self, num_assignments: int) -> int:
        if self.config.activation.is_gated and self._activation_fp4:
            return self._fp4_gated_block_size(num_assignments)
        candidates = self._candidate_block_sizes(num_assignments)
        rows_per_expert = (
            num_assignments + self.config.routing.num_experts - 1
        ) // self.config.routing.num_experts
        if rows_per_expert <= 32:
            return candidates[0]
        if rows_per_expert <= 64 and 64 in candidates:
            return 64
        if rows_per_expert <= 128 and 32 in candidates:
            return 32
        return 64 if 64 in candidates else candidates[0]

    def _fp4_fallback_tactic(
        self, inputs: List[torch.Tensor]
    ) -> tuple[int, int, int, int, int, int, int, int]:
        num_assignments = inputs[2].numel()
        block_size = self._fp4_block_size(num_assignments)
        if self.config.activation.is_gated and self._activation_fp4:
            small_defaults = (
                (8, (0, 128, 256, 2, 256, 128, 2)),
                (16, (0, 256, 256, 1, 256, 256, 1)),
                (32, (0, 256, 128, 2, 128, 128, 2)),
                (64, (1, 256, 128, 2, 128, 128, 2)),
            )
            for limit, stage_tactics in small_defaults:
                if num_assignments > limit:
                    continue
                fuse_gemm1 = bool(stage_tactics[0])
                gemm1_problem = self._fp4_gemm_problem(
                    inputs,
                    stage=1,
                    block_size=block_size,
                    fuse_gemm1=fuse_gemm1,
                )
                gemm2_problem = self._fp4_gemm_problem(
                    inputs, stage=2, block_size=block_size
                )
                if (
                    self._fp4_config_rejection_reason(gemm1_problem, stage_tactics[1:4])
                    is None
                    and self._fp4_config_rejection_reason(
                        gemm2_problem, stage_tactics[4:7]
                    )
                    is None
                ):
                    return (block_size, *stage_tactics)
                break
        fuse_gemm1 = self._fp4_fallback_fuse_gemm1(inputs, block_size)
        gemm1 = self._fp4_gemm_configs(
            self._fp4_gemm_problem(
                inputs,
                stage=1,
                block_size=block_size,
                fuse_gemm1=fuse_gemm1,
            )
        )[0]
        gemm2 = self._fp4_gemm_configs(
            self._fp4_gemm_problem(inputs, stage=2, block_size=block_size)
        )[0]
        return (block_size, int(fuse_gemm1), *gemm1, *gemm2)

    def _factorized_fp4_tactics(
        self, inputs: List[torch.Tensor]
    ) -> list[tuple[int, ...]]:
        fallback = self._fp4_fallback_tactic(inputs)
        block_size = fallback[0]
        gemm1_runner = _CuTileStageRunner(self, 1, block_size, fallback)
        gemm2_runner = _CuTileStageRunner(self, 2, block_size, fallback)
        activation_name = self.config.activation.type.name.lower()
        name_suffix = f"_{activation_name}"
        if not (self._precision_name == "NVFP4" and self._activation_fp4):
            name_suffix = (
                f"_{self._precision_name.lower()}_"
                f"{'a4' if self._activation_fp4 else 'a16'}{name_suffix}"
            )
        return _factorized_cutile_tactics(
            self,
            inputs,
            block_size,
            gemm1_runner,
            gemm2_runner,
            fallback[1:5],
            fallback[5:8],
            name_suffix=name_suffix,
        )

    def get_valid_tactics(self, inputs: List[torch.Tensor], _profile: Any) -> List[Any]:
        self._require_built()
        if len(inputs) != 10:
            raise ValueError(
                f"{type(self).__name__} expects 10 inputs, got {len(inputs)}."
            )
        return self._factorized_fp4_tactics(inputs)

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        hidden_states, num_tokens, hidden_size = self._validate_inputs(act)

        view = weights.get_view(self.backend_key)
        required = (
            "w1",
            "w1_scale",
            "w1_global_scale",
            "w2",
            "w2_scale",
            "w2_global_scale",
        )
        missing = [key for key in required if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        w1, w1_scale, w1_global, w2, w2_scale, w2_global = (
            view[key] for key in required
        )
        num_experts = self.config.routing.num_experts
        intermediate_size = self.config.experts.intermediate_size
        w1_rows = intermediate_size * (2 if self.config.activation.is_gated else 1)
        expected_w1 = (num_experts, w1_rows, hidden_size // 2)
        expected_w2 = (num_experts, hidden_size, intermediate_size // 2)
        if tuple(w1.shape) != expected_w1 or tuple(w2.shape) != expected_w2:
            raise ValueError(
                f"cuTile {self._precision_name} weight shapes "
                f"{tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        w1_scale_groups = hidden_size // self._scale_block_size
        w2_scale_groups = intermediate_size // self._scale_block_size
        linear_s1: tuple[int, ...] = (num_experts, w1_rows, w1_scale_groups)
        linear_s2: tuple[int, ...] = (num_experts, hidden_size, w2_scale_groups)
        swizzled_s1: tuple[int, ...] = (
            num_experts,
            (w1_rows + 127) // 128,
            (w1_scale_groups + 3) // 4,
            32,
            16,
        )
        swizzled_s2: tuple[int, ...] = (
            num_experts,
            (hidden_size + 127) // 128,
            (w2_scale_groups + 3) // 4,
            32,
            16,
        )
        if self._device_arch < 100:
            expected_s1, expected_s2 = linear_s1, linear_s2
        else:
            expected_s1, expected_s2 = swizzled_s1, swizzled_s2
        if tuple(w1_scale.shape) != expected_s1 or tuple(w2_scale.shape) != expected_s2:
            raise ValueError(
                f"cuTile {self._precision_name} block-scale shapes "
                f"{tuple(w1_scale.shape)}/{tuple(w2_scale.shape)} != "
                f"expected {expected_s1}/{expected_s2}. "
                "Prepare weights with device set to the target execution GPU; "
                "scale layouts differ between SM89/90 and SM12x."
            )
        if w1.dtype is not torch.uint8 or w2.dtype is not torch.uint8:
            raise TypeError(
                f"cuTile {self._precision_name} prepared weights must use torch.uint8."
            )
        if (
            w1_scale.dtype is not self._scale_dtype
            or w2_scale.dtype is not self._scale_dtype
        ):
            raise TypeError(
                f"cuTile {self._precision_name} block scales must use "
                f"{self._scale_dtype}."
            )
        if w1_global.dtype is not torch.float32 or w2_global.dtype is not torch.float32:
            raise TypeError(
                f"cuTile {self._precision_name} global scales must use torch.float32."
            )
        if any(
            t.device != self.device
            for t in (w1, w1_scale, w1_global, w2, w2_scale, w2_global)
        ):
            raise ValueError(
                f"cuTile {self._precision_name} prepared weights must match the "
                "runner device."
            )
        if any(
            not t.is_contiguous()
            for t in (w1, w1_scale, w1_global, w2, w2_scale, w2_global)
        ):
            raise ValueError(
                f"cuTile {self._precision_name} prepared weights must be contiguous."
            )

        capacity = map_to_hybrid_bucket(
            num_tokens, self.config.execution.tune_max_num_tokens
        )
        num_assignments = capacity * self.config.routing.top_k
        max_padded_assignments = num_assignments + num_experts * (
            max(self._block_sizes) - 1
        )
        _validate_cutile_int32_routing(
            type(self).__name__, num_assignments, max_padded_assignments
        )
        self._configure_tuning(num_tokens, hidden_size)
        return [
            hidden_states.new_empty((num_tokens, hidden_size)),
            hidden_states,
            act.topk_ids,
            act.topk_weights,
            w1,
            w1_scale,
            w1_global,
            w2,
            w2_scale,
            w2_global,
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if len(inputs) != 10:
            raise ValueError(
                f"{type(self).__name__} expects 10 inputs, got {len(inputs)}."
            )
        if tactic == -1:
            tactic = self._fp4_fallback_tactic(inputs)
        if not isinstance(tactic, (tuple, list)) or len(tactic) != 8:
            raise ValueError(
                f"{type(self).__name__} tactic must be -1 or an eight-integer tuple."
            )
        (
            block_size,
            fuse_gemm1,
            g1_n,
            g1_k,
            g1_occ,
            g2_n,
            g2_k,
            g2_occ,
        ) = map(int, tactic)
        if fuse_gemm1 not in (0, 1):
            raise ValueError("cuTile FP4 GEMM1 fusion flag must be 0 or 1.")
        expected_fuse = not self.config.activation.is_gated
        if not self._activation_fp4 and bool(fuse_gemm1) != expected_fuse:
            raise ValueError(
                f"cuTile A16 requires fuse_gemm1={int(expected_fuse)} for "
                f"{self.config.activation.type.name}."
            )
        if block_size not in self._block_sizes:
            raise ValueError(
                f"cuTile FP4 block size must be one of {self._block_sizes}, "
                f"got {block_size}."
            )
        for stage, config in (
            (1, (g1_n, g1_k, g1_occ)),
            (2, (g2_n, g2_k, g2_occ)),
        ):
            problem = self._fp4_gemm_problem(
                inputs,
                stage=stage,
                block_size=block_size,
                fuse_gemm1=bool(fuse_gemm1) if stage == 1 else False,
            )
            reason = self._fp4_config_rejection_reason(problem, config)
            if reason is not None:
                raise NotImplementedError(
                    f"{type(self).__name__} GEMM{stage} tactic is unsupported: "
                    f"{reason}."
                )
        hidden_size = inputs[1].shape[1]
        self._ensure_workspace(inputs[1].shape[0], hidden_size)
        return self._kernel_module.run_moe(
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            inputs[5],
            inputs[6],
            inputs[7],
            inputs[8],
            inputs[9],
            inputs[0],
            self._workspace,
            activation=self.config.activation,
            activation_fp4=self._activation_fp4,
            scale_block_size=self._scale_block_size,
            fuse_gemm1=bool(fuse_gemm1),
            num_sms=self._num_sms,
            block_size=block_size,
            gemm1_config=self._kernel_module.GemmConfig(g1_n, g1_k, g1_occ),
            gemm2_config=self._kernel_module.GemmConfig(g2_n, g2_k, g2_occ),
        )


class CuTileNvfp4Runner(_CuTileFp4Runner):
    """cuTile NVFP4 weights and inputs for both grouped GEMMs."""

    backend_key = "cutile_nvfp4"
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
    _supported_archs = _CUTILE_NVFP4_ARCHS
    _precision_name = "NVFP4"
    _activation_fp4 = True
    _scale_block_size = 16
    _scale_dtype = torch.float8_e4m3fn


class CuTileNvfp4Bf16Runner(_CuTileFp4Runner):
    """cuTile NVFP4 weights and BF16 activations for both grouped GEMMs."""

    backend_key = "cutile_nvfp4"
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.BF16),)
    _supported_archs = _CUTILE_W4A16_ARCHS
    _precision_name = "NVFP4"
    _activation_fp4 = False
    _scale_block_size = 16
    _scale_dtype = torch.float8_e4m3fn

    def _fp4_gemm_candidates(self) -> tuple[tuple[int, int, int], ...]:
        candidates = super()._fp4_gemm_candidates()
        if self._device_arch in (120, 121):
            return (*candidates, *_CUTILE_NVFP4_W4A16_SM12X_EXTRA_GEMM_CONFIGS)
        return candidates


class CuTileMxfp4Runner(_CuTileFp4Runner):
    """cuTile MXFP4 weights and activations for both grouped GEMMs."""

    backend_key = "cutile_mxfp4"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP4),)
    _supported_archs = _CUTILE_MXFP4_ARCHS
    _precision_name = "MXFP4"
    _activation_fp4 = True
    _scale_block_size = 32
    _scale_dtype = torch.float8_e8m0fnu


class CuTileMxfp4Bf16Runner(_CuTileFp4Runner):
    """cuTile MXFP4 weights and BF16 activations for both grouped GEMMs."""

    backend_key = "cutile_mxfp4"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.BF16),)
    _supported_archs = _CUTILE_W4A16_ARCHS
    _precision_name = "MXFP4"
    _activation_fp4 = False
    _scale_block_size = 32
    _scale_dtype = torch.float8_e8m0fnu


# ---------------------------------------------------------------------------
# CuteDSL runner — delegates to the matching W4A4, W4A8, or W4A16 runner
# ---------------------------------------------------------------------------


class CuteDslRunner(MoERunner):
    """Translate activation and weight packs into a CuTe DSL runner input list."""

    backend_key = "cute_dsl"
    supports_per_token_scale = True
    # CuteDSL has no in-kernel router; it only consumes pre-routed packs.
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = (
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
        (QuantFormat.MXFP8, QuantFormat.MXFP8),
        (QuantFormat.NVFP4, QuantFormat.BF16),
    )
    supported_activation_classes_by_quant: ClassVar[
        dict[tuple[QuantFormat, QuantFormat], tuple[type[ActivationConfig], ...]]
    ] = {
        (QuantFormat.NVFP4, QuantFormat.NVFP4): (SwiGLU, GeGLUTanh, ReLU2, SiTU),
        (QuantFormat.MXFP4, QuantFormat.MXFP8): (SwiGLU, GeGLUTanh, ReLU2, SiTU),
        (QuantFormat.MXFP8, QuantFormat.MXFP8): (SwiGLU, GeGLUTanh, ReLU2, SiTU),
        (QuantFormat.NVFP4, QuantFormat.BF16): (SwiGLU, GeGLUTanh, ReLU2, SiTU),
    }
    # The GEMM2 input is quantized by nvfp4_quantize_per_token_cute_dsl, which
    # takes the recipe as an argument; _check_support() below narrows this to
    # the per-token path, the only one that runs that quantizer.
    supports_nvfp4_4over6 = True

    @property
    def swap_ab(self) -> bool:
        candidates = [
            backend
            for backend in self.config.backend
            if isinstance(backend, CuteDslConfig)
        ]
        if not candidates:
            # Direct legacy runner construction has no backend-specific options.
            return False
        if len(candidates) != 1:
            raise ValueError("CuteDslRunner requires one bound CuteDslConfig")
        return candidates[0].swap_ab

    def _check_support(self) -> None:
        super()._check_support()
        if self.swap_ab and hasattr(self, "device"):
            from .prepare import _cute_dsl_gated_weight_group_size

            _cute_dsl_gated_weight_group_size(
                self.device, self.swap_ab, self.config.quant.pair
            )
        if self.config.quant.swizzled_scale_factors is True:
            raise NotImplementedError(
                f"{type(self).__name__} consumes only the linear activation "
                "block-scale layout; swizzled_scale_factors=True is supported "
                "by the CUTLASS MXFP8 runners only."
            )
        if isinstance(self.config.activation, SiTU) and (
            self.config.activation.clamp_limit is not None
        ):
            raise NotImplementedError(
                f"{type(self).__name__} SiTU does not expose a separate clamp_limit."
            )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )
        if (
            self.config.quant.pair != (QuantFormat.NVFP4, QuantFormat.NVFP4)
            and self.config.quant.per_token_scale
        ):
            raise NotImplementedError(
                f"{type(self).__name__} does not support per-token "
                f"{self.config.quant.weight.name}×{self.config.quant.activation.name} "
                "activation scales."
            )
        # W4A8 (MXFP4 weights) and MXFP8 (MXFP8 weights) share the MXFP8
        # activation path and its limits.
        mxfp8_act = self.config.quant.pair in (
            (QuantFormat.MXFP4, QuantFormat.MXFP8),
            (QuantFormat.MXFP8, QuantFormat.MXFP8),
        )
        mode = (
            "MXFP8"
            if self.config.quant.pair == (QuantFormat.MXFP8, QuantFormat.MXFP8)
            else "W4A8"
        )
        if mxfp8_act and not self.swap_ab:
            if isinstance(self.config.activation, SiTU):
                raise NotImplementedError(f"CuTe-DSL {mode} does not support SiTU.")
            if not self.config.finalize.use_fused_finalize:
                raise NotImplementedError(f"CuTe-DSL {mode} requires fused finalize.")
        if mxfp8_act and hasattr(self, "device"):
            from ..utils import get_compute_capability

            if get_compute_capability(self.device) == (10, 7):
                raise NotImplementedError(f"CuTe-DSL {mode} does not support SM107.")
        if (
            isinstance(self.config.quant.nvfp4_4over6, NVFP44Over6Config)
            and not self.config.quant.per_token_scale
        ):
            # Without per-token activation scales the GEMM2 input is produced
            # by GEMM1's NVFP4 epilogue, which has no 4over6 variant. Only a
            # pinned recipe is rejected: ``None`` (4over6 off) is exactly what
            # that path already does, since it never reads the environment.
            raise NotImplementedError(
                f"{type(self).__name__} honors a pinned QuantConfig.nvfp4_4over6 "
                "only with per_token_scale=True, the one path where it quantizes "
                "the GEMM2 input itself (nvfp4_quantize_per_token_cute_dsl). "
                "Otherwise GEMM1's epilogue emits NVFP4 directly and has no "
                "4over6 variant."
            )
        self._assert_rubin_cute_dsl_available()

    def _assert_rubin_cute_dsl_available(self) -> None:
        """Reject SM107 when the installed CuTe DSL cannot provide its kernels.

        The SM107 gather/activation-fusion and finalize-fusion kernels are built
        on ``cutlass.utils.rubin_helpers``, which only exists from CuTe DSL 4.8.
        Without it the kernel factories raise ``NotImplementedError`` when they
        are first called -- that is, in the middle of ``forward()``, long after
        this backend has been accepted as a candidate.

        Declining here instead lets ``MoELayer`` drop the backend at build time,
        so ``auto`` routes elsewhere and callers that enumerate backends see it
        absent rather than failing mid-call.

        The probe is arch-conditional on purpose: only the SM107 kernels need
        ``rubin_helpers``, so an older DSL is perfectly usable on SM100/SM103.
        """
        from ..utils import get_compute_capability

        # #4787 put this on CuteDslNvfp4Runner; #4793 unified that into
        # CuteDslRunner. Keep the original blast radius -- only the NVFP4 path
        # reaches the SM107 rubin kernels. MXFP4/W4A8 is already declined on
        # SM107 above, and W4A16 gates itself via require_cute_dsl_arch().
        if self.config.quant.pair != (QuantFormat.NVFP4, QuantFormat.NVFP4):
            return

        # check_support() is also exercised on runners built with __new__ and only
        # a config attached (see TestMoERunnerSupport), so there may be no bound
        # device. Nothing arch-specific can be decided in that case; the real
        # dispatch path always sets device in __init__ before check_support().
        device = getattr(self, "device", None)
        if device is None:
            return
        if get_compute_capability(device) != (10, 7):
            return

        # ``cute_dsl.utils`` imports cutlass at module scope, so on a stack with no
        # CuTe DSL installed the probe cannot be reached at all. Failing to import
        # it is itself proof the SM107 kernels are unavailable, so decline rather
        # than propagating an ImportError out of a support check.
        #
        # #4753 adds a cutlass-free ``cute_dsl.availability`` module and reroutes
        # the package off ``utils``; once that lands this collapses to a plain
        # ``from ..cute_dsl.availability import is_rubin_cute_dsl_available``,
        # matching what release-v0.6.18 already does. The try/except is kept so
        # this commit is correct whichever of the two merges first.
        try:
            from ..cute_dsl.utils import is_rubin_cute_dsl_available

            rubin_dsl_available = is_rubin_cute_dsl_available()
        except ImportError:
            rubin_dsl_available = False

        if not rubin_dsl_available:
            raise NotImplementedError(
                f"{type(self).__name__} requires CuTe DSL >= 4.8 on SM107 "
                "(Rubin), which provides cutlass.utils.rubin_helpers; the "
                "installed CuTe DSL does not have it."
            )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        self._inner: Any = None
        self._forward_kwargs: dict[str, Any] = {}
        self.tuning_config = TuningConfig()

    def _build(self) -> None:
        """Create the shape-independent CuTe DSL tuning runner."""
        from .cute_dsl.fused_moe import _cute_dsl_fused_moe_impl
        from .cute_dsl.tuner import (
            CuteDslFusedMoERunner,
            CuteDslFusedMoEW4A16Runner,
        )

        experts = self.config.experts
        routing = self.config.routing
        num_local_experts = experts.local_num_experts or routing.num_experts
        enable_pdl = (
            True
            if self.config.execution.enable_pdl is None
            else self.config.execution.enable_pdl
        )
        if self.config.quant.pair in (
            (QuantFormat.NVFP4, QuantFormat.NVFP4),
            (QuantFormat.MXFP4, QuantFormat.MXFP8),
            (QuantFormat.MXFP8, QuantFormat.MXFP8),
        ):
            self._inner = CuteDslFusedMoERunner(
                forward_impl=_cute_dsl_fused_moe_impl,
                num_experts=routing.num_experts,
                top_k=routing.top_k,
                num_local_experts=num_local_experts,
                local_expert_offset=experts.local_expert_offset,
                use_fused_finalize=self.config.finalize.use_fused_finalize,
                enable_pdl=enable_pdl,
                use_per_token_activation=bool(self.config.quant.per_token_scale),
                quant_mode={
                    (QuantFormat.NVFP4, QuantFormat.NVFP4): "w4a4",
                    (QuantFormat.MXFP4, QuantFormat.MXFP8): "w4a8",
                    (QuantFormat.MXFP8, QuantFormat.MXFP8): "mxfp8",
                }[self.config.quant.pair],
                swap_ab=self.swap_ab,
                **_cute_dsl_activation_kwargs(self.config.activation),
            )
        elif self.config.quant.pair == (QuantFormat.NVFP4, QuantFormat.BF16):
            self._inner = CuteDslFusedMoEW4A16Runner(
                num_experts=routing.num_experts,
                top_k=routing.top_k,
                num_local_experts=num_local_experts,
                local_expert_offset=experts.local_expert_offset,
                use_fused_finalize=self.config.finalize.use_fused_finalize,
                enable_pdl=enable_pdl,
                swap_ab=self.swap_ab,
                **_cute_dsl_activation_kwargs(self.config.activation),
            )
        else:
            raise NotImplementedError(
                f"CuteDslRunner does not support {self.config.quant}."
            )
        # Forwarded only when explicit (like use_fused_finalize), so the
        # default path stays byte-identical to the env-driven behaviour. It
        # rides on **kwargs down to _cute_dsl_fused_moe_nvfp4_impl.
        self._forward_kwargs = (
            {}
            if self.config.quant.nvfp4_4over6 is _UNSET
            else {"nvfp4_4over6": self.config.quant.nvfp4_4over6}
        )
        # tuning_config is an instance attribute on the inner runner (its
        # dummy expert-id span depends on num_experts/offset), so read it from
        # the instance we just built, not off the class.
        self.tuning_config = self._inner.tuning_config

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return self._inner.get_valid_tactics(inputs, profile)

    def _cache_key_extras(self) -> tuple:
        extras = super()._cache_key_extras() + (
            bool(self._inner.use_fused_finalize),
            bool(self._inner.enable_pdl),
        )
        if self.swap_ab:
            extras += ("swap_ab",)
        return extras

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        return self._inner.forward(
            inputs,
            tactic=tactic,
            do_preparation=do_preparation,
            **self._forward_kwargs,
            **kwargs,
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """Translate packs into the selected CuTe DSL runner's input list.

        Expected weight view keys: w1_weight, w1_weight_sf, w1_alpha,
        fc2_input_scale, w2_weight, w2_weight_sf, w2_alpha.
        The W4A4 per-token path inserts ``per_token_scale`` before the trailing
        ``moe_output`` buffer. W4A16 uses its own compact input layout. Both
        tuning configurations include the output buffer so profiling can replace
        it for each token bucket.
        """
        self._require_built()
        self._validate_pack_contract(act)
        v = weights.get_view(self.backend_key)
        num_tokens = act.hidden_states_q.shape[0]
        _validate_prerouted_inputs(act, num_tokens, self._inner.top_k, "CuteDslRunner")
        # prepare_weights defaults to SwiGLU, so a non-gated config paired with a
        # default-prepared view yields 2I rows. The tuner infers intermediate_size
        # from this tensor, so the mismatch would surface as a shape error deep in
        # the kernel rather than here.
        expected_rows = self.config.experts.intermediate_size * (
            2 if self.config.activation.is_gated else 1
        )
        actual_rows = v["w1_weight"].shape[1]
        if actual_rows != expected_rows:
            raise ValueError(
                f"CuteDslRunner: w1_weight has {actual_rows} GEMM1 rows, "
                f"expected {expected_rows} for "
                f"{type(self.config.activation).__name__}; prepare the view with "
                "the same typed activation."
            )
        if self.config.activation.is_gated:
            expected_group_size = 16 if self.swap_ab else 64
            # Unannotated manual views use the original 64-row API contract.
            group_size = v.get("gated_weight_group_size", 64)
            if group_size != expected_group_size:
                raise ValueError(
                    f"CuteDslRunner: gated_weight_group_size={group_size} does "
                    f"not match swap_ab={self.swap_ab}; prepare the weight view "
                    "with the same swap_ab option."
                )

        pair = self.config.quant.pair
        use_per_token_activation = bool(self.config.quant.per_token_scale)
        if (
            pair
            in (
                (QuantFormat.NVFP4, QuantFormat.NVFP4),
                (QuantFormat.MXFP4, QuantFormat.MXFP8),
                (QuantFormat.MXFP8, QuantFormat.MXFP8),
            )
            and not use_per_token_activation
            and act.hidden_states_scale is not None
            and act.per_token_scale is None
        ):
            # MXFP8 activations (W4A8 and MXFP8): one E4M3 byte per element and
            # row-major E8M0 scales, no GEMM2 input scale.
            mxfp8_act = pair != (QuantFormat.NVFP4, QuantFormat.NVFP4)
            hidden_size = act.hidden_states_q.shape[1] * (1 if mxfp8_act else 2)
            moe_output = act.hidden_states_q.new_empty(
                (num_tokens, hidden_size), dtype=torch.bfloat16
            )
            return [
                act.hidden_states_q,
                (
                    act.hidden_states_scale
                    if mxfp8_act
                    else act.hidden_states_scale.unsqueeze(-1)
                ).view(torch.uint8 if mxfp8_act else act.hidden_states_scale.dtype),
                act.topk_ids,
                act.topk_weights,
                v["w1_weight"],
                v["w1_weight_sf"],
                v["w1_alpha"],
                None if mxfp8_act else v["fc2_input_scale"],
                v["w2_weight"],
                v["w2_weight_sf"],
                v["w2_alpha"],
                moe_output,
            ]
        elif (
            pair == (QuantFormat.NVFP4, QuantFormat.NVFP4)
            and use_per_token_activation
            and act.hidden_states_scale is not None
            and act.per_token_scale is not None
        ):
            hidden_size = act.hidden_states_q.shape[1] * 2  # FP4 packed
            moe_output = act.hidden_states_q.new_empty(
                (num_tokens, hidden_size), dtype=torch.bfloat16
            )
            return [
                act.hidden_states_q,
                act.hidden_states_scale.unsqueeze(-1),
                act.topk_ids,
                act.topk_weights,
                v["w1_weight"],
                v["w1_weight_sf"],
                v["w1_alpha"],
                v["fc2_input_scale"],
                v["w2_weight"],
                v["w2_weight_sf"],
                v["w2_alpha"],
                act.per_token_scale,
                moe_output,
            ]
        elif (
            pair == (QuantFormat.NVFP4, QuantFormat.BF16)
            and act.hidden_states_scale is None
            and act.per_token_scale is None
        ):
            hidden_size = act.hidden_states_q.shape[1]
            moe_output = act.hidden_states_q.new_empty(
                (num_tokens, hidden_size), dtype=torch.bfloat16
            )
            return [
                act.hidden_states_q,
                act.topk_ids,
                act.topk_weights,
                v["w1_weight"],
                v["w1_weight_sf"],
                v["w1_alpha"],
                v["w2_weight"],
                v["w2_weight_sf"],
                v["w2_alpha"],
                moe_output,
            ]
        else:
            raise ValueError(
                "CuteDslRunner activation inputs must match W4A4, W4A4 "
                "per-token, W4A8, or W4A16"
            )


# ---------------------------------------------------------------------------
# Firefly — experimental per-token NVFP4 MoE for SM100/SM103 (CuTe DSL)
# ---------------------------------------------------------------------------


class FireflyNvfp4Runner(MoERunner):
    """Run :mod:`flashinfer.experimental.firefly` from the unified packs.

    One ``CuteMoE`` per hidden size serves every batch size up to
    ``tune_max_num_tokens`` with one workspace; its kernels choose their
    schedule from the batch size, so there is a single tactic. The weights
    come with each call (the ``"firefly_nvfp4"`` view), so the runners of all
    the layers of a configuration share one ``CuteMoE`` and its workspace
    (``firefly.moe.shared_moe``), allocated on the first forward. Per-token or per-tensor activations
    (``QuantConfig(per_token_scale=)``; ``None`` is per-tensor), one ``CuteMoE``
    mode per runner.
    """

    backend_key = "firefly_nvfp4"
    supports_per_token_scale = True
    # The kernels read topk_ids / topk_weights as given; no in-kernel router.
    supported_routing_modes = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
    )
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLU,
        SwiGLUStep,
        GeGLU,
        GeGLUTanh,
        SiTU,
        ReLU2,
    )
    # The kernels never read the FLASHINFER_NVFP4_4OVER6* environment, so an
    # explicit ``None`` is honored; _check_support() rejects a resolved recipe.
    supports_nvfp4_4over6 = True

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        self._moes: dict[int, Any] = {}
        self.tuning_config = TuningConfig()

    def _check_support(self) -> None:
        super()._check_support()
        from ..experimental.firefly.activation import as_activation
        from ..experimental.firefly.moe import check_support
        from ..experimental.firefly.weights import check_nvfp4_4over6

        quant = self.config.quant
        if quant.swizzled_scale_factors is True:
            raise NotImplementedError(
                f"{type(self).__name__} consumes only the linear activation "
                "block-scale layout."
            )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )
        check_nvfp4_4over6(quant.nvfp4_4over6)
        as_activation(self.config.activation)  # e.g. SiTU's clamp_limit
        routing = self.config.routing
        # H comes with the pack; 256 passes the hidden-size rule here.
        try:
            check_support(
                routing.num_experts,
                routing.top_k,
                256,
                self.config.experts.intermediate_size,
            )
        except ValueError as e:
            raise NotImplementedError(f"{type(self).__name__}: {e}") from None

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        # The hidden size comes with the pack: one that CuteMoE rejects
        # (H % 256 != 0) drops this candidate before packing.
        q = act.hidden_states_q
        return q.ndim == 2 and q.shape[1] * 2 % 256 == 0

    def _build(self) -> None:
        from ..api_logging import warn_experimental_backend_once
        from ..experimental.firefly.weights import KernelWeights

        self._kernel_weights = KernelWeights
        warn_experimental_backend_once("fused_moe", self.backend_key)

    def _moe_for(self, hidden_size: int) -> Any:
        """The ``CuteMoE`` of this hidden size, on the first forward of that
        size: the one shared by every runner of the same configuration and
        device (its workspace is allocated once for all the layers)."""
        moe = self._moes.get(hidden_size)
        if moe is None:
            from ..experimental.firefly.moe import shared_moe

            experts = self.config.experts
            moe = shared_moe(
                self.config.routing.num_experts,
                self.config.routing.top_k,
                hidden_size,
                experts.intermediate_size,
                max_tokens=self.config.execution.tune_max_num_tokens,
                use_fused_finalize=self.config.finalize.use_fused_finalize,
                activation=self.config.activation,
                enable_pdl=self.config.execution.enable_pdl,
                per_token_scale=bool(self.config.quant.per_token_scale),
                local_expert_offset=experts.local_expert_offset,
                local_num_experts=experts.local_num_experts,
                device=self.device,
            )
            self._moes[hidden_size] = moe
        return moe

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [0]

    def _cache_key_extras(self) -> tuple:
        return super()._cache_key_extras() + (
            bool(self.config.finalize.use_fused_finalize),
            self.config.execution.enable_pdl is not False,
            bool(self.config.quant.per_token_scale),
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """Inputs: hidden_states_q, hidden_states_scale, per_token_scale (None
        for per-tensor activations), topk_ids, topk_weights, the six view
        tensors (w1, w1_sf, w1_gs, w2, w2_sf, w2_gs), the view's split copies
        (w1d, w1d_sf, w2d, w2d_sf; None without, see
        ``FireflyNvfp4Config.prepare_weights(localize=)``) and the BF16 output
        buffer."""
        self._require_built()
        self._validate_pack_contract(act)
        v = weights.get_view(self.backend_key)
        num_tokens = act.hidden_states_q.shape[0]
        _validate_prerouted_inputs(
            act,
            num_tokens,
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32, torch.bfloat16, torch.float16),
        )
        per_token = bool(self.config.quant.per_token_scale)
        if act.hidden_states_scale is None or (
            per_token and act.per_token_scale is None
        ):
            raise ValueError(
                f"{type(self).__name__} requires hidden_states_scale"
                + (
                    " and per_token_scale (per-token NVFP4 activations)."
                    if per_token
                    else " (per-tensor NVFP4 activations, unit global scale)."
                )
            )
        if bool(v.get("gated", True)) != self.config.activation.is_gated:
            raise ValueError(
                f"{type(self).__name__}: the weight view was prepared for a "
                f"{'gated' if v.get('gated', True) else 'non-gated'} activation, "
                f"the layer uses {type(self.config.activation).__name__}; "
                "prepare it with the same activation."
            )
        hidden_size = act.hidden_states_q.shape[1] * 2
        out = act.hidden_states_q.new_empty(
            (num_tokens, hidden_size), dtype=torch.bfloat16
        )
        return [
            act.hidden_states_q,
            act.hidden_states_scale,
            act.per_token_scale,
            act.topk_ids,
            act.topk_weights,
            v["w1"],
            v["w1_sf"],
            v["w1_gs"],
            v["w2"],
            v["w2_sf"],
            v["w2_gs"],
            v.get("w1d"),
            v.get("w1d_sf"),
            v.get("w2d"),
            v.get("w2d_sf"),
            out,
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        q, sf, gs, ids, wts, *w, out = inputs
        moe = self._moe_for(q.shape[1] * 2)
        if do_preparation:
            # Build the batch size's plan (compiling its kernels) and the direct
            # path's descriptors of these weights without a launch.
            if q.shape[0] > 0:
                moe.warmup(
                    [q.shape[0]],
                    weights_dtypes=(wts.dtype,),
                    weights=self._kernel_weights(*w),
                )
            return out
        return moe(
            q,
            sf,
            gs,
            self._kernel_weights(*w),
            topk_ids=ids,
            topk_weights=wts,
            out=out,
        )


# ---------------------------------------------------------------------------
# TRTLLM runners — shared module lifecycle, shape-specific inner runners
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _TrtllmLaunchState:
    """Immutable kwargs for one TRTLLM ``pack_inputs``/``forward`` pair."""

    static_kwargs: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "static_kwargs", MappingProxyType(dict(self.static_kwargs))
        )

    def with_overrides(self, **kwargs: Any) -> "_TrtllmLaunchState":
        updated = dict(self.static_kwargs)
        updated.update(kwargs)
        return _TrtllmLaunchState(updated)


class _TrtllmPackedInputs(list[torch.Tensor]):
    """Tensor-list ABI plus launch metadata local to one TRTLLM call.

    The list remains mutable because the autotuner synthesizes token-bucket
    tensors. The associated tuning config and launch kwargs are immutable and
    never stored on the shared runner.
    """

    def __init__(
        self,
        inputs: List[torch.Tensor],
        *,
        tuning_config: TuningConfig,
        launch_state: _TrtllmLaunchState,
    ) -> None:
        super().__init__(inputs)
        self.tuning_config = tuning_config
        self.launch_state = launch_state

    def with_launch_overrides(self, **kwargs: Any) -> "_TrtllmPackedInputs":
        return _TrtllmPackedInputs(
            list(self),
            tuning_config=self.tuning_config,
            launch_state=self.launch_state.with_overrides(**kwargs),
        )


class _TrtllmRunnerBase(MoERunner):
    """Load the shared TRTLLM-gen module after support validation."""

    _module: Any
    _inner: Any
    _sm8x: Any = None  # set by check_support; replaces the trtllm-gen kernels
    _pair: tuple[QuantFormat, QuantFormat]
    _num_weight_rows: int
    _intermediate_size: int
    device: torch.device
    # Whether packed FP4 weights may also come BlockMajorK,
    # ``[experts, K_bytes / block, Mn, block]`` with 64- or 128-byte blocks.
    accepts_block_major_k_fp4_weights: ClassVar[bool] = False

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """Pack the activation and weight views into the positional launch list.

        Every concrete TRT-LLM runner defines its own packing; this declaration
        is the interface a mixin layered over them can rely on.
        """
        raise NotImplementedError(f"{type(self).__name__} does not define pack_inputs")

    def _check_support(self) -> None:
        super()._check_support()
        if self.config.quant.swizzled_scale_factors is True:
            # TRT-LLM consumes the canonical linear block scale only; the flat
            # CUTLASS swizzled input_sf is a CUTLASS MXFP8 opt-in.
            raise NotImplementedError(
                f"{type(self).__name__} consumes only the linear activation "
                "block-scale layout; swizzled_scale_factors=True is supported "
                "by the CUTLASS MXFP8 runners only."
            )

    def _attach_sm8x(self, arch: int) -> None:
        """Attach the SM8x pipeline where ``arch`` runs it, once a runner's checks
        have passed; a repeated check keeps the (possibly built) pipeline."""
        body = self._sm8x_body_class()
        if body is not None and arch in body._supported_archs:
            if type(self._sm8x) is not body:
                self._sm8x = body(self.config, self.device)
            self._sm8x.check_support()

    def _sm8x_body_class(self) -> Any:
        """The ``grouped_gemm_runners_sm8x`` pipeline for archs without trtllm-gen."""
        return None

    def _build(self) -> None:
        if self._sm8x is not None:
            from .backends.trtllm.sm100_runner import MoERunner as _TuningRunner

            # pack_inputs' tuning config only; the SM8x pipeline runs the forward.
            self._module = _CakeStepFunTuningModule(_TuningRunner)
            self._sm8x.build()
            return
        from .core import get_trtllm_moe_sm100_module

        self._module = get_trtllm_moe_sm100_module()

    def _forward_inner(
        self,
        inputs: List[torch.Tensor],
        tactic: Any,
        do_preparation: bool,
        launch_state: _TrtllmLaunchState | None = None,
    ) -> torch.Tensor | List[torch.Tensor]:
        if launch_state is None:
            launch_state = getattr(inputs, "launch_state", None)
        if not isinstance(launch_state, _TrtllmLaunchState):
            raise RuntimeError(
                "TRTLLM forward requires the launch state returned by pack_inputs."
            )
        if self._sm8x is not None:
            # One pipeline, no tactics or preparation launch.
            if do_preparation:
                return inputs[0]
            return self._sm8x.run(inputs, launch_state.static_kwargs)
        result = self._inner.forward(
            inputs,
            tactic=tactic,
            do_preparation=do_preparation,
            **launch_state.static_kwargs,
        )
        if self.config.finalize.do_finalize:
            return inputs[0]
        return result

    def _validate_fp4_tensors(
        self,
        act: MoEActivationPack,
        view: dict,
        hidden_size: int,
    ) -> torch.Tensor | None:
        num_tokens = act.hidden_states_q.shape[0]
        if self._pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            if act.hidden_states_q.dtype != torch.uint8:
                raise TypeError(
                    "NVFP4 hidden_states_q must be packed uint8, got "
                    f"{act.hidden_states_q.dtype}."
                )
            scale = act.hidden_states_scale
            expected_scale = (num_tokens, hidden_size // 16)
            if (
                scale is None
                or scale.dtype not in (torch.uint8, torch.float8_e4m3fn)
                or tuple(scale.shape) != expected_scale
            ):
                got = None if scale is None else (scale.dtype, tuple(scale.shape))
                raise ValueError(
                    "NVFP4 hidden_states_scale must have shape "
                    f"{expected_scale} and uint8/float8_e4m3fn storage, got {got}."
                )
            if scale.dtype == torch.uint8:
                scale = scale.view(torch.float8_e4m3fn)
            scale_dtype = torch.float8_e4m3fn
            sf_vec_size = 16
        elif self._pair == (QuantFormat.MXFP4, QuantFormat.MXFP8):
            if act.hidden_states_q.dtype != torch.float8_e4m3fn:
                raise TypeError(
                    "MXFP4×MXFP8 hidden_states_q must be float8_e4m3fn, got "
                    f"{act.hidden_states_q.dtype}."
                )
            scale = act.hidden_states_scale
            expected_scale = (num_tokens, hidden_size // 32)
            if (
                scale is None
                or scale.dtype != torch.float8_e4m3fn
                or tuple(scale.shape) != expected_scale
            ):
                got = None if scale is None else (scale.dtype, tuple(scale.shape))
                raise ValueError(
                    "MXFP4×MXFP8 hidden_states_scale must carry UE8M0 bytes in "
                    f"a float8_e4m3fn tensor with shape {expected_scale}, got {got}."
                )
            scale_dtype = torch.float8_e4m3fn
            sf_vec_size = 32
        else:
            if act.hidden_states_q.dtype != torch.bfloat16:
                raise TypeError(
                    "TRTLLM W4A16 hidden_states_q must be bfloat16, got "
                    f"{act.hidden_states_q.dtype}."
                )
            if act.hidden_states_scale is not None:
                raise ValueError("TRTLLM W4A16 does not consume hidden_states_scale.")
            scale = None
            scale_dtype = torch.float8_e4m3fn
            sf_vec_size = 32

        expected_weights = {
            "gemm1_weights": (
                self._num_weight_rows,
                self._intermediate_size * (2 if self.config.activation.is_gated else 1),
                hidden_size // 2,
            ),
            "gemm2_weights": (
                self._num_weight_rows,
                hidden_size,
                self._intermediate_size // 2,
            ),
        }
        for name, (num_experts, mn, k_bytes) in expected_weights.items():
            tensor = view[name]
            shape = tuple(tensor.shape)
            expected: tuple[int, ...] = (num_experts, mn, k_bytes)
            if self.accepts_block_major_k_fp4_weights and tensor.dim() == 4:
                block = shape[-1]
                if block not in (64, 128) or k_bytes % block != 0:
                    raise ValueError(
                        f"{name} BlockMajorK blocks must be 64 or 128 bytes "
                        f"dividing {k_bytes}, got {tensor.dtype} {shape}."
                    )
                expected = (num_experts, k_bytes // block, mn, block)
            if tensor.dtype != torch.uint8 or shape != expected:
                raise ValueError(
                    f"{name} must be packed uint8 with shape {expected}, got "
                    f"{tensor.dtype} {shape}."
                )

        for name, expected in (
            (
                "gemm1_weights_scale",
                (
                    self._num_weight_rows,
                    self._intermediate_size
                    * (2 if self.config.activation.is_gated else 1),
                    hidden_size // sf_vec_size,
                ),
            ),
            (
                "gemm2_weights_scale",
                (
                    self._num_weight_rows,
                    hidden_size,
                    self._intermediate_size // sf_vec_size,
                ),
            ),
        ):
            tensor = view[name]
            if tensor.dtype != scale_dtype or tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{name} must be {scale_dtype} with shape {expected}, got "
                    f"{tensor.dtype} {tuple(tensor.shape)}."
                )

        for name in (
            "gemm1_alpha",
            "gemm1_beta",
            "gemm1_clamp_limit",
            "output1_scale_scalar",
            "output1_scale_gate_scalar",
            "output2_scale_scalar",
        ):
            tensor = view.get(name)
            if tensor is None:
                continue
            if tensor.device != act.hidden_states_q.device:
                raise ValueError(
                    f"{name} is on {tensor.device}, expected "
                    f"{act.hidden_states_q.device}."
                )
            if tensor.dtype != torch.float32:
                raise TypeError(f"{name} must be float32, got {tensor.dtype}.")
            if tuple(tensor.shape) != (self._num_weight_rows,):
                raise ValueError(
                    f"{name} must have shape ({self._num_weight_rows},), got "
                    f"{tuple(tensor.shape)}."
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous.")
        return scale


class TrtllmFp4RoutedRunner(_TrtllmRunnerBase):
    """FP4 adapter over the canonical trtllm-gen ``MoERunner``.

    Translates (MoEActivationPack, MoEWeightPack) into the ``MoeRunnerInputs`` list
    plus the immutable per-call weight/config kwargs that
    ``core.MoERunner.forward`` consumes, then delegates tactic enumeration,
    tuning-config construction, and the tactic'd forward to that inner runner.
    This mirrors
    ``CuteDslRunner`` (which wraps ``CuteDslFusedMoERunner``) and keeps
    the fragile raw-op positional launch in exactly one place —
    ``core.MoERunner.forward``.

    Routing mode is chosen per-call from ``act.routing_input_mode``:

    * **pre-routed** (``RoutingInputMode.PackedPrecomputed``): the pack carries
      ``topk_ids`` / ``topk_weights`` and the runner packs them into int32 top-k ids
      ``(GLOBAL expert_id << 16) | bf16(weight)`` (the kernel maps global ids to the
      local shard via the separately passed ``local_expert_offset``).
    * **unpacked pre-routed** (``RoutingInputMode.UnpackedPrecomputed``): the
      pack carries plain int32 ids plus BF16 or FP32 weights, which are
      forwarded as separate kernel inputs without packed-id construction.
    * **in-kernel** (``RoutingInputMode.FromLogits``): the pack carries
      ``routing_logits`` (+ optional ``routing_bias``); the kernel computes the top-k
      selection per ``RoutingConfig.method`` and writes ``topk_ids`` / ``topk_weights``
      into the OUTPUT buffers we allocate.

    The inner ``MoERunner`` needs the hidden size for its tactic keys and tuning
    buckets, so it is built lazily on the first ``pack_inputs`` call.
    """

    backend_key = "trtllm_fp4_routed"
    supports_per_token_scale = True
    # Threaded as MoERunnerArgs.nvfp4_4over6_code; _check_support() narrows
    # it to the per-token path, the only one that requantizes the GEMM2 input.
    supports_nvfp4_4over6 = True
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
        RoutingInputMode.FromLogits,
    )
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
        (QuantFormat.MXFP4, QuantFormat.BF16),
    )
    supports_fused_shared_experts = True
    supported_activation_classes_by_quant: ClassVar[
        dict[tuple[QuantFormat, QuantFormat], tuple[type[ActivationConfig], ...]]
    ] = {
        (QuantFormat.NVFP4, QuantFormat.NVFP4): (
            SwiGLU,
            SwiGLUStep,
            GeGLU,
            SiTU,
            ReLU2,
        ),
        (QuantFormat.MXFP4, QuantFormat.MXFP8): (SwiGLU, GeGLU, SiTU, ReLU2),
        (QuantFormat.MXFP4, QuantFormat.BF16): (SwiGLU,),
    }

    def _check_support(self) -> None:
        super()._check_support()
        activation = self.config.activation
        if isinstance(activation, SiTU) and activation.linear_scale is None:
            # gemm1_beta is a per-expert float tensor with no encoding for
            # "unclamped"; only the CuTe-DSL scalar ABI can express it.
            raise NotImplementedError(
                f"{type(self).__name__} cannot express SiTU(linear_scale=None); "
                "the TRT-LLM ABI has no unclamped linear-branch encoding."
            )
        pair = self.config.quant.pair
        if pair in self.supported_quant_variants:
            if self.config.quant.per_token_scale and pair != (
                QuantFormat.NVFP4,
                QuantFormat.NVFP4,
            ):
                raise NotImplementedError(
                    f"{type(self).__name__} does not support per-token scale for "
                    f"{pair[0].name}×{pair[1].name}."
                )
            if (
                isinstance(self.config.quant.nvfp4_4over6, NVFP44Over6Config)
                and not self.config.quant.per_token_scale
            ):
                # Only a pinned recipe is rejected: ``None`` is what GEMM1's
                # NVFP4 epilogue (no 4over6 variant) already does.
                raise NotImplementedError(
                    f"{type(self).__name__} honors a pinned QuantConfig.nvfp4_4over6 "
                    "only with per_token_scale=True, the one path that requantizes "
                    "the GEMM2 input."
                )

            from ..utils import get_compute_capability

            # Direct-runner guard: #4280 relanded the SM107 cubins removed by
            # #4171. NVFP4/MXFP4 support SM100/SM103/SM107; W4A16 supports
            # SM100/SM107 and retains the upstream SM103 xfail in #1754.
            compute_capability = get_compute_capability(self.device)
            if compute_capability == (10, 7) and isinstance(activation, SiTU):
                # The pinned Rubin BMM lacks SiTuGlu; its enum value collides
                # with None and would silently disable the activation.
                # TODO: Update TRTLLM_GEN_BMM_RUBIN to an artifact with
                # SiTuGlu, then remove this guard and add SM107 parity coverage.
                raise NotImplementedError(
                    f"{type(self).__name__} does not support SiTU on SM107 with "
                    "the currently pinned Rubin BMM artifact."
                )
            if pair in (
                (QuantFormat.NVFP4, QuantFormat.NVFP4),
                (QuantFormat.MXFP4, QuantFormat.MXFP8),
            ):
                supported = compute_capability in ((10, 0), (10, 3), (10, 7))
            else:
                supported = compute_capability in ((10, 0), (10, 7))
            if not supported:
                raise NotImplementedError(
                    f"TRTLLM {pair[0].name}×{pair[1].name} is unsupported on "
                    f"SM{compute_capability[0]}{compute_capability[1]}."
                )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..tllm_enums import DtypeTrtllmGen, Fp8QuantizationType
        from ..utils import device_support_pdl

        self.config = config
        self.device = device
        self._module: Any = None

        routing = config.routing
        experts = config.experts
        execution = config.execution
        self._num_local_experts = experts.local_num_experts or routing.num_experts
        self._num_fused_shared_experts = experts.num_fused_shared_experts
        self._num_weight_rows = self._num_local_experts + self._num_fused_shared_experts
        self._local_expert_offset = experts.local_expert_offset
        self._intermediate_size = experts.intermediate_size
        self._activation_type = int(config.activation.type)
        self._tune_max_num_tokens = execution.tune_max_num_tokens

        pair = config.quant.pair
        if pair == (QuantFormat.MXFP4, QuantFormat.MXFP8):
            dtype_act = DtypeTrtllmGen.MxE4m3
            dtype_weights = DtypeTrtllmGen.MxE2m1
        elif pair == (QuantFormat.MXFP4, QuantFormat.BF16):
            dtype_act = DtypeTrtllmGen.Bfloat16
            dtype_weights = DtypeTrtllmGen.MxE2m1
        else:
            # Harmless construction default; check_support rejects unknown pairs.
            dtype_act = DtypeTrtllmGen.E2m1
            dtype_weights = DtypeTrtllmGen.E2m1
        self._pair = pair
        self._dtype_act = dtype_act
        self._dtype_weights = dtype_weights
        self._fp8_quantization_type = Fp8QuantizationType.NoneFp8
        self._per_token = bool(self.config.quant.per_token_scale)

        # enable_pdl=None means "auto" — resolve once here exactly like the
        # high-level wrapper does before building its MoERunner, because the raw
        # op (reached via MoERunner.forward) expects a concrete bool.  Resolving
        # once also keeps the value stable across CUDA-graph capture/replay.
        enable_pdl = execution.enable_pdl
        if enable_pdl is None:
            enable_pdl = device_support_pdl(device)
        self._enable_pdl = enable_pdl

        # Built lazily on first pack_inputs once hidden_size is known.
        self._inner: Any = None

    def _ensure_inner(self, hidden_size: int) -> None:
        self._require_built()
        if self._inner is not None:
            return
        from ..tllm_enums import WeightLayout

        self._inner = self._module.MoERunner(
            self._module.moe_op,
            top_k=self.config.routing.top_k,
            num_local_experts=self._num_local_experts,
            dtype_act=self._dtype_act,
            dtype_weights=self._dtype_weights,
            fp8_quantization_type=self._fp8_quantization_type,
            hidden_size=hidden_size,
            intermediate_size=self._intermediate_size,
            activation_type=self._activation_type,
            use_shuffled_weight=True,
            weight_layout=int(WeightLayout.MajorK),
            use_per_token_scaling=self._per_token,
            num_experts=self.config.routing.num_experts,
            num_fused_shared_experts=self._num_fused_shared_experts,
            # Unset reads the environment per call, like the flat API.
            nvfp4_4over6_code=NVFP4_4OVER6_CODE_FROM_ENV
            if self.config.quant.nvfp4_4over6 is _UNSET
            else nvfp4_4over6_code(
                resolve_nvfp4_4over6(self.config.quant.nvfp4_4over6)
            ),
        )

    def get_valid_tactics(  # type: ignore[override]
        self, inputs: List[torch.Tensor], profile: Any
    ) -> List[Any]:
        self._require_built()
        # The inner runner reads num_tokens from inputs + its own instance key;
        # no launch kwargs are needed for tactic enumeration.
        return self._inner.get_valid_tactics(inputs, profile)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | List[torch.Tensor]:
        self._require_built()
        # Finalized calls write into inputs[0]; unfinalized calls return the flat
        # API's three-tensor result. Launch kwargs come from the same packed call
        # even when another pack_inputs invocation interleaves before forward.
        return self._forward_inner(
            inputs, tactic, do_preparation, kwargs.pop("launch_state", None)
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """Translate Packs → the ``MoeRunnerInputs`` list ``core.MoERunner`` expects.

        Expected weight view keys: gemm1_weights, gemm1_weights_scale,
        gemm1_alpha, gemm2_weights, gemm2_weights_scale, and optionally
        output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar.

        Routing mode is read from ``act.routing_input_mode``: ``FromLogits`` drives
        in-kernel routing from ``act.routing_logits``; ``PackedPrecomputed`` packs the
        pre-routed ``act.topk_ids`` / ``act.topk_weights``; and
        ``UnpackedPrecomputed`` forwards int32 ids plus BF16 or FP32 weights directly.

        The local-shard offset comes from ``ExpertConfig.local_expert_offset``
        on the config this runner was built with.  ``topk_ids`` carries
        GLOBAL expert ids and is packed as-is; the kernel performs the
        global→local mapping itself by subtracting ``local_expert_offset``
        (passed via the paired launch state) and dropping ids outside
        ``[offset, offset + local_num_experts)``.
        """
        self._require_built()
        self._validate_pack_contract(act)
        from ..tllm_enums import SfLayout
        from .core import (
            MoeRunnerInputs,
            RoutingInputMode,
            _validate_fp4_nvfp4_hidden_size,
        )

        if self._pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            # Same check as the flat trtllm_fp4_block_scale_* entry points (#9333).
            _validate_fp4_nvfp4_hidden_size(
                act.hidden_states_q, act.hidden_states_scale
            )

        v = weights.get_view(self.backend_key)
        _validate_prepared_activation_params(
            v, self.config.activation, type(self).__name__
        )
        routing = self.config.routing

        num_tokens = act.hidden_states_q.shape[0]
        hidden_size = (
            act.hidden_states_q.shape[1] * 2
            if self._pair == (QuantFormat.NVFP4, QuantFormat.NVFP4)
            else act.hidden_states_q.shape[1]
        )
        hidden_states_scale = self._validate_fp4_tensors(act, v, hidden_size)

        output = act.hidden_states_q.new_empty(
            (
                num_tokens,
                hidden_size if self.config.finalize.do_finalize else 0,
            ),
            dtype=torch.bfloat16,
        )

        routing_input_mode = act.routing_input_mode
        if (
            self._num_fused_shared_experts > 0
            and routing_input_mode is not RoutingInputMode.FromLogits
        ):
            raise NotImplementedError(
                "Dedicated fused shared experts require FromLogits routing; "
                "pre-routed callers must append shared ids and weights themselves."
            )

        if self._per_token and act.per_token_scale is None:
            raise RuntimeError(
                "Per-token NVFP4 scale is configured but no activation scale is given."
            )

        if routing_input_mode == RoutingInputMode.FromLogits:
            # In-kernel routing: topk_ids/expert_weights are OUTPUT buffers the kernel fills.
            # Unlike the FP8 launcher, FP4 receives routing_input_mode explicitly;
            # non-empty output buffers therefore do not select precomputed routing.
            # We allocate them here (mirroring trtllm_fp4_block_scale_moe_op, core.py ~2268)
            # because MoERunner.forward calls the raw op directly, bypassing the buffer-allocating
            # wrapper. Weight dtype mirrors logits dtype (core.py:2253).
            _validate_logits_inputs(
                act, num_tokens, routing.num_experts, "TrtllmFp4RoutedRunner"
            )
            routing_logits = act.routing_logits
            if (
                self._pair
                in (
                    (QuantFormat.MXFP4, QuantFormat.MXFP8),
                    (QuantFormat.MXFP4, QuantFormat.BF16),
                )
                and routing_logits.dtype != torch.bfloat16
            ):
                raise TypeError(
                    f"{self._pair[0].name}×{self._pair[1].name} FromLogits requires "
                    f"bfloat16 routing_logits, got {routing_logits.dtype}."
                )
            routing_bias = act.routing_bias
            topk_ids = act.hidden_states_q.new_empty(
                (
                    num_tokens,
                    routing.top_k + self._num_fused_shared_experts,
                ),
                dtype=torch.int32,
            )
            # MUST be bf16 regardless of logits dtype: the fp4 routing kernel
            # writes bf16 expert weights, so inheriting fp32 from the logits
            # mislabels the returned buffer (gh #3595 — the canonical wrapper
            # in core.py hardcodes bf16 for the same reason).
            expert_weights = routing_logits.new_empty(
                (
                    num_tokens,
                    routing.top_k + self._num_fused_shared_experts,
                ),
                dtype=torch.bfloat16,
            )
        elif routing_input_mode == RoutingInputMode.PackedPrecomputed:
            # Pre-routed: pack the host selection into (GLOBAL expert_id << 16) | bf16(weight).
            # The kernel expects GLOBAL ids and filters/maps them via the separately
            # passed ``local_expert_offset`` (mirrors trtllm_bf16_routed_moe in
            # tests/moe/test_trtllm_gen_routed_fused_moe.py). Do NOT pre-subtract the
            # offset: on ranks with local_expert_offset>0 that yields a local id below
            # the offset, which the kernel treats as non-local and skips → zero output.
            _validate_prerouted_inputs(
                act, num_tokens, routing.top_k, "TrtllmFp4RoutedRunner"
            )
            routing_logits = None
            routing_bias = None
            topk_ids = _pack_prerouted_topk_ids(act)
            # FP4 borrows this buffer but leaves its returned FFI slot undefined.
            # Supply the packed weights so _unpack_trtllm_moe_output() can return
            # them directly for do_finalize=False. Use BF16 to match the weights
            # encoded in topk_ids.
            expert_weights = act.topk_weights.to(torch.bfloat16).contiguous()
        elif routing_input_mode == RoutingInputMode.UnpackedPrecomputed:
            # UnpackedPrecomputed: both routing tensors are caller-owned kernel
            # inputs. Keep global ids intact; the launcher applies
            # local_expert_offset.
            _validate_prerouted_inputs(
                act,
                num_tokens,
                routing.top_k,
                "TrtllmFp4RoutedRunner",
                allowed_weights_dtypes=(torch.bfloat16, torch.float32),
                require_contiguous=True,
            )
            routing_logits = None
            routing_bias = None
            topk_ids = act.topk_ids
            expert_weights = act.topk_weights
        else:
            raise NotImplementedError(
                f"TrtllmFp4RoutedRunner does not support "
                f"routing_input_mode={routing_input_mode!r} "
                "(only FromLogits, PackedPrecomputed, and "
                "UnpackedPrecomputed are wired)."
            )

        moe_inputs = MoeRunnerInputs(
            output=output,
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            expert_weights=expert_weights,
            hidden_states=act.hidden_states_q,
            hidden_states_scale=hidden_states_scale,
            gemm1_lora_delta=None,
            per_token_scale=act.per_token_scale,
        )

        # Static (num_tokens-invariant) launch arguments for the fp4 branch of
        # MoERunner.forward. None-valued entries are optional GEMM bias and
        # activation-scalar paths. per_token_scale intentionally stays in
        # MoeRunnerInputs because it is num_tokens-dynamic and the autotuner
        # resizes it with the synthesized token bucket.
        static_kwargs = dict(
            routing_input_mode=routing_input_mode,
            routing_bias=routing_bias,
            gemm1_weights=v["gemm1_weights"],
            gemm1_weights_scale=v["gemm1_weights_scale"],
            gemm1_bias=None,
            gemm1_alpha=v.get("gemm1_alpha"),
            gemm1_beta=v.get("gemm1_beta"),
            gemm1_clamp_limit=v.get("gemm1_clamp_limit"),
            gemm2_weights=v["gemm2_weights"],
            gemm2_weights_scale=v["gemm2_weights_scale"],
            gemm2_bias=None,
            output1_scale_scalar=v.get("output1_scale_scalar"),
            output1_scale_gate_scalar=v.get("output1_scale_gate_scalar"),
            output2_scale_scalar=v.get("output2_scale_scalar"),
            num_experts=routing.num_experts,
            num_fused_shared_experts=self._num_fused_shared_experts,
            n_group=routing.n_group,
            topk_group=routing.topk_group,
            local_expert_offset=self._local_expert_offset,
            routed_scaling_factor=routing.routed_scaling_factor,
            routing_method_type=int(routing.method),
            do_finalize=self.config.finalize.do_finalize,
            enable_pdl=self._enable_pdl,
        )

        self._ensure_inner(hidden_size)
        # Reuse the inner runner's tuning-config builder so the num_tokens
        # buckets honor ExecutionConfig.tune_max_num_tokens (CR5).
        tuning_config = self._inner._make_tuning_config(
            moe_inputs,
            tune_max_num_tokens=self._tune_max_num_tokens,
            routing_input_mode=routing_input_mode,
            # Declare the activation scale-factor layout instead of letting the
            # runner infer it (deprecated). The unified path's own activation
            # preparation quantizes linear for trtllm-gen — see
            # prepare_trtllm_fp4_activations in prepare.py, which passes
            # is_sf_swizzled_layout=False for both the MXFP4 and NVFP4 variants
            # — which is also the only layout the routed GEMM can consume.
            hidden_states_scale_layout=SfLayout.layout_linear,
            # Match the canonical trtllm-gen wrappers' profiling regime so
            # choose_one() tunes under the same conditions as deployment
            # (otherwise it can cache a tactic picked under a different regime).
            use_cuda_graph=True,
            use_cold_l2_cache=True,
        )
        return _TrtllmPackedInputs(
            moe_inputs.to_list(),
            tuning_config=tuning_config,
            launch_state=_TrtllmLaunchState(static_kwargs),
        )


# ---------------------------------------------------------------------------
# Cake StepFun FC1 inside the trtllm-gen fused-MoE pipeline (exact SM100/SM103)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# TRTLLM block-FP8 runner — DeepSeek FP8 and MXFP8
# ---------------------------------------------------------------------------


class TrtllmFp8BlockRunner(_TrtllmRunnerBase):
    """Block-FP8 adapter over the canonical trtllm-gen ``MoERunner``.

    DeepSeek FP8 and MXFP8 share the kernel family but not scale contracts:
    DeepSeek uses FP32 128-element/128x128 block scales, while MXFP8 uses
    linear UE8M0 scales over 32-element K blocks. Routing can be computed from
    logits or supplied as packed or unpacked precomputed expert IDs and weights.
    """

    backend_key = "trtllm_fp8_block"
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
        RoutingInputMode.FromLogits,
    )
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
        (QuantFormat.MXFP8, QuantFormat.MXFP8),
    )
    supports_fused_shared_experts = True
    supported_activation_classes_by_quant: ClassVar[
        dict[tuple[QuantFormat, QuantFormat], tuple[type[ActivationConfig], ...]]
    ] = {
        (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8): (SwiGLU,),
        (QuantFormat.MXFP8, QuantFormat.MXFP8): (SwiGLU, SwiGLUStep, GeGLU, ReLU2),
    }

    def _check_support(self) -> None:
        super()._check_support()
        from ..utils import get_compute_capability
        from .api import TrtllmFp8BlockConfig

        major, minor = get_compute_capability(self.device)
        arch = major * 10 + minor
        if not TrtllmFp8BlockConfig.supported(arch):
            raise NotImplementedError(
                f"{type(self).__name__} is enabled only on validated "
                f"SM100/SM103 targets, got sm{arch}."
            )
        self._attach_sm8x(arch)

    def _sm8x_body_class(self) -> Any:
        from .api import QuantFormat
        from .grouped_gemm_runners_sm8x import (
            Sm8xTrtllmGroupedGemmDeepSeekFp8Runner,
            Sm8xTrtllmGroupedGemmMxfp8Runner,
        )

        if self.config.quant.pair == (QuantFormat.MXFP8, QuantFormat.MXFP8):
            return Sm8xTrtllmGroupedGemmMxfp8Runner
        return Sm8xTrtllmGroupedGemmDeepSeekFp8Runner

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..tllm_enums import DtypeTrtllmGen, Fp8QuantizationType
        from ..utils import device_support_pdl
        from .api import QuantFormat

        if config.quant.pair == (QuantFormat.MXFP8, QuantFormat.MXFP8):
            dtype = DtypeTrtllmGen.MxE4m3
            fp8_type = Fp8QuantizationType.MxFp8
        else:
            # Use a harmless default while construction precedes check_support().
            # Unsupported variants are rejected before the runner is registered.
            dtype = DtypeTrtllmGen.E4m3
            fp8_type = Fp8QuantizationType.DeepSeekFp8

        self.config = config
        self.device = device
        self._module: Any = None
        self._pair = config.quant.pair
        self._dtype_act = dtype
        self._dtype_weights = dtype
        self._fp8_quantization_type = fp8_type
        self._use_shuffled_weight = self._pair == (QuantFormat.MXFP8, QuantFormat.MXFP8)

        routing = config.routing
        experts = config.experts
        execution = config.execution
        self._num_local_experts = experts.local_num_experts or routing.num_experts
        self._local_expert_offset = experts.local_expert_offset
        self._intermediate_size = experts.intermediate_size
        self._activation_type = int(config.activation.type)
        self._tune_max_num_tokens = execution.tune_max_num_tokens
        # Weights have local + S rows; the kernel still takes the routed count.
        self._num_fused_shared_experts = experts.num_fused_shared_experts
        self._num_weight_rows = self._num_local_experts + self._num_fused_shared_experts

        enable_pdl = execution.enable_pdl
        if enable_pdl is None:
            enable_pdl = device_support_pdl(device)
        self._enable_pdl = enable_pdl

        self._inner: Any = None

    def _ensure_inner(self, hidden_size: int) -> None:
        self._require_built()
        if self._inner is not None:
            return
        from ..tllm_enums import WeightLayout

        self._inner = self._module.MoERunner(
            self._module.moe_op,
            top_k=self.config.routing.top_k,
            num_local_experts=self._num_local_experts,
            dtype_act=self._dtype_act,
            dtype_weights=self._dtype_weights,
            fp8_quantization_type=self._fp8_quantization_type,
            hidden_size=hidden_size,
            intermediate_size=self._intermediate_size,
            activation_type=self._activation_type,
            use_shuffled_weight=self._use_shuffled_weight,
            weight_layout=int(WeightLayout.MajorK),
            use_per_token_scaling=False,
            num_experts=self.config.routing.num_experts,
            num_fused_shared_experts=self._num_fused_shared_experts,
        )

    def get_valid_tactics(  # type: ignore[override]
        self, inputs: List[torch.Tensor], profile: Any
    ) -> List[Any]:
        self._require_built()
        if self._sm8x is not None:
            return [(0, 0)]  # one pipeline; its forward ignores the tactic
        return self._inner.get_valid_tactics(inputs, profile)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | List[torch.Tensor]:
        self._require_built()
        return self._forward_inner(
            inputs, tactic, do_preparation, kwargs.pop("launch_state", None)
        )

    def _validate_fp8_tensors(
        self,
        act: MoEActivationPack,
        view: dict,
        hidden_size: int,
    ) -> torch.Tensor:
        from .api import QuantFormat

        if act.hidden_states_q.dtype != torch.float8_e4m3fn:
            raise TypeError(
                "TrtllmFp8BlockRunner requires float8_e4m3fn hidden_states_q, "
                f"got {act.hidden_states_q.dtype}."
            )
        scale = act.hidden_states_scale
        if scale is None:
            raise ValueError("TrtllmFp8BlockRunner requires hidden_states_scale.")
        num_tokens = act.hidden_states_q.shape[0]
        if self._pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8):
            expected_scale = (hidden_size // 128, num_tokens)
            if scale.dtype != torch.float32 or tuple(scale.shape) != expected_scale:
                raise ValueError(
                    "DeepSeekFp8 hidden_states_scale must be float32 with shape "
                    f"{expected_scale}, got {scale.dtype} {tuple(scale.shape)}."
                )
            expected_w1_scale = (
                self._num_weight_rows,
                self._intermediate_size
                * (2 if self.config.activation.is_gated else 1)
                // 128,
                hidden_size // 128,
            )
            expected_w2_scale = (
                self._num_weight_rows,
                hidden_size // 128,
                self._intermediate_size // 128,
            )
            scale_dtype = torch.float32
        else:
            expected_scale = (num_tokens, hidden_size // 32)
            if scale.dtype != torch.uint8 or tuple(scale.shape) != expected_scale:
                raise ValueError(
                    "MxFp8 hidden_states_scale must be uint8 UE8M0 with shape "
                    f"{expected_scale}, got {scale.dtype} {tuple(scale.shape)}."
                )
            expected_w1_scale = (
                self._num_weight_rows,
                self._intermediate_size * (2 if self.config.activation.is_gated else 1),
                hidden_size // 32,
            )
            expected_w2_scale = (
                self._num_weight_rows,
                hidden_size,
                self._intermediate_size // 32,
            )
            scale_dtype = torch.uint8

        expected_weights = {
            "gemm1_weights": (
                self._num_weight_rows,
                self._intermediate_size * (2 if self.config.activation.is_gated else 1),
                hidden_size,
            ),
            "gemm2_weights": (
                self._num_weight_rows,
                hidden_size,
                self._intermediate_size,
            ),
        }
        for name, expected in expected_weights.items():
            tensor = view[name]
            if tensor.dtype != torch.float8_e4m3fn or tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{name} must be float8_e4m3fn with shape {expected}, got "
                    f"{tensor.dtype} {tuple(tensor.shape)}."
                )
        for name, expected in (
            ("gemm1_weights_scale", expected_w1_scale),
            ("gemm2_weights_scale", expected_w2_scale),
        ):
            tensor = view[name]
            if tensor.dtype != scale_dtype or tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{name} must be {scale_dtype} with shape {expected}, got "
                    f"{tensor.dtype} {tuple(tensor.shape)}."
                )
        _validate_optional_gemm1_activation_params(
            view,
            self._num_weight_rows,
            act.hidden_states_q.device,
            "TrtllmFp8BlockRunner",
        )
        return scale

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        from ..tllm_enums import WeightLayout
        from .core import MoeRunnerInputs, RoutingInputMode

        view = weights.get_view(self.backend_key)
        _validate_prepared_activation_params(
            view, self.config.activation, type(self).__name__
        )
        routing = self.config.routing
        num_tokens, hidden_size = act.hidden_states_q.shape
        hidden_states_scale = self._validate_fp8_tensors(act, view, hidden_size)

        output = act.hidden_states_q.new_empty(
            (
                num_tokens,
                hidden_size if self.config.finalize.do_finalize else 0,
            ),
            dtype=torch.bfloat16,
        )
        routing_input_mode = act.routing_input_mode
        if routing_input_mode == RoutingInputMode.FromLogits:
            _validate_logits_inputs(
                act, num_tokens, routing.num_experts, "TrtllmFp8BlockRunner"
            )
            routing_logits = act.routing_logits
            routing_bias = act.routing_bias
            # Native keys packed-vs-logits on has_precomputed(ids) (2D with
            # size(0)>0), not on routing_input_mode. Empty 1D placeholders keep
            # that false so the launcher uses routing_logits.
            topk_ids = act.hidden_states_q.new_empty((0,), dtype=torch.int32)
            expert_weights = act.hidden_states_q.new_empty((0,), dtype=torch.bfloat16)
        elif routing_input_mode == RoutingInputMode.PackedPrecomputed:
            # The flat pre-routed API has no shared-expert argument. Callers can
            # append shared slots themselves and declare the fused totals.
            if self._num_fused_shared_experts > 0:
                raise NotImplementedError(
                    "TrtllmFp8BlockRunner requires FromLogits routing when "
                    "num_fused_shared_experts > 0. A pre-routed caller can fuse "
                    "the shared experts itself by appending the slots to "
                    "topk_ids/topk_weights and declaring num_experts + "
                    f"{self._num_fused_shared_experts} experts with top_k + "
                    f"{self._num_fused_shared_experts}."
                )
            _validate_prerouted_inputs(
                act, num_tokens, routing.top_k, "TrtllmFp8BlockRunner"
            )
            routing_logits = None
            routing_bias = None
            topk_ids = _pack_prerouted_topk_ids(act)
            expert_weights = act.topk_weights.new_empty(
                (num_tokens, routing.top_k), dtype=torch.bfloat16
            )
        elif routing_input_mode == RoutingInputMode.UnpackedPrecomputed:
            if self._num_fused_shared_experts > 0:
                raise NotImplementedError(
                    "TrtllmFp8BlockRunner requires FromLogits routing when "
                    "num_fused_shared_experts > 0. A pre-routed caller can fuse "
                    "the shared experts itself by appending the slots to "
                    "topk_ids/topk_weights and declaring num_experts + "
                    f"{self._num_fused_shared_experts} experts with top_k + "
                    f"{self._num_fused_shared_experts}."
                )
            _validate_prerouted_inputs(
                act,
                num_tokens,
                routing.top_k,
                "TrtllmFp8BlockRunner",
                allowed_weights_dtypes=(torch.bfloat16, torch.float32),
                require_contiguous=True,
            )
            routing_logits = None
            routing_bias = None
            topk_ids = act.topk_ids
            expert_weights = act.topk_weights
        else:
            raise NotImplementedError(
                "TrtllmFp8BlockRunner supports only FromLogits, "
                "PackedPrecomputed, and UnpackedPrecomputed routing."
            )

        moe_inputs = MoeRunnerInputs(
            output=output,
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            expert_weights=expert_weights,
            hidden_states=act.hidden_states_q,
            hidden_states_scale=hidden_states_scale,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )
        static_kwargs = dict(
            routing_input_mode=routing_input_mode,
            routing_bias=routing_bias,
            gemm1_weights=view["gemm1_weights"],
            gemm1_weights_scale=view["gemm1_weights_scale"],
            # Optional SwiGLU OA controls; absent keys mean alpha=1 / beta=0 / no clamp.
            # Both block-scale variants consume them: MxFp8 in the fused FC1 epilogue,
            # DeepSeekFp8 in its separate activation kernel.
            gemm1_alpha=view.get("gemm1_alpha"),
            gemm1_beta=view.get("gemm1_beta"),
            gemm1_clamp_limit=view.get("gemm1_clamp_limit"),
            gemm2_weights=view["gemm2_weights"],
            gemm2_weights_scale=view["gemm2_weights_scale"],
            num_experts=routing.num_experts,
            num_fused_shared_experts=self._num_fused_shared_experts,
            n_group=routing.n_group,
            topk_group=routing.topk_group,
            local_expert_offset=self._local_expert_offset,
            routed_scaling_factor=routing.routed_scaling_factor,
            routing_method_type=int(routing.method),
            use_shuffled_weight=self._use_shuffled_weight,
            weight_layout=int(WeightLayout.MajorK),
            do_finalize=self.config.finalize.do_finalize,
            enable_pdl=self._enable_pdl,
            # Matches the legacy block-FP8 FromLogits wrapper. Pre-routed
            # execution ignores this flag because weights are already final.
            norm_topk_prob=True,
            routing_replay_out=None,
        )

        if self._sm8x is not None:
            self._sm8x._ensure_workspace(num_tokens, hidden_size)
        self._ensure_inner(hidden_size)
        tuning_config = self._inner._make_tuning_config(
            moe_inputs,
            tune_max_num_tokens=self._tune_max_num_tokens,
            routing_input_mode=routing_input_mode,
            use_cuda_graph=True,
            use_cold_l2_cache=True,
        )
        return _TrtllmPackedInputs(
            moe_inputs.to_list(),
            tuning_config=tuning_config,
            launch_state=_TrtllmLaunchState(static_kwargs),
        )


# ---------------------------------------------------------------------------
# TRTLLM per-tensor FP8 runner — E4M3 activations/weights
# ---------------------------------------------------------------------------


class TrtllmFp8PerTensorRunner(_TrtllmRunnerBase):
    """Per-tensor-FP8 adapter over the canonical trtllm-gen ``MoERunner``.

    The kernel consumes prequantized E4M3 activations and weights. Its calibrated
    activation/weight multipliers are folded into three per-expert FP32 epilogue
    scale vectors, so ``MoEActivationPack.hidden_states_scale`` remains ``None``.
    Routing can be computed from logits or supplied as packed or unpacked
    precomputed expert IDs and weights.
    """

    backend_key = "trtllm_fp8_per_tensor"
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
        RoutingInputMode.FromLogits,
    )
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),
    )
    # GeGLU is representable by the enum but has no matching generated kernel.
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLU,
        SwiGLUStep,
        ReLU2,
    )

    def _check_activation_parameters(self) -> None:
        if (
            isinstance(self.config.activation, SwiGLU)
            and self.config.activation != SwiGLU()
        ):
            raise NotImplementedError(
                f"{type(self).__name__} cannot represent non-default SwiGLU scalars."
            )

    def _check_support(self) -> None:
        super()._check_support()
        from ..tllm_enums import RoutingMethodType
        from ..utils import get_compute_capability
        from .api import TrtllmFp8PerTensorConfig

        if (
            self.config.routing.method is RoutingMethodType.Llama4
            and self.config.routing.top_k != 1
        ):
            raise ValueError(
                f"{type(self).__name__} requires top_k=1 for Llama4 routing."
            )
        major, minor = get_compute_capability(self.device)
        arch = major * 10 + minor
        if not TrtllmFp8PerTensorConfig.supported(arch):
            raise NotImplementedError(
                f"{type(self).__name__} is enabled only on validated "
                f"SM100/SM103 targets, got sm{arch}."
            )
        self._attach_sm8x(arch)

    def _sm8x_body_class(self) -> Any:
        from .grouped_gemm_runners_sm8x import Sm8xTrtllmGroupedGemmFp8PerTensorRunner

        return Sm8xTrtllmGroupedGemmFp8PerTensorRunner

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..tllm_enums import DtypeTrtllmGen, Fp8QuantizationType
        from ..utils import device_support_pdl

        self.config = config
        self.device = device
        self._module: Any = None
        self._dtype_act = DtypeTrtllmGen.E4m3
        self._dtype_weights = DtypeTrtllmGen.E4m3
        self._fp8_quantization_type = Fp8QuantizationType.NoneFp8

        routing = config.routing
        experts = config.experts
        execution = config.execution
        self._num_local_experts = experts.local_num_experts or routing.num_experts
        self._local_expert_offset = experts.local_expert_offset
        self._intermediate_size = experts.intermediate_size
        self._activation_type = int(config.activation.type)
        self._tune_max_num_tokens = execution.tune_max_num_tokens

        enable_pdl = execution.enable_pdl
        if enable_pdl is None:
            enable_pdl = device_support_pdl(device)
        self._enable_pdl = enable_pdl

        self._inner: Any = None

    def _ensure_inner(self, hidden_size: int) -> None:
        self._require_built()
        if self._inner is not None:
            return
        from ..tllm_enums import RoutingMethodType, WeightLayout

        self._inner = self._module.MoERunner(
            self._module.moe_op,
            top_k=self.config.routing.top_k,
            num_local_experts=self._num_local_experts,
            dtype_act=self._dtype_act,
            dtype_weights=self._dtype_weights,
            fp8_quantization_type=self._fp8_quantization_type,
            hidden_size=hidden_size,
            intermediate_size=self._intermediate_size,
            activation_type=self._activation_type,
            use_shuffled_weight=True,
            weight_layout=int(WeightLayout.MajorK),
            use_per_token_scaling=(
                self.config.routing.method is RoutingMethodType.Llama4
            ),
            num_experts=self.config.routing.num_experts,
        )

    def get_valid_tactics(  # type: ignore[override]
        self, inputs: List[torch.Tensor], profile: Any
    ) -> List[Any]:
        self._require_built()
        if self._sm8x is not None:
            return [(0, 0)]  # one pipeline; its forward ignores the tactic
        return self._inner.get_valid_tactics(inputs, profile)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | List[torch.Tensor]:
        self._require_built()
        return self._forward_inner(
            inputs, tactic, do_preparation, kwargs.pop("launch_state", None)
        )

    def _validate_tensors(
        self, act: MoEActivationPack, view: dict, hidden_size: int
    ) -> None:
        if act.hidden_states_q.dtype != torch.float8_e4m3fn:
            raise TypeError(
                f"{type(self).__name__} requires float8_e4m3fn hidden_states_q, "
                f"got {act.hidden_states_q.dtype}."
            )
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} requires hidden_states_scale=None; "
                "the calibrated input scale is folded into epilogue scales."
            )

        for name, expected in (
            (
                "gemm1_weights",
                (
                    self._num_local_experts,
                    self._intermediate_size
                    * (2 if self.config.activation.is_gated else 1),
                    hidden_size,
                ),
            ),
            (
                "gemm2_weights",
                (
                    self._num_local_experts,
                    hidden_size,
                    self._intermediate_size,
                ),
            ),
        ):
            tensor = view[name]
            if tensor.dtype != torch.float8_e4m3fn or tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{name} must be float8_e4m3fn with shape {expected}, got "
                    f"{tensor.dtype} {tuple(tensor.shape)}."
                )
        for name in (
            "output1_scales_scalar",
            "output1_scales_gate_scalar",
            "output2_scales_scalar",
        ):
            tensor = view[name]
            expected_scale_shape = (self._num_local_experts,)
            if (
                tensor.dtype != torch.float32
                or tuple(tensor.shape) != expected_scale_shape
            ):
                raise ValueError(
                    f"{name} must be float32 with shape {expected_scale_shape}, got "
                    f"{tensor.dtype} {tuple(tensor.shape)}."
                )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        from ..tllm_enums import RoutingMethodType
        from .core import MoeRunnerInputs

        view = weights.get_view(self.backend_key)
        _validate_prepared_activation_params(
            view, self.config.activation, type(self).__name__
        )
        _validate_optional_gemm1_activation_params(
            view,
            self._num_local_experts,
            act.hidden_states_q.device,
            type(self).__name__,
        )
        if not isinstance(self.config.activation, SwiGLUStep):
            unsupported = [
                key
                for key in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")
                if view.get(key) is not None
            ]
            if unsupported:
                raise ValueError(
                    f"{type(self).__name__} cannot consume {unsupported}; "
                    "only SwiGLUStep accepts per-expert activation limits."
                )
        routing = self.config.routing
        num_tokens, hidden_size = act.hidden_states_q.shape
        self._validate_tensors(act, view, hidden_size)

        output = act.hidden_states_q.new_empty(
            (
                num_tokens,
                hidden_size if self.config.finalize.do_finalize else 0,
            ),
            dtype=torch.bfloat16,
        )
        routing_input_mode = act.routing_input_mode
        if routing_input_mode == RoutingInputMode.FromLogits:
            _validate_logits_inputs(
                act, num_tokens, routing.num_experts, type(self).__name__
            )
            routing_logits = act.routing_logits
            routing_bias = act.routing_bias
            # The routing kernel writes BF16 expert weights regardless of
            # whether routing_logits is BF16 or FP32.
            topk_ids = act.hidden_states_q.new_empty(
                (num_tokens, routing.top_k), dtype=torch.int32
            )
            expert_weights = act.hidden_states_q.new_empty(
                (num_tokens, routing.top_k), dtype=torch.bfloat16
            )
        elif routing_input_mode == RoutingInputMode.PackedPrecomputed:
            _validate_prerouted_inputs(
                act, num_tokens, routing.top_k, type(self).__name__
            )
            routing_logits = None
            routing_bias = None
            topk_ids = _pack_prerouted_topk_ids(act)
            expert_weights = act.topk_weights.new_empty(
                0, dtype=torch.bfloat16, device=act.topk_weights.device
            )
        elif routing_input_mode == RoutingInputMode.UnpackedPrecomputed:
            _validate_prerouted_inputs(
                act,
                num_tokens,
                routing.top_k,
                type(self).__name__,
                allowed_weights_dtypes=(torch.bfloat16, torch.float32),
                require_contiguous=True,
            )
            routing_logits = None
            routing_bias = None
            topk_ids = act.topk_ids
            expert_weights = act.topk_weights
        else:
            raise NotImplementedError(
                f"{type(self).__name__} supports only FromLogits, "
                "PackedPrecomputed, and UnpackedPrecomputed routing."
            )

        moe_inputs = MoeRunnerInputs(
            output=output,
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            expert_weights=expert_weights,
            hidden_states=act.hidden_states_q,
            hidden_states_scale=None,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )
        static_kwargs = dict(
            routing_input_mode=routing_input_mode,
            routing_bias=routing_bias,
            gemm1_weights=view["gemm1_weights"],
            output1_scales_scalar=view["output1_scales_scalar"],
            output1_scales_gate_scalar=view["output1_scales_gate_scalar"],
            gemm1_clamp_limit=view.get("gemm1_clamp_limit"),
            gemm2_weights=view["gemm2_weights"],
            output2_scales_scalar=view["output2_scales_scalar"],
            num_experts=routing.num_experts,
            n_group=routing.n_group,
            topk_group=routing.topk_group,
            local_expert_offset=self._local_expert_offset,
            routed_scaling_factor=routing.routed_scaling_factor,
            use_routing_scales_on_input=(routing.method is RoutingMethodType.Llama4),
            routing_method_type=int(routing.method),
            do_finalize=self.config.finalize.do_finalize,
            enable_pdl=self._enable_pdl,
            norm_topk_prob=True,
            routing_replay_out=None,
        )

        if self._sm8x is not None:
            self._sm8x._ensure_workspace(num_tokens, hidden_size)
        self._ensure_inner(hidden_size)
        tuning_config = self._inner._make_tuning_config(
            moe_inputs,
            tune_max_num_tokens=self._tune_max_num_tokens,
            routing_input_mode=routing_input_mode,
            use_cuda_graph=True,
            use_cold_l2_cache=True,
        )
        return _TrtllmPackedInputs(
            moe_inputs.to_list(),
            tuning_config=tuning_config,
            launch_state=_TrtllmLaunchState(static_kwargs),
        )


# ---------------------------------------------------------------------------
# TRTLLM BF16 runner — canonical trtllm-gen MoERunner, bf16 dtypes
# ---------------------------------------------------------------------------


class TrtllmBf16RoutedRunner(_TrtllmRunnerBase):
    """BF16 adapter over the canonical trtllm-gen ``MoERunner``.

    Mirrors :class:`TrtllmFp4RoutedRunner` but with ``Bfloat16`` activation +
    weight dtypes and no scale-factor tensors, wrapping the same inner
    ``MoERunner`` (whose ``forward`` dispatches to ``moe_op.trtllm_bf16_moe`` when
    ``dtype_weights == Bfloat16``).  Used for the EP grouped-GEMM bf16 path: the
    packed pre-routed ids carry ``(GLOBAL expert_id << 16) | bf16(weight)`` (with
    ``local_expert_offset`` passed separately), unpacked pre-routed inputs keep
    separate int32 ids and BF16/FP32 weights, and ``FromLogits`` lets the kernel
    compute routing from BF16 or FP32 logits;
    with the EP bridge's synthesized ``top_k=1`` + ``weight=1`` and
    ``do_finalize=True``, the output comes back in input row order.

    The bf16 MoE entry point requires the ``BlockMajorK`` weight layout.
    """

    backend_key = "trtllm_bf16_routed"
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
        RoutingInputMode.FromLogits,
    )
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.BF16, QuantFormat.BF16),
    )
    # GeGLU and SiTU are represented by the launcher enum but have no matching kernels.
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLU,
        SwiGLUStep,
        ReLU2,
    )

    def _check_support(self) -> None:
        super()._check_support()
        from ..utils import get_compute_capability

        major, minor = get_compute_capability(self.device)
        arch = major * 10 + minor
        if arch not in (100, 103, 107):
            raise NotImplementedError(
                f"{type(self).__name__} is enabled only on routed-MoE cubin "
                f"targets SM100/SM103/SM107, got sm{arch}."
            )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..tllm_enums import DtypeTrtllmGen, Fp8QuantizationType
        from ..utils import device_support_pdl

        self.config = config
        self.device = device
        self._module: Any = None

        routing = config.routing
        experts = config.experts
        execution = config.execution
        self._num_local_experts = experts.local_num_experts or routing.num_experts
        self._local_expert_offset = experts.local_expert_offset
        self._intermediate_size = experts.intermediate_size
        self._activation_type = int(config.activation.type)
        self._tune_max_num_tokens = execution.tune_max_num_tokens

        self._dtype_act = DtypeTrtllmGen.Bfloat16
        self._dtype_weights = DtypeTrtllmGen.Bfloat16
        self._fp8_quantization_type = Fp8QuantizationType.NoneFp8

        enable_pdl = execution.enable_pdl
        if enable_pdl is None:
            enable_pdl = device_support_pdl(device)
        self._enable_pdl = enable_pdl

        self._inner: Any = None

    def _ensure_inner(self, hidden_size: int) -> None:
        self._require_built()
        if self._inner is not None:
            return
        from ..tllm_enums import WeightLayout

        self._inner = self._module.MoERunner(
            self._module.moe_op,
            top_k=self.config.routing.top_k,
            num_local_experts=self._num_local_experts,
            dtype_act=self._dtype_act,
            dtype_weights=self._dtype_weights,
            fp8_quantization_type=self._fp8_quantization_type,
            hidden_size=hidden_size,
            intermediate_size=self._intermediate_size,
            activation_type=self._activation_type,
            use_shuffled_weight=True,
            weight_layout=int(WeightLayout.BlockMajorK),
            use_per_token_scaling=False,
            num_experts=self.config.routing.num_experts,
        )

    def get_valid_tactics(  # type: ignore[override]
        self, inputs: List[torch.Tensor], profile: Any
    ) -> List[Any]:
        self._require_built()
        return self._inner.get_valid_tactics(inputs, profile)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | List[torch.Tensor]:
        self._require_built()
        return self._forward_inner(
            inputs, tactic, do_preparation, kwargs.pop("launch_state", None)
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """Translate Packs → the ``MoeRunnerInputs`` list for the bf16 path.

        Expected weight view keys: gemm1_weights, gemm2_weights (BlockMajorK,
        shuffled).  ``act.hidden_states_q`` carries the raw bf16 activations
        (the EP bridge does not quantize on the bf16 path);
        ``act.hidden_states_scale`` is unused.
        """
        self._require_built()
        self._validate_pack_contract(act)
        from .core import MoeRunnerInputs, RoutingInputMode

        v = weights.get_view(self.backend_key)
        _validate_prepared_activation_params(
            v, self.config.activation, type(self).__name__
        )
        _validate_optional_gemm1_activation_params(
            v,
            self._num_local_experts,
            act.hidden_states_q.device,
            type(self).__name__,
        )
        routing = self.config.routing

        hidden_states = act.hidden_states_q  # raw bf16 on this path
        num_tokens, hidden_size = hidden_states.shape

        routing_input_mode = act.routing_input_mode
        if routing_input_mode == RoutingInputMode.FromLogits:
            _validate_logits_inputs(
                act, num_tokens, routing.num_experts, type(self).__name__
            )
            routing_logits = act.routing_logits
            routing_bias = act.routing_bias
            topk_ids = hidden_states.new_empty(
                (num_tokens, routing.top_k), dtype=torch.int32
            )
            # The BF16 routing kernel writes BF16 expert weights even for FP32
            # routing logits.
            expert_weights = hidden_states.new_empty(
                (num_tokens, routing.top_k), dtype=torch.bfloat16
            )
        elif routing_input_mode == RoutingInputMode.PackedPrecomputed:
            _validate_prerouted_inputs(
                act, num_tokens, routing.top_k, type(self).__name__
            )
            routing_logits = None
            routing_bias = None
            # Keep global IDs intact. The kernel applies local_expert_offset;
            # pre-subtracting it here would apply the offset twice and silently
            # drop experts on nonzero-offset ranks.
            topk_ids = _pack_prerouted_topk_ids(act)
            expert_weights = act.topk_weights.new_empty(
                (num_tokens, routing.top_k), dtype=torch.bfloat16
            )
        elif routing_input_mode == RoutingInputMode.UnpackedPrecomputed:
            _validate_prerouted_inputs(
                act,
                num_tokens,
                routing.top_k,
                type(self).__name__,
                allowed_weights_dtypes=(torch.bfloat16, torch.float32),
                require_contiguous=True,
            )
            routing_logits = None
            routing_bias = None
            topk_ids = act.topk_ids
            expert_weights = act.topk_weights
        else:
            raise NotImplementedError(
                f"{type(self).__name__} supports only FromLogits, "
                "PackedPrecomputed, and UnpackedPrecomputed routing."
            )

        output = hidden_states.new_empty(
            (
                num_tokens,
                hidden_size if self.config.finalize.do_finalize else 0,
            )
        )
        moe_inputs = MoeRunnerInputs(
            output=output,
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            expert_weights=expert_weights,
            hidden_states=hidden_states,
            hidden_states_scale=None,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )

        from ..tllm_enums import WeightLayout

        static_kwargs = dict(
            routing_input_mode=routing_input_mode,
            routing_bias=routing_bias,
            gemm1_weights=v["gemm1_weights"],
            gemm2_weights=v["gemm2_weights"],
            gemm1_alpha=v.get("gemm1_alpha"),
            gemm1_beta=v.get("gemm1_beta"),
            gemm1_clamp_limit=v.get("gemm1_clamp_limit"),
            num_experts=routing.num_experts,
            n_group=routing.n_group,
            topk_group=routing.topk_group,
            local_expert_offset=self._local_expert_offset,
            routed_scaling_factor=routing.routed_scaling_factor,
            routing_method_type=int(routing.method),
            use_shuffled_weight=True,
            weight_layout=int(WeightLayout.BlockMajorK),
            do_finalize=self.config.finalize.do_finalize,
            enable_pdl=self._enable_pdl,
            # Matches the canonical BF16 FromLogits wrapper. Precomputed
            # routing ignores this flag because weights are already final.
            norm_topk_prob=True,
        )

        self._ensure_inner(hidden_size)
        tuning_config = self._inner._make_tuning_config(
            moe_inputs,
            tune_max_num_tokens=self._tune_max_num_tokens,
            routing_input_mode=routing_input_mode,
            use_cuda_graph=True,
            use_cold_l2_cache=True,
        )
        return _TrtllmPackedInputs(
            moe_inputs.to_list(),
            tuning_config=tuning_config,
            launch_state=_TrtllmLaunchState(static_kwargs),
        )


# ---------------------------------------------------------------------------
# Cake StepFun runners (exported Cake FC1 kernels inside the trtllm-gen pipeline)
# ---------------------------------------------------------------------------
class _CakeStepFunTuningModule:
    """What the native family's ``_ensure_inner`` reads from ``self._module``.

    The Cake backend loads no trtllm-gen module: ``MoERunner`` is the trtllm-gen
    runner class used only as the tuning-config builder of the inherited
    ``pack_inputs`` (its ``_make_tuning_config`` needs no kernel), and ``moe_op``
    is ``None`` because every kernel of the forward is an exported Cake program.
    """

    moe_op = None

    def __init__(self, runner_cls: type) -> None:
        self.MoERunner = runner_cls


class CakeStepFunRunner(_TrtllmRunnerBase):
    """StepFun fused MoE on the exported Cake programs
    (:mod:`flashinfer.experimental.cake_stepfun_moe`).

    Instantiating this class returns the per-precision subclass for the
    configured quantization: :class:`CakeStepFunNvfp4Runner` (NVFP4; with
    ``per_token_scale`` the ``nvfp4_bf16tok`` family), :class:`CakeStepFunBf16Runner`,
    :class:`CakeStepFunFp8PerTensorRunner` and :class:`CakeStepFunMxfp8Runner`.
    Each inherits the input packing and validation of the matching
    ``Trtllm*Runner`` (the physical weight and activation layouts are identical)
    and runs every stage of the forward -- routing (Renormalize), FC1 with the
    StepFun epilogue, the NVFP4 per-token requantization, FC2 and finalize --
    through :func:`cake_backend.prepare_stepfun_moe`; no trtllm-gen kernel is
    launched and nothing falls back to one. A tactic is the FC1 / FC2 tile:
    :meth:`get_valid_tactics` enumerates ``cake_backend.plans_for`` (the tiles
    exported for the family in both stages that pass the shape rules) and
    ``tactic=-1`` runs ``cake_backend.default_plan`` (the planner's centre tile
    on that ladder).

    The Cake router reads routing logits (``RoutingInputMode.FromLogits``) or
    unpacked pre-computed top-k ids + weights
    (``RoutingInputMode.UnpackedPrecomputed``), each only when the generated
    inventory exports that routing variant (and, for pre-computed weights, a
    finalize variant of their dtype); routing biases, fused shared experts and
    LoRA deltas are not supported. The weight view must come from
    :meth:`CakeStepFunConfig.prepare_weights`: the kernels read the per-expert
    ``gemm1_clamp_limit`` and have no implicit default limit. The knobs
    (``FLASHINFER_CAKE_STEPFUN_FULL_PATH``,
    ``FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS``, the NVFP4 4over6 recipe) are
    resolved once in :meth:`check_support` through
    :func:`flashinfer.fused_moe.api._resolve_cake_stepfun_knobs`; the package
    itself reads no environment variable.
    """

    backend_key = "cake_stepfun"
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLUStep,
    )
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.FromLogits,
        RoutingInputMode.UnpackedPrecomputed,
    )
    supports_fused_shared_experts = False
    # Assigned by the ``Trtllm*Runner`` ``__init__`` of the per-precision subclass.
    _num_local_experts: int
    # The Cake family a subclass serves; NVFP4 resolves its per-token variant
    # from the configuration (``family()``).
    cake_family: ClassVar[str] = ""

    def __new__(
        cls,
        config: MoEConfig | None = None,
        device: Any = None,
        *args: Any,
        **kwargs: Any,
    ):
        if cls is CakeStepFunRunner:
            # The dispatcher is abstract (input packing comes from the family's
            # trtllm-gen parent). Without a config, as the registry lifecycle
            # tests build bare instances, use the first family: before build()
            # only the lifecycle guard is reachable, so the choice is immaterial.
            cls = (
                cls.runner_class_for(config.quant)
                if config is not None
                else _CAKE_STEPFUN_RUNNERS[0]
            )
        return super().__new__(cls)

    @classmethod
    def runner_class_for(cls, quant: QuantConfig) -> type["CakeStepFunRunner"]:
        for runner_cls in _CAKE_STEPFUN_RUNNERS:
            if runner_cls.supports_quant(quant):
                return runner_cls
        raise NotImplementedError(
            f"CakeStepFunRunner has no family for {quant!r}; supported pairs: "
            + ", ".join(f"{w.name}x{a.name}" for w, a in cls.supported_quant_variants)
        )

    @classmethod
    def supports_quant(cls, quant: QuantConfig) -> bool:
        if cls is CakeStepFunRunner:
            return any(r.supports_quant(quant) for r in _CAKE_STEPFUN_RUNNERS)
        return super().supports_quant(quant)

    def family(self) -> str:
        """Cake family of this configuration: ``nvfp4``, ``nvfp4_bf16tok``, ``bf16``,
        ``fp8`` or ``mxfp8``."""
        if self.cake_family == "nvfp4" and self.config.quant.per_token_scale:
            return "nvfp4_bf16tok"
        return self.cake_family

    def _check_support(self) -> None:
        # Fused shared experts are rejected before the base checks so the
        # rejection reads like every other non-supporting backend's whatever
        # activation the configuration names: the Cake family serves SwiGLUStep
        # only, and the base order would report the activation first.
        self._assert_shared_experts_supported()
        super()._check_support()
        from ..tllm_enums import RoutingMethodType
        from .api import _resolve_cake_stepfun_knobs

        compute_capability = get_compute_capability(self.device)
        if compute_capability not in ((10, 0), (10, 3)):
            raise NotImplementedError(
                f"{type(self).__name__} supports exact SM100 and SM103 only, "
                f"got SM{compute_capability[0]}{compute_capability[1]}."
            )
        # The Cake routing stage serves Renormalize (top-k then softmax) with
        # routed experts only; nothing falls back to the native router.
        routing = self.config.routing
        if routing.method != RoutingMethodType.Renormalize:
            raise NotImplementedError(
                f"{type(self).__name__} routes with RoutingMethodType.Renormalize "
                f"only, got {routing.method!r}."
            )
        # FLASHINFER_CAKE_STEPFUN_FULL_PATH (``0`` names the removed FC1-only
        # hybrid and raises), the reserved overlap SMs of the cooperative router
        # and the NVFP4 4over6 recipe, resolved once per runner.
        self._cake_knobs = _resolve_cake_stepfun_knobs(self.config)

    def _build(self) -> None:
        from ..api_logging import warn_experimental_backend_once
        from ..experimental.cake_stepfun_moe import cake_backend
        from .backends.trtllm.sm100_runner import MoERunner as _TuningRunner

        self._cake = cake_backend
        self._cake_arch = cake_backend.arch_for(self.device)
        self._module = _CakeStepFunTuningModule(_TuningRunner)
        warn_experimental_backend_once("fused_moe", "cake_stepfun")

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        view = weights.get_view(self.backend_key)
        if view.get("gemm1_clamp_limit") is None:
            raise ValueError(
                f"{type(self).__name__} requires the per-expert gemm1_clamp_limit "
                "produced by CakeStepFunConfig.prepare_weights in the 'cake_stepfun' view."
            )
        self._check_routing_protocol(act)
        return super().pack_inputs(act, weights)

    def _check_routing_protocol(self, act: MoEActivationPack) -> None:
        """Reject routing protocols the exported Cake routing / finalize kernels do not serve."""
        name = type(self).__name__
        mode = act.routing_input_mode
        if mode is RoutingInputMode.FromLogits:
            kind = "scores"
        elif mode is RoutingInputMode.UnpackedPrecomputed:
            kind = "topk_ids"
        else:
            raise NotImplementedError(
                f"{name} routes from logits (RoutingInputMode.FromLogits) or from "
                "unpacked pre-computed top-k ids and weights "
                "(RoutingInputMode.UnpackedPrecomputed); the Cake router has no "
                f"variant for routing_input_mode={mode!r}."
            )
        if act.routing_bias is not None:
            raise NotImplementedError(
                f"{name}: the Cake router takes no routing bias (Renormalize)."
            )
        inputs = self._cake.routing_inputs()
        if kind not in inputs:
            raise NotImplementedError(
                f"{name}: the generated inventory has no routing kernel reading "
                f"{kind} (exported routing inputs: {', '.join(inputs) or 'none'}), "
                f"so routing_input_mode={mode!r} is unavailable."
            )
        if (
            mode is RoutingInputMode.UnpackedPrecomputed
            and act.topk_weights is not None
        ):
            weights_dtype = {
                torch.float32: "float32",
                torch.bfloat16: "bfloat16",
            }.get(act.topk_weights.dtype, str(act.topk_weights.dtype))
            dtypes = self._cake.finalize_weight_dtypes()
            if weights_dtype not in dtypes:
                raise NotImplementedError(
                    f"{name}: the generated inventory has no finalize kernel reading "
                    f"{weights_dtype} expert weights (exported: "
                    f"{', '.join(dtypes) or 'none'}); pass topk_weights in an "
                    "exported dtype."
                )

    def _problem_size(self, inputs: List[torch.Tensor]) -> tuple[int, int]:
        """``(num_tokens, hidden_size)`` of a packed (or autotuner-bucketed) input list."""
        from .core import MoeRunnerInputs

        moe_inputs = MoeRunnerInputs.from_list(list(inputs))
        per_byte = self._cake.act_per_byte(self.family())
        return (
            int(moe_inputs.hidden_states.shape[0]),
            int(moe_inputs.hidden_states.shape[1]) * per_byte,
        )

    def get_valid_tactics(  # type: ignore[override]
        self, inputs: List[torch.Tensor], profile: Any
    ) -> List[Any]:
        """The tiles exported for the family in both GEMM stages that pass the shape
        rules (``cake_backend.plans_for``); empty when no tile is servable."""
        self._require_built()
        num_tokens, hidden_size = self._problem_size(inputs)
        try:
            plans = self._cake.plans_for(
                self.family(), num_tokens, hidden_size, self._intermediate_size
            )
        except ValueError:
            return []
        return [plan.tile_n for plan in plans]

    def default_tactic(self, inputs: List[torch.Tensor]) -> Any:
        """Tactic ``forward`` runs for ``tactic=-1``: ``cake_backend.default_plan``, the
        planner's centre tile applied to the exported ladder."""
        self._require_built()
        num_tokens, hidden_size = self._problem_size(inputs)
        try:
            plan = self._cake.default_plan(
                self.family(), num_tokens, hidden_size, self._intermediate_size
            )
        except ValueError as error:
            raise NotImplementedError(
                f"{type(self).__name__} has no exported Cake kernel for this problem: "
                f"{error}"
            ) from None
        return plan.tile_n

    def _resolve_tactic(self, inputs: List[torch.Tensor], tactic: Any) -> int:
        if tactic == -1:
            return int(self.default_tactic(inputs))
        return int(tactic)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | List[torch.Tensor]:
        self._require_built()
        return self._forward_inner(
            inputs, tactic, do_preparation, kwargs.pop("launch_state", None)
        )

    def _forward_inner(
        self,
        inputs: List[torch.Tensor],
        tactic: Any,
        do_preparation: bool,
        launch_state: _TrtllmLaunchState | None = None,
    ) -> torch.Tensor | List[torch.Tensor]:
        from .core import MoeRunnerInputs

        if launch_state is None:
            launch_state = getattr(inputs, "launch_state", None)
        if not isinstance(launch_state, _TrtllmLaunchState):
            raise RuntimeError(
                "Cake StepFun forward requires the launch state returned by pack_inputs."
            )
        # The Cake path has no separate preparation step: every call prepares
        # (validation, buffer set, binding) and launches.
        del do_preparation
        static = launch_state.static_kwargs
        moe_inputs = MoeRunnerInputs.from_list(list(inputs))
        mode = static["routing_input_mode"]
        if static.get("routing_bias") is not None:
            raise NotImplementedError(
                f"{type(self).__name__}: the Cake router takes no routing bias."
            )
        if moe_inputs.gemm1_lora_delta is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support gemm1_lora_delta."
            )
        if mode is RoutingInputMode.FromLogits:
            routing_logits = moe_inputs.routing_logits
            topk_ids = topk_weights = None
        elif mode is RoutingInputMode.UnpackedPrecomputed:
            routing_logits = None
            topk_ids = moe_inputs.topk_ids
            topk_weights = moe_inputs.expert_weights
        else:
            raise NotImplementedError(
                f"{type(self).__name__} does not support routing_input_mode={mode!r}."
            )
        do_finalize = bool(static["do_finalize"])

        def scalar(name: str, fp8_name: str) -> torch.Tensor | None:
            # The per-tensor FP8 view spells the activation scalars ``output*_scales_*``.
            value = static.get(name)
            return value if value is not None else static.get(fp8_name)

        launch = self._cake.prepare_stepfun_moe(
            family=self.family(),
            hidden_states=moe_inputs.hidden_states,
            hidden_states_scale=moe_inputs.hidden_states_scale,
            gemm1_weights=static["gemm1_weights"],
            gemm1_weights_scale=static.get("gemm1_weights_scale"),
            output1_scale_scalar=scalar(
                "output1_scale_scalar", "output1_scales_scalar"
            ),
            output1_scale_gate_scalar=scalar(
                "output1_scale_gate_scalar", "output1_scales_gate_scalar"
            ),
            gemm1_clamp_limit=static["gemm1_clamp_limit"],
            per_token_scale=moe_inputs.per_token_scale,
            gemm2_weights=static["gemm2_weights"],
            gemm2_weights_scale=static.get("gemm2_weights_scale"),
            output2_scale_scalar=scalar(
                "output2_scale_scalar", "output2_scales_scalar"
            ),
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            num_experts=int(static["num_experts"]),
            top_k=int(self.config.routing.top_k),
            local_expert_offset=int(static["local_expert_offset"]),
            local_num_experts=int(self._num_local_experts),
            plan=self._resolve_tactic(inputs, tactic),
            output=moe_inputs.output if do_finalize else None,
            do_finalize=do_finalize,
            enable_pdl=bool(static["enable_pdl"]),
            reserved_sms=int(self._cake_knobs["reserved_sms"]),
            global_scale_inv=float(self._cake_knobs["global_scale_inv"]),
        )
        launch.launch()
        if do_finalize:
            return moe_inputs.output
        return launch.outputs()

    def _cache_key_extras(self) -> tuple:
        # The runner name and the Cake family keep the tactic spaces apart.
        return (type(self).__name__, self.family()) + super()._cache_key_extras()


class CakeStepFunNvfp4Runner(CakeStepFunRunner, TrtllmFp4RoutedRunner):
    """NVFP4 StepFun on the Cake programs (E2m1 output; bf16 output with fp32
    per-token scales as the ``nvfp4_bf16tok`` family)."""

    cake_family: ClassVar[str] = "nvfp4"
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
    )
    supported_activation_classes_by_quant: ClassVar[
        dict[tuple[QuantFormat, QuantFormat], tuple[type[ActivationConfig], ...]]
    ] = {
        (QuantFormat.NVFP4, QuantFormat.NVFP4): (SwiGLUStep,),
    }
    supports_fused_shared_experts = False
    supports_per_token_scale = True


class CakeStepFunBf16Runner(CakeStepFunRunner, TrtllmBf16RoutedRunner):
    """BF16 StepFun on the Cake programs (BlockMajorK weights)."""

    cake_family: ClassVar[str] = "bf16"
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.BF16, QuantFormat.BF16),
    )
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLUStep,
    )
    supports_fused_shared_experts = False
    supports_per_token_scale = False


class CakeStepFunFp8PerTensorRunner(CakeStepFunRunner, TrtllmFp8PerTensorRunner):
    """Per-tensor FP8 StepFun on the Cake programs (raw-unit clamp limits)."""

    cake_family: ClassVar[str] = "fp8"
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),
    )
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLUStep,
    )
    supports_fused_shared_experts = False
    supports_per_token_scale = False


class CakeStepFunMxfp8Runner(CakeStepFunRunner, TrtllmFp8BlockRunner):
    """MXFP8 StepFun on the Cake programs (UE8M0 block scales)."""

    cake_family: ClassVar[str] = "mxfp8"
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.MXFP8, QuantFormat.MXFP8),
    )
    supported_activation_classes_by_quant: ClassVar[
        dict[tuple[QuantFormat, QuantFormat], tuple[type[ActivationConfig], ...]]
    ] = {
        (QuantFormat.MXFP8, QuantFormat.MXFP8): (SwiGLUStep,),
    }
    supports_fused_shared_experts = False
    supports_per_token_scale = False


_CAKE_STEPFUN_RUNNERS: tuple[type[CakeStepFunRunner], ...] = (
    CakeStepFunNvfp4Runner,
    CakeStepFunBf16Runner,
    CakeStepFunFp8PerTensorRunner,
    CakeStepFunMxfp8Runner,
)
CakeStepFunRunner.supported_quant_variants = tuple(
    variant
    for runner in _CAKE_STEPFUN_RUNNERS
    for variant in runner.supported_quant_variants
)
CakeStepFunRunner.supports_per_token_scale = any(
    runner.supports_per_token_scale for runner in _CAKE_STEPFUN_RUNNERS
)
CakeStepFunRunner.supported_activation_classes_by_quant = {
    pair: (SwiGLUStep,)
    for runner in _CAKE_STEPFUN_RUNNERS
    for pair in runner.supported_quant_variants
}


# ---------------------------------------------------------------------------
# Prims-TS runner — TRT-LLM routing/finalize + Prims-TS GEMM
# ---------------------------------------------------------------------------


class PrimsTsRunner(_TrtllmRunnerBase):
    """Unified adapter over the inner ``PrimsTs*MoERunner`` classes.

    Routing uses the TRT-LLM Gen module. Rubin non-swap-AB 512/1024 tactics
    can fuse finalize into FC2.
    Other tactics retain the separate finalizer. GEMMs use the Prims-TS CuTe-DSL
    batched path. Weight and activation layouts match the corresponding
    TRT-LLM prepare helpers, except DeepSeekFp8 weight payloads, which are
    shuffled with epilogue tile 64, and the BlockMajorK MXFP4×MXFP8 weights
    of ``PrimsTsConfig.prepare_weights``. FP4 weights are accepted in either
    layout.
    """

    backend_key = "prims_ts"
    supports_per_token_scale = True
    accepts_block_major_k_fp4_weights = True
    supported_routing_modes = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
        RoutingInputMode.FromLogits,
    )
    supported_quant_variants = (
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
        (QuantFormat.MXFP4, QuantFormat.BF16),
        (QuantFormat.BF16, QuantFormat.BF16),
        (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),
        (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
        (QuantFormat.MXFP8, QuantFormat.MXFP8),
    )
    supports_fused_shared_experts = False
    supported_activation_classes_by_quant: ClassVar[
        dict[tuple[QuantFormat, QuantFormat], tuple[type[ActivationConfig], ...]]
    ] = {
        (QuantFormat.NVFP4, QuantFormat.NVFP4): (
            SwiGLU,
            GeGLU,
            SiTU,
            ReLU2,
            SiLU,
        ),
        (QuantFormat.MXFP4, QuantFormat.MXFP8): (
            SwiGLU,
            GeGLU,
            SiTU,
            ReLU2,
            SiLU,
        ),
        (QuantFormat.MXFP4, QuantFormat.BF16): (SwiGLU,),
        (QuantFormat.BF16, QuantFormat.BF16): (SwiGLU, ReLU2, SiLU),
        (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor): (
            SwiGLU,
            ReLU2,
            SiLU,
        ),
        (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8): (SwiGLU,),
        (QuantFormat.MXFP8, QuantFormat.MXFP8): (
            SwiGLU,
            GeGLU,
            ReLU2,
            SiLU,
        ),
    }

    def _check_support(self) -> None:
        super()._check_support()
        from flashinfer.prims_ts.utils import (
            is_prims_ts_arch_available,
            is_prims_ts_available,
        )
        from flashinfer.tllm_enums import RoutingMethodType
        from flashinfer.utils import get_compute_capability

        if not is_prims_ts_available():
            raise RuntimeError(
                "PrimsTsRunner requires nvidia-cutlass-dsl with "
                "cutlass.experimental.primitives and task_scheduling."
            )
        compute_capability = get_compute_capability(self.device)
        arch = compute_capability[0] * 10 + compute_capability[1]
        if arch not in _PRIMS_TS_ARCHS:
            raise NotImplementedError(
                f"{type(self).__name__} is enabled only on SM100/SM103/SM107, "
                f"got SM{compute_capability[0]}{compute_capability[1]}."
            )
        if arch == 107 and not is_prims_ts_arch_available(*compute_capability):
            raise RuntimeError(
                f"PrimsTsRunner requires a CuTe DSL that natively targets SM{arch}."
            )
        if arch == 107 and self.config.quant.pair != (
            QuantFormat.NVFP4,
            QuantFormat.NVFP4,
        ):
            raise NotImplementedError(
                "PrimsTsRunner on SM107 is qualified for NVFP4×NVFP4 only."
            )
        if self.config.experts.intermediate_size % 128 != 0:
            raise NotImplementedError(
                f"{type(self).__name__} requires intermediate_size % 128 == 0, "
                f"got {self.config.experts.intermediate_size}."
            )
        activation = self.config.activation
        if isinstance(activation, SiTU) and activation.linear_scale is None:
            raise NotImplementedError(
                f"{type(self).__name__} cannot express SiTU(linear_scale=None); "
                "the TRT-LLM ABI has no unclamped linear-branch encoding."
            )
        pair = self.config.quant.pair
        if self.config.quant.per_token_scale and pair != (
            QuantFormat.NVFP4,
            QuantFormat.NVFP4,
        ):
            raise NotImplementedError(
                f"{type(self).__name__} does not support per-token scale for "
                f"{pair[0].name}×{pair[1].name}."
            )
        if pair == (QuantFormat.BF16, QuantFormat.BF16) and (
            self.config.routing.method
            in (RoutingMethodType.Sigmoid, RoutingMethodType.DeepSeekV3)
        ):
            raise NotImplementedError(
                f"{type(self).__name__} does not support "
                f"{self.config.routing.method.name} routing for BF16×BF16."
            )
        if pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor):
            if isinstance(activation, SwiGLU) and activation != SwiGLU():
                raise NotImplementedError(
                    f"{type(self).__name__} cannot represent non-default "
                    "SwiGLU scalars for FP8PerTensor×FP8PerTensor."
                )
            if (
                self.config.routing.method is RoutingMethodType.Llama4
                and self.config.routing.top_k != 1
            ):
                raise ValueError(
                    f"{type(self).__name__} requires top_k=1 for Llama4 routing."
                )
            # Mirror the inner support check so MoELayer filters the runner
            # instead of failing in pack_inputs.
            method = self.config.routing.method
            if method is RoutingMethodType.Sigmoid or (
                method is RoutingMethodType.DeepSeekV3 and not activation.is_gated
            ):
                raise NotImplementedError(
                    f"{type(self).__name__} does not support {method.name} routing "
                    f"with {type(activation).__name__} for "
                    "FP8PerTensor×FP8PerTensor."
                )
        if pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8):
            # OA tensors are stripped before the inner support check, which
            # only rejects them when they are still present. Reject here so a
            # non-default SwiGLU is not silently launched as the default.
            if isinstance(activation, SwiGLU) and activation != SwiGLU():
                raise NotImplementedError(
                    f"{type(self).__name__} cannot represent non-default "
                    "SwiGLU scalars for DeepSeekFp8×DeepSeekFp8."
                )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from flashinfer.utils import device_support_pdl

        self.config = config
        self.device = device
        self._module: Any = None

        routing = config.routing
        experts = config.experts
        execution = config.execution
        self._pair = config.quant.pair
        self._num_local_experts = experts.local_num_experts or routing.num_experts
        self._num_weight_rows = self._num_local_experts
        self._local_expert_offset = experts.local_expert_offset
        self._intermediate_size = experts.intermediate_size
        self._activation_type = int(config.activation.type)
        self._tune_max_num_tokens = execution.tune_max_num_tokens
        self._per_token = bool(config.quant.per_token_scale)

        enable_pdl = execution.enable_pdl
        if enable_pdl is None:
            enable_pdl = device_support_pdl(device)
        self._enable_pdl = enable_pdl
        self._inner: Any = None

    def _cache_key_extras(self) -> tuple:
        # PDL changes the compiled GEMMs (use_pdl, skip_early_exit_pdl) and the
        # launch overlap the tactics are timed under, so PDL-on and PDL-off
        # layers are tuned separately.
        extras = super()._cache_key_extras() + (bool(self._enable_pdl),)
        if self._is_rubin_nvfp4():
            extras += (self.config.finalize.use_fused_finalize,)
        return (*extras, get_compute_capability(self.device))

    def legacy_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        """Older Blackwell entries used the base MoE key without architecture or layout."""
        if get_compute_capability(self.device) in ((10, 0), (10, 3)):
            return (super()._cache_key_extras(),)
        return ()

    def validate_cached_tactic(self, inputs, tactic) -> bool:
        """Check launch compatibility, including tactics outside today's tuning shortlist."""
        from .shared.inputs import MoeRunnerInputs

        state = self.launch_state_for(inputs)
        if not isinstance(state, _TrtllmLaunchState) or self._inner is None:
            return False
        try:
            self._inner._check_tactic_geometry(
                tactic, MoeRunnerInputs.from_list(inputs), state.static_kwargs
            )
        except (TypeError, ValueError, IndexError):
            return False
        return True

    def validate_tactic(self, inputs, tactic) -> bool:
        state = self.launch_state_for(inputs)
        if isinstance(state, _TrtllmLaunchState) and self._expert_bias_key(
            state.static_kwargs
        ):
            return self.validate_cached_tactic(inputs, tactic)
        return True

    def _expert_bias_key(self, options: Mapping[str, Any]) -> tuple:
        fc1 = options.get("gemm1_bias") is not None
        fc2 = options.get("gemm2_bias") is not None
        if (fc1 or fc2) and self._is_rubin_nvfp4():
            return ("expert_bias", fc1, fc2)
        return ()

    def _effective_fused_finalize(self, **overrides) -> bool:
        """Resolve the call mode before packing with the execution predicate."""
        if not self._is_rubin_nvfp4():
            return False
        from flashinfer.prims_ts.moe.epilogue_policy import fused_finalize_requested

        options = dict(
            use_fused_finalize=self.config.finalize.use_fused_finalize,
            do_finalize=self.config.finalize.do_finalize,
        )
        options.update(overrides)
        return fused_finalize_requested(self._inner or self, options)

    def _input_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        if self._pair != (QuantFormat.NVFP4, QuantFormat.NVFP4):
            return ()
        state = self.launch_state_for(inputs)
        options = state.static_kwargs if isinstance(state, _TrtllmLaunchState) else {}
        extras: tuple = ("weight_layout", options["weight_layout"]) if options else ()
        if self._is_rubin_nvfp4():
            extras += (
                "effective_fused_finalize",
                self._effective_fused_finalize(**options),
            ) + self._expert_bias_key(options)
        return extras

    def _is_rubin_nvfp4(self) -> bool:
        return self._pair == (
            QuantFormat.NVFP4,
            QuantFormat.NVFP4,
        ) and get_compute_capability(self.device) == (10, 7)

    def _weight_layout(self, view: dict) -> int:
        from flashinfer.tllm_enums import WeightLayout

        if self._pair == (QuantFormat.BF16, QuantFormat.BF16):
            return int(WeightLayout.BlockMajorK)
        # FP4 weights are MajorK [experts, Mn, K_bytes] or BlockMajorK
        # [experts, K_bytes / block, Mn, block]; the rank tells them apart.
        if (
            self._pair[0] in (QuantFormat.NVFP4, QuantFormat.MXFP4)
            and view["gemm1_weights"].dim() == 4
        ):
            return int(WeightLayout.BlockMajorK)
        return int(WeightLayout.MajorK)

    def _validate_fp4_tensors(self, act, view, hidden_size):
        if self._is_rubin_nvfp4():
            if view["gemm1_weights"].dim() != view["gemm2_weights"].dim():
                raise ValueError(
                    "gemm1_weights and gemm2_weights must use the same layout."
                )
            for name, k in (
                ("gemm1_weights", hidden_size),
                ("gemm2_weights", self._intermediate_size),
            ):
                weight = view[name]
                if weight.dim() == 4 and (
                    k % 256 or weight.size(-1) != 128 or not weight.is_contiguous()
                ):
                    raise ValueError(
                        f"{name} must have contiguous BlockMajorK storage with "
                        "128-byte K blocks and K divisible by 256."
                    )
        return super()._validate_fp4_tensors(act, view, hidden_size)

    def _ensure_inner(self, hidden_size: int, weight_layout: int) -> None:
        self._require_built()
        if self._inner is not None:
            return
        # Inner runners live under flashinfer.prims_ts; import only after
        # check_support confirmed the DSL, so ``import flashinfer`` stays lazy.
        from flashinfer.prims_ts.moe.runner import (
            PrimsTsBf16MoERunner,
            PrimsTsFp8BlockScaleMoERunner,
            PrimsTsFp8PerTensorMoERunner,
            PrimsTsMxfp4Bf16MoERunner,
            PrimsTsMxfp4Mxfp8MoERunner,
            PrimsTsNvfp4MoERunner,
        )
        from flashinfer.tllm_enums import Fp8QuantizationType

        moe_op = self._module.moe_op
        common = dict(
            moe_op=moe_op,
            top_k=self.config.routing.top_k,
            num_local_experts=self._num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=self._intermediate_size,
            activation_type=self._activation_type,
            use_shuffled_weight=True,
            weight_layout=weight_layout,
            num_experts=self.config.routing.num_experts,
        )
        pair = self._pair
        if pair == (QuantFormat.BF16, QuantFormat.BF16):
            self._inner = PrimsTsBf16MoERunner(**common)
        elif pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            self._inner = PrimsTsNvfp4MoERunner(
                **common,
                use_per_token_scaling=self._per_token,
                use_fused_finalize=self.config.finalize.use_fused_finalize,
            )
        elif pair == (QuantFormat.MXFP4, QuantFormat.MXFP8):
            self._inner = PrimsTsMxfp4Mxfp8MoERunner(**common)
        elif pair == (QuantFormat.MXFP4, QuantFormat.BF16):
            self._inner = PrimsTsMxfp4Bf16MoERunner(**common)
        elif pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor):
            self._inner = PrimsTsFp8PerTensorMoERunner(**common)
        elif pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8):
            self._inner = PrimsTsFp8BlockScaleMoERunner(
                **common,
                fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8,
            )
        elif pair == (QuantFormat.MXFP8, QuantFormat.MXFP8):
            self._inner = PrimsTsFp8BlockScaleMoERunner(
                **common,
                fp8_quantization_type=Fp8QuantizationType.MxFp8,
            )
        else:
            raise NotImplementedError(
                f"{type(self).__name__} has no inner runner for "
                f"{pair[0].name}×{pair[1].name}."
            )

    def get_valid_tactics(  # type: ignore[override]
        self, inputs: List[torch.Tensor], profile: Any
    ) -> List[Any]:
        self._require_built()
        # Profiling inputs retain the candidate's immutable launch state, even
        # if another forward has updated the inner runner since preparation.
        self._sync_inner_static_extras(getattr(inputs, "launch_state", None))
        return self._inner.get_valid_tactics(inputs, profile)

    def _sync_inner_static_extras(self, launch_state: Any) -> None:
        # The inner enumerates tactics from view-derived flags (bias / OA
        # presence) it keeps as static extras, so they must be set from the
        # launch state of the call being tuned or launched, never from a
        # previous pack.
        if isinstance(launch_state, _TrtllmLaunchState) and self._inner is not None:
            from flashinfer.tllm_enums import WeightLayout

            self._inner.set_cache_key_static_extras(**launch_state.static_kwargs)
            # The weight layout follows the view, so the tactics are enumerated
            # and launched for the weights of this call.
            self._inner.weight_layout = WeightLayout(
                launch_state.static_kwargs["weight_layout"]
            )

    def _bind_tuning_config(
        self, tuning_config: TuningConfig, launch_state: _TrtllmLaunchState
    ) -> TuningConfig:
        # The autotuner calls get_valid_tactics(tensors, profile) with no
        # launch kwargs, but runs inputs_pre_hook first; retain this pack's
        # static extras on the synthesized inputs through the cache write.
        inner, inner_hook = self._inner, tuning_config.inputs_pre_hook

        def _bind_static_extras(tensors: List[torch.Tensor]) -> List[torch.Tensor]:
            inner.set_cache_key_static_extras(**launch_state.static_kwargs)
            tensors = inner_hook(tensors) if inner_hook is not None else tensors
            return _TrtllmPackedInputs(
                tensors, tuning_config=tuning_config, launch_state=launch_state
            )

        return dataclasses.replace(tuning_config, inputs_pre_hook=_bind_static_extras)

    def precompile_tactics(
        self,
        inputs: List[torch.Tensor],
        tactics: List[Any],
        profile: Any,
        **kwargs: Any,
    ) -> bool:
        """Compile the GEMMs of every tactic before the autotuner profiles them."""
        self._require_built()
        launch_state = kwargs.pop("launch_state", None)
        if launch_state is None:
            launch_state = getattr(inputs, "launch_state", None)
        if not isinstance(launch_state, _TrtllmLaunchState) or self._inner is None:
            return False
        self._sync_inner_static_extras(launch_state)
        return self._inner.precompile_tactics(
            inputs, tactics, profile, **launch_state.static_kwargs
        )

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | List[torch.Tensor]:
        self._require_built()
        launch_state = kwargs.pop("launch_state", None)
        if launch_state is None:
            launch_state = getattr(inputs, "launch_state", None)
        self._sync_inner_static_extras(launch_state)
        return self._forward_inner(inputs, tactic, do_preparation, launch_state)

    def _gemm1_oa_launch_kwargs(self, view: dict) -> dict[str, Any]:
        # Prims-TS OA (alpha/beta/clamp) is SwiGLU/SiTU only, and DeepSeek
        # block-scale rejects OA entirely. TRT-LLM FP4 prepare inserts
        # gemm1_alpha=ones for every gated activation, including GeGLU;
        # forwarding that placeholder fails support.
        if self.config.quant.pair == (
            QuantFormat.DeepSeekFp8,
            QuantFormat.DeepSeekFp8,
        ):
            return {
                "gemm1_alpha": None,
                "gemm1_beta": None,
                "gemm1_clamp_limit": None,
            }
        if isinstance(self.config.activation, (SwiGLU, SiTU)):
            return {
                "gemm1_alpha": view.get("gemm1_alpha"),
                "gemm1_beta": view.get("gemm1_beta"),
                "gemm1_clamp_limit": view.get("gemm1_clamp_limit"),
            }
        return {
            "gemm1_alpha": None,
            "gemm1_beta": None,
            "gemm1_clamp_limit": None,
        }

    def _pack_routing(
        self, act: MoEActivationPack
    ) -> tuple[Any, Any, torch.Tensor, torch.Tensor]:
        """Allocate the same 2-D routing buffers as ``TrtllmBf16RoutedRunner``.

        Inner ``_staged_routing_io`` rewrites Packed/FromLogits placeholders
        to the 1-D empties the staged C++ launcher infers mode from.
        """
        from .core import RoutingInputMode

        routing = self.config.routing
        num_tokens = act.hidden_states_q.shape[0]
        hidden = act.hidden_states_q
        mode = act.routing_input_mode
        if mode == RoutingInputMode.FromLogits:
            _validate_logits_inputs(
                act, num_tokens, routing.num_experts, type(self).__name__
            )
            pair = self.config.quant.pair
            if (
                pair
                in (
                    (QuantFormat.MXFP4, QuantFormat.MXFP8),
                    (QuantFormat.MXFP4, QuantFormat.BF16),
                )
                and act.routing_logits.dtype != torch.bfloat16
            ):
                raise TypeError(
                    f"{pair[0].name}×{pair[1].name} FromLogits requires "
                    f"bfloat16 routing_logits, got {act.routing_logits.dtype}."
                )
            topk_ids = hidden.new_empty((num_tokens, routing.top_k), dtype=torch.int32)
            expert_weights = hidden.new_empty(
                (num_tokens, routing.top_k), dtype=torch.bfloat16
            )
            return act.routing_logits, act.routing_bias, topk_ids, expert_weights
        if mode == RoutingInputMode.PackedPrecomputed:
            _validate_prerouted_inputs(
                act, num_tokens, routing.top_k, type(self).__name__
            )
            topk_ids = _pack_prerouted_topk_ids(act)
            expert_weights = act.topk_weights.new_empty(
                (num_tokens, routing.top_k), dtype=torch.bfloat16
            )
            return None, None, topk_ids, expert_weights
        if mode == RoutingInputMode.UnpackedPrecomputed:
            _validate_prerouted_inputs(
                act,
                num_tokens,
                routing.top_k,
                type(self).__name__,
                allowed_weights_dtypes=(torch.bfloat16, torch.float32),
                require_contiguous=True,
            )
            return None, None, act.topk_ids, act.topk_weights
        raise NotImplementedError(
            f"{type(self).__name__} does not support "
            f"routing_input_mode={mode!r} "
            "(only FromLogits, PackedPrecomputed, and "
            "UnpackedPrecomputed are wired)."
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)

        from flashinfer.tllm_enums import RoutingMethodType
        from flashinfer.prims_ts.moe.support import (
            is_prims_ts_bf16_supported,
            is_prims_ts_fp8_block_scale_supported,
            is_prims_ts_fp8_per_tensor_supported,
            is_prims_ts_mxfp4_bf16_supported,
            is_prims_ts_mxfp4_mxfp8_supported,
            is_prims_ts_nvfp4_supported,
        )
        from .core import MoeRunnerInputs

        routing = self.config.routing
        pair = self._pair
        # The Llama4 routing-scales-on-input kernel reads the logits, so the
        # precomputed modes have nothing to feed it.
        if (
            pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor)
            and routing.method is RoutingMethodType.Llama4
            and act.routing_input_mode is not RoutingInputMode.FromLogits
        ):
            raise NotImplementedError(
                f"{type(self).__name__} supports Llama4 routing only with "
                f"routing_input_mode=FromLogits, got {act.routing_input_mode!r}."
            )

        v = weights.get_view(self.backend_key)
        _validate_prepared_activation_params(
            v, self.config.activation, type(self).__name__
        )
        num_tokens = act.hidden_states_q.shape[0]
        is_nvfp4 = pair == (QuantFormat.NVFP4, QuantFormat.NVFP4)
        is_fp4 = pair[0] in (QuantFormat.NVFP4, QuantFormat.MXFP4)
        is_fp8_block = pair in (
            (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
            (QuantFormat.MXFP8, QuantFormat.MXFP8),
        )
        is_fp8_per_tensor = pair == (
            QuantFormat.FP8PerTensor,
            QuantFormat.FP8PerTensor,
        )
        hidden_size = (
            act.hidden_states_q.shape[1] * 2
            if is_nvfp4
            else act.hidden_states_q.shape[1]
        )

        per_token_scale = None
        if is_fp4:
            # MXFP4xMXFP8 keeps the compact TRT-LLM UE8M0 row here;
            # PrimsTsMxfp4Mxfp8MoERunner pads it to the GEMM's row stride.
            hidden_states_scale = self._validate_fp4_tensors(act, v, hidden_size)
            if is_nvfp4:
                if self._per_token and act.per_token_scale is None:
                    raise RuntimeError(
                        "Per-token NVFP4 scale is configured but no activation "
                        "scale is given."
                    )
                per_token_scale = act.per_token_scale
        elif is_fp8_block:
            # Same fields as TrtllmFp8BlockRunner; the validator is not on the
            # shared base, so the cast is only for the type checker.
            hidden_states_scale = TrtllmFp8BlockRunner._validate_fp8_tensors(
                cast(TrtllmFp8BlockRunner, self), act, v, hidden_size
            )
        elif is_fp8_per_tensor:
            TrtllmFp8PerTensorRunner._validate_tensors(
                cast(TrtllmFp8PerTensorRunner, self), act, v, hidden_size
            )
            hidden_states_scale = None
        else:
            _validate_optional_gemm1_activation_params(
                v,
                self._num_local_experts,
                act.hidden_states_q.device,
                type(self).__name__,
            )
            if act.hidden_states_q.dtype != torch.bfloat16:
                raise TypeError(
                    "Prims-TS BF16 hidden_states_q must be bfloat16, got "
                    f"{act.hidden_states_q.dtype}."
                )
            hidden_states_scale = None

        routing_logits, routing_bias, topk_ids, expert_weights = self._pack_routing(act)

        output = act.output if self.config.finalize.do_finalize else None
        if output is None:
            output = act.hidden_states_q.new_empty(
                (
                    num_tokens,
                    hidden_size if self.config.finalize.do_finalize else 0,
                ),
                dtype=torch.bfloat16,
            )
        elif (
            output.dtype != torch.bfloat16
            or tuple(output.shape) != (num_tokens, hidden_size)
            or not output.is_contiguous()
            or output.device != act.hidden_states_q.device
            # The finalize kernels store 16-byte vectors.
            or output.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"{type(self).__name__} output must be a contiguous, 16-byte "
                f"aligned bfloat16 [{num_tokens}, {hidden_size}] tensor on "
                f"{act.hidden_states_q.device}, got {output.dtype} "
                f"{tuple(output.shape)} on {output.device} at "
                f"{output.data_ptr():#x}."
            )
        moe_inputs = MoeRunnerInputs(
            output=output,
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            expert_weights=expert_weights,
            hidden_states=act.hidden_states_q,
            hidden_states_scale=hidden_states_scale,
            gemm1_lora_delta=None,
            per_token_scale=per_token_scale,
        )

        static_kwargs = dict(
            routing_input_mode=act.routing_input_mode,
            routing_bias=routing_bias,
            gemm1_weights=v["gemm1_weights"],
            gemm2_weights=v["gemm2_weights"],
            gemm1_bias=v.get("gemm1_bias"),
            gemm2_bias=v.get("gemm2_bias"),
            **self._gemm1_oa_launch_kwargs(v),
            num_experts=routing.num_experts,
            num_fused_shared_experts=0,
            n_group=routing.n_group,
            topk_group=routing.topk_group,
            local_expert_offset=self._local_expert_offset,
            local_num_experts=self._num_local_experts,
            routed_scaling_factor=routing.routed_scaling_factor,
            routing_method_type=int(routing.method),
            use_shuffled_weight=True,
            weight_layout=self._weight_layout(v),
            do_finalize=self.config.finalize.do_finalize,
            zero_rows_without_local_expert=act.zero_rows_without_local_expert,
            enable_pdl=self._enable_pdl,
            activation_type=self._activation_type,
            norm_topk_prob=True,
            routing_replay_out=None,
        )
        if is_fp4:
            static_kwargs.update(
                gemm1_weights_scale=v.get("gemm1_weights_scale"),
                gemm2_weights_scale=v.get("gemm2_weights_scale"),
                output1_scale_scalar=v.get("output1_scale_scalar"),
                output1_scale_gate_scalar=v.get("output1_scale_gate_scalar"),
                output2_scale_scalar=v.get("output2_scale_scalar"),
            )
        elif is_fp8_block:
            static_kwargs.update(
                gemm1_weights_scale=v["gemm1_weights_scale"],
                gemm2_weights_scale=v["gemm2_weights_scale"],
            )
        elif is_fp8_per_tensor:
            from flashinfer.tllm_enums import RoutingMethodType

            static_kwargs.update(
                output1_scale_scalar=v["output1_scales_scalar"],
                output1_scale_gate_scalar=v["output1_scales_gate_scalar"],
                output2_scale_scalar=v["output2_scales_scalar"],
                use_routing_scales_on_input=(
                    routing.method is RoutingMethodType.Llama4
                ),
            )

        self._ensure_inner(hidden_size, static_kwargs["weight_layout"])
        if is_nvfp4:
            support_fn = is_prims_ts_nvfp4_supported
        elif pair == (QuantFormat.MXFP4, QuantFormat.MXFP8):
            support_fn = is_prims_ts_mxfp4_mxfp8_supported
        elif pair == (QuantFormat.MXFP4, QuantFormat.BF16):
            support_fn = is_prims_ts_mxfp4_bf16_supported
        elif is_fp8_block:
            support_fn = is_prims_ts_fp8_block_scale_supported
        elif is_fp8_per_tensor:
            support_fn = is_prims_ts_fp8_per_tensor_supported
        else:
            support_fn = is_prims_ts_bf16_supported
        ok, reason = support_fn(self._inner, moe_inputs, [-1, -1], **static_kwargs)
        if not ok:
            raise RuntimeError(f"Config not supported by Prims-TS kernel ({reason})")

        tuning_kwargs: dict[str, Any] = dict(
            tune_max_num_tokens=self._tune_max_num_tokens,
            routing_input_mode=act.routing_input_mode,
            use_cuda_graph=True,
            use_cold_l2_cache=True,
        )
        if is_nvfp4:
            from ..tllm_enums import SfLayout

            tuning_kwargs["act_sf_layout"] = SfLayout.layout_linear
        tuning_config = self._inner._make_tuning_config(moe_inputs, **tuning_kwargs)
        launch_state = _TrtllmLaunchState(static_kwargs)
        tuning_config = self._bind_tuning_config(tuning_config, launch_state)
        return _TrtllmPackedInputs(
            moe_inputs.to_list(),
            tuning_config=tuning_config,
            launch_state=launch_state,
        )


# ---------------------------------------------------------------------------
# TRTLLM MxInt4 runner — BF16 activations, packed INT4 BlockMajorK weights
# ---------------------------------------------------------------------------


class TrtllmMxInt4RoutedRunner(_TrtllmRunnerBase):
    """MxInt4 adapter over the canonical TRTLLM MoE runner."""

    backend_key = "trtllm_mxint4_routed"
    supported_routing_modes = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.FromLogits,
    )
    supported_quant_variants = ((QuantFormat.MXINT4, QuantFormat.BF16),)
    supported_activation_classes = (SwiGLU,)

    def _check_support(self) -> None:
        super()._check_support()
        from ..utils import get_compute_capability
        from .api import TrtllmMxInt4Config

        major, minor = get_compute_capability(self.device)
        arch = major * 10 + minor
        if not TrtllmMxInt4Config.supported(arch):
            raise NotImplementedError(
                f"{type(self).__name__} is enabled only on supported "
                f"SM100/SM103/SM107 targets, got sm{arch}."
            )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        from ..tllm_enums import DtypeTrtllmGen, Fp8QuantizationType
        from ..utils import device_support_pdl

        self.config = config
        self.device = device
        self._module: Any = None

        routing = config.routing
        experts = config.experts
        execution = config.execution
        self._num_local_experts = experts.local_num_experts or routing.num_experts
        self._local_expert_offset = experts.local_expert_offset
        self._intermediate_size = experts.intermediate_size
        self._activation_type = int(config.activation.type)
        self._tune_max_num_tokens = execution.tune_max_num_tokens

        self._dtype_act = DtypeTrtllmGen.Bfloat16
        self._dtype_weights = DtypeTrtllmGen.MxInt4
        self._fp8_quantization_type = Fp8QuantizationType.NoneFp8

        enable_pdl = execution.enable_pdl
        if enable_pdl is None:
            enable_pdl = device_support_pdl(device)
        self._enable_pdl = enable_pdl

        self._inner: Any = None

    def _ensure_inner(self, hidden_size: int) -> None:
        self._require_built()
        if self._inner is not None:
            return
        from ..tllm_enums import WeightLayout

        self._inner = self._module.MoERunner(
            self._module.moe_op,
            top_k=self.config.routing.top_k,
            num_local_experts=self._num_local_experts,
            dtype_act=self._dtype_act,
            dtype_weights=self._dtype_weights,
            fp8_quantization_type=self._fp8_quantization_type,
            hidden_size=hidden_size,
            intermediate_size=self._intermediate_size,
            activation_type=self._activation_type,
            use_shuffled_weight=True,
            weight_layout=int(WeightLayout.BlockMajorK),
            use_per_token_scaling=False,
            num_experts=self.config.routing.num_experts,
        )

    def get_valid_tactics(  # type: ignore[override]
        self, inputs: List[torch.Tensor], profile: Any
    ) -> List[Any]:
        self._require_built()
        return self._inner.get_valid_tactics(inputs, profile)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | List[torch.Tensor]:
        self._require_built()
        return self._forward_inner(
            inputs, tactic, do_preparation, kwargs.pop("launch_state", None)
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        from .core import MoeRunnerInputs

        view = weights.get_view(self.backend_key)
        _validate_prepared_activation_params(
            view, self.config.activation, type(self).__name__
        )
        routing = self.config.routing
        hidden_states = act.hidden_states_q
        if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2:
            raise ValueError(f"{type(self).__name__}: hidden_states_q must be 2D BF16.")
        if not hidden_states.is_contiguous():
            raise ValueError(
                f"{type(self).__name__}: hidden_states_q must be contiguous."
            )
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__}: hidden_states_scale must be None."
            )
        num_tokens, hidden_size = hidden_states.shape
        if hidden_size % 256 != 0 or self._intermediate_size % 256 != 0:
            raise ValueError(
                f"{type(self).__name__}: hidden_size and intermediate_size "
                "must be divisible by 256."
            )
        routing_input_mode = act.routing_input_mode
        if routing_input_mode == RoutingInputMode.FromLogits:
            _validate_logits_inputs(
                act, num_tokens, routing.num_experts, type(self).__name__
            )
            routing_logits = act.routing_logits
            routing_bias = act.routing_bias
            # MxInt4 infers routing mode from these placeholders rather than
            # receiving RoutingInputMode explicitly. Non-empty tensors select
            # precomputed routing and would suppress routing_logits.
            topk_ids = hidden_states.new_empty((0,), dtype=torch.int32)
            expert_weights = hidden_states.new_empty((0,), dtype=torch.bfloat16)
        elif routing_input_mode == RoutingInputMode.PackedPrecomputed:
            _validate_prerouted_inputs(
                act, num_tokens, routing.top_k, type(self).__name__
            )
            routing_logits = None
            routing_bias = None
            topk_ids = _pack_prerouted_topk_ids(act)
            expert_weights = act.topk_weights.new_empty(
                (num_tokens, routing.top_k), dtype=torch.bfloat16
            )
        else:
            raise NotImplementedError(
                f"{type(self).__name__} supports only FromLogits and "
                "PackedPrecomputed routing."
            )

        required = (
            "gemm1_weights",
            "gemm1_weights_scale",
            "gemm2_weights",
            "gemm2_weights_scale",
        )
        missing = [key for key in required if key not in view]
        if missing:
            raise KeyError(f"{self.backend_key} weight view is missing {missing}.")
        for key in required:
            tensor = view[key]
            if tensor.device != hidden_states.device:
                raise ValueError(
                    f"{type(self).__name__}: {key} is on {tensor.device}, "
                    f"expected {hidden_states.device}."
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{type(self).__name__}: {key} must be contiguous.")
        if (
            view["gemm1_weights"].dtype != torch.uint8
            or view["gemm2_weights"].dtype != torch.uint8
        ):
            raise TypeError("MxInt4 packed weights must be uint8.")
        if (
            view["gemm1_weights_scale"].dtype != torch.bfloat16
            or view["gemm2_weights_scale"].dtype != torch.bfloat16
        ):
            raise TypeError("MxInt4 weight scales must be bfloat16.")
        expected_shapes = {
            "gemm1_weights": (
                self._num_local_experts,
                hidden_size // 256,
                2 * self._intermediate_size,
                128,
            ),
            "gemm1_weights_scale": (
                self._num_local_experts,
                2 * self._intermediate_size * hidden_size // 32,
            ),
            "gemm2_weights": (
                self._num_local_experts,
                self._intermediate_size // 256,
                hidden_size,
                128,
            ),
            "gemm2_weights_scale": (
                self._num_local_experts,
                hidden_size * self._intermediate_size // 32,
            ),
        }
        for key, expected in expected_shapes.items():
            if tuple(view[key].shape) != expected:
                raise ValueError(
                    f"{type(self).__name__}: {key} shape "
                    f"{tuple(view[key].shape)} != expected {expected}."
                )
        _validate_optional_gemm1_activation_params(
            view,
            self._num_local_experts,
            hidden_states.device,
            type(self).__name__,
        )

        output = hidden_states.new_empty(
            (
                num_tokens,
                hidden_size if self.config.finalize.do_finalize else 0,
            )
        )
        moe_inputs = MoeRunnerInputs(
            output=output,
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            expert_weights=expert_weights,
            hidden_states=hidden_states,
            hidden_states_scale=None,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )

        static_kwargs = dict(
            routing_bias=routing_bias,
            gemm1_weights=view["gemm1_weights"],
            gemm1_weights_scale=view["gemm1_weights_scale"],
            gemm1_alpha=view.get("gemm1_alpha"),
            gemm1_beta=view.get("gemm1_beta"),
            gemm1_clamp_limit=view.get("gemm1_clamp_limit"),
            gemm2_weights=view["gemm2_weights"],
            gemm2_weights_scale=view["gemm2_weights_scale"],
            num_experts=routing.num_experts,
            n_group=routing.n_group,
            topk_group=routing.topk_group,
            local_expert_offset=self._local_expert_offset,
            routed_scaling_factor=routing.routed_scaling_factor,
            routing_method_type=int(routing.method),
            do_finalize=self.config.finalize.do_finalize,
            enable_pdl=self._enable_pdl,
            norm_topk_prob=True,
        )

        self._ensure_inner(hidden_size)
        tuning_config = self._inner._make_tuning_config(
            moe_inputs,
            tune_max_num_tokens=self._tune_max_num_tokens,
            routing_input_mode=routing_input_mode,
            use_cuda_graph=True,
            use_cold_l2_cache=True,
        )
        return _TrtllmPackedInputs(
            moe_inputs.to_list(),
            tuning_config=tuning_config,
            launch_state=_TrtllmLaunchState(static_kwargs),
        )


# ---------------------------------------------------------------------------
# SM80 NVFP4/MXFP4 runners - packed W4A16 weights over w4a16_moe_sm80
# ---------------------------------------------------------------------------


class SM80Nvfp4Bf16Runner(MoERunner):
    """SM80 W4A16 over the view of :class:`SM80Nvfp4Bf16Config`.

    Takes the activations of every NVFP4 x BF16 runner: the typed values, overridden per expert
    by the view's ``gemm1_alpha``, ``gemm1_beta`` and ``gemm1_clamp_limit``, in output units.
    Tactics are ``W4A16_SM80_TACTICS``; -1 runs row tile 64.
    """

    backend_key = "sm80_nvfp4_bf16"
    # One packed-weight view serves W4A16 and W4A4.
    weight_view_aliases: ClassVar[tuple[str, ...]] = ("sm80_nvfp4",)
    weight_view_keys: ClassVar[tuple[str, ...]] = (backend_key, *weight_view_aliases)
    # Pre-routed ids and weights either way, as FrostLowLatencyRunner's
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
    )
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.NVFP4, QuantFormat.BF16),
    )
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    # A contiguous expert block, as B12xW4A16Runner's: the kernels skip the
    # other ranks' ids, so each rank returns its partial sum.
    supports_expert_parallelism = True
    _finalize_only: ClassVar[bool] = True

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._typed: dict[int, torch.Tensor] = {}

    def _check_support(self) -> None:
        super()._check_support()
        major, minor = get_compute_capability(self.device)
        if major * 10 + minor not in _SM80_NVFP4_ARCHS:
            raise RuntimeError(f"{type(self).__name__} requires SM8x.")
        if self._finalize_only and not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )

    def _build(self) -> None:
        from .w4a16_moe_sm80 import _w4a16_moe_sm80, _w4a16_moe_sm80_module

        _w4a16_moe_sm80_module()
        self._run: Callable[..., Any] = _w4a16_moe_sm80
        # The typed values TRT-LLM's parameter tensors cannot default to, as [1]
        act = self.config.activation
        typed = {0: act.m, 2: act.limit} if isinstance(act, PowLU) else {}
        if isinstance(act, SiTU) and act.linear_scale is None:
            typed = {1: float("inf")}
        self._typed = {
            i: torch.full((1,), v, dtype=torch.float32, device=self.device)
            for i, v in typed.items()
            if v is not None
        }
        # NVFP4 x NVFP4's input scale when none is given or per token
        self._unit_scale = torch.ones(1, dtype=torch.float32, device=self.device)
        # Written before a call on any stream reads them
        torch.cuda.current_stream(self.device).synchronize()

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        from .w4a16_moe_sm80 import _W4A16_SM80_PER_TOKEN_TACTICS

        self._require_built()
        per_token = len(inputs) > 12 and inputs[12] is not None
        return list(_W4A16_SM80_PER_TOKEN_TACTICS if per_token else W4A16_SM80_TACTICS)

    def tuning_config_for(self, inputs: List[torch.Tensor]) -> TuningConfig:
        from .w4a16_moe_sm80 import _w4a16_moe_sm80_tuning

        return _w4a16_moe_sm80_tuning(
            self.config.routing.num_experts,
            inputs[0].shape[0],
            self.config.execution.tune_max_num_tokens,
            inputs,
        )

    def _packed_weight_view(
        self, weights: MoEWeightPack, hidden_size: int
    ) -> dict[str, torch.Tensor]:
        key = next(
            (k for k in self.weight_view_keys if k in weights.native_views),
            self.backend_key,
        )
        view = weights.get_view(key)
        experts = self.config.experts
        rows = experts.local_num_experts or self.config.routing.num_experts
        rows += experts.num_fused_shared_experts
        inter = experts.intermediate_size
        gated = self.config.activation.is_gated
        # Packed weights of other sizes may take as many bytes, and gated packed weights reorder
        # FC1's rows: the view must name what it was prepared for, as prepare_weights does
        for name, want in (
            ("hidden_size", hidden_size),
            ("intermediate_size", inter),
            ("gated", gated),
        ):
            if view.get(name) != want:
                raise ValueError(
                    f"{self.backend_key}: the view's packed weights are for {name}="
                    f"{view.get(name)}, the layer's is {want}; prepare the view "
                    f"with the backend config's prepare_weights."
                )
        # A gated MXFP4 expert may scale its halves apart: [rows, 2], up then gate. Only MXFP4
        # weights come with block scales beyond 30 binades (wide), as NVFP4 ones never do.
        mxfp4 = self.config.quant.weight is QuantFormat.MXFP4
        halves = gated and mxfp4
        w1 = view.get("w1")
        wide = (
            mxfp4
            and w1 is not None
            and _sm80_wide_scales(w1, inter * (1 + gated), hidden_size, gated)
        )
        bytes1 = _w4a16_sm80_geometry(inter * (1 + gated), hidden_size, gated, wide)[3]
        bytes2 = _w4a16_sm80_geometry(hidden_size, inter, False, wide)[3]
        expected = {
            "w1": (((rows, bytes1),), torch.uint8),
            "w1_global_scale": (((rows,), (rows, 2))[: 1 + halves], torch.float32),
            "w2": (((rows, bytes2),), torch.uint8),
            "w2_global_scale": (((rows,),), torch.float32),
        }
        for name, (shapes, dtype) in expected.items():
            t = view.get(name)
            if (
                t is None
                or (t.dtype, t.device) != (dtype, self.device)
                or tuple(t.shape) not in shapes
                or not t.is_contiguous()
            ):
                got = "nothing" if t is None else f"{t.dtype} {tuple(t.shape)}"
                raise ValueError(
                    f"{self.backend_key}: {name} must be contiguous {dtype} "
                    f"{' or '.join(map(str, shapes))} on {self.device}, got {got}."
                )
        return view

    def _scales(self, view: dict[str, torch.Tensor]) -> List[torch.Tensor]:
        """GEMM1 and GEMM2 alphas, then the input global scales for W4A4."""
        return [view["w1_global_scale"], view["w2_global_scale"]]

    def _act_params(self, view: dict[str, torch.Tensor]) -> List[Any]:
        """GEMM1's activation parameter tensors (alpha, beta, limit): the view's, else the typed."""
        act, name = self.config.activation, type(self).__name__
        keys = ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")
        params = [view.get(k) for k in keys]
        # The parameters the activation reads, a bit each: none dropped silently
        reads = {
            SwiGLU: 7,
            SiTU: 7,
            SwiGLUStep: 4,
            PowLU: 5,
            GeGLU: 3,
            GeGLUTanh: 3,
        }.get(type(act), 0)
        stray = [
            k
            for i, k in enumerate(keys)
            if params[i] is not None and not reads >> i & 1
        ]
        if stray:
            raise ValueError(f"{name}: {type(act).__name__} does not read {stray}.")
        return [self._typed.get(i) if p is None else p for i, p in enumerate(params)]

    def _typed_scalars(self) -> tuple[float, float, float]:
        """GEMM1's activation scalars (alpha, beta, limit; inf: none) of the typed value."""
        act, inf = self.config.activation, float("inf")
        if isinstance(act, SwiGLU):
            return act.alpha, act.beta, act.limit
        if isinstance(act, SwiGLUStep):
            return 1.0, 0.0, act.limit
        if isinstance(act, SiTU):
            linear, clamp = act.linear_scale, act.clamp_limit
            return (
                act.gate_scale,
                inf if linear is None else linear,
                inf if clamp is None else clamp,
            )
        if isinstance(act, PowLU):
            return act.m, 0.0, inf if act.limit is None else act.limit
        return 1.0, 0.0, inf

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        x = act.hidden_states_q
        if x.ndim != 2 or x.dtype is not torch.bfloat16 or not x.is_contiguous():
            raise TypeError(
                f"{type(self).__name__} requires contiguous 2D BF16 hidden states."
            )
        if x.device != self.device:
            raise ValueError(
                f"{type(self).__name__} requires hidden states on {self.device}."
            )
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} requires hidden_states_scale to be None."
            )
        unpacked = act.routing_input_mode is RoutingInputMode.UnpackedPrecomputed
        _validate_prerouted_inputs(
            act,
            x.shape[0],
            self.config.routing.top_k,
            type(self).__name__,  # the launcher takes BF16 weights with BF16 x
            allowed_weights_dtypes=(torch.bfloat16, torch.float32)
            if unpacked
            else (torch.float32,),
            require_contiguous=True,
        )
        view = self._packed_weight_view(weights, x.shape[1])
        alpha1, alpha2 = self._scales(view)
        ids, offset = act.topk_ids, self.config.experts.local_expert_offset
        ids = ids - offset if offset else ids
        inputs = [x, ids, act.topk_weights, view["w1"], alpha1, view["w2"]]
        # _w4a16_moe_sm80's slots, then the activation parameters
        inputs += [alpha2, x.new_empty(x.shape), *[None] * 5]
        return inputs + self._act_params(view)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> Any:
        self._require_built()
        if tactic != -1 and tuple(tactic) not in W4A16_SM80_TACTICS:
            raise ValueError(
                f"{type(self).__name__} takes -1 or a tactic of W4A16_SM80_TACTICS, "
                f"got {tactic}."
            )
        return self._launch(inputs, tactic)

    def _launch(self, inputs: List[Any], tactic: Any) -> Any:
        from .w4a16_moe_sm80 import _Sm80EpilogueExt

        act, inter = self.config.activation, self.config.experts.intermediate_size
        ext = _Sm80EpilogueExt(int(act.type), tuple(inputs[13:]), self._typed_scalars())
        return self._run(
            *inputs[:8], inter, act.is_gated, tactic, *inputs[8:13], ext=ext
        )


class SM80Nvfp4Runner(SM80Nvfp4Bf16Runner):
    """SM80 W4A4 over the view of :class:`SM80Nvfp4Config`: the NVFP4 x NVFP4 contract of
    :class:`TrtllmFp4RoutedRunner` on SM8x, with the activations of every NVFP4 x NVFP4 runner.

    Takes TRT-LLM's NVFP4 hidden states (uint8 codes under linear E4M3 block scales; per token
    with ``per_token_scale``) or BF16 ones, which the routing prep quantizes to NVFP4 under
    ``"w1_input_global_scale"``. GEMM1 quantizes its output under ``"w2_input_global_scale"``
    (FP32 scalars, the quantization multiplier ``1 / input_scale``; default 1, unread per token).
    The routing prep divides the weights' global scales by them each call, so a CUDA graph reads
    a scale updated in place, as on SM100. The activation parameters are the view tensors in
    output units, as :class:`SM80Nvfp4Bf16Runner` reads them; PowLU's ``m`` and ``limit`` and
    SiTU's unclamped linear branch, beyond TRT-LLM, are the typed values unless the view gives them.
    """

    backend_key = "sm80_nvfp4"
    weight_view_aliases: ClassVar[tuple[str, ...]] = ("sm80_nvfp4_bf16",)
    weight_view_keys: ClassVar[tuple[str, ...]] = (backend_key, *weight_view_aliases)
    supported_routing_modes = TrtllmFp4RoutedRunner.supported_routing_modes
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
    )
    supports_expert_parallelism = True
    supports_fused_shared_experts = True
    supports_per_token_scale = True
    # Applied by the per-token quantizers, as on SM100.
    supports_nvfp4_4over6 = True
    _finalize_only = False

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__(config, device)
        # MXFP4 activations take CuTileMxfp4Runner's contract.
        self._mx4 = config.quant.activation is QuantFormat.MXFP4
        if self._mx4:
            self.supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)

    def _check_support(self) -> None:
        super()._check_support()
        quant, experts = self.config.quant, self.config.experts
        name = type(self).__name__
        if quant.swizzled_scale_factors is True:
            raise NotImplementedError(f"{name} takes linear scale factors.")
        if (
            isinstance(quant.nvfp4_4over6, NVFP44Over6Config)
            and not quant.per_token_scale
        ):
            raise NotImplementedError(
                f"{name} honors a pinned QuantConfig.nvfp4_4over6 only with "
                "per_token_scale=True, as TrtllmFp4RoutedRunner."
            )
        num_experts = self.config.routing.num_experts
        if self._mx4 and (
            experts.local_expert_offset
            or (experts.local_num_experts or num_experts) != num_experts
            or experts.num_fused_shared_experts
            or not self.config.finalize.do_finalize
        ):
            raise NotImplementedError(
                f"{name} runs MXFP4 activations as CuTileMxfp4Runner: no expert "
                "parallelism or fused shared experts, do_finalize=True."
            )

    def _input_scale(self, view: dict[str, torch.Tensor], key: str) -> torch.Tensor:
        scale = view.get(key)
        if scale is None:
            return self._unit_scale
        if (scale.numel(), scale.dtype, scale.device) != (
            1,
            torch.float32,
            self.device,
        ):
            raise ValueError(
                f"{self.backend_key}: {key} must be a one-element FP32 tensor on "
                f"{self.device}, got {scale.dtype} {tuple(scale.shape)}."
            )
        return scale.reshape(1)

    def _scales(self, view: dict[str, torch.Tensor]) -> List[Any]:
        """The weights' global scales, then GEMM2's input global scale and
        GEMM1's (MXFP4: the alphas, then None twice)."""
        g1, g2 = super()._scales(view)
        if self.config.quant.weight is QuantFormat.MXFP4:
            return [g1, g2, None, None]
        given = {} if self.config.quant.per_token_scale else view
        a1 = self._input_scale(given, "w1_input_global_scale")
        return [g1, g2, self._input_scale(given, "w2_input_global_scale"), a1]

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """``[x, ids, weights, w1, output1_scale_gate_scalar, w2,
        output2_scale_scalar, out, hidden_states_scale, output1_scale_scalar,
        routing_bias, None, per_token_scale]`` in ``_w4a16_moe_sm80``'s tuning
        slots (from logits, the logits for the ids and weights), then the
        activation parameters and GEMM1's input global scale (MXFP4: None)."""
        self._require_built()
        self._validate_pack_contract(act)
        quant, routing = self.config.quant, self.config.routing
        name = type(self).__name__
        x, xs, pt = act.hidden_states_q, act.hidden_states_scale, act.per_token_scale
        if x.ndim != 2 or not x.is_contiguous() or (self._mx4 and not x.shape[0]):
            raise ValueError(
                f"{name} requires contiguous 2D hidden states (MXFP4: tokens, as "
                "CuTileMxfp4Runner)."
            )
        if x.device != self.device:
            raise ValueError(f"{name} requires hidden states on {self.device}.")
        tokens, hidden = x.shape[0], x.shape[1] * (2 if x.dtype == torch.uint8 else 1)
        # TRT-LLM's NVFP4 or MXFP8 codes and block scales; else BF16
        code = {
            QuantFormat.NVFP4: (torch.uint8, 16),
            QuantFormat.MXFP8: (torch.float8_e4m3fn, 32),
        }.get(quant.activation)
        if code and (
            x.dtype != torch.bfloat16 or quant.activation is QuantFormat.MXFP8
        ):
            if (
                x.dtype != code[0]
                or xs is None
                or xs.dtype not in (torch.uint8, torch.float8_e4m3fn)
                or tuple(xs.shape) != (tokens, hidden // code[1])
            ):
                raise ValueError(
                    f"{name}: {quant.activation.name} hidden states are {code[0]} "
                    "codes with uint8 or float8_e4m3fn block scales "
                    f"[num_tokens, hidden / {code[1]}]."
                )
            x, xs = x.view(torch.uint8), xs.view(torch.uint8)
        elif x.dtype != torch.bfloat16 or xs is not None or pt is not None:
            raise TypeError(
                f"{name} takes BF16 hidden states without scales (per token: "
                "NVFP4 codes)."
            )
        if quant.per_token_scale and pt is None:
            raise RuntimeError(
                "Per-token NVFP4 scale is configured but no activation scale is given."
            )
        mode = act.routing_input_mode
        if (
            self.config.experts.num_fused_shared_experts
            and mode is not RoutingInputMode.FromLogits
        ):
            raise NotImplementedError(
                "Dedicated fused shared experts require FromLogits routing; "
                "pre-routed callers must append shared ids and weights themselves."
            )
        if mode is RoutingInputMode.FromLogits:
            _validate_logits_inputs(act, tokens, routing.num_experts, name)
            ids = w = act.routing_logits  # routed at launch
            if quant.weight is QuantFormat.MXFP4 and ids.dtype != torch.bfloat16:
                raise TypeError(
                    f"{name}: MXFP4 FromLogits requires bfloat16 routing_logits, "
                    f"got {ids.dtype}."
                )
        else:
            # Packed weights in BF16, as TRT-LLM's; the others as given.
            raw = mode is RoutingInputMode.UnpackedPrecomputed or self._mx4
            allowed = (torch.float32,) if self._mx4 else (torch.bfloat16, torch.float32)
            _validate_prerouted_inputs(
                act,
                tokens,
                routing.top_k,
                name,
                allowed_weights_dtypes=allowed if raw else None,
                require_contiguous=raw,
            )
            ids, w = act.topk_ids.contiguous(), act.topk_weights
            w = w if raw else w.to(torch.bfloat16).contiguous()
        view = self._packed_weight_view(weights, hidden)
        if not self._mx4:
            _validate_prepared_activation_params(view, self.config.activation, name)
        s_gate, s2, s1, a1 = self._scales(view)
        if quant.activation is QuantFormat.NVFP4 and x.dtype == torch.bfloat16:
            xs = a1
        out = None
        if self.config.finalize.do_finalize:
            out = x.new_empty(tokens, hidden, dtype=torch.bfloat16)
        params = self._act_params(view)
        inputs: List[Any] = [x, ids, w, view["w1"], s_gate, view["w2"], s2, out]
        return inputs + [xs, s1, act.routing_bias, None, pt, *params, a1]

    def _launch(self, inputs: List[Any], tactic: Any) -> Any:
        from .w4a16_moe_sm80 import (
            _sm80_moe,
            _Sm80EpilogueExt,
            _trtllm_fp4_sm80_moe,
            _trtllm_routing_sm80,
        )

        cfg, act = self.config, self.config.activation
        x, ids, w, r1, s_gate, r2, s2, out, xs, s1, bias, _, pt, *params, a1 = inputs
        routing, experts = cfg.routing, cfg.experts
        finalize, inter = cfg.finalize.do_finalize, experts.intermediate_size
        tune_max = cfg.execution.tune_max_num_tokens
        if self._mx4:  # quantized here, GEMM1's output to MXFP4 by the SM80 kernels
            from ..quantization.fp4_quantization import mxfp4_quantize
            from ..tllm_enums import SfLayout

            ext = _Sm80EpilogueExt(
                int(act.type), tuple(params), self._typed_scalars(), x_fmt=3, fq=2
            )
            # mxfp4_quantize's CUDA backend copies x to the current device
            with torch.cuda.device(x.device):
                xq, xsf = mxfp4_quantize(x, sfLayout=SfLayout.layout_linear)
                mx = [xq, ids, w, r1, s_gate, r2, s2, out, xsf.view(x.shape[0], -1)]
                return _sm80_moe(mx, inter, act.is_gated, tune_max, tactic, ext=ext)
        slot_experts: List[torch.Tensor] = []
        if ids.is_floating_point():  # logits, routed as TRT-LLM's kernel does
            ids, w, *slot_experts = _trtllm_routing_sm80(
                ids,
                bias,
                int(routing.method),
                routing.top_k,
                routing.n_group,
                routing.topk_group,
                routing.routed_scaling_factor,
                True,
                cfg.execution.enable_pdl,
                experts.num_fused_shared_experts,
                bool(experts.local_expert_offset)
                or (experts.local_num_experts or routing.num_experts)
                != routing.num_experts
                or not finalize,
            )
        mxfp8 = cfg.quant.activation is QuantFormat.MXFP8
        a = dict(
            hidden_states=x.view(torch.float8_e4m3fn) if mxfp8 else x,
            hidden_states_scale=xs,
            per_token_scale=pt,
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=s_gate,
            output2_scale_scalar=s2,
            activation_type=int(act.type),
            do_finalize=finalize,
            intermediate_size=inter,
            output=out,
            fc2_input_out=None,
            valid_hidden_size=None,
            valid_intermediate_size=None,
            local_expert_offset=experts.local_expert_offset,
            gemm1_weights_scale=r1,
            gemm2_weights_scale=r2,
            gemm1_alpha=params[0],
            gemm1_beta=params[1],
            gemm1_clamp_limit=params[2],
            gemm1_bias=None,
            gemm2_bias=None,
            tune_max_num_tokens=tune_max,
            nvfp4_4over6=cfg.quant.nvfp4_4over6,
            _out_limits=True,  # the view's limits, as the BF16 runner reads them
            _input_scales=None if a1 is None else (a1, s1),
        )
        slots = next(iter(slot_experts), None)
        res = _trtllm_fp4_sm80_moe(a, ids, w, slots, tactic=tactic)
        return res[0] if finalize else res


class SM80Mxfp4Runner(SM80Nvfp4Runner):
    """SM80 MXFP4 over the view of :class:`SM80Mxfp4Config`: the MXFP4 x MXFP8 and MXFP4 x BF16
    contracts of :class:`TrtllmFp4RoutedRunner` and the MXFP4 x MXFP4 one of
    :class:`CuTileMxfp4Runner` on SM8x (BF16 hidden states quantized to MXFP4 before the GEMMs,
    GEMM1's output requantized to MXFP4), with the activations of every runner of each pair,
    their limits in output units. MXFP4 x MXFP4 may differ from cuTile in bits: E2M1 ties round to
    nearest even (cuTile's down) and GEMM1's output is requantized from BF16.
    """

    backend_key = "sm80_mxfp4"
    weight_view_aliases = ()
    weight_view_keys = (backend_key, *weight_view_aliases)
    supported_quant_variants = (
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
        (QuantFormat.MXFP4, QuantFormat.BF16),
        (QuantFormat.MXFP4, QuantFormat.MXFP4),
    )
    supported_activation_classes_by_quant = {
        **dict.fromkeys(supported_quant_variants[:2], _CUTLASS_SEMANTIC_ACTIVATIONS),
        supported_quant_variants[2]: _CUTILE_SEMANTIC_ACTIVATIONS,
    }
    supports_per_token_scale = False
    supports_nvfp4_4over6 = False


# ---------------------------------------------------------------------------
# SM12x FP8 runner - fixed tactic, internal op composition
# ---------------------------------------------------------------------------


def _sm12x_fp8_activation_kwargs(activation: ActivationConfig) -> dict[str, Any]:
    if isinstance(activation, SwiGLU):
        default = SwiGLU()
        if activation.alpha != default.alpha or activation.beta != default.beta:
            raise NotImplementedError(
                "SM12x FP8 supports only default SwiGLU alpha and beta."
            )
        return {
            "activation": ActivationType.Swiglu,
            "swiglu_limit": None
            if activation.limit == default.limit
            else activation.limit,
        }
    raise NotImplementedError(
        f"SM12x FP8 does not support {type(activation).__name__}."
    )


def _validate_sm12x_fp8_weight_view(
    view: dict[str, torch.Tensor], x: torch.Tensor, config: MoEConfig
) -> None:
    experts = config.routing.num_experts
    hidden = x.shape[1]
    intermediate = config.experts.intermediate_size
    expected = {
        "w1_weight": (experts, 2 * intermediate, hidden),
        "w1_weight_sf": (experts, hidden // 128, 2 * intermediate // 128),
        "w2_weight": (experts, hidden, intermediate),
        "w2_weight_sf": (experts, intermediate // 128, hidden // 128),
    }
    for key, shape in expected.items():
        tensor = view[key]
        if tensor.device != x.device:
            raise ValueError(f"{key} must be on {x.device}, got {tensor.device}.")
        expected_dtype = torch.float32 if key.endswith("_sf") else torch.float8_e4m3fn
        if tensor.dtype is not expected_dtype:
            raise TypeError(f"{key} must be {expected_dtype}, got {tensor.dtype}.")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{key} shape {tuple(tensor.shape)} != expected {shape}.")
        if not tensor.is_contiguous():
            raise ValueError(f"{key} must be contiguous.")


class SM12xFp8Runner(MoERunner):
    """Unified adapter for the SM12x DeepSeek FP8 internal op chain."""

    backend_key = "sm12x_fp8"
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),)
    supported_activation_classes = (SwiGLU,)
    supports_expert_parallelism = False
    required_weight_keys = (
        "w1_weight",
        "w1_weight_sf",
        "w2_weight",
        "w2_weight_sf",
    )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tuning_config = TuningConfig()

    def _check_activation_parameters(self) -> None:
        _sm12x_fp8_activation_kwargs(self.config.activation)

    def _check_support(self) -> None:
        super()._check_support()
        from ..cute_dsl import is_cute_dsl_available
        from ..jit.cpp_ext import get_cuda_version
        from ..utils import get_compute_capability

        if get_cuda_version().major < 13:
            raise ValueError("SM12x FP8 requires CUDA 13 or later.")
        if not is_cute_dsl_available():
            raise RuntimeError("SM12x FP8 requires the CuTe DSL package.")
        if get_compute_capability(self.device) not in ((12, 0), (12, 1)):
            raise RuntimeError("SM12x FP8 requires SM120 or SM121.")
        if not self.config.finalize.do_finalize:
            raise NotImplementedError("SM12x FP8 requires do_finalize=True.")
        if not self.config.finalize.use_fused_finalize:
            raise NotImplementedError("SM12x FP8 requires use_fused_finalize=True.")

    def _build(self) -> None:
        from .cute_dsl.blackwell_sm12x.moe_fp8_fc1_act_q1 import (
            cute_dsl_sm12x_fc1_act_q1_fp8,
            out_sf_shape,
        )
        from .cute_dsl.blackwell_sm12x.moe_fp8_fc2_finalize import (
            cute_dsl_sm12x_fc2_finalize_fp8,
        )
        from .cute_dsl.blackwell_sm12x.moe_fp8_q0_route_triton import (
            Fp8Q0RouteWorkspace,
            fp8_q0_route_triton,
            make_fp8_q0_route_workspace,
        )

        self._fc1 = cute_dsl_sm12x_fc1_act_q1_fp8
        self._fc2 = cute_dsl_sm12x_fc2_finalize_fp8
        self._out_sf_shape = out_sf_shape
        self._workspace_cls = Fp8Q0RouteWorkspace
        self._make_workspace = make_fp8_q0_route_workspace
        self._route = fp8_q0_route_triton

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        if act.hidden_states_q.dtype is not torch.bfloat16:
            raise TypeError("SM12x FP8 requires BF16 hidden states.")
        if act.hidden_states_scale is not None:
            raise ValueError("SM12x FP8 requires hidden_states_scale to be None.")
        _validate_prerouted_inputs(
            act,
            act.hidden_states_q.shape[0],
            self.config.routing.top_k,
            type(self).__name__,
        )
        if act.topk_weights.dtype is not torch.float32:
            raise TypeError("SM12x FP8 requires FP32 top-k weights.")
        view = weights.get_view(self.backend_key)
        missing = [key for key in self.required_weight_keys if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        _validate_sm12x_fp8_weight_view(view, act.hidden_states_q, self.config)
        x = act.hidden_states_q
        num_experts = self.config.routing.num_experts
        workspace = self._make_workspace(x, act.topk_ids, num_experts)
        total_pairs = x.shape[0] * act.topk_ids.shape[1]
        intermediate_size = view["w1_weight"].shape[1] // 2
        q1 = torch.empty(
            total_pairs,
            intermediate_size,
            dtype=torch.float8_e4m3fn,
            device=x.device,
        )
        sf1 = torch.zeros(
            self._out_sf_shape(total_pairs, intermediate_size, num_experts),
            dtype=torch.float32,
            device=x.device,
        )
        output = torch.zeros(
            x.shape[0], x.shape[1], dtype=torch.bfloat16, device=x.device
        )
        return [
            x,
            act.topk_ids,
            act.topk_weights,
            view["w1_weight"],
            view["w1_weight_sf"],
            view["w2_weight"],
            view["w2_weight_sf"],
            q1,
            sf1,
            output,
            workspace.counts,
            workspace.offsets,
            workspace.expert_cursor,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            workspace.q_out,
            workspace.scale_out,
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError("SM12x FP8 supports only tactic -1.")
        x, ids, topk_weights, w1, w1_sf, w2, w2_sf, q1, sf1, output = inputs[:10]
        workspace = self._workspace_cls(*inputs[10:])
        act_kwargs = _sm12x_fp8_activation_kwargs(self.config.activation)
        enable_pdl = self.config.execution.enable_pdl is not False
        output.zero_()
        offsets, token_map, route_weights, a_q, a_scale = self._route(
            x,
            ids,
            topk_weights,
            self.config.routing.num_experts,
            workspace=workspace,
            token_only=True,
        )
        self._fc1(
            a_q,
            a_scale,
            w1,
            w1_sf,
            offsets,
            enable_pdl=enable_pdl,
            out_q=q1,
            out_sf=sf1,
            token_map=token_map,
            **act_kwargs,
        )
        self._fc2(
            q1,
            sf1,
            w2,
            w2_sf,
            offsets,
            token_map,
            route_weights,
            x.shape[0],
            enable_pdl=enable_pdl,
            out=output,
        )
        return output


# ---------------------------------------------------------------------------
# Specialized SM120 FP8 block-scale runner - agent-generated kernels,
# fixed tactic
# ---------------------------------------------------------------------------


def _specialized_jit_nvcc_release() -> Optional[tuple]:
    """CUDA release of the compiler the JIT build will actually invoke
    (``FLASHINFER_NVCC`` override, else ``$cuda_home/bin/nvcc``), or ``None``
    when that compiler cannot be run. Never substitutes torch's CUDA build
    version: this probe gates a source build, not the runtime."""
    import re
    import subprocess

    nvcc = os.environ.get("FLASHINFER_NVCC", "$cuda_home/bin/nvcc")
    if "$cuda_home" in nvcc:
        try:
            from ..jit.cpp_ext import get_cuda_path

            nvcc = nvcc.replace("$cuda_home", str(get_cuda_path()))
        except Exception:
            return None
    try:
        txt = subprocess.check_output([nvcc, "--version"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"release (\d+)\.(\d+)", txt)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


class SpecializedFp8BlockRunner(MoERunner):
    """Adapter for the specialized (agent-generated) SM120 DeepSeek FP8 kernels.

    Calls the kernels' own module
    (``flashinfer.fused_moe.specialized.fp8_blockscale_moe_sm120``) directly
    — the kernels are not CUTLASS kernels and do not route through
    ``cutlass_fused_moe`` — so ``MoELayer``'s ``backend=auto`` cross-backend
    autotune times and dispatches them as a first-class named candidate. The
    module's shipped dispatch surface stays authoritative: its workload
    allowlist gates construction (contract + validated device profile) and
    per-call acceptance (``num_tokens``), its kill switch
    (``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``) rejects the backend at
    ``check_support`` and again inside the launch, and every launch goes
    through ``maybe_run_specialized`` so the module's guard order and
    dispatch statistics apply unchanged.
    """

    backend_key = "specialized_fp8_block"
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),)
    supported_activation_classes = (SwiGLU,)
    supports_expert_parallelism = False
    required_weight_keys = (
        "w13_weight",
        "w13_weight_sf",
        "w2_weight",
        "w2_weight_sf",
    )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tuning_config = TuningConfig()

    @staticmethod
    def _spec_module():
        from .specialized import fp8_blockscale_moe_sm120

        return fp8_blockscale_moe_sm120

    def _check_activation_parameters(self) -> None:
        default = SwiGLU()
        activation = self.config.activation
        if not isinstance(activation, SwiGLU) or (
            activation.alpha,
            activation.beta,
            activation.limit,
        ) != (
            default.alpha,
            default.beta,
            default.limit,
        ):
            raise NotImplementedError(
                "the specialized SM120 FP8 block-scale backend supports only "
                "default SwiGLU parameters."
            )

    def _check_support(self) -> None:
        super()._check_support()
        spec = self._spec_module()
        # GPU-free checks first (kill switch, dispatch surface, contract), so
        # a disabled or mis-configured backend is rejected without touching
        # the device.
        if os.environ.get(spec._DISABLE_ENV, "0") == "1":
            raise RuntimeError(
                "the specialized SM120 FP8 block-scale backend is disabled "
                f"by {spec._DISABLE_ENV}=1."
            )
        allow = spec._load_allowlist()
        if allow is None:
            raise RuntimeError(
                "the specialized SM120 FP8 block-scale dispatch surface "
                "(workload allowlist) is unavailable."
            )
        routing = self.config.routing
        contract = (
            routing.num_experts,
            routing.top_k,
            self.config.experts.intermediate_size,
        )
        if contract != (spec._E, spec._TOPK, spec._I):
            raise NotImplementedError(
                "the specialized SM120 FP8 block-scale kernels serve only "
                f"their generated contract num_experts={spec._E}, "
                f"top_k={spec._TOPK}, intermediate_size={spec._I}; got "
                f"num_experts={routing.num_experts}, top_k={routing.top_k}, "
                f"intermediate_size={self.config.experts.intermediate_size}."
            )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                "the specialized SM120 FP8 block-scale backend requires "
                "do_finalize=True."
            )
        if not self.config.finalize.use_fused_finalize:
            raise NotImplementedError(
                "the specialized SM120 FP8 block-scale backend requires "
                "use_fused_finalize=True (finalize is fused into its FC2 "
                "accumulation)."
            )
        # The JIT build happens on the dispatch path (outside check_support),
        # so the toolchain must be rejected here: the kernels use
        # cvt.rn.bf16x2.e4m3x2, which needs PTX ISA 9.2 (CUDA 13.2+). CUDA
        # 13.0/13.1 would otherwise pass candidate selection and fail at the
        # first forward's JIT build with no handler. A cached module artifact
        # needs no compiler and is accepted as-is; otherwise the compiler the
        # build will actually invoke (FLASHINFER_NVCC override, else
        # $cuda_home/bin/nvcc) is probed directly — never torch's CUDA build
        # version, which get_cuda_version substitutes when nvcc is missing
        # and which says nothing about the ability to build.
        if not spec.gen_specialized_fused_moe_fp8_blockscale_sm120_module().is_compiled:
            toolkit = _specialized_jit_nvcc_release()
            if toolkit is None:
                raise RuntimeError(
                    "the specialized SM120 FP8 block-scale backend has no "
                    "cached module artifact and the JIT compiler "
                    "(FLASHINFER_NVCC, else $CUDA_HOME/bin/nvcc) is "
                    "unavailable; the module cannot be built."
                )
            if toolkit < (13, 2):
                raise NotImplementedError(
                    "the specialized SM120 FP8 block-scale backend JIT-builds "
                    "an sm_120a module that requires the CUDA 13.2+ toolkit "
                    "(PTX ISA 9.2 for cvt.rn.bf16x2.e4m3x2); the JIT-selected "
                    f"nvcc is CUDA {toolkit[0]}.{toolkit[1]}."
                )
        # Device guards, mirroring the module's shipped dispatch surface.
        cc = tuple(get_compute_capability(self.device))
        if not (allow["min_cc"] <= cc <= allow["max_cc"]):
            raise RuntimeError(
                "the specialized SM120 FP8 block-scale kernels require "
                f"compute capability {allow['min_cc']}..{allow['max_cc']}, "
                f"got {cc}."
            )
        props = torch.cuda.get_device_properties(self.device)
        if props.multi_processor_count != allow["sm_count"]:
            raise RuntimeError(
                "the specialized SM120 FP8 block-scale kernels are validated "
                f"only for the {allow['sm_count']}-SM device profile; got "
                f"{props.multi_processor_count} SMs."
            )

    def _build(self) -> None:
        # Bind the module only; the sm_120a device module JIT-builds on the
        # first dispatch (never under CUDA-graph capture — the flat guard's
        # warmed-variant rule enforces that).
        self._spec = self._spec_module()

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        allow = self._spec._load_allowlist()
        x = act.hidden_states_q
        return (
            allow is not None
            and x.ndim == 2
            and x.shape[1] == self._spec._H
            and act.num_tokens in allow["tokens"]
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        if act.hidden_states_q.dtype is not torch.bfloat16:
            raise TypeError(
                "the specialized SM120 FP8 block-scale backend requires BF16 "
                "hidden states."
            )
        if act.hidden_states_scale is not None:
            raise ValueError(
                "the specialized SM120 FP8 block-scale backend requires "
                "hidden_states_scale to be None."
            )
        _validate_prerouted_inputs(
            act,
            act.hidden_states_q.shape[0],
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32,),
            require_contiguous=True,
        )
        view = weights.get_view(self.backend_key)
        missing = [key for key in self.required_weight_keys if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        x = act.hidden_states_q
        # The launch re-validates every operand through the module's guard
        # (maybe_run_specialized); the output buffer is zeroed there.
        output = torch.empty(
            x.shape[0], x.shape[1], dtype=torch.bfloat16, device=x.device
        )
        return [
            x,
            act.topk_ids,
            act.topk_weights,
            view["w13_weight"],
            view["w13_weight_sf"],
            view["w2_weight"],
            view["w2_weight_sf"],
            output,
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError(
                "the specialized SM120 FP8 block-scale backend supports only tactic -1."
            )
        x, ids, topk_weights, w13, w13_sf, w2, w2_sf, output = inputs
        out, reason = self._spec.maybe_run_specialized(
            input=x,
            token_selected_experts=ids,
            token_final_scales=topk_weights,
            fc1_expert_weights=w13,
            fc2_expert_weights=w2,
            quant_scales=[w13_sf, w2_sf],
            output=output,
            context_ok=True,
        )
        if out is None:
            # check_support and _accepts_shape admit only guard-passing
            # calls, so a refusal here is a call-time state change (e.g. the
            # kill switch flipped after layer construction); fail loudly
            # rather than silently serve another kernel.
            raise RuntimeError(
                "the specialized SM120 FP8 block-scale backend refused the "
                f"call: {reason}."
            )
        return out


# ---------------------------------------------------------------------------
# SM12x MXFP8 x MXFP4 runner - fixed tactic, internal op composition
# ---------------------------------------------------------------------------


def _sm12x_mxfp8_mxfp4_activation_kwargs(
    activation: ActivationConfig,
) -> dict[str, Any]:
    if isinstance(activation, SwiGLU):
        default = SwiGLU()
        if activation.alpha != default.alpha or activation.beta != default.beta:
            raise NotImplementedError(
                "SM12x MXFP8 x MXFP4 supports only default SwiGLU alpha and beta."
            )
        return {
            "activation": ActivationType.Swiglu,
            "swiglu_limit": None
            if activation.limit == default.limit
            else activation.limit,
        }
    if isinstance(activation, SiTU):
        if activation.linear_scale is None or activation.clamp_limit is not None:
            raise NotImplementedError(
                "SM12x MXFP8 x MXFP4 requires a finite SiTU linear scale and no clamp limit."
            )
        return {
            "activation": ActivationType.Situ,
            "situ_beta": activation.gate_scale,
            "situ_linear_beta": activation.linear_scale,
        }
    raise NotImplementedError(
        f"SM12x MXFP8 x MXFP4 does not support {type(activation).__name__}."
    )


def _validate_sm12x_mxfp8_mxfp4_weight_view(
    view: dict[str, torch.Tensor], x: torch.Tensor, config: MoEConfig
) -> None:
    experts = config.routing.num_experts
    hidden = x.shape[1]
    intermediate = config.experts.intermediate_size
    expected = {
        "w1_weight": (experts, 2 * intermediate, hidden // 2),
        "w1_weight_sf": (experts, hidden // 128, 8 * intermediate),
        "w2_weight": (experts, hidden, intermediate // 2),
        "w2_weight_sf": (experts, intermediate // 128, 4 * hidden),
    }
    for key, shape in expected.items():
        tensor = view[key]
        if tensor.device != x.device:
            raise ValueError(f"{key} must be on {x.device}, got {tensor.device}.")
        if tensor.dtype is not torch.uint8:
            raise TypeError(f"{key} must be uint8, got {tensor.dtype}.")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{key} shape {tuple(tensor.shape)} != expected {shape}.")
        if not tensor.is_contiguous():
            raise ValueError(f"{key} must be contiguous.")


class SM12xMxfp8Mxfp4Runner(MoERunner):
    """Unified adapter for the SM12x MXFP8 x MXFP4 internal op chain."""

    backend_key = "sm12x_mxfp8_mxfp4"
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP8),)
    supported_activation_classes = (SwiGLU, SiTU)
    supports_expert_parallelism = False
    required_weight_keys = (
        "w1_weight",
        "w1_weight_sf",
        "w2_weight",
        "w2_weight_sf",
    )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tuning_config = TuningConfig()

    def _check_activation_parameters(self) -> None:
        _sm12x_mxfp8_mxfp4_activation_kwargs(self.config.activation)

    def _check_support(self) -> None:
        super()._check_support()
        from ..cute_dsl import is_cute_dsl_available
        from ..jit.cpp_ext import get_cuda_version
        from ..utils import get_compute_capability

        if get_cuda_version().major < 13:
            raise ValueError("SM12x MXFP8 x MXFP4 requires CUDA 13 or later.")
        if not is_cute_dsl_available():
            raise RuntimeError("SM12x MXFP8 x MXFP4 requires the CuTe DSL package.")
        if get_compute_capability(self.device) not in ((12, 0), (12, 1)):
            raise RuntimeError("SM12x MXFP8 x MXFP4 requires SM120 or SM121.")
        if not self.config.finalize.do_finalize:
            raise NotImplementedError("SM12x MXFP8 x MXFP4 requires do_finalize=True.")
        if not self.config.finalize.use_fused_finalize:
            raise NotImplementedError(
                "SM12x MXFP8 x MXFP4 requires use_fused_finalize=True."
            )

    def _build(self) -> None:
        from .cute_dsl.blackwell_sm12x.moe_mxfp8_mxfp4_fc1_act_q1 import (
            cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4,
            out_sf_shape,
        )
        from .cute_dsl.blackwell_sm12x.moe_mxfp8_mxfp4_fc2_finalize import (
            cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4,
        )
        from .cute_dsl.blackwell_sm12x.moe_mxfp8_q0_route_triton import (
            Mxfp8Q0RouteWorkspace,
            make_mxfp8_q0_route_workspace,
            mxfp8_q0_route_triton,
        )

        self._fc1 = cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4
        self._fc2 = cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4
        self._out_sf_shape = out_sf_shape
        self._workspace_cls = Mxfp8Q0RouteWorkspace
        self._make_workspace = make_mxfp8_q0_route_workspace
        self._route = mxfp8_q0_route_triton

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        if act.hidden_states_q.dtype is not torch.bfloat16:
            raise TypeError("SM12x MXFP8 x MXFP4 requires BF16 hidden states.")
        if act.hidden_states_scale is not None:
            raise ValueError(
                "SM12x MXFP8 x MXFP4 requires hidden_states_scale to be None."
            )
        _validate_prerouted_inputs(
            act,
            act.hidden_states_q.shape[0],
            self.config.routing.top_k,
            type(self).__name__,
        )
        if act.topk_weights.dtype is not torch.float32:
            raise TypeError("SM12x MXFP8 x MXFP4 requires FP32 top-k weights.")
        view = weights.get_view(self.backend_key)
        missing = [key for key in self.required_weight_keys if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        _validate_sm12x_mxfp8_mxfp4_weight_view(view, act.hidden_states_q, self.config)
        x = act.hidden_states_q
        num_experts = self.config.routing.num_experts
        workspace = self._make_workspace(x, act.topk_ids, num_experts)
        total_pairs = x.shape[0] * act.topk_ids.shape[1]
        intermediate_size = view["w1_weight"].shape[1] // 2
        q1 = torch.empty(
            total_pairs,
            intermediate_size,
            dtype=torch.float8_e4m3fn,
            device=x.device,
        )
        sf1 = torch.zeros(
            self._out_sf_shape(total_pairs, intermediate_size, num_experts),
            dtype=torch.int32,
            device=x.device,
        )
        output = torch.zeros(
            x.shape[0], x.shape[1], dtype=torch.bfloat16, device=x.device
        )
        return [
            x,
            act.topk_ids,
            act.topk_weights,
            view["w1_weight"],
            view["w1_weight_sf"],
            view["w2_weight"],
            view["w2_weight_sf"],
            q1,
            sf1,
            output,
            workspace.counts,
            workspace.offsets,
            workspace.expert_cursor,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            workspace.q_out,
            workspace.scale_out,
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError("SM12x MXFP8 x MXFP4 supports only tactic -1.")
        x, ids, topk_weights, w1, w1_sf, w2, w2_sf, q1, sf1, output = inputs[:10]
        workspace = self._workspace_cls(*inputs[10:])
        activation = self.config.activation
        act_kwargs = _sm12x_mxfp8_mxfp4_activation_kwargs(activation)
        enable_pdl = self.config.execution.enable_pdl is not False
        output.zero_()
        offsets, token_map, route_weights, a_q, a_scale = self._route(
            x,
            ids,
            topk_weights,
            self.config.routing.num_experts,
            workspace=workspace,
            enable_pdl=enable_pdl,
            token_only=True,
        )
        self._fc1(
            a_q,
            a_scale,
            w1,
            w1_sf,
            offsets,
            tune=False,
            enable_pdl=enable_pdl,
            out_q=q1,
            out_sf=sf1,
            token_map=token_map,
            **act_kwargs,
        )
        self._fc2(
            q1,
            sf1,
            w2,
            w2_sf,
            offsets,
            token_map,
            route_weights,
            x.shape[0],
            tune=False,
            enable_pdl=enable_pdl,
            out=output,
        )
        return output


# ---------------------------------------------------------------------------
def _sm12x_nvfp4_activation_kwargs(activation: ActivationConfig) -> dict[str, Any]:
    if isinstance(activation, ReLU2):
        return {"activation": ActivationType.Relu2}
    if isinstance(activation, SwiGLU):
        default = SwiGLU()
        if activation.alpha != default.alpha or activation.beta != default.beta:
            raise NotImplementedError(
                "SM12x NVFP4 supports only default SwiGLU alpha and beta."
            )
        return {
            "activation": ActivationType.Swiglu,
            "swiglu_limit": (
                None if activation.limit == default.limit else activation.limit
            ),
        }
    if isinstance(activation, SiTU):
        if activation.linear_scale is None or activation.clamp_limit is not None:
            raise NotImplementedError(
                "SM12x NVFP4 requires a finite SiTU linear scale and no clamp limit."
            )
        return {
            "activation": ActivationType.Situ,
            "situ_beta": activation.gate_scale,
            "situ_linear_beta": activation.linear_scale,
        }
    raise NotImplementedError(
        f"SM12x NVFP4 does not support {type(activation).__name__}."
    )


# SM12x NVFP4 x BF16 runner - shared cuTile NVFP4 weight view, fixed tactic
# ---------------------------------------------------------------------------


class _SM12xNvfp4Bf16Inputs(list):
    """Packed inputs padded to a token bucket; ``num_tokens`` is the real count."""

    num_tokens: int


class SM12xNvfp4Bf16Runner(MoERunner):
    """CuTe-DSL W4A16 over the canonical NVFP4 weights shared with W4A4.

    Kernels are specialized per token count, so calls are padded to the
    layer's hybrid token bucket: padded rows repeat row 0's experts with zero
    router weight, which adds no weight traffic and bounds compilation.
    """

    backend_key = "sm12x_nvfp4_bf16"
    # A view prepared for the cuTile NVFP4 runners is the same tensors.
    weight_view_aliases = ("cutile_nvfp4",)
    weight_view_keys = (backend_key, *weight_view_aliases)
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.BF16),)
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLU,
        ReLU2,
    )
    supports_expert_parallelism = False

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tuning_config = TuningConfig()
        self._workspaces: dict[int, list[torch.Tensor]] = {}

    def _check_activation_parameters(self) -> None:
        activation = self.config.activation
        if isinstance(activation, SwiGLU) and activation != SwiGLU():
            raise NotImplementedError(
                "SM12x NVFP4 x BF16 supports only default SwiGLU alpha, beta and limit."
            )

    def _check_support(self) -> None:
        super()._check_support()
        from ..cute_dsl import is_cute_dsl_available
        from ..jit.cpp_ext import get_cuda_version
        from ..utils import get_compute_capability

        if get_cuda_version().major < 13:
            raise ValueError("SM12x NVFP4 x BF16 requires CUDA 13 or later.")
        if not is_cute_dsl_available():
            raise RuntimeError("SM12x NVFP4 x BF16 requires the CuTe DSL package.")
        if get_compute_capability(self.device) not in ((12, 0), (12, 1)):
            raise RuntimeError("SM12x NVFP4 x BF16 requires SM120 or SM121.")
        if not self.config.finalize.do_finalize:
            raise NotImplementedError("SM12x NVFP4 x BF16 requires do_finalize=True.")
        if self.config.quant.per_token_scale:
            raise NotImplementedError(
                "SM12x NVFP4 x BF16 does not take activation scales."
            )

    def _build(self) -> None:
        from .cute_dsl.blackwell_sm12x.moe_nvfp4_w4a16 import (
            allocate_workspace,
            run_moe_w4a16,
        )

        self._run = run_moe_w4a16
        self._allocate_workspace = allocate_workspace

    def _workspace(self, capacity: int, hidden_size: int) -> list[torch.Tensor]:
        # One per token bucket and runner: layers never share scratch, and the
        # persistent kernel's completion counters stay private to this layer.
        workspace = self._workspaces.get(capacity)
        if workspace is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"{type(self).__name__} workspace for token bucket {capacity} "
                    "must be allocated before CUDA Graph capture; warm this bucket "
                    "first."
                )
            workspace = self._allocate_workspace(
                num_tokens=capacity,
                hidden_size=hidden_size,
                intermediate_size=self.config.experts.intermediate_size,
                num_experts=self.config.routing.num_experts,
                top_k=self.config.routing.top_k,
                is_gated=self.config.activation.is_gated,
                device=self.device,
            )
            self._workspaces[capacity] = workspace
        return workspace

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def _weight_view(self, weights: MoEWeightPack) -> dict[str, torch.Tensor]:
        for key in self.weight_view_keys:
            if key in weights.native_views:
                return weights.get_view(key)
        return weights.get_view(self.backend_key)

    def _canonical_weights(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> tuple[torch.Tensor, ...]:
        required = (
            "w1",
            "w1_scale",
            "w1_global_scale",
            "w2",
            "w2_scale",
            "w2_global_scale",
        )
        missing = [key for key in required if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        w1, s1, g1, w2, s2, g2 = (view[key] for key in required)
        experts = self.config.routing.num_experts
        inter = self.config.experts.intermediate_size
        w1_rows = inter * (2 if self.config.activation.is_gated else 1)
        pad = lambda n, m: (n + m - 1) // m * m  # noqa: E731
        expected = {
            "w1": (w1, (experts, w1_rows, hidden_size // 2), torch.uint8),
            "w2": (w2, (experts, hidden_size, inter // 2), torch.uint8),
            "w1_global_scale": (g1, (experts,), torch.float32),
            "w2_global_scale": (g2, (experts,), torch.float32),
        }
        for key, (tensor, shape, dtype) in expected.items():
            if tuple(tensor.shape) != shape or tensor.dtype is not dtype:
                raise ValueError(
                    f"{self.backend_key}: {key} must be {dtype} {shape}, got "
                    f"{tensor.dtype} {tuple(tensor.shape)}."
                )
        # The cuTile view stores 128x4-swizzled scales as [E, rows/128, K/64, 32, 16];
        # the kernel reads the same bytes as [E, pad128(rows), pad4(K/16)].
        scales = []
        for key, tensor, rows, k in (
            ("w1_scale", s1, w1_rows, hidden_size),
            ("w2_scale", s2, hidden_size, inter),
        ):
            shape = (experts, pad(rows, 128), pad(k // 16, 4))
            if tensor.dtype is not torch.float8_e4m3fn or tensor.numel() != (
                shape[0] * shape[1] * shape[2]
            ):
                raise ValueError(
                    f"{self.backend_key}: {key} must hold 128x4-swizzled E4M3 "
                    f"scales for {shape}, got {tensor.dtype} {tuple(tensor.shape)}."
                )
            scales.append(tensor.view(shape))
        for tensor in (w1, w2, g1, g2, *scales):
            if tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError(
                    f"{self.backend_key} weights must be contiguous on {self.device}."
                )
        return w1, scales[0], g1, w2, scales[1], g2

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        x = act.hidden_states_q
        if x.ndim != 2 or x.dtype is not torch.bfloat16 or not x.is_contiguous():
            raise TypeError(
                f"{type(self).__name__} requires contiguous 2D BF16 hidden states."
            )
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} requires hidden_states_scale to be None."
            )
        num_tokens, hidden_size = x.shape
        if num_tokens == 0:
            raise NotImplementedError(
                f"{type(self).__name__} needs at least one token."
            )
        _validate_prerouted_inputs(
            act,
            num_tokens,
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32,),
            require_contiguous=True,
        )
        ceiling = self.config.execution.tune_max_num_tokens
        if num_tokens > ceiling:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds tune_max_num_tokens={ceiling}."
            )
        w1, s1, g1, w2, s2, g2 = self._canonical_weights(
            self._weight_view(weights), hidden_size
        )
        ids, topk_weights = act.topk_ids, act.topk_weights
        capacity = map_to_hybrid_bucket(num_tokens, ceiling)
        if capacity != num_tokens:
            pad_rows = capacity - num_tokens
            x = torch.cat((x, x[:1].expand(pad_rows, -1)))
            ids = torch.cat((ids, ids[:1].expand(pad_rows, -1)))
            topk_weights = torch.cat(
                (topk_weights, topk_weights.new_zeros(pad_rows, topk_weights.shape[1]))
            )
        packed = _SM12xNvfp4Bf16Inputs(
            [x.new_empty(x.shape), x, ids, topk_weights, w1, s1, g1, w2, s2, g2]
        )
        packed.num_tokens = num_tokens
        return packed

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError(f"{type(self).__name__} supports only tactic -1.")
        out, x, ids, topk_weights, w1, s1, g1, w2, s2, g2 = inputs
        workspace = self._workspace(x.shape[0], x.shape[1])
        self._run(x, ids, topk_weights, w1, s1, g1, w2, s2, g2, out, workspace)
        return out[: getattr(inputs, "num_tokens", out.shape[0])]


class SM12xNvfp4Runner(SM12xNvfp4Bf16Runner):
    """Shape-aware CuTe-DSL W4A4 over canonical weights shared with W4A16.

    BF16 hidden states are quantized to NVFP4 inside the op with the activation
    global scales of the weight view (default 1; ``w2_input_global_scale`` also
    accepts per-expert ``[E]``). Default SwiGLU and ReLU2 select between the
    monolithic and modular implementations on 188-SM devices. Non-default
    SwiGLU limits, SiTU, explicit PDL requests and per-expert
    ``w2_input_global_scale`` use the modular operators. Calls retain hybrid token-bucket padding with
    expert id -1 rows, which the router drops.
    """

    backend_key = "sm12x_nvfp4"
    weight_view_keys = (backend_key, "cutile_nvfp4")
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
    supported_activation_classes = (SwiGLU, SiTU, ReLU2)

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__(config, device)
        self._unit_scale: Optional[torch.Tensor] = None
        self._native_workspaces: dict[tuple[int, int], tuple[Any, ...]] = {}

    def _check_activation_parameters(self) -> None:
        _sm12x_nvfp4_activation_kwargs(self.config.activation)

    def _check_support(self) -> None:
        MoERunner._check_support(self)
        from ..cute_dsl import is_cute_dsl_available
        from ..jit.cpp_ext import get_cuda_version
        from ..utils import get_compute_capability

        if get_cuda_version().major < 13:
            raise ValueError("SM12x NVFP4 requires CUDA 13 or later.")
        if not is_cute_dsl_available():
            raise RuntimeError("SM12x NVFP4 requires the CuTe DSL package.")
        if get_compute_capability(self.device) not in ((12, 0), (12, 1)):
            raise RuntimeError("SM12x NVFP4 requires SM120 or SM121.")
        if not self.config.finalize.do_finalize:
            raise NotImplementedError("SM12x NVFP4 requires do_finalize=True.")
        if self.config.quant.per_token_scale:
            raise NotImplementedError(
                "SM12x NVFP4 quantizes BF16 inputs and takes no per-token scales."
            )
        inter = self.config.experts.intermediate_size
        if inter % 64:
            raise NotImplementedError(
                f"SM12x NVFP4 requires intermediate_size % 64 == 0, got {inter}."
            )
        if self.config.activation.is_gated and inter % 128 and self._requires_native():
            raise NotImplementedError(
                "SM12x NVFP4 modular gated activations require "
                "intermediate_size % 128 == 0."
            )
        if not self.config.activation.is_gated and inter < 128:
            raise NotImplementedError(
                f"SM12x NVFP4 ReLU2 requires intermediate_size >= 128, got {inter}."
            )

    def _build(self) -> None:
        from ..utils import get_device_sm_count
        from .cute_dsl.blackwell_sm12x import (
            moe_fp4_fc1_act_q1,
            moe_fp4_fc2_finalize,
            moe_fp4_q0_route_triton,
        )
        from .cute_dsl.blackwell_sm12x.moe_nvfp4_w4a4 import (
            allocate_workspace,
            run_moe_w4a4,
        )

        self._run = run_moe_w4a4
        self._allocate_workspace = allocate_workspace
        self._fc1_module = moe_fp4_fc1_act_q1
        self._fc2_module = moe_fp4_fc2_finalize
        self._route_module = moe_fp4_q0_route_triton
        self._num_sms = get_device_sm_count(self.device)
        self._zero_stream = torch.cuda.Stream(device=self.device)
        self._zero_fork_event = torch.cuda.Event()
        self._zero_join_event = torch.cuda.Event()

    def _requires_native(self) -> bool:
        activation = self.config.activation
        return (
            self.config.execution.enable_pdl is True
            or isinstance(activation, SiTU)
            or (isinstance(activation, SwiGLU) and activation != SwiGLU())
        )

    def _use_native(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        a2: Optional[torch.Tensor] = None,
    ) -> bool:
        if self._requires_native() or (a2 is not None and a2.numel() > 1):
            return True
        activation = self.config.activation
        inter = self.config.experts.intermediate_size
        if activation.is_gated and inter % 128:
            return False
        if self._num_sms != 188:
            return False
        if isinstance(activation, ReLU2):
            return True
        experts = self.config.routing.num_experts
        tile, _ = self._fc1_module.select_tactic(
            total_rows=ids.numel(),
            n=inter,
            k=x.shape[1],
            num_experts=experts,
            num_sms=self._num_sms,
        )
        return tile[0] != 8 and (inter < 1024 or ids.numel() >= 96 * experts)

    def _native_workspace(self, x: torch.Tensor, ids: torch.Tensor) -> tuple[Any, ...]:
        key = tuple(x.shape)
        scratch = self._native_workspaces.get(key)
        if scratch is not None:
            return scratch
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{type(self).__name__} native workspace for token bucket "
                f"{x.shape[0]} must be allocated before CUDA Graph capture; "
                "warm this bucket first."
            )
        inter = self.config.experts.intermediate_size
        experts = self.config.routing.num_experts
        activation = _sm12x_nvfp4_activation_kwargs(self.config.activation)[
            "activation"
        ]
        fc1_tile, gather = self._fc1_module.select_tactic(
            total_rows=ids.numel(),
            n=inter,
            k=x.shape[1],
            num_experts=experts,
            num_sms=self._num_sms,
            activation=activation,
        )
        fc2_tile = self._fc2_module.select_tile(
            total_rows=ids.numel(),
            n=x.shape[1],
            k=inter,
            num_experts=experts,
            num_sms=self._num_sms,
        )
        if self._fc1_module.is_swapab(fc1_tile):
            workspace = self._route_module.make_nvfp4_route_meta_workspace(
                ids, experts, tile_m=fc1_tile[0]
            )
        elif gather:
            workspace = self._route_module.make_nvfp4_route_meta_workspace(ids, experts)
        else:
            workspace = self._route_module.make_nvfp4_q0_route_workspace(
                x, ids, experts
            )
        work = None
        if self._fc2_module.is_swapab(fc2_tile):
            if self._fc1_module.is_swapab(fc1_tile) and fc1_tile[0] == fc2_tile[0]:
                work = (workspace.worklist, workspace.workcount)
            else:
                work = self._route_module.make_nvfp4_worklist_workspace(
                    ids.numel(), experts, fc2_tile[0], self.device
                )
        q = torch.empty(
            (ids.numel(), inter // 2), dtype=torch.uint8, device=self.device
        )
        sf = torch.zeros(
            self._fc1_module.out_sf_shape(ids.numel(), inter, experts),
            dtype=torch.uint8,
            device=self.device,
        )
        scratch = (workspace, q, sf, fc1_tile, fc2_tile, work)
        self._native_workspaces[key] = scratch
        return scratch

    def _forward_native(self, inputs: List[torch.Tensor]) -> None:
        out, x, ids, topk_weights, w1, s1, g1, w2, s2, g2, a1, a2 = inputs
        with torch.cuda.device(x.device):
            workspace, q, sf, fc1_tile, fc2_tile, work = self._native_workspace(x, ids)
            enable_pdl = self.config.execution.enable_pdl is not False
            if work is not None:
                out.zero_()
            overlap_zero = (
                work is None
                and not self._fc1_module.is_swapab(fc1_tile)
                and out.is_contiguous()
                and out.device == self.device
                and x.device == self.device
                and not any(
                    self._route_module._overlaps(out, tensor)
                    for tensor in (
                        x,
                        ids,
                        topk_weights,
                        q,
                        sf,
                        w1,
                        s1,
                        g1,
                        w2,
                        s2,
                        g2,
                        a1,
                        a2,
                        *vars(workspace).values(),
                    )
                    if isinstance(tensor, torch.Tensor)
                )
            )
            main_stream = torch.cuda.current_stream(x.device)
            zero_forked = False
            before_fc1: Optional[Callable[[], None]] = None
            if overlap_zero:

                def _fork_zero_out() -> None:
                    nonlocal zero_forked
                    capturing = torch.cuda.is_current_stream_capturing()
                    self._zero_fork_event.record(main_stream)
                    with torch.cuda.stream(self._zero_stream):
                        self._zero_stream.wait_event(self._zero_fork_event)
                        try:
                            out.zero_()
                            if not capturing:
                                out.record_stream(self._zero_stream)
                        finally:
                            self._zero_join_event.record(self._zero_stream)
                            zero_forked = True

                before_fc1 = _fork_zero_out
            try:
                offsets, token_map, route_weights, q, sf = (
                    self._fc1_module.cute_dsl_sm12x_route_fc1_act_q1_nvfp4(
                        x,
                        ids,
                        topk_weights,
                        w1,
                        s1,
                        a1,
                        g1,
                        a2,
                        tile=fc1_tile,
                        workspace=workspace,
                        enable_pdl=enable_pdl,
                        out_q=q,
                        out_sf=sf,
                        before_fc1=before_fc1,
                        **_sm12x_nvfp4_activation_kwargs(self.config.activation),
                    )
                )
            finally:
                if zero_forked:
                    main_stream.wait_event(self._zero_join_event)
            work_args = {}
            if work is not None:
                worklist, workcount = work
                if worklist is not getattr(workspace, "worklist", None):
                    self._route_module.build_nvfp4_worklist(
                        offsets,
                        worklist,
                        workcount,
                        fc2_tile[0],
                        total_rows=ids.numel(),
                    )
                work_args = dict(worklist=worklist, workcount=workcount)
            else:
                if not overlap_zero:
                    out.zero_()
                if self._route_module.uses_prefill_smem_route_meta(
                    workspace, ids.numel(), w1.shape[0]
                ):
                    work_args = dict(work_cnt=workspace.work_cnt[1:2])
            self._fc2_module.cute_dsl_sm12x_fc2_finalize_nvfp4(
                q,
                sf,
                w2,
                s2,
                offsets,
                token_map,
                route_weights,
                g2,
                a2,
                x.shape[0],
                tile=fc2_tile,
                tune=False,
                enable_pdl=enable_pdl,
                out=out,
                **work_args,
            )

    def _activation_global_scale(
        self,
        view: dict[str, torch.Tensor],
        key: str,
        *,
        allow_per_expert: bool = False,
    ) -> torch.Tensor:
        scale = view.get(key)
        if scale is None:
            if self._unit_scale is None:
                self._unit_scale = torch.ones(
                    1, dtype=torch.float32, device=self.device
                )
            return self._unit_scale
        experts = self.config.routing.num_experts
        valid_shape = scale.numel() == 1 or (
            allow_per_expert and tuple(scale.shape) == (experts,)
        )
        if not valid_shape or scale.dtype is not torch.float32:
            want = (
                f"one-element or ({experts},) FP32 tensor"
                if allow_per_expert
                else "one-element FP32 tensor"
            )
            raise ValueError(
                f"{self.backend_key}: {key} must be a {want}, got "
                f"{scale.dtype} {tuple(scale.shape)}."
            )
        if scale.device != self.device:
            raise ValueError(f"{self.backend_key}: {key} must be on {self.device}.")
        if not scale.is_contiguous():
            raise ValueError(f"{self.backend_key}: {key} must be contiguous.")
        return scale.reshape(1) if scale.numel() == 1 else scale

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        x = act.hidden_states_q
        if x.ndim != 2 or x.dtype is not torch.bfloat16 or not x.is_contiguous():
            raise TypeError(
                f"{type(self).__name__} requires contiguous 2D BF16 hidden states."
            )
        if act.hidden_states_scale is not None or act.per_token_scale is not None:
            raise ValueError(
                f"{type(self).__name__} quantizes BF16 inputs itself and requires "
                "activation scales None."
            )
        num_tokens, hidden_size = x.shape
        if num_tokens == 0:
            raise NotImplementedError(
                f"{type(self).__name__} needs at least one token."
            )
        if hidden_size % 128:
            raise NotImplementedError(
                f"{type(self).__name__} requires hidden_size % 128 == 0, "
                f"got {hidden_size}."
            )
        _validate_prerouted_inputs(
            act,
            num_tokens,
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32,),
            require_contiguous=True,
        )
        ceiling = self.config.execution.tune_max_num_tokens
        if num_tokens > ceiling:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds tune_max_num_tokens={ceiling}."
            )
        view = self._weight_view(weights)
        w1, s1, g1, w2, s2, g2 = self._canonical_weights(view, hidden_size)
        a1 = self._activation_global_scale(view, "w1_input_global_scale")
        a2 = self._activation_global_scale(
            view, "w2_input_global_scale", allow_per_expert=True
        )
        inter = self.config.experts.intermediate_size
        if a2.numel() > 1 and self.config.activation.is_gated and inter % 128:
            raise NotImplementedError(
                "SM12x NVFP4 per-expert w2_input_global_scale gated activations "
                "require intermediate_size % 128 == 0."
            )
        ids, topk_weights = act.topk_ids, act.topk_weights
        capacity = map_to_hybrid_bucket(num_tokens, ceiling)
        if capacity != num_tokens:
            pad_rows = capacity - num_tokens
            x = torch.cat((x, x.new_zeros(pad_rows, hidden_size)))
            ids = torch.cat((ids, ids.new_full((pad_rows, ids.shape[1]), -1)))
            topk_weights = torch.cat(
                (topk_weights, topk_weights.new_zeros(pad_rows, topk_weights.shape[1]))
            )
        packed = _SM12xNvfp4Bf16Inputs(
            [x.new_empty(x.shape), x, ids, topk_weights, w1, s1, g1, w2, s2, g2, a1, a2]
        )
        packed.num_tokens = num_tokens
        return packed

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError(f"{type(self).__name__} supports only tactic -1.")
        out, x, ids, topk_weights, w1, s1, g1, w2, s2, g2, a1, a2 = inputs
        if self._use_native(x, ids, a2):
            self._forward_native(inputs)
        else:
            workspace = self._workspace(x.shape[0], x.shape[1])
            self._run(
                x, ids, topk_weights, w1, s1, g1, w2, s2, g2, a1, a2, out, workspace
            )
        return out[: getattr(inputs, "num_tokens", out.shape[0])]


# ---------------------------------------------------------------------------
# SM12x b12x runners - fixed tactic, existing wrapper delegation
# ---------------------------------------------------------------------------


class _B12xRunner(MoERunner):
    """Shared unified adapter over ``B12xMoEWrapper``."""

    backend_key: ClassVar[str] = ""
    supports_expert_parallelism = False
    required_weight_keys: ClassVar[tuple[str, ...]] = ()

    # Kernel activation name, resolved in _check_support() rather than
    # __init__() so an unsupported activation is a filterable
    # NotImplementedError instead of a constructor failure.
    activation: str | None

    def _check_activation_parameters(self) -> None:
        if (
            isinstance(self.config.activation, SwiGLU)
            and self.config.activation != SwiGLU()
        ):
            raise NotImplementedError(
                f"{type(self).__name__} cannot represent non-default SwiGLU scalars."
            )

    def _check_support(self) -> None:
        super()._check_support()

        from ..cute_dsl import is_cute_dsl_available
        from ..jit.cpp_ext import get_cuda_version
        from ..utils import get_compute_capability

        if get_cuda_version().major < 13:
            raise ValueError("b12x unified MoE requires CUDA 13 or later.")
        if not is_cute_dsl_available():
            raise RuntimeError("b12x unified MoE requires the CuTe DSL package.")
        major, minor = get_compute_capability(self.device)
        if (major, minor) not in ((12, 0), (12, 1)):
            raise RuntimeError(
                f"b12x unified MoE requires SM120 or SM121, got SM{major}{minor}."
            )

        experts = self.config.experts
        num_experts = self.config.routing.num_experts
        local_num_experts = (
            experts.local_num_experts
            if experts.local_num_experts is not None
            else num_experts
        )
        if experts.local_expert_offset != 0 or local_num_experts != num_experts:
            if not 0 < local_num_experts <= num_experts:
                raise ValueError(
                    f"local_num_experts={local_num_experts} must be in "
                    f"[1, num_experts={num_experts}]."
                )
            if (
                experts.local_expert_offset < 0
                or experts.local_expert_offset + local_num_experts > num_experts
            ):
                raise ValueError(
                    f"local expert block [{experts.local_expert_offset}, "
                    f"{experts.local_expert_offset + local_num_experts}) exceeds "
                    f"num_experts={num_experts}."
                )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError("b12x unified MoE requires do_finalize=True.")

        # super()._check_support() already rejected activations outside the
        # declared capability set; translate any residual gap in the name table
        # into the NotImplementedError that backend selection filters on.
        from .utils import get_b12x_activation_name

        try:
            self.activation = get_b12x_activation_name(self.config.activation.type)
        except ValueError as exc:
            raise NotImplementedError(str(exc)) from exc

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.activation = None
        self.tuning_config = TuningConfig()
        self._local_num_experts = (
            config.experts.local_num_experts
            if config.experts.local_num_experts is not None
            else config.routing.num_experts
        )
        self._local_expert_offset = config.experts.local_expert_offset
        self._prepared_weights: dict[str, torch.Tensor] | None = None
        self._inner: Any = None
        self._wrapper_cls: Any = None

    def _build(self) -> None:
        """Load the b12x wrapper factory; shapes remain per-call."""
        from .cute_dsl import B12xMoEWrapper

        self._wrapper_cls = B12xMoEWrapper

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def _get_quant_mode_name(self) -> str:
        if len(self.supported_quant_variants) != 1:
            raise ValueError(
                f"{type(self).__name__} must support exactly one quant pair."
            )
        pair = self.supported_quant_variants[0]
        if pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            return "nvfp4"
        if pair == (QuantFormat.NVFP4, QuantFormat.BF16):
            return "w4a16"
        raise ValueError(f"Unsupported b12x quant pair: {pair!r}.")

    def _validate_prepared_weights(
        self, prepared_weights: dict[str, torch.Tensor]
    ) -> None:
        missing = [
            key for key in self.required_weight_keys if key not in prepared_weights
        ]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        if any(
            not isinstance(prepared_weights[key], torch.Tensor)
            for key in self.required_weight_keys
        ):
            raise TypeError(f"{self.backend_key} prepared weights must be tensors.")

    def _ensure_inner(self, hidden_size: int, num_tokens: int) -> None:
        self._require_built()
        if (
            self._inner is not None
            and hidden_size == self._inner.hidden_size
            and num_tokens <= self._inner.max_num_tokens
        ):
            return
        num_experts = self.config.routing.num_experts
        expert_map = None
        if self._local_num_experts != num_experts or self._local_expert_offset != 0:
            # ExpertConfig describes a contiguous shard, so expand it into
            # the wrapper's global-to-local map.
            expert_map = torch.full(
                (num_experts,), -1, dtype=torch.int32, device=self.device
            )
            expert_map[
                self._local_expert_offset : self._local_expert_offset
                + self._local_num_experts
            ] = torch.arange(
                self._local_num_experts, dtype=torch.int32, device=self.device
            )
        self._inner = self._wrapper_cls(
            num_experts=num_experts,
            top_k=self.config.routing.top_k,
            hidden_size=hidden_size,
            intermediate_size=self.config.experts.intermediate_size,
            use_cuda_graph=True,
            max_num_tokens=max(1, num_tokens),
            num_local_experts=self._local_num_experts,
            expert_map=expert_map,
            device=self.device,
            activation=self.activation,
            quant_mode=self._get_quant_mode_name(),
            source_format="modelopt",
        )

    def _weight_view(self, weights: MoEWeightPack) -> dict[str, torch.Tensor]:
        """The native view under ``backend_key``, or an identical-layout
        alias (``weight_view_aliases``); the plain lookup's KeyError (listing
        the available keys) is kept when none is registered."""
        for key in self.weight_view_aliases:
            if self.backend_key not in weights.native_views and key in (
                weights.native_views
            ):
                return weights.get_view(key)
        return weights.get_view(self.backend_key)

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        v = self._weight_view(weights)
        self._validate_prepared_weights(v)
        # Only the packed weights are expert-major; SFs are swizzled, alphas may broadcast.
        for key in ("w1_weight", "w2_weight"):
            prepared_experts = v[key].shape[0]
            if prepared_experts != self._local_num_experts:
                raise ValueError(
                    f"{self.backend_key} {key} prepared {prepared_experts} "
                    f"experts, expected {self._local_num_experts} rank-local ones."
                )

        hidden_states = act.hidden_states_q
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(
                f"{self.backend_key} requires BF16 hidden_states, "
                f"got {hidden_states.dtype}."
            )
        if hidden_states.device != self.device:
            raise ValueError(
                f"hidden_states is on {hidden_states.device}, expected {self.device}."
            )
        if hidden_states.ndim != 2:
            raise ValueError(
                "b12x hidden_states must have shape [num_tokens, hidden_size]."
            )
        prepared_hidden_size = int(v["w1_weight"].shape[2]) * 2
        prepared_intermediate_size = int(v["w2_weight"].shape[2]) * 2
        expected_w1_rows = prepared_intermediate_size * (
            2 if self.config.activation.is_gated else 1
        )
        if v["w1_weight"].shape[1] != expected_w1_rows:
            raise ValueError(
                f"{self.backend_key} prepared weights are incompatible with "
                f"activation {self.config.activation.type!r}."
            )
        if prepared_intermediate_size != self.config.experts.intermediate_size:
            raise ValueError(
                f"{self.backend_key} prepared intermediate size "
                f"{prepared_intermediate_size} does not match config "
                f"{self.config.experts.intermediate_size}."
            )
        if hidden_states.shape[1] != prepared_hidden_size:
            raise ValueError(
                f"hidden size {hidden_states.shape[1]} does not match prepared "
                f"weights ({prepared_hidden_size})."
            )
        _validate_prerouted_inputs(
            act,
            hidden_states.shape[0],
            self.config.routing.top_k,
            type(self).__name__,
        )
        if act.topk_weights.dtype != torch.float32:
            raise TypeError("b12x topk_weights must use torch.float32.")
        return self._pack_validated(hidden_states, act, v)

    def _pack_validated(self, hidden_states, act, v):
        self._prepared_weights = v
        self._ensure_inner(hidden_states.shape[1], hidden_states.shape[0])
        return [hidden_states, act.topk_ids, act.topk_weights]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError(f"{self.backend_key} supports only tactic -1.")
        if self._prepared_weights is None:
            raise RuntimeError("pack_inputs must be called before b12x forward.")
        if self._inner is None:
            raise RuntimeError("pack_inputs must initialize the b12x wrapper.")
        if len(inputs) != 3:
            raise ValueError("b12x runner expects [hidden, expert_ids, weights].")
        return self._inner.run(
            x=inputs[0],
            w1_weight=self._prepared_weights["w1_weight"],
            w1_weight_sf=self._prepared_weights["w1_weight_sf"],
            w1_alpha=self._prepared_weights["w1_alpha"],
            fc2_input_scale=self._prepared_weights.get("fc2_input_scale"),
            w2_weight=self._prepared_weights["w2_weight"],
            w2_weight_sf=self._prepared_weights["w2_weight_sf"],
            w2_alpha=self._prepared_weights["w2_alpha"],
            token_selected_experts=inputs[1],
            token_final_scales=inputs[2],
        )


class B12xNvfp4Runner(_B12xRunner):
    """Unified SM120/SM121 adapter for b12x NVFP4/W4A4 MoE."""

    backend_key = "b12x_nvfp4"
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
    supported_activation_classes = (SwiGLU, GeGLUTanh, ReLU2)
    required_weight_keys = (
        "w1_weight",
        "w1_weight_sf",
        "w1_alpha",
        "w2_weight",
        "w2_weight_sf",
        "w2_alpha",
        "fc2_input_scale",
    )


class B12xW4A16Runner(_B12xRunner):
    """Unified SM120/SM121 adapter for b12x W4A16 MoE.

    Supports expert parallelism over a contiguous expert shard
    (``ExpertConfig.local_expert_offset`` / ``local_num_experts``): each rank
    computes a zero-filled partial that the caller sums across the EP group.

    Weights: the ``b12x_w4a16`` view only (swizzled 128-row-padded block
    scales). The ``specialized_w4a16`` view stores scales row-major and
    unpadded, so it is NOT an alias: each candidate needs its own prepared
    view.
    """

    backend_key = "b12x_w4a16"
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.BF16),)
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLU,
        ReLU2,
    )
    supports_expert_parallelism = True
    required_weight_keys: ClassVar[tuple[str, ...]] = (
        "w1_weight",
        "w1_weight_sf",
        "w1_alpha",
        "w2_weight",
        "w2_weight_sf",
        "w2_alpha",
    )


class SpecializedW4A16Runner(B12xW4A16Runner):
    """Unified SM120 adapter that calls the specialized agent-generated
    NVFP4-W4A16 MoE kernels' own module directly
    (:mod:`flashinfer.fused_moe.specialized_moe_nvfp4_w4a16_sm120`); the
    kernels are not b12x kernels and do not route through ``b12x_fused_moe``
    or ``B12xMoEWrapper``.

    The runner serves EXACTLY the kernels' measured domain:
    ``check_support`` gates the fixed contract (E=128, top_k=6, hidden=2688,
    intermediate=1856, ReLU^2, SM120, CUDA >= 13.2 toolkit) and
    ``_accepts_shape`` admits only the allowlisted token counts, so
    ``MoELayer``'s ``backend=auto`` per-token-bucket shootout times the
    specialized kernels on matching buckets — as a first-class named
    candidate, including under autotune tuning mode — and never routes an
    out-of-allowlist call here. A refusal after acceptance raises (with the
    CUDA-graph warmup instruction for capture-state refusals) rather than
    silently serving the call with another kernel: a backend carries only
    its own behavior. The shootout times this runner under a CUDA graph like
    every other candidate: the timing helper runs each candidate eagerly
    before capturing it, which records the launch receipt capture requires.

    The ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` kill switch rejects the
    runner at support-check time and makes ``_accepts_shape`` decline every
    call. Weights: the ``specialized_w4a16`` view only (row-major group-16
    scales at the exact unpadded geometry, from
    :meth:`SpecializedW4A16Config.prepare_weights`). The stock
    ``b12x_w4a16`` view stores scales swizzled and 128-row-padded, so it is
    NOT an alias; ``accepts`` additionally verifies the registered view's
    shapes/dtypes/contiguity so an incompatible pack leaves this candidate
    ineligible instead of raising while the shootout profiles it.

    Weights travel with each packed call. Output and scratch are allocated
    on the forward stream, including in the graph-private pool at capture.
    """

    backend_key = "specialized_w4a16"
    single_flight_graph_replay: ClassVar[bool] = False
    supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.BF16),)
    # The kernels' contract is the non-gated ReLU^2 geometry only.
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        ReLU2,
    )
    supports_expert_parallelism = False

    def _check_support(self) -> None:
        # Generic checks only (quant pair, activation class, routing mode,
        # EP rejection): deliberately skip _B12xRunner's stock-path
        # requirements — the specialized kernels need neither the CuTe DSL
        # package nor SM121 support.
        # Fused shared experts are rejected first, as the Cake runner does:
        # these kernels serve ReLU2 only, and the base order would report
        # the activation before the shared-experts rejection.
        self._assert_shared_experts_supported()
        super(_B12xRunner, self)._check_support()

        from ..utils import get_compute_capability
        from .specialized_moe_nvfp4_w4a16_sm120 import _C, _disabled

        if _disabled():
            raise NotImplementedError(
                "the specialized W4A16 backend is disabled by "
                "FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1."
            )
        routing = self.config.routing
        intermediate = self.config.experts.intermediate_size
        if (
            routing.num_experts != _C["num_experts"]
            or routing.top_k != _C["top_k"]
            or intermediate != _C["intermediate_size"]
        ):
            raise NotImplementedError(
                f"the specialized W4A16 kernels serve only the contract "
                f"E={_C['num_experts']}, top_k={_C['top_k']}, "
                f"intermediate_size={_C['intermediate_size']}; got "
                f"E={routing.num_experts}, top_k={routing.top_k}, "
                f"intermediate_size={intermediate}."
            )
        if list(get_compute_capability(self.device)) != _C["compute_capability"]:
            raise RuntimeError(
                f"the specialized W4A16 kernels require "
                f"SM{_C['compute_capability'][0]}{_C['compute_capability'][1]}."
            )
        # cvt.rn.bf16x2.e2m1x2 needs a CUDA >= 13.2-line ptxas: reject the
        # backend here so MoELayer reports the reason and auto selects among
        # the remaining candidates instead of failing the JIT build later.
        try:
            from ..jit.cpp_ext import get_cuda_version

            _v = get_cuda_version()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"{type(self).__name__}: CUDA toolkit version probe failed "
                f"({type(exc).__name__})."
            ) from exc
        if (_v.major, _v.minor) < (13, 2):
            raise RuntimeError(
                f"{type(self).__name__} requires a CUDA >= 13.2 toolkit "
                f"(cvt.rn.bf16x2.e2m1x2); got {_v.major}.{_v.minor}."
            )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )
        # With JIT compilation disabled, a module absent from the prebuilt
        # cache cannot exist in this deployment: that is "unsupported here",
        # reported like the other rejections. Nothing is compiled by this
        # probe; with JIT enabled the module is compiled in build(), where a
        # failure propagates.
        import os

        if os.environ.get("FLASHINFER_DISABLE_JIT"):
            from ..jit.core import MissingJITCacheError
            from .specialized_moe_nvfp4_w4a16_sm120 import _module

            try:
                _module()
            except MissingJITCacheError as exc:
                raise NotImplementedError(
                    f"{type(self).__name__}: FLASHINFER_DISABLE_JIT is set and "
                    "the specialized module is not in the prebuilt JIT cache."
                ) from exc
        self.activation = "relu2"

    def _build(self) -> None:
        """No b12x wrapper: forward drives the specialized module directly.
        Build it at layer init, never inside a CUDA-graph capture. A failed
        JIT build propagates and fails layer construction, as for every
        other backend: it is never converted into a candidate rejection."""
        self._wrapper_cls = None
        from . import specialized_moe_nvfp4_w4a16_sm120 as _spec

        if _spec._is_capturing(self.device):
            raise RuntimeError(
                "construct SpecializedW4A16Runner before CUDA-graph capture"
            )
        _spec._module()

    @staticmethod
    def _view_matches_contract(view: Any) -> bool:
        """Cheap metadata check that ``view`` carries the kernels' documented
        row-major unpadded layout (shapes, dtypes, contiguity). Memory
        contents are unverifiable from metadata for any backend; this
        excludes every structurally incompatible view (in particular the
        swizzled 128-row-padded ``b12x_w4a16`` storage) at eligibility time."""
        from . import specialized_moe_nvfp4_w4a16_sm120 as _spec

        c = _spec._C
        E, H, I = c["num_experts"], c["hidden_size"], c["intermediate_size"]

        def _ok(t: Any, shape: tuple, dtype: torch.dtype) -> bool:
            return (
                isinstance(t, torch.Tensor)
                and tuple(t.shape) == shape
                and t.dtype == dtype
                and t.is_contiguous()
            )

        try:
            return (
                _ok(view["w1_weight"], (E, I, H // 2), torch.uint8)
                and _ok(view["w1_weight_sf"], (E, I, H // 16), torch.float8_e4m3fn)
                and _ok(view["w1_alpha"], (E,), torch.float32)
                and _ok(view["w2_weight"], (E, H, I // 2), torch.uint8)
                and _ok(view["w2_weight_sf"], (E, H, I // 16), torch.float8_e4m3fn)
                and _ok(view["w2_alpha"], (E,), torch.float32)
            )
        except (KeyError, TypeError):
            return False

    def accepts(self, act: MoEActivationPack, weights: MoEWeightPack) -> bool:
        """Eligible only with a registered, layout-compatible
        ``specialized_w4a16`` view: an absent or incompatible view declines
        the candidate before the cross-backend shootout profiles it."""
        view = weights.native_views.get(self.backend_key)
        if view is None or not self._view_matches_contract(view):
            return False
        return self._accepts_shape(act)

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        from . import specialized_moe_nvfp4_w4a16_sm120 as _spec

        if _spec._disabled():
            return False
        # Decline any pack the call-time guard would refuse, so it is
        # excluded before profiling and winner selection instead of raising
        # in forward (NVFP4xBF16 packs carry raw bf16 [T, H] activations).
        x = act.hidden_states_q
        if (
            x.dim() != 2
            or x.shape[1] != _spec._C["hidden_size"]
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return False
        t = act.num_tokens
        return t in _spec._T_EXACT or t >= _spec._T_MIN_LARGE

    def _pack_validated(self, hidden_states, act, v):
        return [
            hidden_states,
            act.topk_ids,
            act.topk_weights,
            *(v[key] for key in self.required_weight_keys),
        ]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError(f"{self.backend_key} supports only tactic -1.")
        if len(inputs) != 3 + len(self.required_weight_keys):
            raise ValueError(f"{self.backend_key}: expected inputs from pack_inputs.")
        x, expert_ids, routing_weights = inputs[:3]
        v = dict(zip(self.required_weight_keys, inputs[3:], strict=True))
        output = torch.empty_like(x)

        from . import specialized_moe_nvfp4_w4a16_sm120 as _spec

        ok, reasons = _spec.specialized_support_reasons(
            x,
            v["w1_weight"],
            v["w1_weight_sf"],
            v["w2_weight"],
            v["w2_weight_sf"],
            expert_ids,
            routing_weights,
            self.config.routing.num_experts,
            self.config.routing.top_k,
            w1_alpha=v["w1_alpha"],
            w2_alpha=v["w2_alpha"],
            output=output,
            activation=self.activation,
            quant_mode="w4a16",
            source_format="modelopt",
        )
        if ok:
            _spec.dispatch_stats["specialized"] += 1
            return _spec.run_specialized_moe_nvfp4_w4a16(
                x,
                v["w1_weight"],
                v["w1_weight_sf"],
                v["w1_alpha"],
                v["w2_weight"],
                v["w2_weight_sf"],
                v["w2_alpha"],
                expert_ids,
                routing_weights,
                output,
            )
        if any(reason.startswith("graph_capture") for reason in reasons):
            # Never dispatch an uncached/unwarmed variant under capture, and
            # never silently capture the slow fallback in its place.
            raise RuntimeError(
                f"{self.backend_key}: cannot serve this call during CUDA-graph "
                f"capture ({', '.join(reasons)}); run "
                "flashinfer.fused_moe.specialized_moe_nvfp4_w4a16_sm120."
                "warmup(...) before capturing."
            )
        # _accepts_shape and check_support admit only guard-passing calls,
        # so any other refusal here is a call-time state change. Raising
        # keeps the backend honest: it never serves a call with a different
        # kernel (a backend carries only its own behavior).
        _spec.fallback_reasons.append(tuple(reasons))
        raise RuntimeError(
            f"{self.backend_key}: the specialized kernels declined an "
            f"accepted call ({', '.join(reasons)})."
        )


class _W4A16LatentPackedInputs(list):
    """Tensor-list ABI plus the weight view local to one latent-MoE call.

    ``pack_inputs`` binds the prepared weight view to the object it returns
    (the ``MoERunner`` per-call metadata convention), so interleaved
    ``pack_inputs -> forward`` pairs cannot exchange weights. The autotuner's
    profiling path synthesizes plain tensor lists; ``launch_kwargs_for``
    carries the original packed call's view to those launches.
    """

    def __init__(self, inputs: List[torch.Tensor], *, weight_view) -> None:
        super().__init__(inputs)
        self.w4a16_latent_weight_view = weight_view


class W4A16MxFp4LatentRunner(MoERunner):
    """Unified SM90 adapter for the specialized W4A16 mxfp4 latent-MoE kernel.

    Adapts the flat :func:`~flashinfer.fused_moe.w4a16_mxfp4_moe.
    w4a16_mxfp4_latent_routed_moe` entry point to the :class:`MoELayer`
    runner protocol. Every dispatch goes through the flat op with
    ``backend="specialized"``, so its guards (argument consistency, 16-byte
    alignment, CUDA-graph rules, the
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE`` kill switch, dispatch stats)
    stay the single source of truth; this adapter re-encodes none of them.
    Under the kill switch this runner reports itself ineligible
    (``accepts`` → False) so the layer's winner selection never times a
    disabled backend: explicit ``backend="specialized"`` raises when killed,
    and the composable reference path belongs to the flat op (where killed
    ``backend="auto"`` callers are still served), not to the layer.

    The kernel is a fixed-geometry specialist; ``check_support`` pins the
    config to it (``num_experts`` = E_local, ``top_k``, ``intermediate_size``
    read from the flat module's constants) and ``_accepts_shape`` gates the
    per-call hidden size and token envelope, so a pack the kernel cannot
    serve never selects this runner. Expert parallelism is rejected: the
    flat API's global-id / rank-partial semantics are not routable through
    the layer.

    The op has a single fixed tactic (``get_valid_tactics`` → ``[-1]``).
    Only the flat ``backend="auto"`` form refuses tuning-mode calls (it must
    not be enumerated into flat-path tactic tables); the explicit
    ``backend="specialized"`` this runner dispatches runs under tuning mode,
    so ``MoELayer``'s cross-backend shootout times the real fixed-tactic
    dispatch with no tuner-state mutation.
    """

    backend_key = "w4a16_mxfp4_latent"
    supported_routing_modes = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
    )
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.BF16),)
    supported_activation_classes = (SiTU,)
    supports_expert_parallelism = False
    required_weight_keys: ClassVar[tuple[str, ...]] = (
        "w13_packed",
        "w13_scale",
        "w2_packed",
        "w2_scale",
    )

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tuning_config = TuningConfig()
        self._flat: Any = None

    def _check_activation_parameters(self) -> None:
        if (
            isinstance(self.config.activation, SiTU)
            and self.config.activation != SiTU()
        ):
            raise NotImplementedError(
                f"{type(self).__name__} supports only the canonical SiTU() "
                f"scales (gate_scale=4, linear_scale=25, no clamp), got "
                f"{self.config.activation!r}."
            )

    def _check_support(self) -> None:
        # Fused shared experts are rejected before the base checks, as the
        # Cake runner does: this kernel serves SiTU only, and the base order
        # would report the activation before the shared-experts rejection.
        self._assert_shared_experts_supported()
        super()._check_support()

        from . import w4a16_mxfp4_moe as _flat

        major, minor = get_compute_capability(self.device)
        if (major, minor) != (9, 0):
            raise RuntimeError(
                f"{type(self).__name__} requires SM90, got SM{major}{minor}."
            )
        routing = self.config.routing
        experts = self.config.experts
        if routing.num_experts != _flat._E_LOCAL:
            raise NotImplementedError(
                f"{type(self).__name__} is compiled for exactly "
                f"num_experts={_flat._E_LOCAL}, got {routing.num_experts}."
            )
        if routing.top_k != _flat._TOP_K:
            raise NotImplementedError(
                f"{type(self).__name__} is compiled for exactly "
                f"top_k={_flat._TOP_K}, got {routing.top_k}."
            )
        if experts.intermediate_size != _flat._I:
            raise NotImplementedError(
                f"{type(self).__name__} is compiled for exactly "
                f"intermediate_size={_flat._I}, got {experts.intermediate_size}."
            )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )

    def _build(self) -> None:
        """Bind the flat module; the JIT kernel builds on first dispatch."""
        from . import w4a16_mxfp4_moe as _flat

        self._flat = _flat

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        if self._flat is None:
            return False
        if self._flat._killed():
            # the kill switch disables the specialized kernel; a disabled
            # backend is ineligible rather than a winner-selection candidate
            # that raises (or, worse, times the composable reference path)
            return False
        hidden = act.hidden_states_q
        return (
            hidden.ndim == 2
            and hidden.shape[1] == self._flat._L
            and 0 < hidden.shape[0] <= self._flat._MAX_TOKENS
        )

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        view = weights.get_view(self.backend_key)
        missing = [key for key in self.required_weight_keys if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        flat = self._flat
        expected = {
            "w13_packed": (flat._E_LOCAL, 2 * flat._I, flat._L // 2),
            "w13_scale": (flat._E_LOCAL, 2 * flat._I, flat._L // flat._GROUP),
            "w2_packed": (flat._E_LOCAL, flat._L, flat._I // 2),
            "w2_scale": (flat._E_LOCAL, flat._L, flat._I // flat._GROUP),
        }
        for key, shape in expected.items():
            t = view[key]
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"{self.backend_key} weight {key} must be a tensor.")
            if tuple(t.shape) != shape or t.dtype is not torch.uint8:
                raise ValueError(
                    f"{self.backend_key} weight {key} must be uint8 {shape}, "
                    f"got {t.dtype} {tuple(t.shape)} — off the kernel's fixed "
                    "geometry. This runner never serves another kernel; "
                    "prepare the view with "
                    "W4A16MxFp4LatentConfig.prepare_weights."
                )
        hidden_states = act.hidden_states_q
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(
                f"{self.backend_key} requires BF16 hidden_states, "
                f"got {hidden_states.dtype}."
            )
        if hidden_states.device != self.device:
            raise ValueError(
                f"hidden_states is on {hidden_states.device}, expected {self.device}."
            )
        if hidden_states.ndim != 2 or hidden_states.shape[1] != flat._L:
            raise ValueError(
                f"{self.backend_key} hidden_states must be "
                f"[num_tokens, {flat._L}], got {tuple(hidden_states.shape)}."
            )
        _validate_prerouted_inputs(
            act,
            hidden_states.shape[0],
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32,),
            require_contiguous=True,
        )
        return _W4A16LatentPackedInputs(
            [hidden_states, act.topk_ids, act.topk_weights], weight_view=view
        )

    def launch_kwargs_for(self, inputs):
        return {"w4a16_latent_weight_view": inputs.w4a16_latent_weight_view}

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError(f"{self.backend_key} supports only tactic -1.")
        if len(inputs) != 3:
            raise ValueError(
                f"{self.backend_key} expects [hidden, topk_ids, topk_weights]."
            )
        view = getattr(inputs, "w4a16_latent_weight_view", None)
        if view is None:
            view = kwargs.get("w4a16_latent_weight_view")
        if view is None:
            raise RuntimeError(
                "w4a16_mxfp4_latent forward requires packed inputs or the "
                "original call's launch_kwargs_for(inputs)."
            )
        # The kernel module's own entry, with the backend named explicitly:
        # only the flat "auto" form refuses tuning-mode calls (it has no
        # tactic space to enumerate), so this runner needs no tuner-state
        # games while MoELayer times it as a first-class candidate.
        return self._flat.w4a16_mxfp4_latent_routed_moe(
            inputs[0],
            view["w13_packed"],
            view["w13_scale"],
            view["w2_packed"],
            view["w2_scale"],
            inputs[1],
            inputs[2],
            backend="specialized",
        )


# ---------------------------------------------------------------------------
# cuDNN grouped-GEMM runners
# ---------------------------------------------------------------------------
#
# A grouped GEMM multiplies contiguous row segments of one activation matrix by
# per-expert weights; segment ``e`` is ``rows[m_indptr[e]:m_indptr[e + 1]]``.
# The runners compose the flat API into the layer, one kernel per stage:
#
#     hidden_states [T, H], topk_ids / topk_weights [T, k]
#       (1) permute  sort the T*k assignments by expert (m_indptr, row maps),
#                    then gather token rows into that order
#       (2) gemm1    grouped_mm_*(permuted, W1, m_indptr) -> [rows, 2I | I]
#       (3) act      typed ActivationConfig -> [rows, I] bf16, requantized for a
#                    quantized gemm2 in a separate pass
#       (4) gemm2    grouped_mm_*(intermediate, W2, m_indptr) -> [rows, H]
#       (5) finalize out[t] = sum_k topk_weights[t, k] * rows[token_to_row[t, k]]

# Expert-segment tile of the block-scaled runners (cuDNN reads block scales in
# 128-row tiles) and the multiple their hidden_size and intermediate_size need.
_BLOCK_SCALE_TILE = 128
# Expert-segment tile of the BF16 and FP8 runners: the smallest moe_sort tile.
_PLAIN_SEGMENT_ROWS = 16
# The largest expert count and top-k moe_sort's routing kernels are compiled for.
_MOE_SORT_MAX_EXPERTS = 2048
_MOE_SORT_MAX_TOP_K = 32

# (gemm1, gemm2) plan indices of the fallback tactic
_FALLBACK_STAGE_TACTIC: tuple[int, int] = (-1, -1)


def _check_moe_sort_limits(name: str, config: MoEConfig) -> None:
    routing = config.routing
    if (
        routing.num_experts > _MOE_SORT_MAX_EXPERTS
        or routing.top_k > _MOE_SORT_MAX_TOP_K
    ):
        raise NotImplementedError(
            f"{name} routes with moe_sort, which supports up to "
            f"{_MOE_SORT_MAX_EXPERTS} experts and top_k {_MOE_SORT_MAX_TOP_K}, "
            f"got num_experts={routing.num_experts}, top_k={routing.top_k}."
        )


@dataclass
class _GroupedGemmLayout:
    """Expert-sorted row layout of one call; rows beyond ``m_indptr[-1]`` are padding."""

    m_indptr: torch.Tensor  # [E_local + 1] int32 segment offsets for grouped_mm_*
    token_to_row: torch.Tensor  # [T, k] int32 row of every assignment, -1 if non-local
    _row_expert: Optional[torch.Tensor] = None

    def row_expert(self, rows: int) -> torch.Tensor:
        """``[rows]`` local expert of every row (padding: the last expert), built on
        first use: only the per-expert dequant of the FP8 and NVFP4 runners reads it."""
        if self._row_expert is None:
            row = torch.arange(
                rows, dtype=self.m_indptr.dtype, device=self.m_indptr.device
            )
            self._row_expert = torch.searchsorted(
                self.m_indptr[1:], row, right=True
            ).clamp_(max=self.m_indptr.numel() - 2)
        return self._row_expert


def _scatter_rows(
    source: torch.Tensor, token_to_row: torch.Tensor, *, out: torch.Tensor
) -> torch.Tensor:
    """``out[token_to_row[t, j]] = source[t]``; the spare last row of ``out`` absorbs the -1 slots."""
    num_tokens, top_k = token_to_row.shape
    spare = out.shape[0] - 1
    rows = torch.where(
        token_to_row >= 0, token_to_row, torch.full_like(token_to_row, spare)
    )
    is_fp8 = out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    storage = out.view(torch.int8) if is_fp8 else out
    source_storage = source.view(torch.int8) if is_fp8 else source
    expanded = source_storage.unsqueeze(1).expand(-1, top_k, -1)
    storage.index_copy_(
        0, rows.reshape(-1).to(torch.int64), expanded.reshape(num_tokens * top_k, -1)
    )
    return out


def _dequant_rows_by_expert(
    out: torch.Tensor, per_expert: torch.Tensor, layout: _GroupedGemmLayout
) -> torch.Tensor:
    """Multiply every GEMM output row by its expert's dequant factor, in place."""
    return out.mul_(
        per_expert.index_select(0, layout.row_expert(out.shape[0]))[:, None]
    )


@dataclass
class _GroupedGemmWorkspace:
    """Stage buffers of one ``(token bucket, hidden_size)``, allocated on the
    bucket's first use, plus its ``moe_sort`` buffers. The GEMM2 output is
    allocated per call."""

    num_rows: int
    permuted_hidden_states: torch.Tensor  # [rows, H / k_pack], activation dtype
    gemm1_out: torch.Tensor  # [rows, 2I | I], the runner's _gemm1_out_dtype
    # [rows, I] bf16 activation output; only live rows are written, so padding
    # rows keep finite values from earlier calls. The FP8 runner rescales it in
    # place to requantize it.
    intermediate: torch.Tensor
    sort: dict[str, torch.Tensor]  # moe_sort out_* buffers
    # Block-scaled runners: token-major permuted scale rows with a spare last row
    # for the -1 slots, and their swizzled 128x4 copy that the GEMM1 graph reads.
    permuted_hidden_states_scale_rows: Optional[torch.Tensor] = None
    permuted_hidden_states_scale: Optional[torch.Tensor] = None


class _CudnnGroupedGemmRunnerBase(MoERunner):
    """Shared pipeline of the cuDNN grouped-GEMM MoE runners.

    permute (``moe_sort`` + ``moe_permute``)
    -> GEMM1
    -> activation (``moe_activation``)
    -> GEMM2
    -> finalize (``moe_unpermute``).

    Every expert segment is padded to ``_segment_alignment`` rows; padding rows
    are computed but never read back. Stage buffers hold the token bucket's
    worst-case row count and every stage covers all of it: the cuDNN grouped
    GEMM offsets (``_cudnn_moe_first_token_offset``: segment starts, or explicit
    boundaries ending at the buffer's row count) run the last expert's segment
    to the end of the buffer.
    """

    supported_routing_modes = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
    )
    supported_activation_classes = (SwiGLU, GeGLU, GELU, ReLU, SiLU, Identity)
    supports_expert_parallelism = True
    _num_top_tactics_per_stage: ClassVar[int] = 2
    _x_dtype: ClassVar[torch.dtype]
    _weight_dtype: ClassVar[torch.dtype]
    _supported_archs: ClassVar[tuple[int, ...]]
    _required_weight_keys: ClassVar[tuple[str, ...]]
    _expected_num_inputs: ClassVar[int]
    _segment_alignment: ClassVar[int] = _PLAIN_SEGMENT_ROWS
    # Packed-input index of the [E_local] float32 GEMM2 weight dequant, if any.
    _fc2_dequant_input: ClassVar[Optional[int]] = None
    # GEMM2's operand dtype: the bf16 activation output, or its E4M3
    # requantization for FP8.
    _intermediate_dtype: ClassVar[torch.dtype] = torch.bfloat16
    # GEMM1's stored output, the activation's input.
    _gemm1_out_dtype: ClassVar[torch.dtype] = torch.bfloat16
    _k_pack: ClassVar[int] = 1  # elements per stored byte along K (2 for packed FP4)

    def __init__(self, config: MoEConfig, device: torch.device) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires CUDA, got {device}.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        major, minor = get_compute_capability(self.device)
        self._device_arch = major * 10 + minor
        self._workspace_cache: dict[tuple[int, int], _GroupedGemmWorkspace] = {}
        self.tuning_config = TuningConfig()

    # --- lifecycle --------------------------------------------------------

    def _check_support(self) -> None:
        super()._check_support()
        if self.config.execution.enable_pdl is True:
            raise NotImplementedError(
                f"{type(self).__name__} does not support PDL launches."
            )
        if self._device_arch not in self._supported_archs:
            raise RuntimeError(
                f"{type(self).__name__} does not support SM{self._device_arch}; "
                f"supported architectures are {self._supported_archs}."
            )
        if self.config.quant.per_token_scale:
            raise NotImplementedError(
                f"{type(self).__name__} does not support per_token_scale=True; the "
                "cuDNN grouped GEMMs take no per-token activation scale."
            )
        if self.config.quant.swizzled_scale_factors is True:
            raise NotImplementedError(
                f"{type(self).__name__} reads token-major activation block scales "
                "only; swizzled_scale_factors=True is not supported."
            )
        intermediate_size = self.config.experts.intermediate_size
        # moe_activation moves the bf16 GEMM1 rows in 16-byte (8-element) copies.
        if intermediate_size % 8:
            raise NotImplementedError(
                f"{type(self).__name__} requires intermediate_size divisible by 8 "
                f"(the moe_activation kernel), got {intermediate_size}."
            )
        _check_moe_sort_limits(type(self).__name__, self.config)
        from ..grouped_mm.cudnn import _CUDNN_MOE_MIN_VERSION, _check_cudnn_version

        if self._runs_cudnn():
            _check_cudnn_version(_CUDNN_MOE_MIN_VERSION, f"{self.backend_key} MoE")

    def _runs_cudnn(self) -> bool:
        """Whether the grouped GEMMs run on cuDNN (not the SM8x dense GEMM)."""
        return True

    def _check_activation_parameters(self) -> None:
        activation = self.config.activation
        if isinstance(activation, SwiGLU) and (
            activation.alpha != 1.0
            or activation.beta != 0.0
            or activation.limit != DEFAULT_SWIGLU_LIMIT
        ):
            raise NotImplementedError(
                f"{type(self).__name__} requires SwiGLU with default alpha, beta "
                f"and limit (the moe_activation kernel), got {activation!r}."
            )

    def _build(self) -> None:
        """Load the ``moe_utils`` sort, permute, activation and finalize kernels."""
        from .cute_dsl.moe_utils import MoeActivationType, _get_moe_utils_module

        _get_moe_utils_module()
        self._moe_activation_type = MoeActivationType[self.config.activation.type.name]

    # --- geometry and workspace -------------------------------------------

    @property
    def _num_local_experts(self) -> int:
        experts = self.config.experts
        return (
            experts.local_num_experts
            if experts.local_num_experts is not None
            else self.config.routing.num_experts
        )

    @property
    def _gemm1_rows(self) -> int:
        return self.config.experts.intermediate_size * (
            2 if self.config.activation.is_gated else 1
        )

    def _activation_geometry(self, hidden_states: torch.Tensor) -> tuple[int, int]:
        return hidden_states.shape[0], hidden_states.shape[1] * self._k_pack

    def _layout_rows(self, num_tokens: int) -> int:
        """Rows of the expert-sorted layout: one per assignment, every expert
        segment padded to ``_segment_alignment``."""
        from .cute_dsl.moe_utils import get_max_num_permuted_tokens

        return get_max_num_permuted_tokens(
            num_tokens,
            self.config.routing.top_k,
            self._num_local_experts,
            self._segment_alignment,
        )

    def _ensure_workspace(
        self, num_tokens: int, hidden_size: int
    ) -> _GroupedGemmWorkspace:
        """Stage buffers for the token bucket of ``num_tokens``, allocated once per bucket."""
        self._require_built()
        ceiling = self.config.execution.tune_max_num_tokens
        if num_tokens > ceiling:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds tune_max_num_tokens={ceiling}."
            )
        bucket = map_to_hybrid_bucket(num_tokens, ceiling)
        key = (bucket, hidden_size)
        workspace = self._workspace_cache.get(key)
        if workspace is None:
            if self._is_current_stream_capturing():
                raise RuntimeError(
                    f"{type(self).__name__} workspace for token bucket {bucket} "
                    "must be allocated before CUDA Graph capture; warm this bucket first."
                )
            workspace = self._allocate_workspace(bucket, hidden_size)
            self._workspace_cache[key] = workspace
        return workspace

    def _is_current_stream_capturing(self) -> bool:
        with torch.cuda.device(self.device):
            return torch.cuda.is_current_stream_capturing()

    def _allocate_workspace(
        self, bucket: int, hidden_size: int
    ) -> _GroupedGemmWorkspace:
        """Stage and ``moe_sort`` buffers of one token bucket; the permuted and
        activation rows start zeroed so padding rows are finite."""
        from .cute_dsl.moe_utils import allocate_moe_sort_buffers

        def empty(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.empty(*shape, dtype=dtype, device=self.device)

        rows = self._layout_rows(bucket)
        return _GroupedGemmWorkspace(
            num_rows=rows,
            permuted_hidden_states=torch.zeros(
                rows,
                hidden_size // self._k_pack,
                dtype=self._x_dtype,
                device=self.device,
            ),
            gemm1_out=empty(rows, self._gemm1_rows, dtype=self._gemm1_out_dtype),
            intermediate=torch.zeros(
                rows,
                self.config.experts.intermediate_size,
                dtype=torch.bfloat16,
                device=self.device,
            ),
            sort=allocate_moe_sort_buffers(
                bucket,
                self.config.routing.num_experts,
                self.config.routing.top_k,
                num_local_experts=self._num_local_experts,
                tile_tokens_dim=self._segment_alignment,
                device=self.device,
            ),
        )

    # --- pack_inputs ------------------------------------------------------

    def _validate_input_count(self, inputs: Sequence[Any]) -> None:
        expected = self._expected_num_inputs + int(self.config.finalize.do_finalize)
        if len(inputs) != expected:
            raise ValueError(
                f"{type(self).__name__} expects {expected} inputs, got {len(inputs)}."
            )

    def _validate_hidden_states(self, hidden_states: torch.Tensor) -> tuple[int, int]:
        if hidden_states.dtype is not self._x_dtype:
            raise TypeError(
                f"{type(self).__name__} requires 2D {self._x_dtype} hidden_states_q, "
                f"got dtype={hidden_states.dtype}."
            )
        if hidden_states.ndim != 2:
            raise ValueError(
                f"{type(self).__name__} requires 2D {self._x_dtype} hidden_states_q, "
                f"got shape={tuple(hidden_states.shape)}."
            )
        if hidden_states.device != self.device or not hidden_states.is_contiguous():
            raise ValueError(
                f"{type(self).__name__} requires contiguous hidden states on {self.device}."
            )
        num_tokens, hidden_size = self._activation_geometry(hidden_states)
        if num_tokens == 0:
            raise NotImplementedError(
                f"{type(self).__name__} does not support zero tokens."
            )
        # Rows are whole 16-byte chunks (moe_permute's copy width) on every path.
        row_elements = 16 * self._k_pack // hidden_states.element_size()
        if hidden_size % row_elements:
            raise ValueError(
                f"{type(self).__name__} requires hidden_size divisible by "
                f"{row_elements} for {self._x_dtype} rows, got {hidden_size}."
            )
        return num_tokens, hidden_size

    def _pack_weight_inputs(
        self, view: dict[str, torch.Tensor], hidden_size: int
    ) -> List[torch.Tensor]:
        missing = [key for key in self._required_weight_keys if key not in view]
        if missing:
            raise KeyError(
                f"{self.backend_key} prepared weights are missing {missing}."
            )
        w1, w2 = view["fc1_expert_weights"], view["fc2_expert_weights"]
        pack = self._k_pack
        expected_w1 = (self._num_local_experts, self._gemm1_rows, hidden_size // pack)
        expected_w2 = (
            self._num_local_experts,
            hidden_size,
            self.config.experts.intermediate_size // pack,
        )
        if w1.dtype is not self._weight_dtype or w2.dtype is not self._weight_dtype:
            raise TypeError(
                f"{self.backend_key} prepared weights must be {self._weight_dtype}, "
                f"got {w1.dtype}/{w2.dtype}."
            )
        if tuple(w1.shape) != expected_w1 or tuple(w2.shape) != expected_w2:
            raise ValueError(
                f"{self.backend_key} weight shapes {tuple(w1.shape)}/{tuple(w2.shape)} "
                f"!= expected {expected_w1}/{expected_w2}."
            )
        for tensor in (w1, w2):
            if tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError(
                    f"{self.backend_key} prepared weights must be contiguous on {self.device}."
                )
        return [w1, w2]

    def _require_view_tensor(
        self,
        view: dict[str, torch.Tensor],
        name: str,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        tensor = view[name]
        if tensor.dtype is not dtype or tuple(tensor.shape) != shape:
            raise ValueError(
                f"{self.backend_key} {name} must be {dtype} {shape}, "
                f"got {tensor.dtype} {tuple(tensor.shape)}."
            )
        if tensor.device != self.device or not tensor.is_contiguous():
            raise ValueError(
                f"{self.backend_key} {name} must be contiguous on {self.device}."
            )
        return tensor

    def _pack_extra_inputs(
        self, act: MoEActivationPack, view: dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        """Validated inputs appended after the five base ones (scale tensors)."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _pack_extra_inputs."
        )

    def _token_sized_extra_inputs(self) -> tuple[int, ...]:
        """Packed-input indices beyond the first three whose dim 0 is the token count."""
        return ()

    def _prepare_tuning_inputs(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Give synthesized profiles a valid, balanced routing over the local experts."""
        num_tokens, hidden_size = self._activation_geometry(inputs[0])
        self._ensure_workspace(num_tokens, hidden_size)
        top_k = self.config.routing.top_k
        offset = self.config.experts.local_expert_offset
        assignments = torch.arange(
            num_tokens * top_k, dtype=torch.int32, device=inputs[1].device
        ).reshape(num_tokens, top_k)
        inputs[1].copy_(assignments % self._num_local_experts + offset)
        inputs[2].fill_(1.0 / top_k)
        return inputs

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        if act.routing_input_mode not in self.supported_routing_modes:
            raise NotImplementedError(
                f"{type(self).__name__} supports pre-routed packs only "
                f"(PackedPrecomputed / UnpackedPrecomputed), got {act.routing_input_mode!r}."
            )
        if act.per_token_scale is not None:
            raise ValueError(
                f"{type(self).__name__} takes no per_token_scale; the cuDNN grouped "
                "GEMMs have no per-token activation scale input."
            )
        # The cuDNN-specific reasons above come first; the shared pack contract is
        # the common gate every unified runner passes through (see
        # tests/moe/test_unified_moe_pack_contract.py).
        self._validate_pack_contract(act)
        num_tokens, hidden_size = self._validate_hidden_states(act.hidden_states_q)
        _validate_prerouted_inputs(
            act,
            num_tokens,
            self.config.routing.top_k,
            type(self).__name__,
            allowed_weights_dtypes=(torch.float32, torch.bfloat16),
            require_contiguous=True,
        )
        view = weights.get_view(self.backend_key)
        weight_inputs = self._pack_weight_inputs(view, hidden_size)
        extra_inputs = self._pack_extra_inputs(act, view)
        self._ensure_workspace(num_tokens, hidden_size)
        # Packed routing narrows the weights to BF16; unpacked routing hands the
        # caller's tensor through unchanged.
        topk_weights = (
            act.topk_weights
            if act.routing_input_mode is RoutingInputMode.UnpackedPrecomputed
            else act.topk_weights.to(torch.bfloat16)
        )
        inputs = [
            act.hidden_states_q,
            act.topk_ids,
            topk_weights,
            *weight_inputs,
            *extra_inputs,
        ]
        if self.config.finalize.do_finalize:
            inputs.append(
                torch.empty(
                    num_tokens, hidden_size, dtype=torch.bfloat16, device=self.device
                )
            )
        return inputs

    def tuning_config_for(self, inputs: List[torch.Tensor]) -> TuningConfig:
        token_sized = [0, 1, 2, *self._token_sized_extra_inputs()]
        if self.config.finalize.do_finalize:
            token_sized.append(len(inputs) - 1)
        ceiling = self.config.execution.tune_max_num_tokens
        return TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=tuple(token_sized),
                    dim_idx=(0,) * len(token_sized),
                    gen_tuning_buckets=(
                        map_to_hybrid_bucket(inputs[0].shape[0], ceiling),
                    ),
                    map_to_tuning_buckets=make_hybrid_bucket_mapper(ceiling),
                ),
            ),
            use_cuda_graph=True,
            inputs_pre_hook=self._prepare_tuning_inputs,
        )

    # --- execution --------------------------------------------------------

    def _layout_from_moe_sort(
        self,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        workspace: _GroupedGemmWorkspace,
    ) -> _GroupedGemmLayout:
        """Segments from ``moe_sort``'s tile tables; tiles at or beyond ``num_non_exiting_tiles`` are unused."""
        from .cute_dsl.moe_utils import moe_sort

        tile = self._segment_alignment
        num_local_experts = self._num_local_experts
        tile_expert, _, token_to_row, _, _, num_tiles = moe_sort(
            topk_ids,
            topk_weights,
            self.config.routing.num_experts,
            self.config.routing.top_k,
            local_expert_offset=self.config.experts.local_expert_offset,
            num_local_experts=num_local_experts,
            tile_tokens_dim=tile,
            **workspace.sort,
        )
        device = topk_ids.device
        tile_in_use = torch.arange(tile_expert.numel(), device=device) < num_tiles
        # Unused tiles count for no expert.
        tile_expert = torch.where(
            tile_in_use, tile_expert, torch.full_like(tile_expert, num_local_experts)
        )
        tiles_per_expert = torch.zeros(
            num_local_experts + 1, dtype=torch.int32, device=device
        ).index_add_(0, tile_expert.long(), torch.ones_like(tile_expert))
        m_indptr = torch.cat(
            (
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.cumsum(tiles_per_expert[:num_local_experts], 0, dtype=torch.int32)
                * tile,
            )
        )
        token_to_row = token_to_row[: topk_ids.shape[0]]
        if not self.config.finalize.do_finalize:
            # The sort buffer is rewritten by the next call while the returned
            # unfinalized triple stays with the caller.
            token_to_row = token_to_row.clone()
        return _GroupedGemmLayout(m_indptr=m_indptr, token_to_row=token_to_row)

    def _permute(
        self, inputs: List[torch.Tensor]
    ) -> tuple[_GroupedGemmLayout, _GroupedGemmWorkspace]:
        hidden_states, topk_ids, topk_weights = inputs[:3]
        workspace = self._ensure_workspace(*self._activation_geometry(hidden_states))
        from .cute_dsl.moe_utils import moe_permute

        layout = self._layout_from_moe_sort(topk_ids, topk_weights, workspace)
        sort = workspace.sort
        moe_permute(
            hidden_states,
            workspace.permuted_hidden_states,
            sort["out_tile_idx_to_mn_limit"],
            sort["out_permuted_idx_to_expanded_idx"],
            sort["out_num_non_exiting_tiles"],
            workspace.num_rows,
            self.config.routing.top_k,
            self._segment_alignment,
        )
        return layout, workspace

    def _run_plan(
        self,
        stage: int,
        tactic: int,
        run: Callable[[int], Optional[torch.Tensor]],
    ) -> torch.Tensor:
        """``run(tactic)``; a plan index beyond cuDNN's count for this shape runs the heuristic plan."""
        result = run(tactic)
        if result is not None:
            return result
        warnings.warn(
            f"{self.backend_key} GEMM{stage} tactic {tactic} is not a cuDNN "
            "execution-plan index for this shape on this device; running the "
            "heuristic plan instead.",
            stacklevel=2,
        )
        return run(-1)

    def _gemm1(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        tactic: int,
    ) -> torch.Tensor:
        """GEMM1 into ``workspace.gemm1_out``; returns the dequantized ``[rows, 2I | I]`` BF16 rows."""
        raise NotImplementedError(f"{type(self).__name__} must implement _gemm1.")

    def _activate(
        self,
        gemm1_out: torch.Tensor,
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        inputs: List[torch.Tensor],
    ) -> torch.Tensor:
        """Activation of the live rows into ``workspace.intermediate``; gated
        activations read GEMM1's [up | gate] halves from the canonical fc1 row order."""
        from .cute_dsl.moe_utils import moe_activation

        sort = workspace.sort
        moe_activation(
            gemm1_out,
            workspace.intermediate,
            sort["out_tile_idx_to_mn_limit"],
            sort["out_num_non_exiting_tiles"],
            self._moe_activation_type,
            workspace.num_rows,
            self._segment_alignment,
        )
        return workspace.intermediate

    def _gemm2(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        intermediate: torch.Tensor,
        tactic: int,
    ) -> torch.Tensor:
        """GEMM2 of ``intermediate``; returns new ``[rows, H]`` BF16 rows (per-expert dequant pending)."""
        raise NotImplementedError(f"{type(self).__name__} must implement _gemm2.")

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> Any:
        self._require_built()
        self._validate_input_count(inputs)
        if tactic == -1 or tactic is None:
            gemm1_tactic, gemm2_tactic = _FALLBACK_STAGE_TACTIC
        elif isinstance(tactic, (tuple, list)) and len(tactic) == 2:
            gemm1_tactic, gemm2_tactic = int(tactic[0]), int(tactic[1])
        else:
            raise ValueError(
                "cuDNN grouped-GEMM tactic must be -1 or a (gemm1, gemm2) pair, "
                f"got {tactic!r}."
            )
        _, topk_ids, topk_weights = inputs[:3]
        layout, workspace = self._permute(inputs)
        gemm1_out = self._gemm1(inputs, layout, workspace, gemm1_tactic)
        intermediate = self._activate(gemm1_out, layout, workspace, inputs)
        gemm2_out = self._gemm2(inputs, layout, workspace, intermediate, gemm2_tactic)
        fc2_dequant = (
            None if self._fc2_dequant_input is None else inputs[self._fc2_dequant_input]
        )
        if not self.config.finalize.do_finalize:
            if fc2_dequant is not None:
                _dequant_rows_by_expert(gemm2_out, fc2_dequant, layout)
            return [gemm2_out, topk_weights, layout.token_to_row.reshape(-1)]
        if fc2_dequant is not None:
            # GEMM2's per-expert dequant rides on the routing weights of the
            # finalize (a [T, k] product) instead of a pass over the [rows, H]
            # output; slots of non-local experts are skipped by the finalize.
            local = topk_ids.long() - self.config.experts.local_expert_offset
            topk_weights = (
                topk_weights.float()
                * fc2_dequant[local.clamp(0, self._num_local_experts - 1)]
            )
        from .cute_dsl.moe_utils import moe_unpermute

        out = inputs[-1]
        num_tokens, top_k = topk_ids.shape
        moe_unpermute(
            gemm2_out, out, layout.token_to_row, topk_weights, num_tokens, top_k
        )
        return out

    # --- autotuning -------------------------------------------------------

    def _plan_indices(self, a: torch.Tensor, weights: torch.Tensor) -> List[Any]:
        """``range(plan_count)`` of the plain graph for these operand shapes, ``[-1]`` when none."""
        from ..grouped_mm.cudnn import _cudnn_moe_grouped_gemm_plan_count

        m_indptr = torch.zeros(
            self._num_local_experts + 1, dtype=torch.int32, device=self.device
        )
        count = _cudnn_moe_grouped_gemm_plan_count(
            a, weights, m_indptr, out_dtype=torch.bfloat16
        )
        return list(range(count)) if count > 0 else [-1]

    def _block_scale_plan_indices(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        a_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        block_size: int,
    ) -> List[Any]:
        """``_plan_indices`` for the block-scaled graphs."""
        from ..grouped_mm.cudnn import _cudnn_moe_block_scale_grouped_gemm_plan_count

        m_indptr = torch.zeros(
            self._num_local_experts + 1, dtype=torch.int32, device=self.device
        )
        count = _cudnn_moe_block_scale_grouped_gemm_plan_count(
            a,
            weights,
            a_scale,
            weight_scale,
            m_indptr,
            out_dtype=torch.bfloat16,
            block_size=block_size,
        )
        return list(range(count)) if count > 0 else [-1]

    def _stage_tactics(self, inputs: List[torch.Tensor], stage: int) -> List[Any]:
        """Valid tactics of GEMM ``stage`` (1 or 2) for the bucket shape of ``inputs``."""
        workspace = self._ensure_workspace(*self._activation_geometry(inputs[0]))
        a = (
            workspace.permuted_hidden_states
            if stage == 1
            else torch.empty(
                workspace.num_rows,
                self.config.experts.intermediate_size,
                dtype=self._intermediate_dtype,
                device=self.device,
            )
        )
        return self._plan_indices(a, inputs[2 + stage])

    def get_valid_tactics(self, inputs: List[torch.Tensor], _profile: Any) -> List[Any]:
        """Rank each GEMM's plans on its own (the other GEMM at -1), then pair the top
        ``_num_top_tactics_per_stage`` of each and add the all-heuristic fallback.
        """
        self._require_built()
        self._validate_input_count(inputs)
        # The tuning hook rewrites the routing and activation scales; rank on
        # copies so the caller's tensors stay untouched.
        inputs = list(inputs)
        for index in (1, 2, *self._token_sized_extra_inputs()):
            inputs[index] = inputs[index].clone()
        tuner = AutoTuner.get()
        tuning_config = TuningConfig(
            use_cuda_graph=True, inputs_pre_hook=self._prepare_tuning_inputs
        )
        prefix = f"moe_{self.backend_key}_sm{self._device_arch}"
        ranked = []
        for stage in (1, 2):
            tactics = tuner.rank_tactics(
                f"{prefix}_gemm{stage}",
                [_GroupedGemmStageRunner(self, stage)],
                tuning_config,
                inputs,
                k=self._num_top_tactics_per_stage,
            )
            ranked.append([int(t) for t in tactics])
        pairs = list(dict.fromkeys((g1, g2) for g1 in ranked[0] for g2 in ranked[1]))
        if _FALLBACK_STAGE_TACTIC not in pairs:
            pairs.append(_FALLBACK_STAGE_TACTIC)
        return pairs

    def _cache_key_extras(self) -> tuple:
        extras = super()._cache_key_extras() + (self._device_arch,)
        if not self._runs_cudnn():
            return extras
        # Plan indices are only meaningful for the cuDNN build that produced them.
        import cudnn

        return extras + (int(cudnn.backend_version()),)


class CudnnGroupedGemmBf16Runner(_CudnnGroupedGemmRunnerBase):
    """BF16 MoE over ``grouped_mm_bf16``; no extra packed inputs."""

    backend_key = "cudnn_grouped_gemm_bf16"
    supported_quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)
    _x_dtype = torch.bfloat16
    _weight_dtype = torch.bfloat16
    _supported_archs: ClassVar[tuple[int, ...]] = _CUDNN_GROUPED_GEMM_BF16_ARCHS
    _required_weight_keys = ("fc1_expert_weights", "fc2_expert_weights")
    _expected_num_inputs = 5

    def _pack_extra_inputs(
        self, act: MoEActivationPack, view: dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} BF16 activations do not use hidden_states_scale."
            )
        return []

    def _gemm1(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_bf16

        return self._run_plan(
            1,
            tactic,
            lambda plan: grouped_mm_bf16(
                workspace.permuted_hidden_states,
                inputs[3],
                layout.m_indptr,
                out=workspace.gemm1_out,
                tactic=plan,
            ),
        )

    def _gemm2(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        intermediate: torch.Tensor,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_bf16

        return self._run_plan(
            2,
            tactic,
            lambda plan: grouped_mm_bf16(
                intermediate, inputs[4], layout.m_indptr, tactic=plan
            ),
        )


class CudnnGroupedGemmFp8PerTensorRunner(_CudnnGroupedGemmRunnerBase):
    """FP8 per-tensor MoE over ``grouped_mm_fp8``.

    The canonical per-tensor FP8 pack (no activation scale); the view carries
    the folded static scales. GEMM1 rows are scaled by ``fc1_dequant_scale``,
    the bf16 intermediate is requantized to E4M3 with ``fc2_act_quant_scale``
    before GEMM2, and the finalize applies ``fc2_dequant_scale``.
    Extra packed inputs: ``[fc1_dequant_scale, fc2_act_quant_scale, fc2_dequant_scale]``.
    """

    backend_key = "cudnn_grouped_gemm_fp8_per_tensor"
    supported_quant_variants = ((QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),)
    _x_dtype = torch.float8_e4m3fn
    _weight_dtype = torch.float8_e4m3fn
    _supported_archs = _CUDNN_GROUPED_GEMM_FP8_ARCHS
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_dequant_scale",
        "fc2_act_quant_scale",
        "fc2_dequant_scale",
    )
    _expected_num_inputs = 8
    _fc2_dequant_input = 7
    _fc2_act_quant_scale_input = 6  # the static E4M3 requantization scale
    _intermediate_dtype = torch.float8_e4m3fn

    def _runs_cudnn(self) -> bool:  # SM80 to SM87 run grouped_mm_fp8 without cuDNN
        return not 80 <= self._device_arch < 89

    def _pack_extra_inputs(
        self, act: MoEActivationPack, view: dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} activations do not use hidden_states_scale; "
                "the static multipliers live in the weight view."
            )
        expected = (self._num_local_experts,)
        return [
            self._require_view_tensor(
                view, "fc1_dequant_scale", dtype=torch.float32, shape=expected
            ),
            self._require_view_tensor(
                view, "fc2_act_quant_scale", dtype=torch.float32, shape=()
            ),
            self._require_view_tensor(
                view, "fc2_dequant_scale", dtype=torch.float32, shape=expected
            ),
        ]

    def _gemm1(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_fp8

        out = self._run_plan(
            1,
            tactic,
            lambda plan: grouped_mm_fp8(
                workspace.permuted_hidden_states,
                inputs[3],
                layout.m_indptr,
                out=workspace.gemm1_out,
                tactic=plan,
            ),
        )
        return _dequant_rows_by_expert(out, inputs[5], layout)

    def _gemm2(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        intermediate: torch.Tensor,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_fp8

        # Requantize in place on the scratch intermediate, so the only new
        # buffer is the E4M3 operand.
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        quantized = (
            intermediate.mul_(inputs[self._fc2_act_quant_scale_input])
            .clamp_(-fp8_max, fp8_max)
            .to(torch.float8_e4m3fn)
        )
        return self._run_plan(
            2,
            tactic,
            lambda plan: grouped_mm_fp8(
                quantized, inputs[4], layout.m_indptr, tactic=plan
            ),
        )


class _CudnnGroupedGemmBlockScaleRunnerBase(_CudnnGroupedGemmRunnerBase):
    """Block-scaled runners: pre-quantized activations with token-major block
    scales (``hidden_states_scale [M, H // _block_size]``, the last extra input),
    128-row expert segments and sizes divisible by 128. The permuted scale rows
    are swizzled into cuDNN's 128x4 layout for GEMM1; the intermediate is
    quantized straight into that layout for GEMM2. Subclasses declare
    ``_block_size`` and ``_block_scale_dtype``.
    """

    _segment_alignment = _BLOCK_SCALE_TILE
    _block_size: ClassVar[int]
    _block_scale_dtype: ClassVar[torch.dtype]

    @property
    def _hidden_states_scale_input(self) -> int:
        """Packed-input index of the activation block scales: the last extra input."""
        return self._expected_num_inputs - 1

    def _token_sized_extra_inputs(self) -> tuple[int, ...]:
        return (self._hidden_states_scale_input,)

    def _prepare_tuning_inputs(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        inputs = super()._prepare_tuning_inputs(inputs)
        scale = inputs[self._hidden_states_scale_input]
        scale.fill_(127 if scale.dtype == torch.uint8 else 1.0)
        return inputs

    def _allocate_workspace(
        self, bucket: int, hidden_size: int
    ) -> _GroupedGemmWorkspace:
        """Add the permuted scale rows with one spare row for the -1 slots."""
        workspace = super()._allocate_workspace(bucket, hidden_size)
        workspace.permuted_hidden_states_scale_rows = torch.zeros(
            workspace.num_rows + 1,
            hidden_size // self._block_size,
            dtype=self._block_scale_dtype,
            device=self.device,
        )
        # Native cuDNN block-scale plans need the captured scale address to
        # remain valid across repeated graph captures. Keep it in the bucket's
        # workspace instead of replacing it with a new tensor on every call.
        workspace.permuted_hidden_states_scale = torch.empty(
            workspace.num_rows,
            hidden_size // self._block_size,
            dtype=self._block_scale_dtype,
            device=self.device,
        )
        return workspace

    def _stage_tactics(self, inputs: List[torch.Tensor], stage: int) -> List[Any]:
        workspace = self._ensure_workspace(*self._activation_geometry(inputs[0]))
        rows = workspace.num_rows
        k = (
            self._activation_geometry(inputs[0])[1]
            if stage == 1
            else self.config.experts.intermediate_size
        )
        a = torch.empty(
            rows, k // self._k_pack, dtype=self._x_dtype, device=self.device
        )
        a_scale = torch.empty(
            rows,
            k // self._block_size,
            dtype=self._block_scale_dtype,
            device=self.device,
        )
        return self._block_scale_plan_indices(
            a,
            inputs[2 + stage],
            a_scale,
            inputs[4 + stage],
            block_size=self._block_size,
        )

    def _runs_cudnn(
        self,
    ) -> bool:  # SM8x runs the block-scaled grouped GEMMs without cuDNN
        return self._device_arch // 10 != 8

    def _check_support(self) -> None:
        super()._check_support()
        from ..grouped_mm.cudnn import (
            _check_cudnn_version,
            _cudnn_moe_block_scale_min_version,
        )

        if self._runs_cudnn():
            _check_cudnn_version(
                _cudnn_moe_block_scale_min_version(self._device_arch),
                f"{self.backend_key} MoE on SM{self._device_arch}",
            )
        intermediate_size = self.config.experts.intermediate_size
        if intermediate_size % _BLOCK_SCALE_TILE:
            raise NotImplementedError(
                f"{type(self).__name__} requires intermediate_size divisible by "
                f"{_BLOCK_SCALE_TILE}, got {intermediate_size}."
            )

    def _validate_hidden_states(self, hidden_states: torch.Tensor) -> tuple[int, int]:
        num_tokens, hidden_size = super()._validate_hidden_states(hidden_states)
        if hidden_size % _BLOCK_SCALE_TILE:
            raise ValueError(
                f"{type(self).__name__} requires hidden_size divisible by "
                f"{_BLOCK_SCALE_TILE}, got {hidden_size}."
            )
        return num_tokens, hidden_size

    def _pack_hidden_states_scale(
        self, act: MoEActivationPack, hidden_size: int
    ) -> torch.Tensor:
        """The pack's token-major ``[M, H // block]`` scales (``uint8`` or ``float8_e4m3fn`` storage)."""
        scale = act.hidden_states_scale
        expected = (act.hidden_states_q.shape[0], hidden_size // self._block_size)
        if (
            scale is None
            or scale.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or tuple(scale.shape) != expected
        ):
            got = None if scale is None else (scale.dtype, tuple(scale.shape))
            raise ValueError(
                f"{type(self).__name__} requires hidden_states_scale as token-major "
                f"uint8 or float8_e4m3fn block scales of shape {expected}, got {got}."
            )
        if scale.device != self.device or not scale.is_contiguous():
            raise ValueError(
                f"{type(self).__name__} requires contiguous hidden_states_scale on "
                f"{self.device}."
            )
        return scale.view(self._block_scale_dtype)

    def _permute(
        self, inputs: List[torch.Tensor]
    ) -> tuple[_GroupedGemmLayout, _GroupedGemmWorkspace]:
        """Scatter the token-major scale rows into expert order, then swizzle them."""
        layout, workspace = super()._permute(inputs)
        assert workspace.permuted_hidden_states_scale_rows is not None
        _scatter_rows(
            inputs[self._hidden_states_scale_input],
            layout.token_to_row,
            out=workspace.permuted_hidden_states_scale_rows,
        )
        # cuDNN's swizzled 128x4 layout. The rows are a multiple of 128 and the
        # columns of 4 (128-row segments, hidden_size % 128 == 0), so the
        # swizzled buffer has exactly the row-major one's size.
        from ..quantization.fp4_quantization import block_scale_interleave

        scale_rows = workspace.permuted_hidden_states_scale_rows[: workspace.num_rows]
        assert workspace.permuted_hidden_states_scale is not None
        block_scale_interleave(
            scale_rows.view(torch.uint8),
            out=workspace.permuted_hidden_states_scale.view(torch.uint8).view(-1),
        )
        return layout, workspace


class CudnnGroupedGemmMxfp8Runner(_CudnnGroupedGemmBlockScaleRunnerBase):
    """MXFP8 MoE over ``grouped_mm_mxfp8``.

    E4M3 rows with UE8M0 ``uint8 [M, H // 32]`` token-major scales; E4M3 weights
    with UE8M0 block scales per expert.
    Extra packed inputs: ``[fc1_weight_scale, fc2_weight_scale, hidden_states_scale]``.
    """

    backend_key = "cudnn_grouped_gemm_mxfp8"
    supported_quant_variants = ((QuantFormat.MXFP8, QuantFormat.MXFP8),)
    _x_dtype = torch.float8_e4m3fn
    _weight_dtype = torch.float8_e4m3fn
    _supported_archs = _CUDNN_GROUPED_GEMM_MXFP8_ARCHS
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_weight_scale",
        "fc2_weight_scale",
    )
    _expected_num_inputs = 8
    _block_size = 32
    _block_scale_dtype = torch.uint8

    def _pack_extra_inputs(
        self, act: MoEActivationPack, view: dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        hidden_size = act.hidden_states_q.shape[1]
        num_experts = self._num_local_experts
        intermediate_size = self.config.experts.intermediate_size
        return [
            self._require_view_tensor(
                view,
                "fc1_weight_scale",
                dtype=torch.uint8,
                shape=(num_experts, self._gemm1_rows, hidden_size // self._block_size),
            ),
            self._require_view_tensor(
                view,
                "fc2_weight_scale",
                dtype=torch.uint8,
                shape=(num_experts, hidden_size, intermediate_size // self._block_size),
            ),
            self._pack_hidden_states_scale(act, hidden_size),
        ]

    def _gemm1(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_mxfp8

        assert workspace.permuted_hidden_states_scale is not None
        return self._run_plan(
            1,
            tactic,
            lambda plan: grouped_mm_mxfp8(
                workspace.permuted_hidden_states,
                inputs[3],
                workspace.permuted_hidden_states_scale,
                inputs[5],
                layout.m_indptr,
                out=workspace.gemm1_out,
                tactic=plan,
            ),
        )

    def _gemm2(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        intermediate: torch.Tensor,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_mxfp8
        from .prepare import _quantize_mxfp8_rows

        quantized, scale = _quantize_mxfp8_rows(intermediate)
        return self._run_plan(
            2,
            tactic,
            lambda plan: grouped_mm_mxfp8(
                quantized,
                inputs[4],
                scale,
                inputs[6],
                layout.m_indptr,
                tactic=plan,
            ),
        )


class CudnnGroupedGemmNvfp4Runner(_CudnnGroupedGemmBlockScaleRunnerBase):
    """NVFP4 MoE over ``grouped_mm_fp4`` (16-wide blocks).

    Packed E2M1 ``uint8 [M, H // 2]`` rows with ``float8_e4m3fn [M, H // 16]``
    token-major scales and a global scale of one; packed E2M1 weights with E4M3
    block scales and one global dequant per expert. The intermediate is
    requantized with a global scale of one.
    Extra packed inputs: ``[fc1_weight_scale, fc2_weight_scale, fc1_dequant,
    fc2_dequant, hidden_states_scale]``.
    """

    backend_key = "cudnn_grouped_gemm_nvfp4"
    supported_quant_variants = ((QuantFormat.NVFP4, QuantFormat.NVFP4),)
    _x_dtype = torch.uint8
    _weight_dtype = torch.uint8
    _k_pack = 2
    _supported_archs = _CUDNN_GROUPED_GEMM_FP4_ARCHS
    _required_weight_keys = (
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_weight_scale",
        "fc2_weight_scale",
        "fc1_dequant",
        "fc2_dequant",
    )
    _expected_num_inputs = 10
    _fc2_dequant_input = 8
    _block_size = 16
    _block_scale_dtype = torch.float8_e4m3fn

    def _pack_extra_inputs(
        self, act: MoEActivationPack, view: dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        hidden_size = act.hidden_states_q.shape[1] * self._k_pack
        num_experts = self._num_local_experts
        intermediate_size = self.config.experts.intermediate_size
        return [
            self._require_view_tensor(
                view,
                "fc1_weight_scale",
                dtype=torch.float8_e4m3fn,
                shape=(num_experts, self._gemm1_rows, hidden_size // self._block_size),
            ),
            self._require_view_tensor(
                view,
                "fc2_weight_scale",
                dtype=torch.float8_e4m3fn,
                shape=(num_experts, hidden_size, intermediate_size // self._block_size),
            ),
            self._require_view_tensor(
                view, "fc1_dequant", dtype=torch.float32, shape=(num_experts,)
            ),
            self._require_view_tensor(
                view, "fc2_dequant", dtype=torch.float32, shape=(num_experts,)
            ),
            self._pack_hidden_states_scale(act, hidden_size),
        ]

    def _gemm1(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_fp4

        assert workspace.permuted_hidden_states_scale is not None
        out = self._run_plan(
            1,
            tactic,
            lambda plan: grouped_mm_fp4(
                workspace.permuted_hidden_states,
                inputs[3],
                workspace.permuted_hidden_states_scale,
                inputs[5],
                layout.m_indptr,
                out=workspace.gemm1_out,
                block_size=self._block_size,
                tactic=plan,
            ),
        )
        return _dequant_rows_by_expert(out, inputs[7], layout)

    def _gemm2(
        self,
        inputs: List[torch.Tensor],
        layout: _GroupedGemmLayout,
        workspace: _GroupedGemmWorkspace,
        intermediate: torch.Tensor,
        tactic: int,
    ) -> torch.Tensor:
        from ..grouped_mm import grouped_mm_fp4
        from .prepare import _quantize_nvfp4_rows

        quantized, scale, _ = _quantize_nvfp4_rows(intermediate)
        return self._run_plan(
            2,
            tactic,
            lambda plan: grouped_mm_fp4(
                quantized,
                inputs[4],
                scale,
                inputs[6],
                layout.m_indptr,
                block_size=self._block_size,
                tactic=plan,
            ),
        )


class _GroupedGemmStageRunner(TunableRunner):
    """Autotuner view of one GEMM stage: varies its plan, keeps the other at -1."""

    def __init__(self, parent: _CudnnGroupedGemmRunnerBase, stage: int) -> None:
        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        self.parent = parent
        self.stage = stage

    def get_valid_tactics(self, inputs: List[torch.Tensor], _profile: Any) -> List[Any]:
        self.parent._validate_input_count(inputs)
        return self.parent._stage_tactics(inputs, self.stage)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> Any:
        compound = list(_FALLBACK_STAGE_TACTIC)
        compound[self.stage - 1] = int(tactic)
        return self.parent.forward(
            inputs, tactic=tuple(compound), do_preparation=do_preparation, **kwargs
        )

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        return (*self.parent._cache_key_extras(), "stage", self.stage)

    def __hash__(self) -> int:
        return hash((hash(self.parent), "stage", self.stage))


def __getattr__(name: str):
    if name == "CuteDslNvfp4Runner":
        warnings.warn(
            "CuteDslNvfp4Runner is deprecated; use CuteDslRunner instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return CuteDslRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
