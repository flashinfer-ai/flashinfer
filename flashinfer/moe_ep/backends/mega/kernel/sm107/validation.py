"""Contracts shared by the Rubin block-scaled backends."""

from __future__ import annotations

import math
import os

import torch

from .....core.validation.common import MoEEpConfigError
from .....shims.cutedsl_provider import provider_from_kernel_name


def make_workspace_config(
    k, fleet_params, *, rank, world_size, quant_kind, gate_up_clamp, overrides
):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        KNOB_KEYS,
        Sm107BlockScaledMoeConfig,
    )

    tuning = {name: getattr(k, name) for name in KNOB_KEYS if hasattr(k, name)}
    tuning["reduce_topk_in_kernel"] = k.in_kernel_fc2_reduce
    tuning.update(overrides)
    provider = provider_from_kernel_name(k.kernel_name)
    if provider == "cutedsl_internal":
        tuning = {name: value for name, value in tuning.items() if value is not None}
        if k.kernel_variant == "genphase":
            from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.knob_cache import (
                default_knobs,
            )

            tuning = (
                default_knobs(
                    fleet_params.max_tokens_per_rank,
                    quant_kind=quant_kind,
                    kernel_variant=k.kernel_variant,
                    combine_dtype=k.combine_dtype,
                    provider=provider,
                )
                | tuning
            )
    die_aware = getattr(k, "die_aware", "off")  # an NVFP4 option
    if die_aware != "off":
        # The die-aware forms run on GenPhase's decode scheduler only.
        policy = tuning.get("schedule_policy")
        if not policy or policy[0] != "decode":
            tuning["schedule_policy"] = ("decode", None)
        tuning["work_id_mode"] = "atomic_counter"
        # "on" halves every expert's weight rows, each die's half a whole number
        # of cluster tiles: where (4, 1)'s 512-row tiles do not fit, (2, 1)'s
        # 256-row tiles may (e.g. hidden 3584).
        if (
            die_aware == "on"
            and tuning.get("cluster_shape_mn") == (4, 1)
            and (
                (2 * k.intermediate_size) % 1024
                or fleet_params.token_hidden_size % 1024
            )
        ):
            tuning["cluster_shape_mn"] = (2, 1)
    if k.max_sm_count is not None:
        # An SM budget (e.g. to leave SMs to a concurrent shared-expert MLP on a
        # side stream) needs a uniform cluster launch: the mixed-CGA fallback
        # occupancy is resolved from the hardware probe, so cached / heuristic
        # knobs that name a fallback cluster are launched uniformly instead.
        tuning["fallback_cluster_shape_mn"] = None
    for name in (
        "mma_tiler_mnk",
        "cluster_shape_mn",
        "fallback_cluster_shape_mn",
        "fc2_tma_stages",
    ):
        if tuning.get(name) is None:
            tuning.pop(name, None)
    try:
        from ..sm100.common.block_scaled_batch_invariant import (
            block_scaled_batch_invariant_metadata,
        )

        return Sm107BlockScaledMoeConfig(
            num_total_experts=fleet_params.num_experts,
            max_tokens_per_rank=fleet_params.max_tokens_per_rank,
            num_topk=k.top_k,
            hidden=fleet_params.token_hidden_size,
            intermediate=k.intermediate_size,
            rank=rank,
            world_size=world_size,
            quant_kind=quant_kind,
            provider=provider,
            kernel_variant=k.kernel_variant,
            combine_dtype=k.combine_dtype,
            gate_up_clamp=gate_up_clamp,
            activation=k.activation,
            situ_beta=k.situ_beta,
            situ_linear_beta=k.situ_linear_beta,
            **(
                dict(swiglu_alpha=k.swiglu_alpha, swiglu_beta=k.swiglu_beta)
                if getattr(k, "batch_invariant", False)
                else {}
            ),
            use_tanh_sigmoid=k.use_tanh_sigmoid,
            epilogue_warpgroups=k.epilogue_warpgroups,
            shared_expert=k.shared_expert,
            combine_dedup=k.combine_dedup,
            die_aware=die_aware,
            apply_routing_weights_before_fc2=k.apply_routing_weights_before_fc2,
            max_sm_count=k.max_sm_count,
            **block_scaled_batch_invariant_metadata(k),
            **tuning,
        )
    except (TypeError, ValueError) as exc:
        raise MoEEpConfigError(str(exc)) from exc


def validate_unit_scalars(t) -> None:
    for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
        if getattr(t, name) is not None:
            raise MoEEpConfigError(
                f"SM107 MX formats do not accept {name}; "
                "global normalization scalars are supported only for NVFP4."
            )


def validate_input_norm_const(value, *, name="input_norm_const") -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise MoEEpConfigError(f"{name} must be positive and finite")


def validate_nvfp4_scalars(values, *, num_local_experts, device) -> None:
    """Validate FP32 expert vectors, allowing strided inputs for the copy path."""
    for name, value in values.items():
        if value is None:
            continue
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != (num_local_experts,)
            or value.dtype != torch.float32
        ):
            raise MoEEpConfigError(
                f"{name} must be a float32 vector of {num_local_experts} local experts"
            )
        if not value.is_cuda or value.device != device:
            raise MoEEpConfigError(
                f"{name} must be on the same CUDA device as the inputs"
            )
        torch._assert_async(
            (torch.isfinite(value) & (value > 0)).all(),
            f"{name} must contain positive, finite values",
        )


def validate_forward_metadata(
    hidden_states,
    topk_ids,
    topk_weights,
    fleet_params,
    *,
    top_k,
    quantize_input,
    quant_kind,
    scales=None,
) -> None:
    """Validate metadata without synchronizing the GPU or reading tensor values."""
    if hidden_states.ndim != 2:
        raise MoEEpConfigError("hidden_states must be 2D [num_tokens, hidden]")
    tokens, cols = hidden_states.shape
    hidden = fleet_params.token_hidden_size
    fp4 = quant_kind in ("nvfp4", "mxfp4")
    if quant_kind not in ("nvfp4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8"):
        raise MoEEpConfigError(f"unsupported quant_kind {quant_kind!r}")
    expected_cols = hidden // 2 if fp4 and not quantize_input else hidden
    if tokens > fleet_params.max_tokens_per_rank or cols != expected_cols:
        raise MoEEpConfigError(
            f"hidden_states must have at most {fleet_params.max_tokens_per_rank} "
            f"rows and {expected_cols} columns; got {tuple(hidden_states.shape)}"
        )
    data_dtype = (
        getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        if fp4
        else torch.float8_e4m3fn
        if quant_kind in ("mxfp8_e4m3", "mxfp4_mxfp8")
        else torch.float8_e5m2
    )
    allowed = (
        (torch.bfloat16,)
        if quantize_input
        else ((data_dtype, torch.uint8) if fp4 else (data_dtype,))
    )
    if hidden_states.dtype not in allowed:
        raise MoEEpConfigError(f"hidden_states dtype must be one of {allowed}")
    if topk_ids.shape != (tokens, top_k) or topk_weights.shape != topk_ids.shape:
        raise MoEEpConfigError(
            f"topk_ids and topk_weights must have shape ({tokens}, {top_k})"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise MoEEpConfigError("topk_ids must have dtype int32 or int64")
    if not topk_weights.is_floating_point():
        raise MoEEpConfigError("topk_weights must have a floating-point dtype")
    tensors = [hidden_states, topk_ids, topk_weights]
    if not quantize_input:
        if scales is None:
            raise MoEEpConfigError(
                "MoEEpTensors.scales is required when quantize_input=False"
            )
        sf_cols = hidden // (16 if quant_kind == "nvfp4" else 32)
        padded_cols = (sf_cols + 3) // 4 * 4
        if (
            scales.ndim != 2
            or scales.shape[0] != tokens
            or not sf_cols <= scales.shape[1] <= padded_cols
        ):
            raise MoEEpConfigError(
                f"scales must have {tokens} rows and {sf_cols}..{padded_cols} columns"
            )
        expected_sf = (
            torch.float8_e4m3fn if quant_kind == "nvfp4" else torch.float8_e8m0fnu
        )
        if scales.dtype not in (expected_sf, torch.uint8):
            raise MoEEpConfigError(
                f"scales must have dtype {expected_sf} or uint8 containing its raw bytes"
            )
        tensors.append(scales)
    if not hidden_states.is_cuda or any(
        t.device != hidden_states.device for t in tensors
    ):
        raise MoEEpConfigError(
            "all SM107 forward tensors must be on the same CUDA device"
        )
    if hidden_states.device.index != torch.cuda.current_device():
        raise MoEEpConfigError("SM107 inputs must be on the current CUDA device")


def validate_eplb_staging(config, t, fleet_params, routing) -> None:
    if (
        config.knobs == "auto"
        or config.batch_invariant
        or os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") == "0"
        or os.environ.get("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "0") != "0"
    ):
        raise MoEEpConfigError(
            "EPLB routing requires fixed SM107 fused staging with batch invariance "
            "and route checks disabled"
        )
    if (
        routing.expert_load.numel() != fleet_params.num_experts
        or routing.expert_load.device != t.hidden_states.device
    ):
        raise MoEEpConfigError(
            "EPLB routing requires one load counter per physical expert "
            "on the input CUDA device"
        )
    if (
        t.topk_ids.shape != (t.num_tokens, config.top_k)
        or t.topk_weights.shape != t.topk_ids.shape
        or t.topk_weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise MoEEpConfigError(
            "SM107 EPLB requires matching top-k routes and FP16, BF16 or FP32 scores"
        )


def validate_routing_values(
    topk_ids, topk_weights, num_experts: int, *, workspace=None
) -> None:
    """Check routing values when FLASHINFER_SM107_MEGA_CHECK_ROUTES=1.

    Duplicate valid routes violate the router's workspace capacity proof.
    -1 is a masked slot whose score is ignored; all other IDs must be in range
    and have finite scores. A failed CUDA assertion invalidates that worker's
    CUDA context, as with invalid indices in other CUDA indexing operations.
    """
    if os.environ.get("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "0") == "0":
        return
    if (
        topk_ids.is_cuda
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and topk_ids.shape[1] <= 32
        and topk_weights.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and os.environ.get("FLASHINFER_SM107_FUSED_ROUTE_CHECK", "1") != "0"
    ):
        from .routing_validation import check_routing

        check_routing(topk_ids, topk_weights, num_experts, workspace)
        return
    ordered = topk_ids.sort(dim=1).values
    unique = (ordered[:, 1:] != ordered[:, :-1]) | (ordered[:, 1:] == -1)
    valid = ((topk_ids >= -1) & (topk_ids < num_experts)).all()
    finite = ((topk_ids == -1) | torch.isfinite(topk_weights)).all()
    valid = valid & unique.all() & finite
    torch._assert_async(
        valid,
        "SM107 routes require unique expert IDs in [0, E), or -1, and finite scores for valid routes",
    )


def validate_weight_layout(weight, scale, *, scale_dtype) -> None:
    if not weight.permute(0, 2, 1).is_contiguous():
        raise MoEEpConfigError(
            "SM107 weights must have contiguous physical [expert, output, K] storage (K stride 1)"
        )
    if scale.dtype != scale_dtype or not scale.is_contiguous():
        raise MoEEpConfigError(
            f"SM107 weight scales must be contiguous {scale_dtype}; reinterpret raw bytes explicitly"
        )
    if weight.device != scale.device:
        raise MoEEpConfigError("SM107 weights and scales must be on the same device")
    if weight.data_ptr() % 16 or scale.data_ptr() % 16:
        raise MoEEpConfigError("SM107 weights and scales must be 16-byte aligned")
