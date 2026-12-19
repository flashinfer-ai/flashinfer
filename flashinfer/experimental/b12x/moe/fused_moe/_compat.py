"""Heuristic planning for the tensor-based fused-MoE API."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

from b12x.preparation import detect_device
from . import _impl
from ._preparation import _codec_scalar, _control_snapshot
from ._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    TUNING,
    _validate_relu2_direct_scope,
    validate_moe_decode_config,
    _nvfp4_materialization_eligible,
    _validate_w2s_backend,
    _w2s_backend_ok,
)


@dataclass(frozen=True, kw_only=True)
class Caps(_impl.TPMoEScratchCaps):
    decode_config: MoeDecodeConfig | None = None

    def __post_init__(self):
        if (
            self.decode_config is None
            or (
                isinstance(self.decode_config, MoeDecodeConfig)
                and self.decode_config.backend == "dynamic"
                and self.decode_config.dynamic_route_mode == "direct"
                and getattr(self.weight_plan, "activation", None) == "relu2"
            )
            # Explicit PRQ configs get the canonical planner's format checks.
            or (
                isinstance(self.decode_config, MoeDecodeConfig)
                and getattr(self.weight_plan, "source_format", None) == "prq2"
            )
        ):
            weight = self.weight_plan
            if not isinstance(weight, _impl.MoEWeightPreparationPlan):
                raise TypeError("weight_plan must be a MoEWeightPreparationPlan")
            quant_mode = _impl._normalize_quant_mode_for_source(
                self.quant_mode,
                weight.source_format,
            )
            limit, alpha, beta = _impl._normalize_swiglu_params(
                weight.activation,
                self.swiglu_limit,
                self.swiglu_alpha,
                self.swiglu_beta,
            )
            query = MoeDecodeQuery(
                quant_mode=quant_mode,
                quant_modes=tuple(sorted(weight.quant_modes)),
                source_format=weight.source_format,
                activation=weight.activation,
                io_dtype=weight.io_dtype,
                num_experts=weight.num_experts,
                hidden_size=weight.hidden_size,
                intermediate_size=weight.intermediate_size,
                top_k=self.num_topk,
                num_tokens=self.max_tokens,
                # The weight plan has no expert tensors: trust an explicit
                # shared-input request here. Binding and execution check it
                # against the experts (can_share_input). PRQ W2-s preparation
                # fixes unit input scales (immutable): the staged plan may share.
                shared_input_scales=bool(
                    getattr(weight, "prq_w2s", False)
                    # Static scales: one multiplier per projection, shared by experts.
                    or getattr(weight, "prq_static_input", False)
                    or (
                        isinstance(self.decode_config, MoeDecodeConfig)
                        and self.decode_config.nvfp4_share_input
                    )
                ),
                routed_rows=self.max_tokens * self.num_topk,
                route_num_experts=self.route_num_experts,
                route_logits_dtype=None
                if self.route_logits_dtype is None
                else str(self.route_logits_dtype).removeprefix("torch."),
                apply_router_weight_on_input=self.apply_router_weight_on_input,
                collect_activation_amax=self.collect_activation_amax,
                deterministic_output=(
                    # W2-s and static scales: resolve the environment default as
                    # the session planner does, so the staged fallback sees the
                    # determinism it will run.
                    _impl._dynamic_deterministic_output_enabled(
                        quant_mode=quant_mode, device=self.device
                    )
                    if self.deterministic_output is None
                    and (
                        getattr(weight, "prq_w2s", False)
                        or getattr(weight, "prq_static_input", False)
                    )
                    else self.deterministic_output
                ),
                swiglu_limit=_codec_scalar(limit),
                swiglu_alpha=_codec_scalar(alpha),
                swiglu_beta=_codec_scalar(beta),
                w13_layout=weight.w13_layout,
                weight_layouts=tuple(
                    sorted(layout.value for layout in weight.weight_layouts)
                ),
                w4a16_weight_layout=weight.w4a16_weight_layout,
                w4a16_scale_format=weight.w4a16_scale_format,
                w4a16_block_size_m=self.w4a16_block_size_m,
                fast_math=self.w4a16_fast_math,
                numerical_recipe=None,
                controls=_control_snapshot(),
                prq_w2s=bool(getattr(weight, "prq_w2s", False)),
                prq_static_input=bool(getattr(weight, "prq_static_input", False)),
            )
            if self.deterministic_output is None and (
                query.prq_w2s or query.prq_static_input
            ):
                # Keep the resolved mode: scratch planning must not read the
                # environment again and pick another reduction.
                object.__setattr__(
                    self, "deterministic_output", query.deterministic_output
                )
            if self.decode_config is None:
                configured = TUNING.configure(
                    query, device=detect_device(self.device).identity, search=False
                )
                default = configured.default
                if query.prq_w2s and (
                    default.backend != "dynamic" or not _w2s_backend_ok(query, default)
                ):
                    # W2-s tensor plans run the dynamic kernels only: take the staged
                    # phases when they are eligible (else the checks below raise).
                    staged = replace(
                        default,
                        backend="dynamic",
                        dynamic_tile_m=128,
                        dynamic_route_mode="grouped",
                        max_active_clusters=None,
                        w4a16_route_mode=None,
                        w4a16_tile_config=None,
                        w4a16_block_size_m=None,
                        w4a16_pipeline_stages=None,
                        nvfp4_share_input=bool(query.shared_input_scales),
                        nvfp4_materialize_intermediate=True,
                    )
                    if query.controls.get(
                        "dynamic_nvfp4_materialized"
                    ) is not False and _nvfp4_materialization_eligible(query, staged):
                        default = staged
                    elif query.quant_mode == "nvfp4":
                        # A4 without staged phases (e.g. no determinism): the
                        # unstaged dynamic tile applies T_G where it decodes the
                        # format and admits the shape (an FC2 tail does not).
                        unstaged = replace(staged, nvfp4_materialize_intermediate=False)
                        if _w2s_backend_ok(query, unstaged):
                            try:
                                validate_moe_decode_config(query, unstaged, None)
                                default = unstaged
                            except ValueError:
                                pass
                object.__setattr__(self, "decode_config", default)
            elif weight.source_format == "prq2":
                validate_moe_decode_config(query, self.decode_config, None)
            else:
                _validate_relu2_direct_scope(query, self.decode_config)
        if (
            getattr(self.weight_plan, "prq_static_input", False)
            and (
                _impl._normalize_quant_mode_for_source(
                    self.quant_mode, self.weight_plan.source_format
                )
                == "nvfp4"
                or self.w4a16_prq2_a4
            )
            and _impl._dynamic_down_scale_enabled()
        ):
            # Also the fused A4 loop selected under quant_mode="w4a16": the dynamic
            # down scale would replace the static FC2 multiplier.
            raise ValueError(
                "PRQ2 A4 with static activation scales quantizes the FC2 input with "
                "its static multiplier: unset B12X_ENABLE_DYNAMIC_DOWN_SCALE"
            )
        if getattr(self.weight_plan, "prq_w2s", False) and isinstance(
            self.decode_config, MoeDecodeConfig
        ):
            # Every explicit or default A4 config of W2-s weights: only the dynamic
            # kernels and the fused A4 loop apply T_G.
            mode = _impl._normalize_quant_mode_for_source(
                self.quant_mode, self.weight_plan.source_format
            )
            # A caller-set w4a16_prq2_a4 (fused PRQ A4 under quant_mode="w4a16")
            # is A4 too.
            if mode == "nvfp4" or self.w4a16_prq2_a4:
                _validate_w2s_backend(
                    SimpleNamespace(
                        prq_w2s=True,
                        quant_mode="nvfp4",
                        w4a16_scale_format=self.weight_plan.w4a16_scale_format,
                        apply_router_weight_on_input=self.apply_router_weight_on_input,
                        collect_activation_amax=self.collect_activation_amax,
                    ),
                    self.decode_config,
                )
                if self.decode_config.backend != "dynamic":
                    # The tensor scratch binding has no fused-launch carrier for the
                    # PRQ A4 loop: W2-s tensor plans run the dynamic kernels only.
                    raise ValueError(
                        "PRQ W2-s tensor plans run the dynamic kernels only; use "
                        "plan_execution(experts=...) for the fused A4 loop"
                    )
        weight = self.weight_plan
        if (
            isinstance(self.decode_config, MoeDecodeConfig)
            and self.decode_config.backend == "w4a16"
            and isinstance(weight, _impl.MoEWeightPreparationPlan)
            and weight.source_format == "prq2"
            and _impl._normalize_quant_mode_for_source(
                self.quant_mode, weight.source_format
            )
            == "nvfp4"
        ):
            # PRQ2 A4 in the fused W4A16 loop: the same lowering as the
            # canonical planner (_preparation._lower_caps). The fused loop's
            # limits were checked above; check the requested A4 mode here.
            if "nvfp4" not in weight.quant_modes:
                raise ValueError("quant_mode='nvfp4' is absent from the weight plan")
            object.__setattr__(self, "quant_mode", "w4a16")
            object.__setattr__(self, "w4a16_prq2_a4", True)
            object.__setattr__(
                self, "w4a16_block_size_m", self.decode_config.w4a16_block_size_m or 8
            )
        super().__post_init__()


def activation_mode(caps):
    # The fused PRQ A4 loop also uses the W4A16 backend.
    return (
        "a16" if caps.quant_mode == "w4a16" and not caps.w4a16_prq2_a4 else "quantized"
    )


def plan(caps: Caps, *, prewarm_launches=True, prepare_both_modes=False):
    """Prepare a tensor plan. Optionally permit A16 and NVFP4 on the same weights.

    Pass required_mode="a16" or "quantized" to bind. The default "any" uses
    the original caps. Capture each precision separately for CUDA graph replay.
    """
    primary = _impl.plan_tp_moe_scratch(caps, prewarm_launches=prewarm_launches)
    if not prepare_both_modes:
        return primary
    if (
        caps.quant_mode not in ("nvfp4", "w4a16")
        or not {"nvfp4", "w4a16"} <= caps.weight_plan.quant_modes
    ):
        raise ValueError("Both modes require NVFP4 and W4A16 in the weight plan")
    other = replace(
        caps,
        quant_mode="nvfp4" if activation_mode(caps) == "a16" else "w4a16",
        decode_config=None,
        w4a16_prq2_a4=False,
        w4a16_block_size_m=None,
    )
    alternate = _impl.plan_tp_moe_scratch(other, prewarm_launches=prewarm_launches)
    larger = max(primary, alternate, key=lambda p: p.layout.total_nbytes)
    return replace(primary, _alternate=alternate, _scratch_specs=larger.scratch_specs())


def plan_execution(
    *,
    num_tokens,
    num_topk,
    device,
    weight_plan,
    quant_mode,
    decode_config=None,
    **kwargs,
):
    caps = Caps(
        max_tokens=num_tokens,
        num_topk=num_topk,
        device=device,
        weight_plan=weight_plan,
        quant_mode=quant_mode,
        decode_config=decode_config,
        **kwargs,
    )
    return _impl.plan_tp_moe_execution(
        num_tokens=num_tokens,
        num_topk=num_topk,
        device=device,
        weight_plan=weight_plan,
        quant_mode=caps.quant_mode,
        decode_config=caps.decode_config,
        prq2_a4=caps.w4a16_prq2_a4,
        # The reduction mode Caps resolved (PRQ W2-s / static scales), not a
        # second read of the environment.
        **{**kwargs, "deterministic_output": caps.deterministic_output},
    )
