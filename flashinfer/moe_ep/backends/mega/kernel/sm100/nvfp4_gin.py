# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in NCCL GIN integration for the standard NVFP4 backend only."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from .....config import FinalizeMode, FleetParams

if TYPE_CHECKING:
    from .....tensors import MoEEpTensors
from .nvfp4_nvfp4_bf16_cutedsl.staging import (
    validate_fc1_activation_per_token_scale,
    validate_nvfp4_forward_inputs,
)


class Nvfp4GinBackendMixin:
    """Keep the default provider intact and add a constrained GIN resource path."""

    _config: Any

    def __init__(self, config):
        super().__init__(config)
        self._gin_workspace = None
        self._gin_device = None
        if config.internode:
            self.requires_collective_forward_validation = True
            self.supports_live_token_tuning = False

    def runtime_requirements(self, bootstrap):
        if self._config.internode:
            from .....core.runtime.bootstrap import TORCH_DIST

            return frozenset({TORCH_DIST})
        return super().runtime_requirements(bootstrap)

    def validate_init(self, bootstrap, fleet_params):
        if not self._config.internode:
            return super().validate_init(bootstrap, fleet_params)
        import torch.distributed as dist
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.gin import (
            collective_gin_preflight,
        )

        k = self._config
        error = None
        try:
            if (
                bootstrap.world_size,
                k.ranks_per_node,
                fleet_params.max_tokens_per_rank,
                fleet_params.token_hidden_size,
                k.intermediate_size,
                fleet_params.num_experts,
                k.top_k,
            ) != (4, 2, 32, 7168, 1536, 48, 4):
                raise ValueError(
                    "Standard NVFP4 GIN currently requires fixed N2R2 geometry."
                )
            if (
                k.kernel_variant != "inference"
                or k.batch_invariant
                or k.activation != "swiglu"
                or k.swiglu_alpha is not None
                or k.swiglu_beta is not None
                or k.gate_up_clamp is not None
                or k.activation_clamp is not None
                or k.situ_beta is not None
                or k.situ_linear_beta is not None
                or k.enable_in_kernel_fc2_reduce
                or k.combine_dtype != "bf16"
                or k.enable_fc1_activation_per_token_scale
                or any(
                    value is not None
                    for value in (k.fc1_alpha, k.fc2_alpha, k.fc1_norm_const)
                )
                or not k.apply_routing_weights_before_fc2
                or k.knobs is not None
                or k.finalize_mode not in (FinalizeMode.AUTO, FinalizeMode.DEFAULT)
                or k.num_valid_tokens_tensor is not None
                or k.mma_tiler_mnk is not None
                or k.cluster_shape_mn is not None
                or k.schedule_policy is not None
                or k.input_norm_const != 1.0
                or not k.fast_math
            ):
                raise ValueError(
                    "Standard NVFP4 GIN does not support tuning/math/finalizer overrides."
                )
            self._gin_device = torch.cuda.current_device()
            super().validate_init(bootstrap, fleet_params)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        collective_gin_preflight(
            dist,
            signature=(
                bootstrap.world_size,
                k.ranks_per_node,
                fleet_params.max_tokens_per_rank,
                fleet_params.token_hidden_size,
                k.intermediate_size,
                fleet_params.num_experts,
                k.top_k,
            ),
            local_error=error,
            phase="sources-gin-backend-init",
            requested_group=bootstrap.process_group,
        )

    def _workspace_config(self, fleet):
        if not self._config.internode:
            return super()._workspace_config(fleet)
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.gin_workspace import (
            Sm100Nvfp4GinConfig,
        )

        return Sm100Nvfp4GinConfig(
            num_total_experts=fleet.num_experts,
            max_tokens_per_rank=fleet.max_tokens_per_rank,
            num_topk=self._config.top_k,
            hidden=fleet.token_hidden_size,
            intermediate=self._config.intermediate_size,
            rank=self.ep_rank,
            world_size=self.ep_world_size,
            ranks_per_node=self._config.ranks_per_node,
            quant_kind="nvfp4",
            mma_tiler_mnk=(128, 128, 256),
            cluster_shape_mn=(1, 1),
            schedule_policy=("grouped", None),
            work_id_mode="grid_stride",
            epi_flag_batches=(1, 4),
            token_in_flag_batch=4,
            # Relay rows are scattered into the rail peer's landing buffer by
            # the native FC2 epilogue, rather than the ordinary return warps.
            token_back_mode="epi_warps",
        )

    def _allocate_workspace(self, fleet_params):
        if not self._config.internode:
            return super()._allocate_workspace(fleet_params)
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.gin_workspace import (
            Sm100Nvfp4GinWorkspace,
        )

        workspace = Sm100Nvfp4GinWorkspace(
            self._workspace_config(fleet_params), process_group=self.ep_comm_group
        )
        self._gin_workspace = workspace
        return workspace

    def _workspace_pool_key(self, fleet_params):
        if self._config.internode:
            return None  # Registered arenas are owned by one layer/session.
        return super()._workspace_pool_key(fleet_params)

    def live_token_buckets(self, fleet_params):
        if self._config.internode:
            return []
        return super().live_token_buckets(fleet_params)

    def coordinate_workspace_replacement(self, workspace):
        if self._config.internode:
            return False
        return super().coordinate_workspace_replacement(workspace)

    def validate_forward(self, t, fleet_params, *, quantize_input):
        if not self._config.internode:
            return super().validate_forward(
                t, fleet_params, quantize_input=quantize_input
            )
        self.validate_collective_forward(
            t, fleet_params, quantize_input=quantize_input, compile_tokens_per_rank=None
        )

    def validate_collective_forward(
        self,
        t,
        fleet_params,
        *,
        quantize_input,
        compile_tokens_per_rank,
        eplb_routing=None,
    ):
        import torch.distributed as dist
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.gin import (
            collective_gin_preflight,
        )

        capturing = torch.cuda.is_current_stream_capturing()
        error = None
        try:
            if eplb_routing is not None:
                raise ValueError("Internode GIN does not support EPLB routing.")
            if compile_tokens_per_rank is not None:
                raise ValueError("GIN supports only compile_tokens_per_rank=None.")
            if capturing and (
                self._gin_workspace is None or self._gin_workspace._compiled is None
            ):
                raise ValueError(
                    "GIN capture requires warmup on all ranks before capture."
                )
            self._validate_gin_inputs(
                t,
                fleet_params,
                quantize_input=quantize_input,
                check_route_values=not capturing,
            )
            if t.output is not None and (
                t.output.dtype != torch.bfloat16
                or t.output.device != t.hidden_states.device
                or t.output.ndim != 2
                or t.output.shape[0] < t.num_tokens
                or t.output.shape[1] != fleet_params.token_hidden_size
            ):
                raise ValueError("GIN caller output shape, dtype or device is invalid.")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        collective_gin_preflight(
            dist,
            signature=("sources-nvfp4-gin-v1", capturing, compile_tokens_per_rank),
            local_error=error,
            phase="sources-gin-forward",
        )

    def validate_capture_ready(self, workspace, transformed_weights):
        if not self._config.internode:
            return super().validate_capture_ready(workspace, transformed_weights)
        error = None
        try:
            error = workspace.capture_ready_error(transformed_weights)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        import torch.distributed as dist
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.gin import (
            collective_gin_preflight,
        )

        collective_gin_preflight(
            dist,
            signature=(
                "sources-gin-capture-ready",
                torch.cuda.is_current_stream_capturing(),
            ),
            local_error=error,
            phase="sources-gin-capture-ready",
        )

    def compute(self, workspace, transformed_weights, *, output):
        if not self._config.internode:
            return super().compute(workspace, transformed_weights, output=output)
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.block_scaled import (
            _expected_weight_shapes,
            _validate_weight_leg,
        )

        error = None
        n = None
        try:
            if workspace._destroyed or workspace._gin_session._closed:
                raise ValueError("GIN workspace is destroyed.")
            cfg = workspace.config
            n = workspace.staged_tokens()
            if n is None or not 0 <= n <= cfg.max_tokens_per_rank:
                raise ValueError("GIN compute requires a valid staged token count.")
            if output is not None and (
                output.dtype != torch.bfloat16
                or output.device != workspace.device
                or output.ndim != 2
                or output.shape[0] < n
                or output.shape[1] != cfg.hidden
            ):
                raise ValueError(
                    "GIN compute output shape, dtype or device is invalid."
                )
            fc1_shape, fc2_shape, fc1_sf, fc2_sf = _expected_weight_shapes(cfg)
            l1, l2 = transformed_weights
            _validate_weight_leg("fc1", l1, fc1_shape, fc1_sf, cfg, workspace.device)
            _validate_weight_leg("fc2", l2, fc2_shape, fc2_sf, cfg, workspace.device)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        workspace._gin_agree(error, "sources-gin-compute")
        # The native wrapper infers live tokens from its output rows. Caller
        # storage can be larger than the live input or even workspace capacity.
        result = super().compute(
            workspace,
            transformed_weights,
            output=None if output is None else output[:n],
        )
        return result if output is None else output

    def _validate_gin_inputs(
        self,
        t: "MoEEpTensors",
        fleet_params: FleetParams,
        *,
        quantize_input: bool,
        check_route_values: bool = True,
    ) -> None:
        if self._config.internode:
            if any(
                value is not None
                for value in (t.fc1_alpha, t.fc2_alpha, t.fc1_norm_const)
            ):
                raise ValueError(
                    "GIN runtime epilogue-scale overrides are not qualified."
                )
            expected_dtype = (
                torch.bfloat16 if quantize_input else torch.float4_e2m1fn_x2
            )
            if t.hidden_states.dtype != expected_dtype:
                raise ValueError(f"GIN hidden_states must have dtype {expected_dtype}.")
            if t.topk_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("GIN route IDs must be int32 or int64.")
            if t.topk_weights.dtype != torch.float32:
                raise ValueError("GIN route weights must be FP32.")
            tensors = [t.hidden_states, t.topk_ids, t.topk_weights]
            if not quantize_input and t.scales is not None:
                if t.scales.dtype != torch.float8_e4m3fn:
                    raise ValueError("GIN activation SF must be float8_e4m3fn.")
                tensors.append(t.scales)
            current_device = torch.cuda.current_device()
            if current_device != self._gin_device:
                raise ValueError("GIN inputs must use the session's bound CUDA device.")
            device = torch.device("cuda", current_device)
            if any(
                tensor.device != device or not tensor.is_contiguous()
                for tensor in tensors
            ):
                raise ValueError(
                    "GIN inputs must be contiguous on the bound CUDA device."
                )
        validate_nvfp4_forward_inputs(
            t.hidden_states,
            t.topk_ids,
            t.topk_weights,
            fleet_params,
            top_k=self._config.top_k,
            quantize_input=quantize_input,
            scales=t.scales,
        )
        validate_fc1_activation_per_token_scale(
            t.fc1_activation_per_token_scale,
            num_tokens=t.hidden_states.shape[0],
            enabled=self._config.enable_fc1_activation_per_token_scale,
        )
        if self._config.internode and check_route_values:
            ids = t.topk_ids
            if torch.any((ids < -1) | (ids >= fleet_params.num_experts)).item():
                raise ValueError(
                    "GIN route IDs must be -1 or a valid global expert ID."
                )
