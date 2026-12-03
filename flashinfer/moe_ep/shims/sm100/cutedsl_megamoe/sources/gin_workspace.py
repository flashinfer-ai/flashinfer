# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""NCCL GIN ownership and prepared launches for standard Blackwell NVFP4."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from flashinfer.moe_ep.core.tuning_state import AutoTuningState

from .block_scaled import BlockScaledQuantKind, _cu_stream
from .gin import (
    GinFatalError,
    _failed_sessions,
    build_gin_arena_layout,
    collective_gin_preflight,
    create_gin_session,
    require_gin_apis,
)
from .standard import Sm100BlockScaledMoeConfig, Sm100BlockScaledSymmBuffer


@dataclasses.dataclass(frozen=True)
class Sm100Nvfp4GinConfig(Sm100BlockScaledMoeConfig):
    """Fixed, untuned NVFP4 inference plan for the initial N2R2 integration."""

    quant_kind: BlockScaledQuantKind = "nvfp4"
    internode: bool = dataclasses.field(default=True, kw_only=True)
    ranks_per_node: int = dataclasses.field(default=2, kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        if not self.internode or (
            self.world_size,
            self.ranks_per_node,
            self.max_tokens_per_rank,
            self.hidden,
            self.intermediate,
            self.num_total_experts,
            self.num_topk,
        ) != (4, 2, 32, 7168, 1536, 48, 4):
            raise ValueError(
                "Standard NVFP4 GIN currently requires fixed N2R2 geometry."
            )
        if (
            self.quant_kind != "nvfp4"
            or self.token_back_mode != "epi_warps"
            or self.kernel_variant != "inference"
            or self.batch_invariant
            or self.combine_dtype != "bf16"
            or self.reduce_topk_in_kernel
            or self.use_custom_finalize
            or self.use_persistent_finalize_kernel
            or self.enable_fc1_activation_per_token_scale
            or self.activation != "swiglu"
            or self.gate_up_clamp is not None
            or self.swiglu_alpha is not None
            or self.swiglu_beta is not None
            or not self.apply_routing_weights_before_fc2
        ):
            raise ValueError(
                "Standard NVFP4 GIN does not support math/finalizer overrides."
            )


def gin_config_signature(config):
    """Compare common construction parameters without rank-local identities."""
    return tuple(
        (field.name, getattr(config, field.name))
        for field in dataclasses.fields(config)
        if field.name != "rank"
    )


class Sm100Nvfp4GinWorkspace(Sm100BlockScaledSymmBuffer):
    """One registered arena and one NCCL session; never use the symmetric heap."""

    def __init__(self, config: Sm100Nvfp4GinConfig, *, process_group=None):
        import torch.distributed as dist

        self.config = config
        self._process_group = process_group
        self._destroyed = True
        signature = gin_config_signature(config)
        prepared = None
        error = None
        try:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(
                    "GIN initialization must run outside CUDA Graph capture."
                )
            self._require_device()
            self._configure_dsl()
            require_gin_apis()
            from .gin_bitcode import use_blackwell_inline_nccl_device_bitcode

            inlined = use_blackwell_inline_nccl_device_bitcode()
            prepared = self._prepare_session_local()
            prepared["_nccl_device_bitcode_inlined"] = inlined
            shared_bytes = max(
                int(prepared["kernel"]._device_workspace.total_bytes("shared")), 1
            )
            arena = build_gin_arena_layout(
                shared_workspace_bytes=shared_bytes,
                num_tokens=config.padded_tokens_per_rank,
                hidden=config.hidden,
                num_topk=config.num_topk,
                sf_cols=prepared["sf_cols"],
            )
            signal_count = prepared["kernel"].token_comm._router.required_signal_count
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        collective_gin_preflight(
            dist,
            signature=signature,
            local_error=error,
            phase="sources-gin-local-prepare",
            requested_group=process_group,
        )
        session = create_gin_session(
            rank=config.rank,
            world_size=config.world_size,
            ranks_per_node=config.ranks_per_node,
            device=prepared["device"].index,
            layout=arena,
            signal_count=signal_count,
            signature=signature,
            process_group=process_group,
        )
        with session.workspace_construction():
            self._gin_session = session
            self.__dict__.update(prepared)
            self.num_valid_tokens = None
            tokens = config.padded_tokens_per_rank
            self.shared_workspace = session.view(
                "shared_workspace",
                dtype=torch.uint8,
                shape=(shared_bytes,),
            )
            self.x = session.view(
                "activation",
                dtype=config.torch_act_data_dtype,
                shape=(tokens, config.hidden // 2),
            )
            self.x_sf = session.view(
                "activation_sf",
                dtype=config.torch_act_sf_dtype,
                shape=(tokens, self.sf_cols),
            )
            self.topk_weights = session.view(
                "topk_weights",
                dtype=torch.float32,
                shape=(tokens, config.num_topk),
            )
            assert session.root is not None
            self._symmetric_base = int(session.root.data_ptr())
            self._peer_offsets = session.peer_offsets
            self._pre_reduced_activation = None
            self._pre_reduced_activation_sf = None
            self.fc1_activation_per_token_scale = None
            self._tuning_state = AutoTuningState()
            self._compiled: Any = None
            self._launch_key = None
            self._launch_kwargs = None
            self._launch_weights = None
            self._staged_tokens = None
            self._destroyed = False

    @classmethod
    def _build_kernel(cls, config):
        from .gin_reduce import GinTopkReduce

        kernel = super()._build_kernel(config)
        kernel._topk_reduce = GinTopkReduce(
            kernel.hidden_size,
            kernel.topk,
            kernel.combine_format,
            num_experts=config.num_total_experts,
            internode=(
                kernel.local_expert_count,
                config.ranks_per_node,
                kernel.token_comm.relay_slot_count,
            ),
        )
        return kernel

    def _peer_mapper(self):
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.communication.internode.lsa_peer_mapper import (
            LsaPeerMapperHost,
        )

        return LsaPeerMapperHost(
            base_address=self._symmetric_base,
            offsets=tuple(self._peer_offsets),
            rank=self.config.rank,
            ranks_per_node=self.config.ranks_per_node,
        )

    def _runtime_kwargs(self, transformed_l1, transformed_l2):
        import cutlass
        from nccl.core.device import cute as nccl_cute

        kwargs = super()._runtime_kwargs(transformed_l1, transformed_l2)
        kwargs.update(
            tmp_buffer=None,
            gin_dev_comm=nccl_cute.DevComm(self._gin_session.dev_comm),
            gin_window=nccl_cute.Window(self._gin_session.window),
            gin_shared_window_offset=cutlass.Int64(0),
        )
        return kwargs

    def binding_key(self, transformed_l1, transformed_l2):
        """The native kernel is fixed; pointer bindings exclude rank-local streams."""
        return tuple(
            tensor.data_ptr()
            for leg in (transformed_l1, transformed_l2)
            for tensor in leg
        )

    def capture_ready_error(self, transformed_weights):
        """Check capture readiness without rebuilding arguments or reading GPU data."""
        if self._destroyed or self._gin_session._closed:
            return "GIN workspace is destroyed."
        if self._compiled is None or self._launch_key != self.binding_key(
            *transformed_weights
        ):
            return "GIN capture requires a prepared launch; warm up these weights/workspace first."
        return None

    def _gin_agree(self, error, phase):
        import torch.distributed as dist

        collective_gin_preflight(
            dist,
            signature=(
                self._gin_session.identity,
                torch.cuda.is_current_stream_capturing(),
            ),
            local_error=error,
            phase=phase,
        )

    def prepare(self, transformed_l1, transformed_l2):
        import cutlass.cute as cute

        error = None
        local_exception = None
        kwargs = compiled = key = None
        try:
            if self._destroyed or self._gin_session._closed:
                raise RuntimeError("GIN workspace is destroyed.")
            if torch.cuda.current_device() != self._gin_session.device:
                raise ValueError("GIN launch uses a different CUDA device.")
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and (
                message := self.capture_ready_error((transformed_l1, transformed_l2))
            ):
                raise ValueError(message)
            key = self.binding_key(transformed_l1, transformed_l2)
            kwargs = self._launch_kwargs
            compiled = self._compiled
            if key != self._launch_key:
                kwargs = self._runtime_kwargs(transformed_l1, transformed_l2)
            if compiled is None:
                compiled = cute.compile(self.kernel, **kwargs)
        except Exception as exc:
            local_exception = exc
            error = f"{type(exc).__name__}: {exc}"
        try:
            self._gin_agree(error, "sources-gin-prepare")
        except Exception as exc:
            if local_exception is not None:
                raise exc from local_exception
            raise
        self._compiled, self._launch_key, self._launch_kwargs = compiled, key, kwargs
        self._launch_weights = (transformed_l1, transformed_l2)
        self._launch_kwargs["stream"] = _cu_stream(torch.cuda.current_stream())

    def launch(self, transformed_l1, transformed_l2):
        """The native GIN component owns per-launch communication state and reduction."""
        self.prepare(transformed_l1, transformed_l2)
        if torch.cuda.is_current_stream_capturing():
            self._tuning_state.graph_captured = True
        self._compiled(**self._launch_kwargs)

    def destroy(self):
        if self._destroyed:
            return
        self._gin_agree(
            "GIN destruction must run outside CUDA Graph capture."
            if torch.cuda.is_current_stream_capturing()
            else None,
            "sources-gin-before-destroy",
        )
        error = None
        try:
            self._gin_session.close()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _failed_sessions.append(self._gin_session)
        try:
            self._gin_agree(error, "sources-gin-destroy")
        except Exception as exc:
            raise GinFatalError("GIN destruction failed; terminate all ranks.") from exc
        self._compiled = self._launch_kwargs = self._launch_weights = None
        self.shared_workspace = self.local_workspace = self.tmp_workspace = None
        self.x = self.x_sf = self.topk_weights = self.topk_idx = None
        self.output_activation = None
        self.fc1_alpha = self.fc2_alpha = self.fc1_norm_const = None
        self._destroyed = True
