# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM120 unified Fused-EP MegaMoE backend for ``flashinfer.moe_ep``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.distributed as dist

from ......config import BootstrapConfig, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.validation.common import (
    MoEEpArchError,
    MoEEpConfigError,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack
from .config import KERNEL_NAME, Sm120_Mxfp4_FusedEp_MegaMoeConfig
from .runtime import (
    ACT_FP8,
    ACT_MXFP4,
    ReturnCodec,
    UnifiedFusedEpLayer,
)
from .weights import (
    TransformedFusedEpWeights,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

if TYPE_CHECKING:
    from ......tensors import MoEEpTensors

MAX_RANKS = 8
MAX_TOP_K = 8
MAX_HIDDEN = 8192
MAX_TOKENS_PER_RANK = 8192

_CODEC_BY_NAME = {
    "auto": ReturnCodec.LOSSLESS_AUTO,
    "bf16": ReturnCodec.LOSSLESS_BF16,
    "int8": ReturnCodec.LOSSLESS_INT8,
}


@dataclass
class FusedEpWorkspace:
    """Per-group workspace holding a persistent :class:`UnifiedFusedEpLayer` session
    and stable workspace-owned input/output buffers for CUDA Graph replay."""

    layer: UnifiedFusedEpLayer
    output: torch.Tensor
    x_buf: torch.Tensor
    x_sf_buf: torch.Tensor
    topk_ids_buf: torch.Tensor
    topk_weights_buf: torch.Tensor
    capacity: int
    hidden: int
    top_k: int
    compile_tokens_per_rank: Optional[int] = None
    staged_rows: int = 0
    staged_quantized: bool = False

    def destroy(self) -> None:
        self.layer.destroy()

    def close(self) -> None:
        self.destroy()


@register_mega_kernel(KERNEL_NAME)
class Sm120Mxfp4FusedEpMegaKernelBackend(MegaKernelBackend):
    """Unified SM120 Fused-EP MegaMoE backend (W4A4 MXFP4 + software-unpacked W4A8 MXFP8)."""

    supports_output_view = True

    def __init__(self, config: Sm120_Mxfp4_FusedEp_MegaMoeConfig) -> None:
        if not isinstance(config, Sm120_Mxfp4_FusedEp_MegaMoeConfig):
            raise TypeError(
                f"{KERNEL_NAME} config must be Sm120_Mxfp4_FusedEp_MegaMoeConfig, "
                f"got {type(config).__name__}"
            )
        super().__init__(config)
        self._kernel_config = config

    @classmethod
    def kernel_name(cls) -> str:
        return KERNEL_NAME

    def validate_init(
        self, bootstrap: BootstrapConfig, fleet_params: FleetParams
    ) -> None:
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            if capability != (12, 0):
                raise MoEEpArchError(
                    f"{KERNEL_NAME} requires sm_120 (compute capability 12.0); host has "
                    f"sm_{capability[0]}{capability[1]}"
                )
        config = self._kernel_config
        world = bootstrap.world_size
        validate_mega_fleet_params(
            fleet_params,
            world,
            intermediate_size=config.intermediate_size,
            top_k=config.top_k,
            alignment=128,
        )
        hidden = fleet_params.token_hidden_size
        checks = (
            (1 <= world <= MAX_RANKS, f"EP world size in [1, {MAX_RANKS}]"),
            (config.top_k <= MAX_TOP_K, f"top_k <= {MAX_TOP_K}"),
            (config.top_k <= fleet_params.num_experts, "top_k <= num_experts"),
            (
                hidden >= 512 and hidden <= MAX_HIDDEN and hidden % 512 == 0,
                f"token_hidden_size in [512, {MAX_HIDDEN}] and divisible by 512",
            ),
            (
                0 < fleet_params.max_tokens_per_rank <= MAX_TOKENS_PER_RANK,
                f"max_tokens_per_rank in [1, {MAX_TOKENS_PER_RANK}]",
            ),
        )
        for ok, requirement in checks:
            if not ok:
                raise MoEEpConfigError(f"{KERNEL_NAME} supports {requirement}")

    def preprocess_weights(
        self, weights: MoEWeightPack, fleet_params: FleetParams
    ) -> TransformedFusedEpWeights:
        return preprocess_mega_weights(
            weights,
            hidden_size=fleet_params.token_hidden_size,
            intermediate_size=self._kernel_config.intermediate_size,
            scale_layout=self._kernel_config.scale_layout,
        )

    def validate_transformed_weights(
        self,
        transformed_weights: TransformedFusedEpWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        validate_transformed_mega_weights(
            transformed_weights,
            hidden_size=fleet_params.token_hidden_size,
            intermediate_size=self._kernel_config.intermediate_size,
            local_experts=fleet_params.num_experts // bootstrap.world_size,
        )

    def _allocate_workspace(self, fleet_params: FleetParams) -> FusedEpWorkspace:
        config = self._kernel_config
        device = torch.device("cuda", torch.cuda.current_device())
        codec = _CODEC_BY_NAME[config.return_codec]
        cap = fleet_params.max_tokens_per_rank
        hidden = fleet_params.token_hidden_size
        x_row = hidden if config.activation == "mxfp8" else (hidden // 2)
        agree = torch.ones(1, dtype=torch.int64, device=device)
        output: Optional[torch.Tensor] = None
        x_buf: Optional[torch.Tensor] = None
        x_sf_buf: Optional[torch.Tensor] = None
        topk_ids_buf: Optional[torch.Tensor] = None
        topk_weights_buf: Optional[torch.Tensor] = None
        try:
            output = torch.empty((cap, hidden), dtype=torch.bfloat16, device=device)
            x_buf = torch.empty((cap, x_row), dtype=torch.uint8, device=device)
            x_sf_buf = torch.empty(
                (cap, hidden // 32), dtype=torch.uint8, device=device
            )
            topk_ids_buf = torch.empty(
                (cap, config.top_k), dtype=torch.int64, device=device
            )
            topk_weights_buf = torch.empty(
                (cap, config.top_k), dtype=torch.float32, device=device
            )
        except Exception:
            agree.zero_()
        if self.ep_world_size > 1 and dist.is_initialized():
            dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=self._ep_comm_group)
        if int(agree.item()) == 0:
            raise RuntimeError(
                f"{KERNEL_NAME}: workspace buffer allocation failed on >=1 EP rank"
            )
        assert output is not None
        assert x_buf is not None
        assert x_sf_buf is not None
        assert topk_ids_buf is not None
        assert topk_weights_buf is not None
        layer = UnifiedFusedEpLayer(
            group=self._ep_comm_group,
            num_experts=fleet_params.num_experts,
            hidden=hidden,
            intermediate=config.intermediate_size,
            top_k=config.top_k,
            capacity=cap,
            support_w4a8=(config.activation == "mxfp8"),
            swiglu_limit=config.swiglu_limit,
            routed_scale=config.routed_scaling_factor,
            return_codec=codec,
            allow_lossy_return=False,
            num_logical_experts=config.num_logical_experts,
            use_fast_math=config.fast_math,
        )
        return FusedEpWorkspace(
            layer=layer,
            output=output,
            x_buf=x_buf,
            x_sf_buf=x_sf_buf,
            topk_ids_buf=topk_ids_buf,
            topk_weights_buf=topk_weights_buf,
            capacity=cap,
            hidden=hidden,
            top_k=config.top_k,
        )

    def _workspace_pool_key(self, fleet_params: FleetParams) -> Any:
        config = self._kernel_config
        return (
            KERNEL_NAME,
            torch.cuda.current_device(),
            self.ep_rank,
            self.ep_world_size,
            id(self._ep_comm_group),
            fleet_params.num_experts,
            config.num_logical_experts,
            fleet_params.max_tokens_per_rank,
            config.top_k,
            fleet_params.token_hidden_size,
            config.intermediate_size,
            config.activation,
            config.return_codec,
            config.fast_math,
        )

    def validate_forward(
        self, t: "MoEEpTensors", fleet_params: FleetParams, *, quantize_input: bool
    ) -> None:
        if t.hidden_states.ndim != 2:
            raise MoEEpConfigError(
                f"{KERNEL_NAME}: hidden_states must be 2-D, got shape {tuple(t.hidden_states.shape)}"
            )
        rows = int(t.hidden_states.shape[0])
        if rows > fleet_params.max_tokens_per_rank:
            raise MoEEpConfigError(
                f"{KERNEL_NAME}: rows={rows} exceeds max_tokens_per_rank={fleet_params.max_tokens_per_rank}"
            )
        hidden = fleet_params.token_hidden_size
        if quantize_input:
            if (
                t.hidden_states.dtype != torch.bfloat16
                or int(t.hidden_states.shape[1]) != hidden
            ):
                raise MoEEpConfigError(
                    f"{KERNEL_NAME}: quantize_input=True expects bfloat16 [{rows}, {hidden}], "
                    f"got {t.hidden_states.dtype} {tuple(t.hidden_states.shape)}"
                )
        else:
            if t.scales is None:
                raise MoEEpConfigError(
                    f"{KERNEL_NAME}: quantize_input=False requires block scales in MoEEpTensors.scales"
                )
            exp_x_cols = (
                hidden if self._kernel_config.activation == "mxfp8" else (hidden // 2)
            )
            if int(t.hidden_states.shape[1]) != exp_x_cols:
                raise MoEEpConfigError(
                    f"{KERNEL_NAME}: pre-quantized hidden_states second dim {t.hidden_states.shape[1]} "
                    f"!= expected {exp_x_cols} for activation={self._kernel_config.activation!r}"
                )
            if t.scales.ndim != 2 or tuple(t.scales.shape) != (rows, hidden // 32):
                raise MoEEpConfigError(
                    f"{KERNEL_NAME}: scales shape {tuple(t.scales.shape)} != expected ({rows}, {hidden // 32})"
                )
        if (
            t.topk_ids.ndim != 2
            or int(t.topk_ids.shape[0]) != rows
            or int(t.topk_ids.shape[1]) != self._kernel_config.top_k
        ):
            raise MoEEpConfigError(
                f"{KERNEL_NAME}: topk_ids must have shape ({rows}, {self._kernel_config.top_k}), "
                f"got {tuple(t.topk_ids.shape)}"
            )
        if t.topk_weights.ndim != 2 or tuple(t.topk_weights.shape) != tuple(
            t.topk_ids.shape
        ):
            raise MoEEpConfigError(
                f"{KERNEL_NAME}: topk_weights shape {tuple(t.topk_weights.shape)} != topk_ids shape {tuple(t.topk_ids.shape)}"
            )

    def set_compile_tokens_per_rank(
        self, workspace: Any, compile_tokens_per_rank: int | None
    ) -> None:
        ws: FusedEpWorkspace = workspace
        if compile_tokens_per_rank is not None and not (
            0 <= int(compile_tokens_per_rank) <= ws.capacity
        ):
            raise MoEEpConfigError(
                f"{KERNEL_NAME}: compile_tokens_per_rank={compile_tokens_per_rank} must be in "
                f"[0, {ws.capacity}]"
            )
        ws.compile_tokens_per_rank = (
            None if compile_tokens_per_rank is None else int(compile_tokens_per_rank)
        )

    def stage_inputs(
        self, t: "MoEEpTensors", workspace: Any, *, quantize_input: bool
    ) -> None:
        """Copy or quantize inputs into stable workspace-owned buffers (CUDA Graph safe)."""
        ws: FusedEpWorkspace = workspace
        rows = int(t.hidden_states.shape[0])
        bound = ws.compile_tokens_per_rank
        if bound is not None and rows > bound:
            raise MoEEpConfigError(
                f"{KERNEL_NAME}: compile_tokens_per_rank={bound} is below this rank's {rows} tokens"
            )
        ws.staged_rows = rows
        ws.staged_quantized = not quantize_input
        if quantize_input:
            act_dtype = (
                ACT_FP8 if self._kernel_config.activation == "mxfp8" else ACT_MXFP4
            )
            ws.layer.stage_bf16(
                t.hidden_states,
                t.topk_ids,
                t.topk_weights,
                act_dtype=act_dtype,
            )
        elif rows > 0:
            assert t.scales is not None
            ws.x_buf[:rows].copy_(t.hidden_states.view(torch.uint8))
            ws.x_sf_buf[:rows].copy_(t.scales.view(torch.uint8))
            ws.topk_ids_buf[:rows].copy_(t.topk_ids.to(torch.int64))
            ws.topk_weights_buf[:rows].copy_(t.topk_weights.float())

    def workspace_output(self, workspace: Any) -> torch.Tensor:
        return workspace.output

    def compute(
        self,
        workspace: Any,
        transformed_weights: TransformedFusedEpWeights,
        *,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        ws: FusedEpWorkspace = workspace
        rows = ws.staged_rows
        config = self._kernel_config
        act_dtype = ACT_FP8 if config.activation == "mxfp8" else ACT_MXFP4
        codec = _CODEC_BY_NAME[config.return_codec]
        transport_arg = None if config.transport == "auto" else config.transport
        tokens_bound = ws.compile_tokens_per_rank
        collective_agreed = tokens_bound is not None

        if output is not None and output.device != ws.output.device:
            raise MoEEpConfigError(
                f"{KERNEL_NAME}: output device {output.device} != workspace device {ws.output.device}"
            )
        direct = (
            output is not None
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.shape[0] == rows
            and output.shape[1] == ws.hidden
        )
        out_buf = output if direct else ws.output[:rows]

        if ws.staged_quantized:
            ws.layer.forward(
                ws.x_buf[:rows],
                ws.x_sf_buf[:rows],
                ws.topk_ids_buf[:rows],
                ws.topk_weights_buf[:rows],
                transformed_weights.w1_fp4,
                transformed_weights.w2_fp4,
                transformed_weights.w1_sfb,
                transformed_weights.w2_sfb,
                out_buf,
                act_dtype=act_dtype,
                scale_layout=transformed_weights.scale_layout,
                transport=transport_arg,
                tile_mode=config.tile_mode,
                swiglu_limit=config.swiglu_limit,
                routed_scale=config.routed_scaling_factor,
                expert_remap=transformed_weights.expert_remap,
                return_codec=codec,
                allow_lossy_return=False,
                tokens_bound=tokens_bound,
                fp8_unpack_mode=config.fp8_unpack_mode,
                collective_agreed=collective_agreed,
            )
        else:
            ws.layer.launch_staged(
                out_buf,
                transformed_weights.w1_fp4,
                transformed_weights.w2_fp4,
                transformed_weights.w1_sfb,
                transformed_weights.w2_sfb,
                act_dtype=act_dtype,
                scale_layout=transformed_weights.scale_layout,
                transport=transport_arg,
                tile_mode=config.tile_mode,
                swiglu_limit=config.swiglu_limit,
                routed_scale=config.routed_scaling_factor,
                expert_remap=transformed_weights.expert_remap,
                return_codec=codec,
                allow_lossy_return=False,
                tokens_bound=tokens_bound,
                fp8_unpack_mode=config.fp8_unpack_mode,
                collective_agreed=collective_agreed,
            )

        if output is not None and not direct:
            output[:rows].copy_(out_buf)
            return output
        return out_buf

    def protocol_error(self, workspace: Any) -> int:
        ws: FusedEpWorkspace = workspace
        _, err_code, err_count, _ = ws.layer.status()
        return int(err_code) if err_code != 0 else int(err_count)


__all__ = [
    "FusedEpWorkspace",
    "KERNEL_NAME",
    "Sm120Mxfp4FusedEpMegaKernelBackend",
]
