# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant MegaMoE rollout through the public cuDNN Frontend API."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from typing import TYPE_CHECKING

import torch

from ....core.kernel.base import MegaKernelBackend
from ....core.selection import Collective
from ....core.validation.common import MoEEpConfigError
from ....weights import MoEWeightPack
from .cudnn_config import cudnn_contract
from .cudnn_weights import prepare_activation, prepare_weights

if TYPE_CHECKING:
    import cudnn


@dataclass(frozen=True)
class _Weights:
    # Keep the exact tensor objects alive across forwards. MoeEp tracks both
    # identity and version to decide when to repack, including during capture.
    fc1: torch.Tensor | cudnn.BlockScaledTensor
    fc2: torch.Tensor | cudnn.BlockScaledTensor


@dataclass
class _Workspace:
    op: cudnn.MoeEp
    inputs: (
        tuple[torch.Tensor | cudnn.BlockScaledTensor, torch.Tensor, torch.Tensor] | None
    ) = None
    ready: bool = False
    staging: dict[str, torch.Tensor] = field(default_factory=dict)
    staging_captured: bool = False

    def stage(self, name, src, *, dtype=None):
        # compute_staged() can be captured without stage_inputs(). All batch
        # sizes must update the same storage, even across intervening forwards.
        buf = self.staging.get(name)
        if buf is None:
            # Warmup and subsequent staging may use different inference modes.
            with torch.inference_mode(False):
                buf = src.new_empty(
                    (self.op.max_tokens_per_rank, src.shape[1]), dtype=dtype
                )
            self.staging[name] = buf
        if buf.device != src.device:
            raise MoEEpConfigError("Cannot change the cuDNN workspace device")
        return buf[: src.shape[0]].copy_(src)

    def destroy(self):
        self.op.close()
        self.inputs = None
        self.staging.clear()


class CudnnMegaKernel(MegaKernelBackend):
    """One MoeEp instance per layer and capacity, shared by all batch sizes."""

    supports_auto_workspaces = True
    is_batch_invariant = True

    def __init__(self, config):
        super().__init__(config)
        self._contract = cudnn_contract(config)
        self._fc1_projections = self._contract.get("fc1_projections", 2)
        self._output_dtype = (
            torch.float32
            if self._contract.get("output_format") == "fp32"
            else torch.bfloat16
        )
        try:
            import cudnn

            self._weight = cudnn.MoeFormat(self._contract["operand_format"])
            self._activation = cudnn.MoeFormat(self._contract["activation_format"])
            pointwise = {}
            if self._fc1_projections == 1:
                pointwise = dict(
                    act_func=self._contract["act_func"],
                    tanh_clamp_scale=self._contract["tanh_clamp_scale"],
                    output_format=cudnn.MoeFormat.FP32
                    if self._output_dtype == torch.float32
                    else cudnn.MoeFormat.BF16,
                )
            self._path = cudnn.MoeEpDataPathConfig(
                operand_format=self._weight,
                activation_format=None
                if self._activation == self._weight
                else self._activation,
                gate_up_clamp=self._contract["gate_up_clamp"],
                apply_topk_in_fc1=self._contract["apply_routing_weights_before_fc2"],
                **pointwise,
            )
        except (ImportError, AttributeError, TypeError) as exc:
            feature = "BF16 pointwise MoeEp" if self._fc1_projections == 1 else "MoeEp"
            raise ImportError(
                "MegaMoE batch_invariant=True requires nvidia-cudnn-frontend>=1.36.0 "
                f"with {feature} support"
            ) from exc

    @classmethod
    def kernel_name(cls):
        return "cudnn_moe_ep"

    def runtime_requirements(self, bootstrap):
        # MoeEp owns the symmetric workspace and communication runtime.
        return (
            super().runtime_requirements(bootstrap)
            if bootstrap.world_size > 1
            else frozenset()
        )

    def validate_init(self, bootstrap, fleet_params):
        self._ensure_ep_bootstrap(bootstrap)
        if self._contract["top_k"] > fleet_params.num_experts:
            raise MoEEpConfigError("top_k cannot exceed num_experts")

    def _prepare(self, step):
        """Agree on local adapter failures before entering collective cuDNN work."""
        if self.ep_world_size == 1:
            return step()
        group = Collective(self._ep_bootstrap)
        try:
            result = step()
        except Exception as exc:
            group.gather(f"{type(exc).__name__}: {exc}")
            raise
        errors = group.gather(None)
        if any(errors):
            raise MoEEpConfigError(f"MegaMoE preparation failed on a peer: {errors}")
        return result

    def agree_on_weights(self, step):
        return self._prepare(step)

    def preprocess_weights(self, weights, fleet_params):
        return self._prepare(
            lambda: _Weights(
                *prepare_weights(
                    weights,
                    self._weight,
                    self._contract["intermediate"],
                    fleet_params.token_hidden_size,
                    activation_format=self._activation,
                    fc1_projections=self._fc1_projections,
                )
            )
        )

    def prepare_transformed_weights(self, transformed_weights, bootstrap, fleet_params):
        def check():
            if not isinstance(transformed_weights, _Weights):
                raise MoEEpConfigError(
                    "cuDNN batch_invariant requires transformed_weights from a "
                    "cuDNN-backed MegaMoE layer or the original MoEWeightPack"
                )
            return transformed_weights

        return self._prepare(check)

    def _allocate_workspace(self, fleet_params):
        import cudnn

        cfg = cudnn.MoeEpConfig(
            model=cudnn.MoeEpModelConfig(
                num_experts=fleet_params.num_experts,
                hidden_size=fleet_params.token_hidden_size,
                intermediate_size=self._contract["intermediate"],
                top_k=self._contract["top_k"],
            ),
            parallel=cudnn.MoeEpParallelConfig(
                max_tokens_per_rank=fleet_params.max_tokens_per_rank,
                ep_group=self.ep_comm_group if self.ep_world_size > 1 else None,
            ),
            data_path=self._path,
            batch_invariant=True,
        )
        return _Workspace(cudnn.MoeEp(cfg))

    def _preflight(self, workspace, step):
        if workspace.ready:
            return step()
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError("Warm up cuDNN MegaMoE before CUDA graph capture")
        return self._prepare(step)

    def _validate_output(self, output, workspace, ids):
        if output is not None and (
            output.dtype != self._output_dtype
            or output.device != ids.device
            or output.ndim != 2
            or output.shape[0] < ids.shape[0]
            or output.shape[1] != workspace.op.hidden_size
        ):
            fmt = self._contract.get("output_format", "bf16").upper()
            raise MoEEpConfigError(
                f"Expected a {fmt} output covering the live token rows"
            )

    def _inputs(self, t, workspace, *, quantize_input, stage=False):
        for name in (
            "fc1_alpha",
            "fc2_alpha",
            "fc1_norm_const",
            "fc1_activation_per_token_scale",
            "recv_count",
            "num_tokens_per_expert",
            "shared_hidden_states",
            "shared_scales",
        ):
            if getattr(t, name) is not None:
                raise MoEEpConfigError(f"cuDNN batch_invariant does not support {name}")
        x = prepare_activation(
            t, self._activation, quantize_input, workspace.op.hidden_size
        )
        if (
            t.topk_ids.shape != (t.num_tokens, self._contract["top_k"])
            or t.topk_ids.shape != t.topk_weights.shape
            or t.topk_ids.device != t.hidden_states.device
            or t.topk_weights.device != t.hidden_states.device
        ):
            raise MoEEpConfigError(
                "topk_ids and topk_weights must have shape [tokens, top_k] on the activation device"
            )
        self._validate_output(t.output, workspace, t.topk_ids)
        # MoeEp consumes dense global IDs. Keep each slot in its original
        # position and suppress masked scores, including NaN padding.
        mask = t.topk_ids == -1
        if stage:
            if t.num_tokens > workspace.op.max_tokens_per_rank:
                raise MoEEpConfigError("Token count exceeds max_tokens_per_rank")
            if t.topk_ids.dtype not in (torch.int32, torch.int64):
                raise MoEEpConfigError("topk_ids must be int32 or int64")
            if not t.topk_weights.is_floating_point():
                raise MoEEpConfigError("topk_weights must be floating point")
            if isinstance(x, torch.Tensor):
                x = workspace.stage("activation", x)
            else:
                x = replace(
                    x,
                    data=workspace.stage("activation", x.data),
                    scale=workspace.stage("scale", x.scale),
                )
            ids = workspace.stage("ids", t.topk_ids, dtype=torch.int64)
            scores = workspace.stage("scores", t.topk_weights, dtype=torch.float32)
            return x, ids.masked_fill_(mask, 0), scores.masked_fill_(mask, 0)
        return (
            x,
            t.topk_ids.masked_fill(mask, 0),
            t.topk_weights.masked_fill(mask, 0),
        )

    def forward(
        self,
        t,
        workspace,
        transformed_weights,
        *,
        quantize_input,
        return_workspace_view=False,
        direct_output=False,
        output_addend=None,
        before_reduce=None,
        eplb_routing=None,
    ):
        # Keep immediate inputs local. Holding the previous activation on every
        # layer would retain the entire batch (or its backing allocation).
        workspace.inputs = None
        if not workspace.staging_captured:
            workspace.staging.clear()

        def prepare():
            if (
                return_workspace_view
                or direct_output
                or output_addend is not None
                or before_reduce is not None
            ):
                raise MoEEpConfigError(
                    "cuDNN MegaMoE returns owned outputs. Use t.output for a caller-owned copy"
                )
            if eplb_routing is not None:
                raise MoEEpConfigError("cuDNN MegaMoE requires physical expert IDs")
            return self._inputs(t, workspace, quantize_input=quantize_input)

        inputs = self._preflight(workspace, prepare)
        return self._launch(workspace, transformed_weights, inputs, t.output)

    @torch.no_grad()
    def stage_inputs(
        self, t, workspace, *, quantize_input, compile_tokens_per_rank=None
    ):
        def prepare():
            if (
                compile_tokens_per_rank is not None
                and compile_tokens_per_rank < t.num_tokens
            ):
                raise MoEEpConfigError(
                    "compile_tokens_per_rank cannot be smaller than the live token count"
                )
            return self._inputs(t, workspace, quantize_input=quantize_input, stage=True)

        workspace.inputs = self._preflight(workspace, prepare)
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            workspace.staging_captured = True

    def compute(self, workspace, transformed_weights, *, output):
        # Explicit compute_staged() may supply a new destination after staging.
        self._preflight(
            workspace,
            lambda: self._validate_output(output, workspace, workspace.inputs[1]),
        )
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            workspace.staging_captured = True
        return self._launch(workspace, transformed_weights, workspace.inputs, output)

    @staticmethod
    def _launch(workspace, transformed_weights, inputs, output):
        x, ids, scores = inputs
        result = workspace.op(
            x, transformed_weights.fc1, transformed_weights.fc2, ids, scores
        )
        # Leave preflight enabled on *every* rank after a failed first pack.
        workspace.ready = True
        if output is None:
            return result
        return output[: result.shape[0]].copy_(result)

    def ep_weight_pack(self, weights):
        if self._fc1_projections == 1:
            return weights
        # AutoConfig's canonical layout is [up, gate]. Direct MegaConfig
        # callers already supply [gate, up].
        up, gate = weights.w13.chunk(2, dim=1)
        return MoEWeightPack(torch.cat((gate, up), dim=1), weights.w2)

    def ep_tuning_contract(self, fleet_params):
        import cudnn

        return {**self._contract, "revision": cudnn.__version__}

    def batch_invariant_fingerprint(self, fleet_params):
        return json.dumps(
            dict(
                self.ep_tuning_contract(fleet_params),
                hidden=fleet_params.token_hidden_size,
                experts=fleet_params.num_experts,
            ),
            sort_keys=True,
        )

    def get_tuned_knobs(self, workspace=None):
        # cuDNN owns kernel selection. No FlashInfer knobs to serialize.
        return {}

    def ep_prepare_fixed(self, workspace, weights):
        # MoeEp prepares lazily, outside the selector's local preparation.
        pass

    def ep_force_tune(self, workspace, tensors, weights, output):
        return self.forward(
            replace(tensors, output=output), workspace, weights, quantize_input=True
        )
