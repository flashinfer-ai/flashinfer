# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Adapt the unified W4A16 MoE layer to cuDNN's batch-invariant MXFP4 x BF16 recipe."""

from __future__ import annotations

import operator
from typing import Any, List

import torch

from ...batch_invariant.support import LazyNames, unsupported
from ...utils import _configure_cudnn_compiled_cache
from ..api import QuantFormat, RoutingInputMode
from .runner import BatchInvariantBf16Runner, _PackedInputs, _resolve_output_buffer
from .spec_w4a16 import CLASS, K_ALIGN


def _load_cudnn():
    # Keep support checks and fingerprints usable without the GPU runtime.
    try:
        from cudnn import ops
        from cudnn.moe.batch_invariant.api_w4a16 import MoEWeightsW4A16

        if not all(
            callable(fn)
            for fn in (
                ops.moe_prepare_weights,
                ops.moe_forward,
                MoEWeightsW4A16.view,
                MoEWeightsW4A16.from_view,
            )
        ):
            raise ImportError("cuDNN MoE operators or weight views are unavailable")
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "BatchInvariantW4A16Config requires cuDNN Frontend >= 1.36.0 with the "
            "batch-invariant mxfp4_bf16 MoE recipe"
        ) from exc
    # These handle-less ops still use the cuDNN Frontend compiled-kernel cache.
    _configure_cudnn_compiled_cache()
    return dict(ops=ops, weights_type=MoEWeightsW4A16)


_cudnn = LazyNames(_load_cudnn)


def prepare_w4a16(w1, w2, chain, device, *, block_scales=None):
    """Keep the existing weight view so callers can store or replace individual tensors."""
    from .api import _WeightView, keep_weights, kept_weights

    ops = _cudnn.ops
    if device is None and block_scales is None:
        device = w1.device if w1.is_cuda else torch.device("cuda")
    # cuDNN checks the source devices before packing. Leave same-device inputs
    # in place so it can stream CPU-resident floating weights one expert at a time.
    if device is not None and (
        w1.device != w2.device or any(s.device != w1.device for s in block_scales or ())
    ):
        w1, w2 = w1.to(device=device), w2.to(device=device)
        if block_scales is not None:
            block_scales = tuple(s.to(device=device) for s in block_scales)
    w = ops.moe_prepare_weights(
        w1,
        w2,
        recipe="mxfp4_bf16",
        batch_invariant=True,
        gated=chain.gated,
        activation=chain.act,
        activation_params=chain.params,
        block_scales=block_scales,
        device=device,
    )
    view = _WeightView(w.view())
    _, ticket = kept_weights(view, CLASS)
    keep_weights(view, ticket, CLASS, w, cache_operands=False)
    return view


class BatchInvariantW4A16Runner(BatchInvariantBf16Runner):
    """cuDNN owns routing, both grouped GEMMs, the tile selection and the combine."""

    backend_key = "batch_invariant_w4a16"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.BF16),)
    CLASS = CLASS
    ROW_ALIGN = K_ALIGN
    ROW_RULE = "a positive multiple of 128 (whole 128-element decode stages of the MXFP4 weight)"
    TACTIC_TAG = "moe.w4a16-cudnn-v1"
    N_WEIGHT_TENSORS = 4

    def _act_tensors(self, act) -> List[torch.Tensor]:
        xs = super()._act_tensors(act)
        if xs[0].data_ptr() % 16:
            raise unsupported(
                self.CLASS,
                "hidden_states_q at a storage offset that is not a multiple of 16 bytes",
                "16-byte aligned rows (the gather's vector loads)",
            )
        return xs

    def _read_weights(self, view):
        from .api import keep_weights, kept_weights

        w, ticket = kept_weights(view, CLASS)
        if w is None:
            w = _cudnn.weights_type.from_view(view)
            keep_weights(view, ticket, CLASS, w, cache_operands=False)
        return w, None

    def _weight_tensors(self, w):
        return [w.w1i, w.s1t, w.w2, w.s2t]

    def _weights_from_tensors(self, a, tensors):
        return _cudnn.weights_type(*tensors, a.gated, a.act, a.params)

    def pack_inputs(self, act, weights):
        xs, w = self._validate_layer_inputs(act, weights)
        if act.routing_input_mode is RoutingInputMode.FromLogits:
            routing = [act.routing_logits]
            if act.routing_bias is not None:
                routing.append(act.routing_bias)
        else:
            routing = [act.topk_ids, act.topk_weights]
        packed = _PackedInputs(xs + self._weight_tensors(w) + routing)
        packed.weights = w
        has_output = self.config.finalize.do_finalize and act.output is not None
        if has_output:
            x = xs[0]
            packed.append(
                _resolve_output_buffer(
                    act, x.shape[0], x.shape[1], x.device, True, type(self).__name__
                )
            )
        packed.launch_state = (act.routing_input_mode, has_output)
        return packed

    def get_valid_tactics(self, inputs, profile):
        self._require_built()
        return [0]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        *,
        launch_state=None,
        **kwargs,
    ):
        self._require_built()
        if tactic not in (-1, None, 0):
            raise ValueError(f"Unknown cuDNN W4A16 tactic {tactic!r}")
        start = 1 + self.N_WEIGHT_TENSORS
        w = getattr(inputs, "weights", None)
        if w is None:
            # Profiling may rebuild the tensor list without its Python attributes.
            w = self._weights_from_tensors(self._activation(), inputs[1:start])
        state = getattr(inputs, "launch_state", launch_state)
        if state is None:
            raise ValueError("W4A16 requires the routing mode from pack_inputs")
        mode, has_output = state
        if mode is RoutingInputMode.FromLogits:
            routing = dict(
                routing_logits=inputs[start],
                top_k=operator.index(self.config.routing.top_k),
                routing_method=self._method.name,
                routing_bias=inputs[start + 1] if self._method.bias else None,
                routing_scale=self._scale_tensor() if self._method.scaled else None,
            )
        elif mode in (
            RoutingInputMode.UnpackedPrecomputed,
            RoutingInputMode.PackedPrecomputed,
        ):
            routing = dict(
                topk_ids=inputs[start],
                topk_weights=inputs[start + 1],
                packed=mode is RoutingInputMode.PackedPrecomputed,
            )
        else:
            raise ValueError("W4A16 requires the routing mode from pack_inputs")
        finalize = self.config.finalize.do_finalize
        result = _cudnn.ops.moe_forward(
            inputs[0],
            w,
            batch_invariant=True,
            local_expert_offset=self._local_experts()[0],
            num_experts=operator.index(self.config.routing.num_experts),
            finalize=finalize,
            **routing,
        )
        if not finalize:
            return list(result)
        out = result["output"]
        if not has_output:
            return out
        # cuDNN allocates its result. The caller's buffer may have been created
        # in inference mode even when the current call is outside it.
        with torch.inference_mode():
            return inputs[-1].copy_(out)
