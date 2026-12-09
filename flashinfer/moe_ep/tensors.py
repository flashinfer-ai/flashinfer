"""MoEEpTensors — the bundle of tensors `MoEEpLayer.forward()` consumes.

`hidden_states` and `topk_ids` / `topk_weights` are required; the rest are
optional outputs the backend may populate during dispatch/combine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch


@dataclass
class MoEEpTensors:
    """Per-iteration tensor bundle for MoE EP.

    Mutable on purpose: backends populate ``num_tokens_per_expert`` /
    ``recv_count`` in place during dispatch when an
    :class:`flashinfer.moe_ep.algo_knobs.HandleAlgoKnobNumReceivedTokens`
    knob targets them.
    """

    hidden_states: "torch.Tensor"
    topk_ids: "torch.Tensor"
    topk_weights: "torch.Tensor"
    scales: Optional["torch.Tensor"] = None
    fc1_alpha: Optional["torch.Tensor"] = None
    fc2_alpha: Optional["torch.Tensor"] = None
    fc1_norm_const: Optional["torch.Tensor"] = None
    # ``(num_tokens,)`` fp32 per-token fc1 activation scale (NVFP4 mega path,
    # requires ``enable_fc1_activation_per_token_scale`` on the kernel config):
    # multiplied into the dequantized fc1 output before the clamp / activation.
    fc1_activation_per_token_scale: Optional["torch.Tensor"] = None
    recv_count: Optional["torch.Tensor"] = None
    num_tokens_per_expert: Optional["torch.Tensor"] = None
    output: Optional["torch.Tensor"] = None
    # Largest ``num_tokens`` over the EP ranks for this step, the same on
    # every rank. ``MoEEpSplitLayer`` passes it to
    # :meth:`MoEEpCommunication.dispatch` as ``runtime_max_tokens_per_rank``,
    # which sizes the receive rows and the inner kernel's batch; ``None``
    # uses ``FleetParams.max_tokens_per_rank``. ``MoEEpMegaLayer`` hands it to
    # its backend, where the NVLinkOneSided MegaMoE picks the step's tactic
    # (synchronization protocol and schedule) from it while the capacity only
    # sizes the workspace; every rank then passes the same value, step after
    # step in the same order. Fleet/Handle transports and the other mega
    # backends ignore it.
    runtime_max_tokens_per_rank: Optional[int] = None
    # Shared-expert input when routed activations are already quantized in a
    # different format. BF16 is quantized by the backend; MXFP8 also needs scales.
    shared_hidden_states: Optional["torch.Tensor"] = None
    shared_scales: Optional["torch.Tensor"] = None
    # Internal receipt populated only by ``MoEEpMegaLayer.staging_buffers()`` so
    # ``forward()`` / ``stage_inputs()`` can verify and skip re-staging when an
    # upstream fused kernel wrote directly into the workspace's staging planes.
    _prestaged_workspace: Any = field(
        default=None, init=False, repr=False, compare=False
    )
    _prestaged_rows: Optional[int] = field(
        default=None, init=False, repr=False, compare=False
    )
    _prestaged_protocol: Optional[str] = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def num_tokens(self) -> int:
        """Batch size for this forward (``hidden_states.shape[0]``)."""
        return self.hidden_states.shape[0]
