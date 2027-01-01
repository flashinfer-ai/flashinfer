"""NVLink two-sided MoE communication over MNNVL FIFO channels.

Sender and receiver kernels exchange packets through per-peer FIFOs in
symmetric memory, like a collective. A prepare step first exchanges the
routing (expert ids, weights, EPLB statistics) and per-rank token counts; the
token payloads then follow as all-to-all-v transfers. The symmetric footprint
depends on the number of channels, not on the token count.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Optional, Sequence

from .....core.comm.communication import (
    MoEEpCommParams,
    MoEEpCommunication,
    MoEEpDispatchResult,
    register_communication,
)
from ..nvlink_common import (
    mnnvl_mapping_and_config,
    nvlink_platform_supported,
    validate_extra_payloads,
)
from .config import NVLinkTwoSidedConfig

if TYPE_CHECKING:
    import torch

    from ......comm.mapping import Mapping
    from .....config import BootstrapConfig


# One FIFO entry holds 128 packets of 1920 payload bytes (240 KiB), so each
# transferred row must fit in one entry, be positive, and align to 16 bytes.
_MAX_ROW_BYTES = 240 * 1024


@register_communication("nvlink_two_sided")
class NVLinkTwoSidedAlltoAll(MoEEpCommunication):
    """Run two-sided all-to-all-v over NVLink with :class:`NVLinkTwoSidedConfig`.

    Requires ``num_experts`` divisible by 4 and contiguous 2-D token rows
    (activations, scale factors, extra payloads) starting 16-byte aligned, with
    element size dividing 8 bytes and positive row width a multiple of 16 bytes
    up to 240 KiB. EPLB statistics, when passed to :meth:`dispatch`, must cover
    all ``num_experts`` experts.

    **Layout.** Dispatch packs tokens consecutively in source rank order.
    The first slot for a source follows all tokens received from lower
    ranks. Order within a source is unspecified. Dispatch sets every
    expert ID in the unused tail to ``invalid_expert_id``.
    """

    # FIFO and prepare workspaces keyed by (ep_rank, ep_size). The FIFO
    # positions persist in the workspace across calls, so a workspace lives as
    # long as the process and every instance of the same group shares it.
    _WORKSPACES: ClassVar[dict[tuple[int, int], dict[str, Any]]] = {}

    def __init__(
        self,
        bootstrap: "BootstrapConfig",
        params: MoEEpCommParams,
        config: Optional[NVLinkTwoSidedConfig] = None,
    ) -> None:
        self.config = NVLinkTwoSidedConfig() if config is None else config
        # Collective platform check across the EP group; it runs before the
        # base class's local check so that no rank fails alone.
        mapping, mnnvl_config = mnnvl_mapping_and_config(
            bootstrap, self.config.comm_backend
        )
        super().__init__(bootstrap, params)
        from ......comm.mnnvl import MnnvlMemory

        if params.num_experts % 4 != 0:
            raise ValueError(
                "NVLinkTwoSidedAlltoAll requires num_experts divisible by 4, "
                f"got {params.num_experts}"
            )
        MnnvlMemory.initialize()
        if mnnvl_config is not None:
            MnnvlMemory.set_comm_from_config(mapping, mnnvl_config)  # type: ignore[attr-defined]
        workspaces = self._acquire_workspaces(mapping)
        self._workspace: "torch.Tensor | None" = workspaces["workspace"]
        self._prepare_workspace: "torch.Tensor | None" = workspaces["prepare_workspace"]
        self._state: Optional[dict[str, Any]] = None

    @classmethod
    def is_platform_supported(cls) -> bool:
        return nvlink_platform_supported()

    def _acquire_workspaces(self, mapping: "Mapping") -> dict[str, Any]:
        import torch

        from ......comm.mnnvl import MnnvlMemory
        from .kernels import (
            comm_workspace_size_per_rank,
            prepare_workspace_size_per_rank,
        )

        key = (self.ep_rank, self.ep_size)
        workspaces = self._WORKSPACES.get(key)
        if workspaces is None:
            memory = MnnvlMemory(mapping, comm_workspace_size_per_rank(self.ep_size))
            prepare_memory = MnnvlMemory(
                mapping, prepare_workspace_size_per_rank(self.ep_size)
            )
            workspaces = {
                "memory": memory,
                "prepare_memory": prepare_memory,
                "workspace": memory.as_torch_strided_tensor(torch.uint64),
                "prepare_workspace": prepare_memory.as_torch_strided_tensor(
                    torch.uint64
                ),
            }
            self._WORKSPACES[key] = workspaces
        return workspaces

    def _alltoallv(
        self,
        x: "torch.Tensor",
        output: "torch.Tensor",
        send_cumsum: "torch.Tensor",
        send_indices: "torch.Tensor",
        recv_cumsum: "torch.Tensor",
        recv_indices: "torch.Tensor",
    ) -> "torch.Tensor":
        """Move the rows of ``x`` selected by the send indices to the receive
        indices of ``output`` on the peer ranks; rows nobody sends to keep
        their contents."""
        from .kernels import alltoallv

        if x.dim() != 2:
            raise ValueError(f"expected a 2D tensor, got shape {tuple(x.shape)}")
        alltoallv(
            x,
            send_cumsum,
            send_indices,
            output,
            recv_cumsum,
            recv_indices,
            self._workspace,
            self.ep_rank,
            self.ep_size,
        )
        return output

    def dispatch(
        self,
        hidden_states: "torch.Tensor",
        topk_ids: "torch.Tensor",
        topk_weights: "torch.Tensor | None" = None,
        *,
        hidden_states_scale: "torch.Tensor | None" = None,
        runtime_max_tokens_per_rank: Optional[int] = None,
        eplb_local_stats: "torch.Tensor | None" = None,
        extra_payloads: "Sequence[torch.Tensor]" = (),
    ) -> MoEEpDispatchResult:
        import torch

        from .kernels import prepare

        if self._workspace is None:
            raise RuntimeError("NVLinkTwoSidedAlltoAll has been destroyed")
        if self._state is not None:
            raise RuntimeError("dispatch called twice without an intervening combine")
        tokens_per_rank = self._resolve_runtime_max_tokens_per_rank(
            runtime_max_tokens_per_rank
        )
        extras = validate_extra_payloads(
            extra_payloads, hidden_states, topk_ids.shape[0]
        )
        for index, payload in enumerate(extras):
            elt_size = payload.element_size()
            if elt_size > 8 or 8 % elt_size != 0:
                raise ValueError(
                    f"extra_payloads[{index}] element size ({elt_size} bytes) "
                    "must divide 8 bytes for NVLinkTwoSidedAlltoAll"
                )
            row_bytes = payload.shape[1] * elt_size
            if row_bytes <= 0 or row_bytes % 16 != 0 or row_bytes > _MAX_ROW_BYTES:
                raise ValueError(
                    f"extra_payloads[{index}] row width ({row_bytes} bytes) "
                    f"must be a positive multiple of 16 bytes and at most "
                    f"{_MAX_ROW_BYTES} bytes for NVLinkTwoSidedAlltoAll"
                )
            if payload.data_ptr() % 16 != 0:
                raise ValueError(
                    f"extra_payloads[{index}] data pointer must be 16-byte "
                    "aligned for NVLinkTwoSidedAlltoAll"
                )
        if topk_ids.dtype != torch.int32:
            topk_ids = topk_ids.to(torch.int32)
        if topk_weights is not None and topk_weights.dtype != torch.float32:
            topk_weights = topk_weights.to(torch.float32)

        num_experts = self.params.num_experts
        (
            recv_topk_ids,
            recv_topk_weights,
            send_cumsum,
            send_indices,
            recv_cumsum,
            recv_indices,
            backward_recv_indices,
            gathered_stats,
        ) = prepare(
            topk_ids,
            topk_weights,
            eplb_local_stats,
            self._prepare_workspace,
            tokens_per_rank,
            self.ep_rank,
            self.ep_size,
            num_experts,
            num_experts,
            self.params.top_k,
        )
        # The prepare kernel uses num_experts for all IDs in the unused tail.
        if self.params.invalid_expert_id != num_experts:
            recv_topk_ids.masked_fill_(
                recv_topk_ids == num_experts, self.params.invalid_expert_id
            )

        # recv_indices places all received tokens at the start of this buffer.
        recv_rows = self.ep_size * tokens_per_rank

        def receive(payload: "torch.Tensor") -> "torch.Tensor":
            return self._alltoallv(
                payload,
                payload.new_empty(recv_rows, payload.shape[1]),
                send_cumsum,
                send_indices,
                recv_cumsum,
                recv_indices,
            )

        recv_hidden = receive(hidden_states)
        recv_scale = None
        if hidden_states_scale is not None:
            recv_scale = receive(hidden_states_scale)
        recv_extra = tuple(receive(payload) for payload in extras)

        self._state = {
            "send_cumsum": send_cumsum,
            "recv_cumsum": recv_cumsum,
            "recv_indices": recv_indices,
            "backward_recv_indices": backward_recv_indices,
            "local_num_tokens": hidden_states.shape[0],
        }
        return MoEEpDispatchResult(
            hidden_states=recv_hidden,
            hidden_states_scale=recv_scale,
            topk_ids=recv_topk_ids,
            topk_weights=recv_topk_weights,
            tokens_per_rank=tokens_per_rank,
            eplb_gathered_stats=gathered_stats,
            extra_payloads=recv_extra,
        )

    def combine(
        self,
        expert_output: "torch.Tensor",
        *,
        output: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        import torch

        state = self._state
        if state is None:
            raise RuntimeError("combine called before dispatch")
        if expert_output.dim() == 3:
            expert_output = expert_output.flatten(0, 1)
        top_k = self.params.top_k
        num_tokens = state["local_num_tokens"]
        # Send each received row back to the top-k slot it came from, then
        # reduce over the slots; slots without a row stay zero.
        per_slot = self._alltoallv(
            expert_output,
            expert_output.new_zeros(num_tokens * top_k, expert_output.shape[1]),
            state["recv_cumsum"],
            state["recv_indices"],
            state["send_cumsum"],
            state["backward_recv_indices"],
        )
        self._state = None
        combined = torch.sum(
            per_slot.view(num_tokens, top_k, expert_output.shape[1]), dim=1
        )
        if output is not None:
            output.copy_(combined)
            return output
        return combined

    def destroy(self) -> None:
        # The workspaces stay with the process for later instances.
        self._workspace = None
        self._prepare_workspace = None
        self._state = None
