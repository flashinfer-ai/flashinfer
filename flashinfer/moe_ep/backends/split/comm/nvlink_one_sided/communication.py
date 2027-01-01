"""One-sided NVLink communication for expert parallelism.

Dispatch sends each token once to each rank that owns a selected expert.
Combine sums the ranks' contributions on the source rank. With fence,
the source reads peer outputs after a completion signal. With sentinel,
peers write their outputs to the source, which checks each vector for
arrival.
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Optional, Sequence

from .....core.comm.communication import (
    MoEEpCommParams,
    MoEEpCommunication,
    MoEEpDispatchResult,
    register_communication,
)
from ..nvlink_common import (
    check_round_owner,
    mnnvl_mapping_and_config,
    nvlink_platform_supported,
    remap_mnnvl_memory,
    unmap_mnnvl_memory,
    validate_extra_payloads,
)
from .config import NVLinkOneSidedConfig
from .kernels import get_nvlink_one_sided_alltoall_module, layout_constants

if TYPE_CHECKING:
    import torch

    from ......comm.abstractions import CommBackend
    from .....config import BootstrapConfig

logger = logging.getLogger(__name__)

_MAX_TIMEOUT_SEC = 24 * 60 * 60
# Top-k values the kernels are specialized for.
_SUPPORTED_TOP_K = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 22)
# Sentinel protocol: its payload format (layout constant suffix) per dispatch format.
_SENTINEL_FORMATS = {
    None: "BF16",
    "BF16": "BF16",
    "MXFP8": "MXFP8",
    "DeepSeekFp8": "FP8_BLOCK128",
    "NVFP4": "NVFP4",
}


class _SentinelRow(NamedTuple):
    """Row geometry of a sentinel payload format, from the kernel module."""

    hidden_bytes: int  # one token's hidden states
    scale_bytes: int  # one token's scales (0 for BF16)
    blocks_per_token: int  # dispatch blocks per token slot
    bytes_per_row: int  # sentinel workspace bytes per (source rank, token) row


def _sentinel_row(
    module: Any, index: Any, sentinel_format: str, params: MoEEpCommParams
) -> _SentinelRow:
    """Raises if the kernels do not take rows of ``params.hidden_size``."""
    return _SentinelRow(
        *map(
            int,
            module.moe_a2a_sentinel_row_bytes(
                getattr(index, f"SENTINEL_FORMAT_{sentinel_format}"),
                params.hidden_size,
                params.top_k,
            ),
        )
    )


def _probe_sentinel_support(
    module: Any,
    params: MoEEpCommParams,
    config: NVLinkOneSidedConfig,
    ep_size: int,
    index: Any,
) -> Optional[str]:
    import torch

    if not module.moe_a2a_sentinel_available():
        return "the kernel module has no sentinel kernels for this GPU"
    if ep_size > index.SENTINEL_MAX_RANKS:
        return f"it supports at most {index.SENTINEL_MAX_RANKS} EP ranks"
    if params.top_k > index.SENTINEL_MAX_TOP_K:
        return f"it supports top_k <= {index.SENTINEL_MAX_TOP_K}"
    if params.token_dtype != torch.bfloat16:
        return "it combines BF16 expert outputs only"
    if config.use_low_precision_combine:
        return "it has no FP8 combine"
    if ((params.invalid_expert_id - index.SENTINEL_ID_ROW_SENTINEL) & 0xFFFFFFFF) == 0:
        return "invalid_expert_id equals its expert-id sentinel as an int32"
    name = getattr(params.dispatch_format, "name", None)
    if name not in _SENTINEL_FORMATS:
        return f"it does not carry the dispatch format {name}"
    _sentinel_row(module, index, _SENTINEL_FORMATS[name], params)
    return None


def _sentinel_unsupported_reason(
    module: Any,
    params: MoEEpCommParams,
    config: NVLinkOneSidedConfig,
    ep_size: int,
    index: Any,
) -> Optional[str]:
    """Why this rank cannot use the sentinel protocol, or ``None`` if it can.

    Never raises: every rank must reach the collective protocol agreement, and
    a rank whose probe fails falls back to the fence protocol with the others.
    """
    try:
        return _probe_sentinel_support(module, params, config, ep_size, index)
    except Exception as exc:  # CUDA queries and the kernels' row checks alike
        return f"the sentinel support probe failed: {type(exc).__name__}: {exc}"


@register_communication("nvlink_one_sided")
class NVLinkOneSidedAlltoAll(MoEEpCommunication):
    """Dispatch and combine tokens over NVLink using :class:`NVLinkOneSidedConfig`.

    Each token travels to a destination rank once, even if several of its
    selected experts run there. Your expert kernel applies the routing
    weights and sums the local contributions for each token. :meth:`combine`
    then sums the contributions from all ranks in the original token order.

    See the :ref:`dispatch and combine example <nvlink-one-sided-example>`
    for a complete step. The `NVLinkOneSided paper <https://arxiv.org/abs/2611.13188>`_
    describes the rank-major buffer layout and the Fence and Sentinel protocols.

    Parameters
    ----------
    bootstrap : BootstrapConfig
        The expert-parallel (EP) group and this rank's index in it.
    params : MoEEpCommParams
        Token capacity, activation format and routing dimensions. The number
        of experts must be divisible by the EP group size. Supported
        ``top_k`` values are 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18 and 22.
    config : NVLinkOneSidedConfig, optional
        Protocol and workspace options. Defaults to :class:`NVLinkOneSidedConfig`
        with ``sync_protocol="auto"``. See
        :ref:`Sentinel requirements <moe-ep-sentinel-requirements>`
        for supported configurations and when dispatch falls back to fence.

    Note
    ----
    **Call order.** All ranks create, use and destroy their instances in
    the same order. A rank with no local work still calls :meth:`dispatch`,
    processes any tokens it receives and calls :meth:`combine`. It can pass
    empty tensors or pad its inputs to the captured shape. Reuse the
    instance across steps and call :meth:`destroy` after the last step.

    **Shared workspaces.** Instances with the same layout share buffers
    and routing state. Only one dispatch/combine pair can be in flight
    per workspace. Finish the matching combine before dispatching the next
    microbatch, even on another instance. Use CUDA events across streams.
    Creating a second instance with the same layout does not provide a
    separate workspace for overlap.

    **CUDA Graphs.** Create the instance before capture. Capture fixes both
    the local input shape (including padding) and ``runtime_max_tokens_per_rank``.
    All ranks must agree on the limit, but their local token counts can
    differ. If the local shape and the limit vary independently, match
    both when selecting a graph. With ``sync_protocol="auto"``, replay uses
    the protocol selected at capture. Rank masking requires eager execution.
    """

    # Dispatch sends a token only to the ranks owning one of its valid expert
    # ids. The fence combine reads the received rows of the slots it filled,
    # the sentinel combine the rows whose ids row names this rank a target.
    combine_reads_only_local_expert_rows: ClassVar[bool] = True
    # Workspaces shared by instances with the same layout, keyed by
    # (ep_rank, ep_size, layout).
    _WORKSPACES: ClassVar[dict[tuple, dict[str, Any]]] = {}

    def __init__(
        self,
        bootstrap: "BootstrapConfig",
        params: MoEEpCommParams,
        config: Optional[NVLinkOneSidedConfig] = None,
    ) -> None:
        import torch

        from ......comm.mnnvl import MnnvlMemory
        from ......utils import device_support_pdl

        self.config = config = NVLinkOneSidedConfig() if config is None else config
        # Collective platform check across the EP group; it runs before the
        # base class's local check so that no rank fails alone.
        mapping, mnnvl_config = mnnvl_mapping_and_config(bootstrap, config.comm_backend)
        super().__init__(bootstrap, params)

        if config.extra_payload_bytes_per_token < 0:
            raise ValueError("extra_payload_bytes_per_token must be non-negative")
        if not 0 <= config.eplb_stats_num_experts <= params.num_experts:
            raise ValueError("eplb_stats_num_experts must be in [0, num_experts]")
        if isinstance(config.timeout_sec, bool) or not isinstance(
            config.timeout_sec, int
        ):
            raise TypeError("timeout_sec must be an integer number of seconds")
        if not 0 < config.timeout_sec <= _MAX_TIMEOUT_SEC:
            raise ValueError(f"timeout_sec must be in 1..{_MAX_TIMEOUT_SEC}")
        if params.top_k not in _SUPPORTED_TOP_K:
            raise ValueError(
                f"NVLinkOneSidedAlltoAll supports top_k in {_SUPPORTED_TOP_K}, "
                f"got {params.top_k}"
            )

        self._module = get_nvlink_one_sided_alltoall_module()
        self._index = index = layout_constants()
        if self.ep_size > index.MAX_RANKS:
            raise ValueError(
                f"NVLinkOneSidedAlltoAll supports at most {index.MAX_RANKS} EP "
                f"ranks, got {self.ep_size}"
            )

        MnnvlMemory.initialize()
        MnnvlMemory.set_comm_from_config(mapping, mnnvl_config)
        comm = MnnvlMemory.get_comm(mapping)
        device = torch.device("cuda", torch.cuda.current_device())
        self._enable_pdl = (
            device_support_pdl(device)
            if config.enable_pdl is None
            else config.enable_pdl
        )

        # Every rank must agree on the protocol and, under "auto", on an
        # explicit sentinel limit (they decide each step's protocol and the
        # workspace layout) and on whether all of them support the sentinel
        # protocol: one collective for all.
        protocol = config._effective_sync_protocol()
        auto_limit = (
            config._effective_auto_protocol_token_threshold()
            if protocol == "auto"
            else None
        )
        sentinel_reason = None
        if protocol != "fence":
            sentinel_reason = _sentinel_unsupported_reason(
                self._module, params, config, self.ep_size, index
            )
        votes = comm.allgather(
            (protocol, auto_limit, protocol != "fence" and sentinel_reason is None)
        )
        for i, name in enumerate(("sync_protocol", "auto_protocol_token_threshold")):
            if len({v[i] for v in votes}) > 1:
                raise ValueError(
                    f"{name} must be the same on every EP rank, got "
                    + ", ".join(sorted({repr(v[i]) for v in votes}))
                )
        sentinel_capable = all(v[2] for v in votes)
        if protocol != "fence" and not sentinel_capable:
            (logger.warning if protocol == "sentinel" else logger.info)(
                "NVLink one-sided sentinel protocol disabled, every step takes the "
                "fence protocol: %s",
                sentinel_reason or "another EP rank does not support it",
            )

        tokens = self.ep_size * params.max_tokens_per_rank
        alignment = index.WORKSPACE_ALIGNMENT
        # Each dispatch payload (activations, scale factors, expert ids,
        # weights) starts on its own aligned boundary.
        dispatch_bytes = (
            tokens
            * (
                params.dispatch_bytes_per_token
                + 2 * params.top_k * 4
                + config.extra_payload_bytes_per_token
            )
            + index.MAX_PAYLOADS * alignment
        )
        # Expert outputs come back unquantized, at least 16 bits wide.
        combine_element_size = max(params.token_dtype.itemsize, 2)
        combine_input_bytes = tokens * params.hidden_size * combine_element_size
        self._sentinel_max_tokens = 0
        self._sentinel_format: Optional[str] = None
        self._sentinel_row: Optional[_SentinelRow] = None
        sentinel_format_index = 0
        if protocol == "sentinel":
            max_tokens = params.max_tokens_per_rank
        else:
            max_tokens = 256 if auto_limit is None else auto_limit
        max_tokens = min(max_tokens, params.max_tokens_per_rank)
        if sentinel_capable and max_tokens > 0:
            sentinel_format = _SENTINEL_FORMATS[
                getattr(params.dispatch_format, "name", None)
            ]
            self._sentinel_row = _sentinel_row(
                self._module, index, sentinel_format, params
            )
            self._sentinel_max_tokens = max_tokens
            self._sentinel_format = sentinel_format
            sentinel_format_index = getattr(index, f"SENTINEL_FORMAT_{sentinel_format}")
        metainfo = torch.empty(index.NUM_METAINFO_FIELDS, dtype=torch.int64)
        self._module.moe_a2a_get_workspace_layout(
            self.ep_size,
            params.max_tokens_per_rank,
            params.top_k,
            dispatch_bytes,
            combine_input_bytes,
            config.eplb_stats_num_experts,
            self._sentinel_max_tokens,
            sentinel_format_index,
            params.hidden_size,
            metainfo,
        )
        self._state = self._acquire_workspace(mapping, comm, metainfo)
        self.workspace: "torch.Tensor" = self._state["workspace"]
        self.metainfo: "torch.Tensor" = self._state["metainfo"]
        # Contiguous bytes of this rank's slice of the workspace.
        self._rank_bytes = self.workspace[self.ep_rank]
        self._round: Optional[dict[str, Any]] = None

    def _acquire_workspace(
        self,
        mapping: Any,
        comm: "CommBackend",
        metainfo: "torch.Tensor",
    ) -> dict[str, Any]:
        import torch

        from ......comm.mnnvl import MnnvlMemory

        key = (self.ep_rank, self.ep_size, tuple(metainfo.tolist()))
        state = self._WORKSPACES.get(key)
        if state is None:
            size = int(metainfo[self._index.WORKSPACE_SIZE_INDEX])
            mnnvl_mem = MnnvlMemory(mapping, size)
            workspace = mnnvl_mem.as_torch_strided_tensor(torch.uint8)
            self._module.moe_a2a_initialize(
                workspace, metainfo, self.ep_rank, self.ep_size
            )
            # No peer may publish into this workspace until every rank has
            # cleared its own slice.
            comm.barrier()
            if self._sentinel_max_tokens and self.ep_rank == 0:
                sentinel_bytes = size - int(
                    metainfo[self._index.SENTINEL_STATE_OFFSET_INDEX]
                )
                logger.info(
                    "NVLink one-sided sentinel protocol: steps of up to %d tokens per "
                    "rank, %.1f MiB of workspace per rank",
                    self._sentinel_max_tokens,
                    sentinel_bytes / (1 << 20),
                )
            state = {
                "key": key,
                "mnnvl_mem": mnnvl_mem,
                "workspace": workspace,
                "metainfo": metainfo,
                "views": {},
                # Instances sharing the workspace, and CFT endpoints bound to it
                # (cft.CftEndpoints); the last one to drop its reference frees it.
                "refcount": 0,
                # Instance whose dispatch awaits its combine on this workspace.
                "round_owner": None,
            }
            self._WORKSPACES[key] = state
        state["refcount"] += 1
        return state

    @classmethod
    def is_platform_supported(cls) -> bool:
        return nvlink_platform_supported()

    def active_rank_mask(self, active_ranks: Sequence[int]) -> "torch.Tensor":
        """Build a mask of live ranks for experimental fault tolerance.

        Set ``enable_rank_mask=True`` in :class:`NVLinkOneSidedConfig` and pass
        the same mask to :meth:`dispatch` and :meth:`combine` on every live
        rank. Your application must detect failures and agree on the live
        ranks before dispatch.

        Masked ranks receive no tokens and contribute nothing to the result.
        The routing weights of the remaining experts stay unchanged.

        Parameters
        ----------
        active_ranks : Sequence[int]
            Live EP rank IDs, including this rank.

        Returns
        -------
        torch.Tensor
            CPU bitmask of type ``uint64``. Bit ``r`` marks rank ``r`` as active.
        """
        import torch

        mask = 0
        for rank in active_ranks:
            rank = int(rank)
            if not 0 <= rank < self.ep_size:
                raise ValueError(f"rank {rank} out of range [0, {self.ep_size})")
            mask |= 1 << rank
        words = (self._index.MAX_RANKS + 63) // 64
        return torch.tensor(
            [(mask >> (64 * word)) & 0xFFFFFFFFFFFFFFFF for word in range(words)],
            dtype=torch.uint64,
        )

    def _workspace_view(
        self, offset: int, dtype: "torch.dtype", shape: tuple[int, ...]
    ) -> "torch.Tensor":
        """Cached ``shape`` view of this rank's workspace bytes at ``offset``."""
        views = self._state["views"]
        key = (offset, dtype, shape)
        view = views.get(key)
        if view is None:
            numel = 1
            for extent in shape:
                numel *= extent
            nbytes = numel * dtype.itemsize
            view = self._rank_bytes.narrow(0, offset, nbytes).view(dtype).view(shape)
            views[key] = view
        return view

    @property
    def _sentinel_enabled(self) -> bool:
        return self._state is not None and self._sentinel_max_tokens > 0

    def _sentinel_carries(
        self,
        tokens_per_rank: int,
        hidden_states: "torch.Tensor",
        hidden_states_scale: "torch.Tensor | None",
        topk_weights: "torch.Tensor | None",
        eplb_local_stats: "torch.Tensor | None",
    ) -> bool:
        """Whether this step takes the sentinel protocol: few enough tokens, no
        EPLB statistics and payloads in the instance's format. The fence
        protocol takes the other steps.

        Depends only on values every rank passes alike, so all ranks take the
        same protocol.
        """
        if tokens_per_rank > self._sentinel_max_tokens or eplb_local_stats is not None:
            return False
        row = self._sentinel_row

        def row_bytes(tensor: "torch.Tensor | None") -> int:
            if tensor is None:
                return 0
            return tensor.shape[1] * tensor.element_size() if tensor.dim() == 2 else -1

        if (row_bytes(hidden_states), row_bytes(hidden_states_scale)) != (
            row.hidden_bytes,
            row.scale_bytes,
        ):
            return False
        # Senders rewrite payload words equal to a sentinel the way the format
        # keeps its values (NaN stays NaN), so the dtype must be the format's.
        if self._sentinel_format == "BF16":
            import torch

            if hidden_states.dtype != torch.bfloat16:
                return False
        elif hidden_states.element_size() != 1:  # quantized values are bytes
            return False
        return topk_weights is None or (
            topk_weights.dim() == 2
            and (topk_weights.shape[1], topk_weights.element_size())
            == (self.params.top_k, 4)
        )

    def _check_rank_mask(self, active_rank_mask: "torch.Tensor | None") -> None:
        import torch

        if not self.config.enable_rank_mask:
            if active_rank_mask is not None:
                raise ValueError("active_rank_mask requires enable_rank_mask=True")
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "NVLinkOneSidedAlltoAll with enable_rank_mask=True cannot be "
                "captured into a CUDA graph: the active-rank mask is fixed at "
                "capture time."
            )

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
        active_rank_mask: "torch.Tensor | None" = None,
    ) -> MoEEpDispatchResult:
        """Send tokens and their routing information to the selected experts.

        Each token payload must be a contiguous 2-D tensor on this rank's
        GPU with a 16-byte aligned starting address. All ranks must agree
        on ``runtime_max_tokens_per_rank`` and on the number, order, width
        and dtype of the payloads. Local token counts can differ.

        Parameters
        ----------
        hidden_states : torch.Tensor
            Activations of shape ``[local_num_tokens, cols]`` in the
            format specified by ``MoEEpCommParams.dispatch_format``.
        topk_ids : torch.Tensor
            Global expert IDs of shape ``[local_num_tokens, top_k]``.
            Dispatch converts them to ``int32``.
        topk_weights : torch.Tensor, optional
            Routing weights of shape ``[local_num_tokens, top_k]``.
            Use FP32 for sentinel. Fence reserves four bytes per weight.
            For wider weights, include the excess in
            ``extra_payload_bytes_per_token`` as described in
            :meth:`MoEEpCommunication.dispatch`. Either all ranks supply
            weights or all omit them. When sending weights, use shape
            ``[0, top_k]`` for an empty input. A mismatch can return stale
            weights or cause a timeout.
        hidden_states_scale : torch.Tensor, optional
            Block scales of shape ``[local_num_tokens, num_scales]`` for
            quantized activations.
        runtime_max_tokens_per_rank : int, optional
            Positive upper bound on ``local_num_tokens`` across the EP group,
            including input padding. Defaults to
            ``MoEEpCommParams.max_tokens_per_rank`` and cannot exceed it.
            In ``"auto"`` mode, dispatch uses this limit to choose the protocol.
        eplb_local_stats : torch.Tensor, optional
            Local statistics for expert-parallel load balancing (EPLB).
            Pass a 1-D ``int32`` tensor of the same length on every rank,
            or omit it everywhere. The length must be between 1 and
            ``eplb_stats_num_experts``. Gathering statistics selects fence.
        extra_payloads : Sequence[torch.Tensor], optional
            Additional tensors of shape ``[local_num_tokens, cols]`` to send
            unchanged with each token. In :class:`NVLinkOneSidedConfig`, set
            ``extra_payload_bytes_per_token`` to at least
            ``sum(t.shape[1] * t.element_size() for t in extra_payloads)``.
            If payloads vary across steps, reserve the largest per-token total.

            Set ``sync_protocol="fence"`` explicitly. Both ``"auto"`` and
            ``"sentinel"`` raise ``ValueError`` for nonempty extra payloads.

            Each dispatch supports six tensors in total, including
            ``hidden_states``, ``topk_ids`` and any scales and weights.
        active_rank_mask : torch.Tensor, optional
            Live ranks for experimental fault tolerance, from
            :meth:`active_rank_mask`. Required when ``enable_rank_mask=True``
            and disallowed otherwise.

        Returns
        -------
        MoEEpDispatchResult
            Received tokens and routing information. The tensors are views
            of the workspace, valid until the matching :meth:`combine`.

        Note
        ----
        **Input padding.** For each padding token, set all entries in
        ``topk_ids`` to ``MoEEpCommParams.invalid_expert_id`` (default ``-1``).
        Both protocols still check the IDs but skip sending the token's
        activations, scales and routing weights. Sentinel sends invalid IDs
        to peers to signal that the slot is unused. Setting only the routing
        weights to zero still sends the token to its selected experts.

        **Receive layout.** In the result ``recv``, each source rank has a block
        of ``recv.tokens_per_rank`` slots. This field holds the limit passed
        as ``runtime_max_tokens_per_rank``. If you omit the limit or pass
        ``None``, it holds ``MoEEpCommParams.max_tokens_per_rank``.

        * **Fence** packs valid slots at the start of each block in
          unspecified order.
        * **Sentinel** places token ``t`` from rank ``src`` at slot
          ``src * recv.tokens_per_rank + t`` if routed here. Unused slots
          can occur anywhere in the block.

        Both protocols set every expert ID in each unused slot to
        ``invalid_expert_id``. Ignore all other data in those slots.
        For each valid slot, evaluate the experts owned by this rank
        and write their weighted sum to the same slot for :meth:`combine`.

        **Custom kernels.** If your expert kernel uses programmatic
        dependent launch (PDL) to overlap with dispatch, call
        ``cudaGridDependencySynchronize()`` (PTX ``griddepcontrol.wait``)
        before reading the received tensors. Ordinary same-stream launches
        already enforce this ordering.
        """
        import torch

        if self._state is None:
            raise RuntimeError("NVLinkOneSidedAlltoAll has been destroyed")
        extras = validate_extra_payloads(
            extra_payloads, hidden_states, topk_ids.shape[0]
        )
        if extras and self.config.sync_protocol != "fence":
            # The sentinel protocol rewrites payload words equal to its
            # sentinel, so it cannot carry opaque bytes.
            raise ValueError(
                "extra_payloads need an instance constructed with "
                'NVLinkOneSidedConfig(sync_protocol="fence"), got '
                f"sync_protocol={self.config.sync_protocol!r}"
            )
        check_round_owner(self, self._state)
        self._check_rank_mask(active_rank_mask)
        params = self.params
        tokens_per_rank = self._resolve_runtime_max_tokens_per_rank(
            runtime_max_tokens_per_rank
        )
        if topk_ids.dtype != torch.int32:
            topk_ids = topk_ids.to(torch.int32)

        payloads = [hidden_states]
        if hidden_states_scale is not None:
            payloads.append(hidden_states_scale)
        expert_id_index = len(payloads)
        payloads.append(topk_ids)
        if topk_weights is not None:
            payloads.append(topk_weights)
        extra_index = len(payloads)
        payloads.extend(extras)

        use_sentinel = self._sentinel_carries(
            tokens_per_rank,
            hidden_states,
            hidden_states_scale,
            topk_weights,
            eplb_local_stats,
        )
        recv_offsets, combine_offset, eplb_offset = self._module.moe_a2a_dispatch(
            topk_ids,
            payloads,
            self.workspace,
            self.metainfo,
            tokens_per_rank,
            self.ep_rank,
            self.ep_size,
            params.top_k,
            params.num_experts,
            eplb_local_stats,
            expert_id_index if use_sentinel else -1,
            params.invalid_expert_id,
            use_sentinel,
            self.config.enable_rank_mask,
            active_rank_mask,
            self.config.timeout_sec,
            self._enable_pdl,
        )

        recv = [
            self._workspace_view(
                int(offset),
                payload.dtype,
                (self.ep_size, tokens_per_rank, payload.shape[1]),
            )
            for offset, payload in zip(recv_offsets, payloads, strict=True)
        ]
        if not use_sentinel:
            # Sentinel dispatches fill the padding rows' expert ids themselves.
            self._module.moe_a2a_sanitize_expert_ids(
                recv[expert_id_index],
                self.workspace,
                self.metainfo,
                self.ep_rank,
                params.invalid_expert_id,
                self._enable_pdl,
            )
        eplb_gathered_stats = None
        if eplb_local_stats is not None:
            eplb_gathered_stats = self._workspace_view(
                int(eplb_offset),
                torch.int32,
                (self.ep_size, eplb_local_stats.shape[0]),
            )
        self._round = {
            "tokens_per_rank": tokens_per_rank,
            "local_num_tokens": topk_ids.shape[0],
            "combine_offset": int(combine_offset),
            "sentinel": use_sentinel,
        }
        self._state["round_owner"] = self
        recv = [t.flatten(0, 1) for t in recv]
        return MoEEpDispatchResult(
            hidden_states=recv[0],
            hidden_states_scale=recv[1] if hidden_states_scale is not None else None,
            topk_ids=recv[expert_id_index],
            topk_weights=recv[expert_id_index + 1]
            if topk_weights is not None
            else None,
            tokens_per_rank=tokens_per_rank,
            eplb_gathered_stats=eplb_gathered_stats,
            extra_payloads=tuple(recv[extra_index:]),
        )

    def get_combine_input_buffer(self, dtype: "torch.dtype") -> "torch.Tensor":
        """Return a workspace view for writing local expert outputs.

        Call after :meth:`dispatch`. With fence, writing directly into this
        buffer and passing it to :meth:`combine` avoids a copy. With
        ``use_low_precision_combine=True``, combine quantizes the buffer in
        place. Sentinel reads expert outputs directly from any input buffer.

        Parameters
        ----------
        dtype : torch.dtype
            Data type of the expert outputs. It determines how many bytes
            the view spans, independently of the dispatch format. The view
            performs no conversion. Use BF16 for sentinel.

        Returns
        -------
        torch.Tensor
            Workspace view of shape ``[ep_size * recv.tokens_per_rank, hidden_size]``
            in ``dtype``, valid until the matching :meth:`combine`.
        """
        if self._round is None:
            raise RuntimeError("get_combine_input_buffer called before dispatch")
        rows = self.ep_size * self._round["tokens_per_rank"]
        nbytes = rows * self.params.hidden_size * dtype.itemsize
        capacity = int(self.metainfo[self._index.COMBINE_INPUT_SIZE_INDEX])
        if nbytes > capacity:
            raise ValueError(
                f"a {dtype} combine input needs {nbytes} bytes, more than the "
                f"{capacity}-byte combine region"
            )
        return self._workspace_view(
            self._round["combine_offset"], dtype, (rows, self.params.hidden_size)
        )

    def combine(
        self,
        expert_output: "torch.Tensor",
        *,
        output: "torch.Tensor | None" = None,
        active_rank_mask: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        """Sum the contributions for each token on its source rank.

        Parameters
        ----------
        expert_output : torch.Tensor
            Local expert outputs of shape
            ``[ep_size * recv.tokens_per_rank, hidden_size]`` or
            ``[ep_size, recv.tokens_per_rank, hidden_size]``. For each valid slot
            from :meth:`dispatch`, apply the routing weights and sum over
            local experts before calling this method.

            Pass a contiguous, 16-byte aligned CUDA tensor. Fence accepts
            FP16 and BF16. Sentinel requires BF16.
        output : torch.Tensor, optional
            Preallocated result of shape ``[local_num_tokens, hidden_size]``
            on the same device and with the same dtype as ``expert_output``.
            Pass this buffer to reuse it across steps. If omitted, FlashInfer
            allocates a new tensor.
        active_rank_mask : torch.Tensor, optional
            For experimental fault tolerance, pass the same live-rank mask
            as in :meth:`dispatch`.

        Returns
        -------
        torch.Tensor
            Combined outputs in the original local token order, with shape
            ``[local_num_tokens, hidden_size]`` and the dtype of ``expert_output``.
            If you supply ``output``, this method writes into it and returns it.
        """
        import torch

        state = self._round
        if state is None:
            raise RuntimeError("combine called before dispatch")
        self._check_rank_mask(active_rank_mask)
        tokens_per_rank = state["tokens_per_rank"]
        if expert_output.dim() == 2:
            payload = expert_output.view(self.ep_size, tokens_per_rank, -1)
        elif expert_output.dim() == 3:
            payload = expert_output
        else:
            raise ValueError(
                f"expert_output must be 2D or 3D, got shape {tuple(expert_output.shape)}"
            )
        hidden = payload.shape[-1]
        if output is None:
            output = torch.empty(
                state["local_num_tokens"],
                hidden,
                dtype=payload.dtype,
                device=payload.device,
            )
        # A sentinel dispatch is followed by a sentinel combine.
        use_sentinel = state["sentinel"]
        self._module.moe_a2a_combine(
            payload,
            state["local_num_tokens"],
            self.workspace,
            self.metainfo,
            tokens_per_rank,
            self.ep_rank,
            self.ep_size,
            self.params.top_k,
            state["combine_offset"],
            False,
            self.config.use_low_precision_combine,
            self.config.enable_rank_mask,
            active_rank_mask,
            output,
            self.config.timeout_sec,
            self._enable_pdl,
            use_sentinel,
        )
        self._round = None
        self._state["round_owner"] = None
        return output

    def checkpoint_prepare(self) -> None:
        """Release the workspace's physical memory before a process checkpoint.

        Call on every EP rank between steps, after all work on the
        workspace completes. The virtual addresses stay
        reserved so captured CUDA graphs can reuse them after
        :meth:`checkpoint_restore`.

        .. code-block:: python

            comm.checkpoint_prepare()
            # Checkpoint the process, then restore it.
            comm.checkpoint_restore(comm_backend)

        Repeated calls on a shared workspace have no effect. If unmapping
        fails partway through, restart the rank.
        """
        state = self._state
        if state is None:
            raise RuntimeError("NVLinkOneSidedAlltoAll has been destroyed")
        if state["round_owner"] is not None:
            raise RuntimeError("checkpoint_prepare called between dispatch and combine")
        unmap_mnnvl_memory(state["mnnvl_mem"])

    def checkpoint_restore(self, comm_backend: "CommBackend") -> None:
        """Restore the workspace after resuming from a process checkpoint.

        Call on every EP rank in the same order after :meth:`checkpoint_prepare`.
        If the workspace is already mapped, this call has no effect. If
        remapping fails partway through, restart the rank.

        Parameters
        ----------
        comm_backend : CommBackend
            A fresh communicator for the original EP group. Each peer must
            retain its original EP rank. FlashInfer checks only the local
            rank and group size.
        """
        state = self._state
        if state is None:
            raise RuntimeError("NVLinkOneSidedAlltoAll has been destroyed")
        if not remap_mnnvl_memory(state["mnnvl_mem"], comm_backend):
            return
        self._module.moe_a2a_initialize(
            self.workspace, self.metainfo, self.ep_rank, self.ep_size
        )
        # No peer may publish into this workspace until every rank has
        # cleared its own slice.
        comm_backend.barrier()
        self._round = None

    def destroy(self) -> None:
        """Release this instance's reference to the workspace.

        If you created the instance with :func:`create_communication`, call
        ``destroy()`` on every rank before tearing down the process group.
        First complete the final combine on all ranks, retire any CUDA graphs
        that use the workspace and wait for outstanding GPU work to finish.
        For a split layer, ``layer.destroy()`` handles this cleanup.

        The last reference releases the shared workspace. Repeated calls
        have no effect.
        """
        state = self._state
        if state is None:
            return
        if state["round_owner"] is self:
            state["round_owner"] = None
        self._state = None
        self._round = None
        self.workspace = None
        self.metainfo = None
        self._rank_bytes = None
        self._release_workspace(state)

    @classmethod
    def _release_workspace(cls, state: dict[str, Any]) -> None:
        """Drop one reference to a workspace; the last one frees it."""
        import torch

        state["refcount"] -= 1
        if state["refcount"] > 0:
            return
        torch.cuda.synchronize()
        cls._WORKSPACES.pop(state["key"], None)
        state.clear()

    @property
    def sentinel_enabled(self) -> bool:
        """Deprecated. Whether sentinel is available to this instance.

        Dispatch selects the protocol per step. This property is scheduled
        for removal no earlier than v0.9.0.
        """
        warnings.warn(
            "NVLinkOneSidedAlltoAll.sentinel_enabled is deprecated. "
            "Dispatch selects the protocol for each step.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._sentinel_enabled

    @property
    def sentinel_max_tokens(self) -> int:
        """Deprecated. Sentinel workspace capacity in tokens per rank.

        Dispatch selects the protocol per step. This property is scheduled
        for removal no earlier than v0.9.0.
        """
        warnings.warn(
            "NVLinkOneSidedAlltoAll.sentinel_max_tokens is deprecated. "
            "Dispatch selects the protocol for each step.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._sentinel_max_tokens

    @property
    def lamport_enabled(self) -> bool:
        """Deprecated since v0.7.5. Scheduled for removal in v0.9.0."""
        warnings.warn(
            "NVLinkOneSidedAlltoAll.lamport_enabled is deprecated and will be "
            "removed in v0.9.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._sentinel_enabled

    @property
    def lamport_max_tokens(self) -> int:
        """Deprecated since v0.7.5. Scheduled for removal in v0.9.0."""
        warnings.warn(
            "NVLinkOneSidedAlltoAll.lamport_max_tokens is deprecated and will be "
            "removed in v0.9.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._sentinel_max_tokens
