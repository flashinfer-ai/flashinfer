"""NVLink one-sided MoE communication over MNNVL symmetric memory.

The dispatch kernel writes each token directly into the receive buffers of the
ranks that own its experts; the combine kernel reads the expert outputs back
from those ranks and reduces them locally. A step synchronizes by one of two
protocols (``NVLinkOneSidedConfig.sync_protocol``): the fence protocol publishes
per-peer completion flags behind a system-scope fence; under the sentinel
protocol (``include/flashinfer/comm/moe_alltoall_sentinel.cuh``) every pushed
vector carries its own arrival, so neither direction waits for flags.

One symmetric workspace, laid out by ``moe_a2a_get_workspace_layout``, holds
each protocol's regions of a rank: the fence round state, dispatch receive
region and combine input region grow with ``ep_size * max_tokens_per_rank``,
the sentinel round state, landing rows and receive buffers with ``ep_size *
sentinel_max_tokens``. Instances with the same layout share one workspace.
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
    """Expert-parallel dispatch and combine over NVLink by one-sided writes.

    Every rank maps the workspace of every rank of the EP group (MNNVL
    symmetric memory). :meth:`dispatch` writes each token, with its scale
    factors, expert ids, routing weights and any extra payloads, straight into
    the receive rows of the ranks that own its experts; :meth:`combine` reads the expert outputs
    back from those ranks and sums each token's results on its source rank.
    :class:`NVLinkOneSidedConfig` selects how a rank learns that rows have
    arrived (the fence or the sentinel protocol) and the optional features.

    .. code-block:: python

        comm = create_communication(bootstrap, params, NVLinkOneSidedConfig())
        recv = comm.dispatch(hidden_states, topk_ids, topk_weights)
        expert_output = run_experts(recv)  # one output row per received row
        output = comm.combine(expert_output)  # [local_num_tokens, hidden]
        comm.destroy()

    Every call is collective: each rank of the EP group constructs its
    instances, dispatches, combines and destroys them in the same order, also
    in steps where it has no tokens (empty ``[0, ...]`` tensors). Each
    dispatch is followed by exactly one combine, and instances with the same
    layout share one workspace, so their steps must not interleave. After an
    eager step with the same shapes, dispatch and combine can be captured into
    CUDA graphs, except with ``enable_rank_mask``.

    Received rows are rank-major. A step of ``tokens_per_rank`` tokens per
    rank returns ``ep_size * tokens_per_rank`` rows; rows ``src *
    tokens_per_rank`` to ``(src + 1) * tokens_per_rank - 1`` hold the tokens
    that rank ``src`` routed here, each once with its full top-k routing: in
    an unspecified order under the fence protocol, token ``t`` at row ``src *
    tokens_per_rank + t`` under the sentinel protocol. Rows that hold no token
    have every expert id set to ``invalid_expert_id``. Received ``topk_ids``
    are global expert ids; the expert computation evaluates only this rank's
    experts, applies ``topk_weights`` and writes one output row per received
    row for :meth:`combine`.

    Parameters
    ----------
    bootstrap : BootstrapConfig
        The EP group: ``world_size`` ranks, of which this is ``rank``.
    params : MoEEpCommParams
        Experts, top-k, the per-rank token capacity and the token row; they
        size the workspace.
    config : NVLinkOneSidedConfig, optional
        Backend options; ``None`` uses the defaults.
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
        """The ``active_rank_mask`` argument of dispatch and combine that marks
        ``active_ranks`` as live (see the fault tolerance notes of
        :class:`NVLinkOneSidedConfig`).

        Parameters
        ----------
        active_ranks : Sequence[int]
            EP ranks taking part in the step, this rank among them.

        Returns
        -------
        torch.Tensor
            CPU ``uint64`` bitmask, bit ``r`` for rank ``r``.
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
        """Send each token to the ranks that own its experts.

        A step takes the sentinel protocol if its ``runtime_max_tokens_per_rank``
        is at most :attr:`sentinel_max_tokens` and it meets the other
        conditions listed in :class:`NVLinkOneSidedConfig`; otherwise it takes
        the fence protocol.

        Parameters
        ----------
        hidden_states : torch.Tensor
            ``[local_num_tokens, *]`` token rows, as
            ``MoEEpCommParams.dispatch_format`` describes them.
        topk_ids : torch.Tensor
            ``[local_num_tokens, top_k]`` global expert ids.
        topk_weights : torch.Tensor, optional
            ``[local_num_tokens, top_k]`` routing weights, forwarded with the
            tokens. Every rank passes them in a step or none does; a rank
            without tokens passes an empty ``[0, top_k]`` tensor, not ``None``.
            A mismatch is not detected: a rank that passes weights reads, for
            a peer that passed none, whatever an earlier step left in its
            weight rows, and a sentinel step can also leave a stale weight row
            for a later step or time out.
        hidden_states_scale : torch.Tensor, optional
            ``[local_num_tokens, *]`` per-token scale factors of quantized
            ``hidden_states``.
        runtime_max_tokens_per_rank : int, optional
            Largest ``local_num_tokens`` over all ranks for this step, the
            same on every rank, at most ``MoEEpCommParams.max_tokens_per_rank``.
            It sets ``tokens_per_rank`` of the result and is fixed in a
            captured CUDA graph. ``None`` uses ``max_tokens_per_rank``.
        eplb_local_stats : torch.Tensor, optional
            This rank's EPLB statistics, a 1-D ``int32`` tensor of at most
            ``eplb_stats_num_experts`` values, all-gathered with the dispatch.
        extra_payloads : Sequence[torch.Tensor]
            Further contiguous 2-D ``[local_num_tokens, cols]`` tensors of any
            dtype on the same device as ``hidden_states``, starting 16-byte
            aligned, sent with the tokens bytes unchanged. Every rank passes
            the same number of them, with the same row widths and dtypes, in a
            step; a mismatch is not detected. Their rows need room in the
            workspace (``extra_payload_bytes_per_token``). Only instances
            constructed with ``sync_protocol="fence"`` take them; the others,
            ``"auto"`` included, raise ``ValueError``. A dispatch carries up to
            six payloads, ``hidden_states``, ``topk_ids`` and the optional
            ``hidden_states_scale`` and ``topk_weights`` included.
        active_rank_mask : torch.Tensor, optional
            Live ranks, from :meth:`active_rank_mask`; tokens routed to a
            masked-off rank are dropped. Requires ``enable_rank_mask=True``.

        Returns
        -------
        MoEEpDispatchResult
            Views of this rank's workspace, valid until :meth:`combine`:
            ``hidden_states``, ``hidden_states_scale``, ``topk_ids``,
            ``topk_weights`` and ``extra_payloads`` with ``ep_size *
            tokens_per_rank`` rank-major rows, the step's ``tokens_per_rank``,
            and ``eplb_gathered_stats`` (``[ep_size, n]``) when
            ``eplb_local_stats`` was passed. Rows that hold no token are
            unspecified apart from their expert ids.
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
        """``[ep_size * tokens_per_rank, hidden_size]`` view of this rank's
        combine input region, valid between :meth:`dispatch` and
        :meth:`combine`.

        Under the fence protocol, an expert computation that writes its output
        here and passes this tensor to :meth:`combine` saves combine a copy
        into the workspace; a sentinel combine reads ``expert_output`` where
        it is.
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
        """Return each token's expert outputs, summed over the ranks it was
        sent to.

        Parameters
        ----------
        expert_output : torch.Tensor
            ``[ep_size * tokens_per_rank, hidden]``, or ``[ep_size,
            tokens_per_rank, hidden]``, outputs of the expert computation, one
            row per received row, already weighted and reduced over this
            rank's experts. Under the fence protocol it may be the tensor from
            :meth:`get_combine_input_buffer`.
        output : torch.Tensor, optional
            Preallocated ``[local_num_tokens, hidden]`` result.
        active_rank_mask : torch.Tensor, optional
            The mask passed to :meth:`dispatch`.

        Returns
        -------
        torch.Tensor
            ``[local_num_tokens, hidden]`` in the dtype of ``expert_output``.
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

        A CUDA process checkpoint cannot save the workspace's MNNVL physical
        memory, which peer processes import. This method releases it but keeps
        the workspace's virtual addresses reserved, so CUDA graphs captured on
        the workspace replay correctly once :meth:`checkpoint_restore` has
        backed it with new memory:

        .. code-block:: python

            communication.checkpoint_prepare()
            # checkpoint and restore the process
            communication.checkpoint_restore(comm_backend)

        Collective over the EP group: every rank calls it in the same order,
        after all work on the workspace has completed and only between
        rounds. Instances sharing the workspace may call it again, which does
        nothing. If it raises once unmapping has begun, the workspace cannot be
        reused: restart the rank rather than retry.
        """
        state = self._state
        if state is None:
            raise RuntimeError("NVLinkOneSidedAlltoAll has been destroyed")
        if state["round_owner"] is not None:
            raise RuntimeError("checkpoint_prepare called between dispatch and combine")
        unmap_mnnvl_memory(state["mnnvl_mem"])

    def checkpoint_restore(self, comm_backend: "CommBackend") -> None:
        """Back the workspace with new memory after :meth:`checkpoint_prepare`
        and fill its sentinel regions with their sentinels again.

        Collective over ``comm_backend``, a fresh backend that must span the
        EP group with the original ranks and world size. Every rank calls it
        in the same order. Does nothing when the workspace is mapped. If it
        raises once remapping has begun, the workspace cannot be reused:
        restart the rank rather than retry.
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
        """Release this instance's share of the workspace.

        The last instance on a workspace frees it, unless CFT endpoints are
        still bound to it; every rank must have finished its last combine on
        it.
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
        """Deprecated. Whether sentinel is available to this instance."""
        warnings.warn(
            "NVLinkOneSidedAlltoAll.sentinel_enabled is deprecated. "
            "Dispatch selects the protocol for each step.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._sentinel_enabled

    @property
    def sentinel_max_tokens(self) -> int:
        """Deprecated. Sentinel workspace capacity in tokens per rank."""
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
