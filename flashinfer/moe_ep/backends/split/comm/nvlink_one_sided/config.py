"""Config selecting the NVLink one-sided communication backend."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, Optional

if TYPE_CHECKING:
    from ......comm.abstractions import CommBackend

SyncProtocol = Literal["auto", "fence", "sentinel"]
SYNC_PROTOCOLS = ("auto", "fence", "sentinel")
# Under sync_protocol="auto", steps whose busiest rank sends at most this many
# tokens take the sentinel protocol and larger steps the fence protocol.
AUTO_SENTINEL_MAX_TOKENS = 256

# Deprecated fields and what each one does now.
_DEPRECATED_FIELDS = {
    "cft": "CFT counted writes are not available; cft=True selects "
    'sync_protocol="fence" and cft=False has no effect',
    "cft_max_tokens_for_dispatch": "it has no effect",
    "cft_max_tokens_for_combine": "it has no effect",
}


@dataclass(kw_only=True)
class NVLinkOneSidedConfig:
    """Options of :class:`NVLinkOneSidedAlltoAll`, all keyword-only.

    Pass to ``create_communication(..., backend=NVLinkOneSidedConfig(...))`` or
    ``MoEEpLayer(..., backend=SplitConfig(comm=NVLinkOneSidedConfig(...)))``.

    Parameters
    ----------
    sync_protocol : {"auto", "fence", "sentinel"}
        How a rank learns that the rows of a step have arrived. It must be the
        same on every EP rank, or constructing the communication raises
        ``ValueError``.

        * ``"fence"``: senders write their rows, then publish per-peer
          completion flags behind a system-scope fence, and receivers wait for
          the flags of every peer. Carries every step.
        * ``"sentinel"``: receivers poll the rows themselves (see Notes), with
          no flags and no fence between data and its readiness. Takes every
          step it can carry, up to ``max_tokens_per_rank`` tokens per rank.
        * ``"auto"`` (default): the sentinel protocol for steps whose busiest
          rank sends at most ``AUTO_SENTINEL_MAX_TOKENS`` (256) tokens, the
          fence protocol for the others.

        A step's busiest-rank count is the ``runtime_max_tokens_per_rank``
        passed to dispatch, ``max_tokens_per_rank`` when it is ``None``;
        ``MoEEpSplitLayer`` passes ``MoEEpTensors.runtime_max_tokens_per_rank``.
    comm_backend : CommBackend, optional
        Exchanges the MNNVL memory handles at construction. ``None`` (default)
        uses torch.distributed over the bootstrap process group.
    timeout_sec : int
        Bound on every wait for a peer rank, in nominal seconds at a 2 GHz SM
        clock, from 1 to 86400; a wait that exceeds it traps the kernel. CUDA
        graphs record it at capture time. Default 300.
    use_low_precision_combine : bool
        Send combine payloads as FP8. The sentinel protocol is then
        unavailable. Default ``False``.
    enable_pdl : bool, optional
        Launch the dispatch and combine kernels with programmatic dependent
        launch. ``None`` (default) enables it on compute capability 9.0 and
        newer.
    extra_payload_bytes_per_token : int
        Bytes reserved per token in the dispatch receive region beyond its
        activations (``MoEEpCommParams.dispatch_format``), scale factors and
        routing. Default 0.
    eplb_stats_num_experts : int
        Largest number of EPLB statistics a rank contributes to a dispatch
        (see Notes); at most ``MoEEpCommParams.num_experts``. 0 (default)
        reserves no room for them.
    enable_rank_mask : bool
        Let dispatch and combine take an ``active_rank_mask``, for the
        experimental fault tolerance (see Notes). Default ``False``.
    cft, cft_max_tokens_for_dispatch, cft_max_tokens_for_combine : optional
        Deprecated, with a ``DeprecationWarning`` when set: CFT counted writes
        are not available. ``cft=True`` selects ``sync_protocol="fence"``;
        ``cft`` cannot be combined with a ``sync_protocol`` other than
        ``"auto"``. The other two have no effect.

    Notes
    -----
    **Sentinel protocol.** Every landing row of the sentinel protocol holds a
    sentinel word that no payload word takes, and every 16-byte vector a
    sender pushes replaces it. Payload words equal to the sentinel arrive
    rewritten to the same value (NaN stays NaN), so callers sending other
    bytes in BF16 rows use ``"fence"``, as the split layer does for kernels
    that pack their dispatch rows.

    The sentinel protocol needs compute capability 10.0, 10.3 or 10.7, at most
    64 EP ranks, BF16 expert outputs without ``use_low_precision_combine``,
    and a BF16, ``MXFP8``, ``DeepSeekFp8`` or ``NVFP4`` dispatch format with
    ``hidden_size`` a multiple of 8, 256, 512 or 256 respectively. If any rank
    does not support it, every rank uses the fence protocol (logged as a
    warning under ``"sentinel"``). Steps with ``eplb_local_stats``, or whose
    rows differ in width from the instance's format, also take the fence
    protocol. Formats of equal row widths look alike to it (MXFP8 and
    ``DeepSeekFp8`` scales of the same ``hidden_size``), so every step's
    payloads must be in the instance's ``dispatch_format``.

    A sentinel step places the rows it receives from rank ``src`` for its
    token ``t`` at ``src * tokens_per_rank + t``, ``tokens_per_rank`` being
    the step's ``runtime_max_tokens_per_rank``. Like the fence protocol, it
    needs every rank to pass ``topk_weights`` in a step or none (see
    :meth:`NVLinkOneSidedAlltoAll.dispatch`). Its landing, combine and receive
    regions hold ``ep_size`` rows per token of its largest step, next to the
    fence protocol's regions in the workspace; rank 0 logs their size.

    **EPLB statistics.** Expert-parallel load balancing (EPLB) moves or
    replicates experts across ranks by how many tokens each expert receives,
    so it needs the load seen by every rank. A dispatch can all-gather that
    load without a separate collective: each rank passes ``eplb_local_stats``,
    a 1-D ``int32`` tensor of ``n <= eplb_stats_num_experts`` values (for
    example its token count per expert slot), and writes it into every peer's
    workspace before it signals the dispatch complete. The result's
    ``eplb_gathered_stats`` then holds the ``[ep_size, n]`` statistics, row
    ``r`` from rank ``r``, as a view of the workspace that stays valid until
    the step's combine. The values pass through unchanged. Every rank passes
    statistics of the same length in a step, or none does; steps with
    statistics take the fence protocol.

    **Fault tolerance (experimental).** The active-rank mask lets the ranks
    that remain keep exchanging tokens after some EP ranks fail. With
    ``enable_rank_mask=True``, :meth:`~NVLinkOneSidedAlltoAll.dispatch` and
    :meth:`~NVLinkOneSidedAlltoAll.combine` take an ``active_rank_mask``, a
    CPU ``uint64`` tensor from :meth:`NVLinkOneSidedAlltoAll.active_rank_mask`
    that marks the live ranks. Both protocols then send no token to a
    masked-off rank and never write to, read from or wait for it, as its
    memory may be unreachable: a token's top-k slots on experts of
    masked-off ranks add nothing to its combined output, and its routing
    weights are not renormalized. Detecting failed ranks and agreeing on the
    mask are up to the caller; every live rank passes the same mask, which
    marks itself, to a step's dispatch and combine. The kernels take the mask
    at launch, so these instances cannot be captured into CUDA graphs. The
    feature is still being tested.
    """

    # Registered name of the backend.
    backend_name: ClassVar[str] = "nvlink_one_sided"
    sync_protocol: SyncProtocol = "auto"
    comm_backend: Optional["CommBackend"] = None
    timeout_sec: int = 300
    use_low_precision_combine: bool = False
    enable_pdl: Optional[bool] = None
    extra_payload_bytes_per_token: int = 0
    eplb_stats_num_experts: int = 0
    enable_rank_mask: bool = False
    cft: Optional[bool] = None
    cft_max_tokens_for_dispatch: Optional[int] = None
    cft_max_tokens_for_combine: Optional[int] = None

    def __post_init__(self) -> None:
        if self.sync_protocol not in SYNC_PROTOCOLS:
            raise ValueError(
                f"sync_protocol must be one of {SYNC_PROTOCOLS}, "
                f"got {self.sync_protocol!r}"
            )
        for name, note in _DEPRECATED_FIELDS.items():
            if getattr(self, name) is not None:
                warnings.warn(
                    f"NVLinkOneSidedConfig.{name} is deprecated: {note}.",
                    DeprecationWarning,
                    stacklevel=3,
                )
        if self.sync_protocol != "auto" and self.cft is not None:
            raise ValueError(
                f"cft cannot be combined with sync_protocol={self.sync_protocol!r}"
            )

    def _effective_sync_protocol(self) -> SyncProtocol:
        """``sync_protocol`` with the deprecated ``cft`` applied."""
        if self.cft is True:
            return "fence"
        return self.sync_protocol
