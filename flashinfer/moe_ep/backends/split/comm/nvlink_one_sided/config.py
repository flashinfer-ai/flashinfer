"""Config selecting the NVLink one-sided communication backend."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    from ......comm.abstractions import CommBackend

SyncProtocol = Literal["auto", "fence", "sentinel"]
SYNC_PROTOCOLS = ("auto", "fence", "sentinel")

# Fused NVFP4 sentinel dispatch + routing and fused finalize + combine limits.
FUSED_DISPATCH_SUPPORTED_TOP_K = (4, 6, 8)
FUSED_DISPATCH_SUPPORTED_TILE_SIZES = (16, 32, 64, 128, 256)
FUSED_DISPATCH_SUPPORTED_THREADS = (128, 256)
FUSED_DISPATCH_MAX_LOCAL_EXPERTS = 128
FUSED_DISPATCH_NUM_BUFFERS = 3
FUSED_FINALIZE_SUPPORTED_TOP_K = (1, 2, 4, 6, 8)
FUSED_FINALIZE_SUPPORTED_SOURCE_LANES = (1, 2, 4)


def select_fused_dispatch_route_ctas(ep_size: int, override: int = 0) -> int:
    """Return the cooperative routing CTA count for fused NVFP4 sentinel dispatch.

    The returned count always divides ``ep_size`` so each routing CTA owns an
    equal stripe of source ranks.
    """
    if ep_size <= 0:
        raise ValueError(f"ep_size must be positive, got {ep_size}")
    if override < 0:
        raise ValueError(
            f"fused_nvfp4_dispatch_route_ctas must be >= 0, got {override}"
        )
    if override > 0:
        if ep_size % override == 0:
            return int(override)
        raise ValueError(
            f"fused_nvfp4_dispatch_route_ctas={override} must divide ep_size={ep_size}"
        )
    for cand in (8, 16, 4, 2, 1):
        if cand <= ep_size and (ep_size % cand) == 0:
            return cand
    return 1


def select_fused_finalize_source_lanes(
    ep_size: int,
    tokens_per_rank: int,
    hidden_size: int,
    override: int = 0,
    max_resident_ctas: int = 1216,
) -> int:
    """Select the wave-0 source-lane split for fused finalize + sentinel combine."""
    if override not in (0, *FUSED_FINALIZE_SUPPORTED_SOURCE_LANES):
        raise ValueError(
            "fused_finalize_source_lanes must be 0 or one of "
            f"{FUSED_FINALIZE_SUPPORTED_SOURCE_LANES}, got {override}"
        )
    if tokens_per_rank <= 0 or hidden_size <= 0 or ep_size <= 0:
        return 1
    chunks_per_cta = 2 if tokens_per_rank > 64 else 1
    ctas_per_tok = max(1, (hidden_size // 1024) // chunks_per_cta)

    def _safe(lanes: int) -> int:
        while lanes > 1 and lanes * ctas_per_tok * tokens_per_rank > max_resident_ctas:
            lanes //= 2
        return lanes

    if override > 0:
        return _safe(int(override))
    if ep_size <= 4:
        return 1
    if ep_size <= 16:
        return _safe(2)
    return _safe(4 if tokens_per_rank <= 64 else 1)


def assign_fused_dispatch_slots(num_slots: int, count: int) -> tuple[int, ...]:
    """Assign rotating buffer slots to ``count`` sequential layers.

    Consecutive layers never share a slot, and when ``num_slots >= 3`` and
    ``count >= 2``, the last layer is also guaranteed to differ from the first
    layer so consecutive graph replays do not collide at the boundary.
    """
    if num_slots <= 0:
        raise ValueError(f"num_slots must be positive, got {num_slots}")
    if count <= 0:
        return ()
    slots = [i % num_slots for i in range(count)]
    if count >= 2 and num_slots >= 3 and slots[-1] == slots[0]:
        prev_slot = slots[-2]
        slots[-1] = next(
            s for s in range(num_slots) if s != slots[0] and s != prev_slot
        )
    return tuple(slots)


# Deprecated fields and what each one does now.
_DEPRECATED_FIELDS = {
    "cft": "CFT counted writes are not available; cft=True selects "
    'sync_protocol="fence" and cft=False has no effect',
    "cft_max_tokens_for_dispatch": "it has no effect",
    "cft_max_tokens_for_combine": "it has no effect",
    "lamport": 'use sync_protocol; lamport=False selects sync_protocol="fence" '
    'and lamport=True keeps "auto"',
    "lamport_max_tokens": "use auto_protocol_token_threshold; it sets the largest "
    'step of the sentinel protocol under sync_protocol="auto"',
}


@dataclass
class NVLinkOneSidedConfig:
    """Options of :class:`NVLinkOneSidedAlltoAll`.

    Pass to ``create_communication(..., backend=NVLinkOneSidedConfig(...))`` or
    ``MoEEpLayer(..., backend=SplitConfig(comm=NVLinkOneSidedConfig(...)))``.

    Parameters
    ----------
    sync_protocol : {"auto", "fence", "sentinel"}, keyword-only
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
          rank sends at most ``auto_protocol_token_threshold`` tokens, the
          fence protocol for the others.

        A step's busiest-rank count is the ``runtime_max_tokens_per_rank``
        passed to dispatch, ``max_tokens_per_rank`` when it is ``None``;
        ``MoEEpSplitLayer`` passes ``MoEEpTensors.runtime_max_tokens_per_rank``.
    auto_protocol_token_threshold : int, optional, keyword-only
        Largest step, in tokens per rank, that the sentinel protocol takes
        under ``sync_protocol="auto"``. ``None`` (default) uses 256 tokens per
        rank. An explicit threshold must be a positive integer, the
        same on every EP rank, and cannot be combined with a ``sync_protocol``
        other than ``"auto"`` or with the deprecated ``lamport_max_tokens``.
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
        Bytes reserved per token in the dispatch receive region for the
        ``extra_payloads`` of :meth:`NVLinkOneSidedAlltoAll.dispatch`: the sum
        of their row sizes. Extra payloads need ``sync_protocol="fence"``: the
        sentinel protocol does not carry opaque bytes. Default 0.
    eplb_stats_num_experts : int
        Largest number of EPLB statistics a rank contributes to a dispatch
        (see Notes); at most ``MoEEpCommParams.num_experts``. 0 (default)
        reserves no room for them.
    enable_rank_mask : bool
        Let dispatch and combine take an ``active_rank_mask``, for the
        experimental fault tolerance (see Notes). Default ``False``.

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

    .. deprecated:: 0.7.5
        The following fields are retained for backwards compatibility and
        scheduled for removal in v0.9.0; each emits a ``DeprecationWarning``
        when set:

        * ``lamport``: ``False`` selects ``sync_protocol="fence"``; ``True``
          keeps ``"auto"``.
        * ``lamport_max_tokens``: alias of ``auto_protocol_token_threshold``.
        * ``cft``: CFT counted writes are not available; ``True`` selects
          ``sync_protocol="fence"`` and ``False`` has no effect.
        * ``cft_max_tokens_for_dispatch``, ``cft_max_tokens_for_combine``: no
          effect.

        ``lamport``, ``lamport_max_tokens`` and ``cft`` cannot be combined with
        a ``sync_protocol`` other than ``"auto"``, nor ``lamport=True`` with
        ``cft=True``.
    """

    backend_name: str = "nvlink_one_sided"
    extra_payload_bytes_per_token: int = 0
    eplb_stats_num_experts: int = 0
    enable_rank_mask: bool = False
    use_low_precision_combine: bool = False
    comm_backend: Optional["CommBackend"] = None
    cft: Optional[bool] = None
    cft_max_tokens_for_dispatch: Optional[int] = None
    cft_max_tokens_for_combine: Optional[int] = None
    lamport: Optional[bool] = None
    lamport_max_tokens: Optional[int] = None
    timeout_sec: int = 300
    enable_pdl: Optional[bool] = None
    sync_protocol: SyncProtocol = field(default="auto", kw_only=True)
    auto_protocol_token_threshold: Optional[int] = field(default=None, kw_only=True)
    fused_nvfp4_dispatch: bool = field(default=False, kw_only=True)
    fused_nvfp4_dispatch_max_tokens: int = field(default=256, kw_only=True)
    fused_nvfp4_dispatch_route_ctas: int = field(default=0, kw_only=True)
    fused_nvfp4_dispatch_threads: int = field(default=256, kw_only=True)
    fused_finalize_source_lanes: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        if self.sync_protocol not in SYNC_PROTOCOLS:
            raise ValueError(
                f"sync_protocol must be one of {SYNC_PROTOCOLS}, "
                f"got {self.sync_protocol!r}"
            )
        if self.fused_nvfp4_dispatch_max_tokens < 0:
            raise ValueError(
                "fused_nvfp4_dispatch_max_tokens must be >= 0, "
                f"got {self.fused_nvfp4_dispatch_max_tokens}"
            )
        if self.fused_nvfp4_dispatch_route_ctas < 0:
            raise ValueError(
                "fused_nvfp4_dispatch_route_ctas must be >= 0, "
                f"got {self.fused_nvfp4_dispatch_route_ctas}"
            )
        if self.fused_nvfp4_dispatch_threads not in FUSED_DISPATCH_SUPPORTED_THREADS:
            raise ValueError(
                "fused_nvfp4_dispatch_threads must be one of "
                f"{FUSED_DISPATCH_SUPPORTED_THREADS}, "
                f"got {self.fused_nvfp4_dispatch_threads}"
            )
        if self.fused_finalize_source_lanes not in (
            0,
            *FUSED_FINALIZE_SUPPORTED_SOURCE_LANES,
        ):
            raise ValueError(
                "fused_finalize_source_lanes must be 0 or one of "
                f"{FUSED_FINALIZE_SUPPORTED_SOURCE_LANES}, "
                f"got {self.fused_finalize_source_lanes}"
            )
        for name, note in _DEPRECATED_FIELDS.items():
            if getattr(self, name) is not None:
                warnings.warn(
                    f"NVLinkOneSidedConfig.{name} is deprecated: {note}.",
                    DeprecationWarning,
                    stacklevel=3,
                )
        if self.sync_protocol != "auto" and any(
            getattr(self, name) is not None
            for name in (
                "lamport",
                "lamport_max_tokens",
                "cft",
                "auto_protocol_token_threshold",
            )
        ):
            raise ValueError(
                "lamport, lamport_max_tokens, auto_protocol_token_threshold and cft "
                f"cannot be combined with sync_protocol={self.sync_protocol!r}"
            )
        if self.lamport is True and self.cft is True:
            raise ValueError(
                "lamport=True and cft=True select different protocols; "
                "use sync_protocol"
            )
        if (
            self.auto_protocol_token_threshold is not None
            and self.lamport_max_tokens is not None
        ):
            raise ValueError(
                "auto_protocol_token_threshold and lamport_max_tokens cannot both "
                "be set; use auto_protocol_token_threshold"
            )
        for name in ("auto_protocol_token_threshold", "lamport_max_tokens"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer or None")

    def _effective_sync_protocol(self) -> SyncProtocol:
        """``sync_protocol`` with the deprecated ``lamport`` and ``cft`` applied."""
        if self.lamport is False or self.cft is True:
            return "fence"
        return self.sync_protocol

    def _effective_auto_protocol_token_threshold(self) -> Optional[int]:
        """Explicit sentinel limit under ``"auto"``, or ``None`` for the default."""
        if self.auto_protocol_token_threshold is not None:
            return self.auto_protocol_token_threshold
        return self.lamport_max_tokens
