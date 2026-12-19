"""Config selecting the NVLink one-sided communication backend."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    from ......comm.abstractions import CommBackend

SyncProtocol = Literal["auto", "fence", "sentinel"]
SYNC_PROTOCOLS = ("auto", "fence", "sentinel")
# Under sync_protocol="auto", steps whose busiest rank sends at most this many
# tokens take the sentinel protocol and larger steps the fence protocol.
AUTO_SENTINEL_MAX_TOKENS = 256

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
    "lamport_max_tokens": "it sets the largest step of the sentinel protocol "
    'under sync_protocol="auto"',
}


@dataclass
class NVLinkOneSidedConfig:
    """Options of :class:`NVLinkOneSidedAlltoAll`.

    Pass to ``create_communication(..., backend=NVLinkOneSidedConfig(...))`` or
    ``MoEEpLayer(..., backend=SplitConfig(comm=NVLinkOneSidedConfig(...)))``.

    The dispatch workspace holds each token's activations as described by
    ``MoEEpCommParams.dispatch_format`` plus its routing;
    ``extra_payload_bytes_per_token`` reserves room for anything else sent per
    token. ``eplb_stats_num_experts`` enables all-gathering EPLB statistics of
    that many experts during dispatch. ``enable_rank_mask`` compiles in
    rank-mask support for ``active_rank_mask``. ``use_low_precision_combine``
    sends combine payloads as FP8. ``comm_backend`` exchanges the MNNVL memory
    handles and defaults to torch.distributed over the bootstrap process group.

    ``sync_protocol`` selects how a rank learns that the rows of a step have
    arrived:

    * ``"fence"``: senders write their rows, then publish per-peer completion
      flags behind a system-scope fence, and receivers wait for the flags of
      every peer. Carries every step.
    * ``"sentinel"``: every landing row holds a sentinel word that no payload
      word takes, and every 16-byte vector a sender pushes replaces it, so
      receivers poll the data itself: no flags and no fence between data and
      its readiness. Takes every step it can carry, up to
      ``max_tokens_per_rank`` tokens.
    * ``"auto"`` (default): the sentinel protocol for steps whose busiest rank
      sends at most ``AUTO_SENTINEL_MAX_TOKENS`` (256) tokens, the fence
      protocol for the others.

    ``sync_protocol`` must be the same on every EP rank; constructing the
    communication raises ``ValueError`` otherwise. A step's busiest-rank count
    is the ``runtime_max_tokens_per_rank`` passed to dispatch (the same on
    every rank, fixed in a captured CUDA graph), which ``MoEEpSplitLayer``
    passes from ``MoEEpTensors.runtime_max_tokens_per_rank``; a step that
    passes none is compared at the capacity, ``max_tokens_per_rank``.

    The sentinel protocol needs compute capability 10.0, 10.3 or 10.7, at most
    64 EP ranks, a BF16 combine and a BF16, ``MXFP8``, ``DeepSeekFp8`` or
    ``NVFP4`` dispatch format. Where a rank does not support it, every rank
    uses the fence protocol (logged as a warning under ``"sentinel"``). It
    cannot carry steps with ``eplb_local_stats`` or with payloads outside the
    instance's format; those take the fence protocol. Payload words equal to
    its sentinel arrive rewritten to the same value (NaN stays NaN), so callers
    sending other bytes in BF16 rows use ``"fence"``, as the split layer does
    for kernels that pack their dispatch rows. A sentinel step places the rows
    it receives from rank ``src`` for its token ``t`` at
    ``src * tokens_per_rank + t``, ``tokens_per_rank`` being the step's
    ``runtime_max_tokens_per_rank``. Like the fence protocol, it needs every
    rank to pass ``topk_weights`` in a step or none (see
    ``NVLinkOneSidedAlltoAll.dispatch``). Its landing, combine and receive
    regions hold ``ep_size`` rows per token of its largest step, next to the
    fence protocol's regions in the workspace; rank 0 logs their size.

    ``timeout_sec`` bounds every wait on a peer rank, in nominal seconds at a
    2 GHz SM clock; a wait that exceeds it traps the kernel. It is recorded
    into CUDA graphs at capture time.

    ``enable_pdl`` launches the dispatch and combine kernels with programmatic
    dependent launch; ``None`` (default) enables it on compute capability 9.0
    and newer.

    Deprecated, each with a ``DeprecationWarning`` when set:

    * ``lamport``: ``False`` selects ``sync_protocol="fence"``; ``True`` keeps
      ``"auto"``.
    * ``lamport_max_tokens``: the largest step the sentinel protocol takes
      under ``"auto"``, the same on every rank.
    * ``cft``: CFT counted writes are not available; ``True`` selects
      ``sync_protocol="fence"``, ``False`` has no effect.
    * ``cft_max_tokens_for_dispatch``, ``cft_max_tokens_for_combine``: no
      effect.

    ``lamport``, ``lamport_max_tokens`` and ``cft`` cannot be combined with a
    ``sync_protocol`` other than ``"auto"``, nor ``lamport=True`` with
    ``cft=True``; either raises ``ValueError``.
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
            for name in ("lamport", "lamport_max_tokens", "cft")
        ):
            raise ValueError(
                "lamport, lamport_max_tokens and cft cannot be combined with "
                f"sync_protocol={self.sync_protocol!r}"
            )
        if self.lamport is True and self.cft is True:
            raise ValueError(
                "lamport=True and cft=True select different protocols; "
                "use sync_protocol"
            )

    def _effective_sync_protocol(self) -> SyncProtocol:
        """``sync_protocol`` with the deprecated ``lamport`` and ``cft`` applied."""
        if self.lamport is False or self.cft is True:
            return "fence"
        return self.sync_protocol
