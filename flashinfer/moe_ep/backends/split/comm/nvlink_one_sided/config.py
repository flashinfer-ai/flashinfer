"""Config selecting the NVLink one-sided communication backend."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    from ......comm.abstractions import CommBackend

SyncProtocol = Literal["auto", "fence", "sentinel"]
SYNC_PROTOCOLS = ("auto", "fence", "sentinel")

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
    """Configuration for :class:`NVLinkOneSidedAlltoAll`.

    Parameters
    ----------
    sync_protocol : {"auto", "fence", "sentinel"}, keyword-only
        How ranks detect incoming data. Use the same setting on all EP ranks.

        * ``"auto"`` (default) uses sentinel for eligible steps up to
          ``auto_protocol_token_threshold`` tokens per rank and fence otherwise.
        * ``"fence"`` waits for a completion flag from each peer. Select this
          mode when sending ``extra_payloads``.
        * ``"sentinel"`` checks the receive buffers for arriving data. It uses
          sentinel for every eligible step up to the workspace capacity and
          falls back to fence otherwise.
    auto_protocol_token_threshold : int, optional, keyword-only
        Token threshold per rank. Set this only with ``sync_protocol="auto"``.
        Pass the same positive integer on every rank or leave it unset on
        all ranks. ``None`` uses 256 tokens per rank.
    comm_backend : CommBackend, optional
        Exchanges memory handles during setup. Defaults to the
        ``torch.distributed`` group in :class:`BootstrapConfig`, or the
        default group. See the `CommBackend interface
        <https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/comm/abstractions.py#L20-L46>`__.
    timeout_sec : int
        Timeout for each peer wait in seconds (1 to 86400, default 300).
        The kernel traps on timeout.
    use_low_precision_combine : bool
        Transfer expert outputs in FP8 during combine. This selects fence
        and preserves the output dtype. Defaults to ``False``.
    enable_pdl : bool, optional
        Enable programmatic dependent launch. ``None`` enables it on GPUs
        with compute capability 9.0 or higher.
    extra_payload_bytes_per_token : int
        Total bytes to reserve per token for extra dispatch payloads.
        For example, an extra ``int32`` ID needs 4 bytes. Defaults to 0.
    eplb_stats_num_experts : int
        Maximum number of statistics per rank to gather for expert-parallel
        load balancing (EPLB). Cannot exceed ``num_experts``. Defaults to 0.
    enable_rank_mask : bool
        Enable rank masking for experimental fault tolerance. Pass the
        result of :meth:`~NVLinkOneSidedAlltoAll.active_rank_mask` to both
        dispatch and combine. Requires eager execution. Defaults to ``False``.

    Examples
    --------
    For standalone dispatch and combine, pass the config to
    :func:`create_communication`. This example sets the threshold to
    128 tokens per rank.

    .. code-block:: python

        config = NVLinkOneSidedConfig(
            sync_protocol="auto",
            auto_protocol_token_threshold=128,
        )
        comm = create_communication(bootstrap, params, backend=config)

    For a split layer, set ``comm`` in ``SplitConfig``. This backend requires
    the rank-major layout and the low-latency algorithm.

    .. code-block:: python

        fleet = FleetParams(
            num_experts=256,
            max_tokens_per_rank=4096,
            token_hidden_size=7168,
            layout=EpLayout.RANK_MAJOR,
            algorithm=EpAlgorithm.LOW_LATENCY,
        )
        layer = MoEEpLayer(
            bootstrap, fleet, weights,
            backend=SplitConfig(comm=NVLinkOneSidedConfig(), kernel=kernel_config),
        )

    Notes
    -----
    **Token limits.** ``max_tokens_per_rank`` in :class:`MoEEpCommParams`
    or :class:`FleetParams` sets the workspace capacity per rank.
    At dispatch, ``runtime_max_tokens_per_rank`` bounds the number of tokens
    any rank sends in that step. For a split layer, set this bound on
    :class:`MoEEpTensors`. Omitting it uses the full capacity.

    For example, with capacity 4096 and the default settings, a bound of 64
    selects sentinel for an eligible step. Omitting the bound selects fence
    even when each rank sends fewer than 64 tokens.

    **Sentinel requirements.** Sentinel supports up to 64 EP ranks on GPUs
    with compute capability 10.0, 10.3 or 10.7. Larger groups (up to 256
    ranks) use fence. Combine requires BF16 expert outputs for sentinel.
    The dispatch format determines the required hidden size.

    .. list-table::
       :header-rows: 1

       * - Dispatch format
         - ``hidden_size`` must be a multiple of
       * - BF16
         - 8
       * - MXFP8 or NVFP4
         - 256
       * - DeepSeekFp8
         - 512

    If any rank lacks support, all ranks use fence. FlashInfer logs a
    warning if you requested ``"sentinel"`` explicitly. Steps that gather
    EPLB statistics or send payloads of an unexpected width also use fence.

    Use the configured ``dispatch_format`` even when two formats occupy
    the same number of bytes. Sentinel may rewrite a reserved bit pattern
    while preserving its numerical value. Use ``"fence"`` for packed data
    that must arrive byte for byte.

    **Workspace size.** Sentinel buffers consume additional memory. In
    ``"auto"`` mode their capacity per rank is the smaller of the threshold
    and ``max_tokens_per_rank``. In ``"sentinel"`` mode they use the full
    capacity. A smaller runtime bound leaves the allocation unchanged.

    **Timeout.** The timeout assumes a 2 GHz SM clock. Actual wait times
    vary with clock speed. CUDA graphs fix the timeout at capture.

    **Migration to v0.9.0.** Pass options by keyword and omit
    ``backend_name``. The `planned constructor changes
    <https://github.com/flashinfer-ai/flashinfer/issues/10670>`__ make all
    options keyword-only and remove ``backend_name`` from the constructor.

    .. deprecated:: 0.7.5
        Setting any of the following options emits a ``DeprecationWarning``.
        They are scheduled for removal in v0.9.0.

        * ``lamport=False`` selects fence. ``lamport=True`` keeps auto.
        * ``lamport_max_tokens`` is an alias for ``auto_protocol_token_threshold``.
          Set only one of them.
        * ``cft=True`` selects fence. ``cft=False`` has no effect.
        * ``cft_max_tokens_for_dispatch`` and ``cft_max_tokens_for_combine``
          have no effect.

        ``lamport``, ``lamport_max_tokens`` and ``cft`` require
        ``sync_protocol="auto"``. Setting both ``lamport=True`` and
        ``cft=True`` raises ``ValueError``.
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
