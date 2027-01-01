"""Config selecting the NVLink one-sided communication backend."""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from functools import wraps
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


def _warn_deprecated_constructor(cls):
    """Warn on legacy call syntax while preserving the dataclass signature."""
    init = cls.__init__

    @wraps(init)
    def wrapped(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if args:
            # The first positional argument always supplies backend_name.
            message = (
                "NVLinkOneSidedConfig positional arguments are deprecated. "
                "Omit backend_name and pass all options by keyword."
            )
        elif "backend_name" in kwargs:
            # dataclasses.replace forwards all init fields, including backend_name.
            if sys._getframe(1).f_globals.get("__name__") == "dataclasses":
                return
            message = (
                "Passing backend_name to NVLinkOneSidedConfig is deprecated. "
                "Omit backend_name when constructing the config."
            )
        else:
            return
        warnings.warn(message, DeprecationWarning, stacklevel=2)

    cls.__init__ = wrapped
    return cls


@_warn_deprecated_constructor
@dataclass
class NVLinkOneSidedConfig:
    """Configuration for :class:`NVLinkOneSidedAlltoAll`.

    Parameters
    ----------
    sync_protocol : {"auto", "fence", "sentinel"}, keyword-only
        How ranks detect incoming data. Use the same setting on all EP ranks.

        * ``"auto"`` (default) selects sentinel or fence for each dispatch
          based on the token limit and sentinel requirements below.
        * ``"fence"`` waits for a completion flag from each peer. Select this
          mode when sending ``extra_payloads``.
        * ``"sentinel"`` checks the receive buffers for arriving data. It uses
          sentinel for every eligible step up to the workspace capacity and
          falls back to fence otherwise.
    auto_protocol_token_threshold : int, optional, keyword-only
        Only valid with ``sync_protocol="auto"``. Dispatch uses sentinel for
        eligible steps when ``runtime_max_tokens_per_rank`` is at or below
        this threshold. Otherwise it uses fence. If the runtime limit is
        omitted, dispatch compares ``max_tokens_per_rank`` instead.

        Set the same positive integer on every rank or leave it unset on
        all ranks. ``None`` defaults to 256 tokens per rank.
    comm_backend : CommBackend, optional
        Exchanges memory handles during setup. Defaults to the
        ``torch.distributed`` group in :class:`BootstrapConfig`, or the
        default group. See the `CommBackend interface
        <https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/comm/abstractions.py>`__.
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
        Bytes reserved per token for ``extra_payloads`` (default 0). For
        example, four ``int32`` values and 48 ``uint8`` values per token require
        at least 64 bytes. For routing weights wider than four bytes, also
        reserve space for the excess as described in
        :meth:`MoEEpCommunication.dispatch`. Use ``sync_protocol="fence"``
        to send extra payloads.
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

    .. note::

        **Token limits.** Set ``max_tokens_per_rank`` in :class:`MoEEpCommParams`
        or :class:`FleetParams` to reserve workspace. For each step, pass
        ``runtime_max_tokens_per_rank`` to :meth:`NVLinkOneSidedAlltoAll.dispatch`
        or set it on :class:`MoEEpTensors` for a Split layer.

        For example, with ``max_tokens_per_rank=4096`` and the default threshold
        of 256, a runtime limit of 64 selects sentinel for an eligible step.
        Omitting the limit selects fence even if every rank sends fewer than
        64 tokens.

        **Tuning.** Compare dispatch plus combine time with
        ``sync_protocol="fence"`` and ``sync_protocol="sentinel"`` at the token
        limits you serve. Keep the EP group, hidden size, and dispatch
        format fixed. Check that sentinel is available before comparing.
        Set ``auto_protocol_token_threshold`` to the largest limit in the
        range of small batches where sentinel is faster. If fence is
        faster at every limit, use ``sync_protocol="fence"``.

        **Workspace size.** In ``"auto"`` mode, sentinel capacity per rank is
        the smaller of the threshold and ``max_tokens_per_rank``. In
        ``"sentinel"`` mode, sentinel buffers use the full capacity. Lowering
        the runtime limit leaves the allocation unchanged.

        **Timeout.** The timeout assumes a 2 GHz SM clock. Lower clock
        speeds lengthen the wait. CUDA graphs fix the timeout at capture.
        If the kernel traps, restart the affected processes. Check that
        every rank calls dispatch and combine in the same order, including
        ranks with no input tokens, and that all ranks agree on whether
        to pass ``topk_weights``.

    .. _moe-ep-sentinel-requirements:

    .. admonition:: Sentinel requirements
        :class: note

        Sentinel supports up to 64 EP ranks on GPUs with compute capability
        10.0, 10.3 or 10.7. Larger groups (up to 256 ranks) use fence.
        Combine requires BF16 expert outputs. The 32-bit representation of
        ``invalid_expert_id`` must differ from the reserved value ``0x88888888``.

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
        the same number of bytes. See :ref:`moe-ep-sentinel-bit-patterns`
        for the values sentinel rewrites. Use ``"fence"`` if packed data
        must arrive byte for byte.

    **Constructor changes.** Pass all options by keyword and omit
    ``backend_name``. Positional arguments and explicit ``backend_name``
    values trigger a ``DeprecationWarning``. Both forms are scheduled for
    removal no earlier than v0.9.0.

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
                    stacklevel=4,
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
