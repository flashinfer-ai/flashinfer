"""Config selecting the Cake MoE all-to-all backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ......comm.abstractions import CommBackend


@dataclass
class CakeAlltoAllConfig:
    """Options of :class:`CakeAlltoAll`.

    Pass to ``create_communication(..., backend=CakeAlltoAllConfig(...))`` or
    ``MoEEpLayer(..., backend=SplitConfig(comm=CakeAlltoAllConfig()))``.

    The dispatch workspace holds each token's activations in
    ``MoEEpCommParams.dispatch_format`` and its routing information.
    Set ``extra_payload_bytes_per_token`` to cover the combined size of all
    ``extra_payloads`` per token. If payloads vary across steps, reserve the
    largest per-token total. Routing weights wider than four bytes also
    need space for the excess. See :meth:`MoEEpCommunication.dispatch`.

    Set ``eplb_stats_num_experts`` to gather statistics for that many
    experts for expert-parallel load balancing (EPLB) during
    dispatch. ``enable_rank_mask`` compiles in rank-mask support for
    ``active_rank_mask``. ``use_low_precision_combine`` sends combine payloads
    as FP8. ``comm_backend`` exchanges the MNNVL memory handles and defaults
    to torch.distributed over the bootstrap process group.
    ``enable_pdl`` launches the kernels with programmatic dependent launch;
    ``None`` (default) enables it on compute capability 9.0 and newer.
    """

    backend_name: str = "cake"
    extra_payload_bytes_per_token: int = 0
    eplb_stats_num_experts: int = 0
    enable_rank_mask: bool = False
    use_low_precision_combine: bool = False
    comm_backend: Optional["CommBackend"] = None
    enable_pdl: Optional[bool] = None
