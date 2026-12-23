"""Shared setup for the NVLink symmetric-memory communication backends."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

if TYPE_CHECKING:
    import torch

    from .....comm.abstractions import CommBackend
    from .....comm.mapping import Mapping
    from .....comm.mnnvl import MnnvlConfig, MnnvlMemory
    from ....config import BootstrapConfig

logger = logging.getLogger(__name__)


def nvlink_platform_supported() -> bool:
    """Whether this rank can run the NVLink backends; logs the reason if not.

    The rank needs CUDA and must meet :meth:`MnnvlMemory.supports_mnnvl`, i.e.
    its GPU has P2P-capable NVLinks and all of them are up.
    """
    try:
        import pynvml
        import torch
    except ImportError as exc:
        logger.error("NVLink backends unavailable: %s", exc)
        return False
    if not torch.cuda.is_available():
        logger.error("NVLink backends unavailable: CUDA is not available")
        return False
    try:
        from .....comm.mnnvl import MnnvlMemory

        supported = bool(MnnvlMemory.supports_mnnvl())
    except pynvml.NVMLError as exc:
        logger.error("NVLink backends unavailable: NVML query failed: %s", exc)
        return False
    except (ImportError, RuntimeError, OSError) as exc:
        logger.error("NVLink backends unavailable: %s: %s", type(exc).__name__, exc)
        return False
    if not supported:
        logger.error(
            "NVLink backends unavailable: GPU %d has no P2P-capable NVLink or "
            "not all of its NVLinks are up",
            torch.cuda.current_device(),
        )
    return supported


def mnnvl_mapping_and_config(
    bootstrap: "BootstrapConfig",
    comm_backend: Optional["CommBackend"] = None,
) -> tuple["Mapping", "MnnvlConfig"]:
    """Describe the EP group as a pure-EP :class:`Mapping` plus the communicator
    used to exchange MNNVL memory handles.

    ``comm_backend`` defaults to torch.distributed over
    ``bootstrap.process_group`` (the default group when unset), which must
    already be initialized.

    Collective: every rank reports whether it can run the NVLink backends,
    and all ranks raise if any cannot, so an unsupported rank never fails alone
    while its peers wait in the symmetric-memory setup. Each unsupported rank
    logs its own reason.
    """
    from .....comm.comm_backend import TorchDistBackend
    from .....comm.mapping import Mapping
    from .....comm.mnnvl import MnnvlConfig

    if comm_backend is None:
        comm_backend = TorchDistBackend(group=bootstrap.process_group)
    if comm_backend.Get_size() != bootstrap.world_size:
        raise ValueError(
            f"MNNVL communicator has {comm_backend.Get_size()} ranks but the EP "
            f"group has world_size={bootstrap.world_size}"
        )
    if comm_backend.Get_rank() != bootstrap.rank:
        raise ValueError(
            f"MNNVL communicator rank {comm_backend.Get_rank()} does not match "
            f"the EP rank {bootstrap.rank}"
        )
    verdicts = comm_backend.allgather(nvlink_platform_supported())
    unsupported = [rank for rank, supported in enumerate(verdicts) if not supported]
    if unsupported:
        raise RuntimeError(
            f"NVLink backends are not supported on EP ranks {unsupported}; see "
            "their logs for the reason"
        )
    mapping = Mapping(
        world_size=bootstrap.world_size,
        rank=bootstrap.rank,
        gpus_per_node=bootstrap.world_size,
        tp_size=bootstrap.world_size,
        moe_ep_size=bootstrap.world_size,
    )
    return mapping, MnnvlConfig(comm_backend=comm_backend)


def unmap_mnnvl_memory(
    memory: "MnnvlMemory", before_release: Optional[Callable[[], Any]] = None
) -> bool:
    """Release the physical backing of ``memory`` on every rank while keeping
    its virtual addresses reserved, e.g. so that the process can be
    checkpointed.

    Collective over the allocation's communicator once every rank has quiesced
    its CUDA work. ``before_release`` runs after that point and before the
    memory is unmapped, for resources bound to it. Returns ``False``, without
    communicating, when ``memory`` is already unmapped.
    """
    import torch

    from .....comm.mnnvl import MnnvlMemory

    record = MnnvlMemory.allocated_map[memory.ptr]
    if not record.mapped:
        return False
    # Every rank must stop using the memory before any rank releases it.
    torch.cuda.synchronize()
    record.comm.barrier()
    if before_release is not None:
        before_release()
    MnnvlMemory._unmap_and_release_handles(record)
    record.mem_handles = [None] * record.comm_size
    record.mapped = False
    # Do not return until every rank has released its backing.
    record.comm.barrier()
    return True


def remap_mnnvl_memory(memory: "MnnvlMemory", comm_backend: "CommBackend") -> bool:
    """Back the reserved virtual addresses of ``memory``, released by
    :func:`unmap_mnnvl_memory`, with new physical memory whose handles are
    exchanged over ``comm_backend``. The new memory is uninitialized.

    Collective over ``comm_backend``, a replacement communicator for the
    original EP group. Each peer must keep its original EP rank. If
    ``memory`` is already mapped, return ``False`` without communicating.
    """
    import torch

    from .....comm.mnnvl import MnnvlMemory

    record = MnnvlMemory.allocated_map[memory.ptr]
    if record.mapped:
        return False
    comm_size = comm_backend.Get_size()
    comm_rank = comm_backend.Get_rank()
    if comm_size != record.comm_size or comm_rank != record.comm_rank:
        raise RuntimeError(
            "Cannot remap MNNVL memory over a communicator with rank/size "
            f"{comm_rank}/{comm_size}; it was allocated over "
            f"{record.comm_rank}/{record.comm_size}"
        )
    torch.cuda.synchronize()
    record.mem_handles, record.handle_type = MnnvlMemory._create_and_map_handles(
        comm_backend,
        record.aligned_size,
        record.start_address,
        record.rank_stride,
        record.address_offset,
    )
    record.comm = comm_backend
    MnnvlMemory.comm = comm_backend
    record.mapped = True
    return True


def check_round_owner(instance: Any, state: dict[str, Any]) -> None:
    """Reject a dispatch while a round on ``state``'s workspace awaits its combine.

    Instances with the same geometry share one workspace, including its receive
    buffers, routing metadata and round counters, so each rank must finish a
    round (dispatch, then combine) before any of them starts the next.
    Interleaving rounds, e.g. two micro-batches overlapping their dispatches,
    would overwrite data the earlier round still needs.
    """
    owner = state["round_owner"]
    if owner is instance:
        raise RuntimeError("dispatch called twice without an intervening combine")
    if owner is not None:
        raise RuntimeError(
            f"another {type(instance).__name__} sharing this workspace has a "
            "dispatch awaiting its combine; instances that share a workspace "
            "must run their rounds one after another"
        )


def validate_extra_payloads(
    extra_payloads: Sequence["torch.Tensor"],
    hidden_states: "torch.Tensor",
    local_num_tokens: int,
) -> tuple["torch.Tensor", ...]:
    """Validate ``extra_payloads`` before any collective or kernel launch.

    Every extra payload must be a contiguous 2-D tensor with ``local_num_tokens``
    rows on the same device as ``hidden_states``.
    """
    extras = tuple(extra_payloads)
    for index, payload in enumerate(extras):
        if payload.dim() != 2:
            raise ValueError(
                f"extra_payloads[{index}] must be a 2-D tensor, got shape "
                f"{tuple(payload.shape)}"
            )
        if payload.shape[0] != local_num_tokens:
            raise ValueError(
                f"extra_payloads[{index}] must have {local_num_tokens} rows "
                f"to match hidden_states, got {payload.shape[0]}"
            )
        if payload.device != hidden_states.device:
            raise ValueError(
                f"extra_payloads[{index}] must be on {hidden_states.device}, "
                f"got {payload.device}"
            )
        if not payload.is_contiguous():
            raise ValueError(
                f"extra_payloads[{index}] must be contiguous, got shape "
                f"{tuple(payload.shape)} and stride {tuple(payload.stride())}"
            )
    return extras
