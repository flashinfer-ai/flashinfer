"""Process-wide runtime bootstrap for moe_ep (torch.distributed, NVSHMEM, …)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, FrozenSet

from ...config import BootstrapConfig

Requirement = str
TORCH_DIST = "torch_dist"
NVSHMEM = "nvshmem"

_logger = logging.getLogger(__name__)


@dataclass
class MoEEpRuntimeHandle:
    """Opaque token returned by :func:`bootstrap_moe_ep_runtime`."""

    requirements: FrozenSet[str]
    closed: bool = False


@dataclass
class _RuntimeState:
    ref_count: int = 0
    owned_torch_dist: bool = False
    owned_nvshmem: bool = False
    active_requirements: FrozenSet[str] = frozenset()
    nvshmem_identity: Any = None


_STATE = _RuntimeState()


def _mega_no_dist() -> bool:
    return bool(int(os.environ.get("MEGA_NO_DIST", "0")))


def _nvshmem_initialized() -> bool:
    try:
        from nvshmem.core.memory import InternalInitStatus, _is_initialized

        return _is_initialized["status"] == InternalInitStatus.INITIALIZED
    except (ImportError, AttributeError, KeyError):
        return False


def _launched_via_torchrun() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def _single_gpu_gloo() -> bool:
    # Same env the kernel drops' own bootstraps honor (read at call time):
    # rank-sharing single-GPU boxes (RTX sm_12x, GB10 / DGX Spark) cannot
    # build an NCCL communicator with two ranks on one device, so the process
    # group falls back to gloo and NVSHMEM UID travels over CPU.
    return bool(int(os.environ.get("MEGA_SINGLE_GPU_GLOO", "0")))


def _resolve_local_device(bootstrap: BootstrapConfig) -> int:
    """CUDA device ordinal for this rank.

    ``bootstrap.device`` wins when set (host frameworks pass the device they
    already bound); otherwise fall back to the LOCAL_RANK env var and then
    ``bootstrap.rank`` (torchrun convention). Only under the sm_12x
    rank-sharing flow (``MEGA_SINGLE_GPU_GLOO=1``, N ranks per GPU) is the
    rank folded onto the physical GPUs (``local_rank % device_count``,
    drop-bootstrap parity); the default one-rank-per-GPU mapping stays raw.
    """
    if bootstrap.device is not None:
        return bootstrap.device

    local_rank = int(os.environ.get("LOCAL_RANK", str(bootstrap.rank)))
    if not _single_gpu_gloo():
        return local_rank
    import torch

    count = torch.cuda.device_count()
    return local_rank % count if count else 0


def _ensure_cuda_device(bootstrap: BootstrapConfig) -> None:
    import torch

    if not torch.cuda.is_available():
        return
    torch.cuda.set_device(_resolve_local_device(bootstrap))


def ensure_moe_ep_cuda_device(bootstrap: BootstrapConfig) -> None:
    """Bind the process to this rank's device before any CUDA allocations.

    See :func:`_resolve_local_device` for how the device is chosen.
    """
    _ensure_cuda_device(bootstrap)


def _ensure_torch_dist(bootstrap: BootstrapConfig) -> bool:
    """Ensure ``torch.distributed`` is initialized. Returns True if this call did it."""
    import torch
    import torch.distributed as dist

    if dist.is_initialized():
        from ...core.validation.common import validate_bootstrap_world_size

        validate_bootstrap_world_size(bootstrap)
        return False

    _ensure_cuda_device(bootstrap)

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        if _single_gpu_gloo():
            dist.init_process_group(backend="gloo")
        else:
            device = torch.device(f"cuda:{_resolve_local_device(bootstrap)}")
            dist.init_process_group(backend="nccl", device_id=device)
    elif bootstrap.world_size == 1:
        # Standalone EP1 has no peer processes to discover.
        dist.init_process_group(
            backend="gloo",
            rank=bootstrap.rank,
            world_size=bootstrap.world_size,
            store=dist.HashStore(),
        )
    else:
        raise RuntimeError(
            "MoEEpLayer requires torch.distributed to be initialized before "
            "construction when RANK/WORLD_SIZE are not set in the environment."
        )

    from ...core.validation.common import validate_bootstrap_world_size

    validate_bootstrap_world_size(bootstrap)
    return True


def _init_nvshmem_after_dist(bootstrap: BootstrapConfig) -> bool:
    """Initialize NVSHMEM after ``torch.distributed`` is already up.

    Mirrors ``src.bootstrap.init_dist_and_nvshmem`` without re-initing the
    process group (avoids Gloo mesh setup on clusters where only NCCL works).
    Returns True if this call initialized NVSHMEM.
    """
    if _mega_no_dist() or _nvshmem_initialized():
        return False

    # No kernel-tree path bootstrap here: nvshmem.core is a pip package, and
    # each kernel tree's shim bootstraps its own src/ paths at import. Pulling
    # a specific tree's package in from core would eagerly import that tree's
    # kernel modules and trip the sm90/sm100 process-exclusivity guard for the
    # other tree's sessions.
    import numpy as np
    import nvshmem.core
    import torch
    import torch.distributed as dist

    try:
        from cuda.core.experimental import Device
    except ImportError:
        from cuda.core import Device

    if not dist.is_initialized():
        raise RuntimeError(
            "NVSHMEM bootstrap requires torch.distributed to be initialized first."
        )

    from ..bootstrap_utils import bootstrap_comm_group, bootstrap_ep_rank_world

    pg = bootstrap_comm_group(bootstrap)
    rank, world_size = bootstrap_ep_rank_world(bootstrap)

    local_device = _resolve_local_device(bootstrap)
    torch.cuda.set_device(local_device)
    dev = Device(local_device)
    dev.set_current()

    uid = nvshmem.core.get_unique_id(empty=(rank != 0))
    uid_bytes = uid._data.view(np.uint8).copy()
    source_rank = dist.get_global_rank(pg, 0)
    if _single_gpu_gloo():
        # gloo has no CUDA broadcast; the UID travels on the host.
        uid_tensor = torch.from_numpy(uid_bytes)
        dist.broadcast(uid_tensor, src=source_rank, group=pg)
        dist.barrier(group=pg)
        uid._data[:] = uid_tensor.numpy().view(uid._data.dtype)
    else:
        uid_tensor = torch.from_numpy(uid_bytes).cuda()
        dist.broadcast(uid_tensor, src=source_rank, group=pg)
        dist.barrier(group=pg)
        uid._data[:] = uid_tensor.cpu().numpy().view(uid._data.dtype)

    nvshmem.core.init(
        device=dev,
        uid=uid,
        rank=rank,
        nranks=world_size,
        initializer_method="uid",
    )
    return True


def _ensure_nvshmem(bootstrap: BootstrapConfig) -> tuple[bool, bool]:
    """Ensure NVSHMEM (+ torch.distributed when needed) is initialized.

    Returns ``(owned_nvshmem, owned_torch_dist)``.
    """
    if _mega_no_dist():
        return False, False
    owned_torch_dist = _ensure_torch_dist(bootstrap)
    from ..bootstrap_utils import bootstrap_comm_group, bootstrap_ep_rank_world

    pg = bootstrap_comm_group(bootstrap)
    rank, world_size = bootstrap_ep_rank_world(bootstrap)
    identity = (pg, rank, world_size, _resolve_local_device(bootstrap))
    if _nvshmem_initialized():
        import nvshmem.core

        if (int(nvshmem.core.my_pe()), int(nvshmem.core.n_pes())) != (rank, world_size):
            raise RuntimeError(
                "existing NVSHMEM PE rank/count does not match the requested EP group"
            )
        if _STATE.nvshmem_identity is not None and _STATE.nvshmem_identity != identity:
            raise RuntimeError(
                "existing NVSHMEM runtime belongs to another EP group or CUDA device"
            )
        _STATE.nvshmem_identity = identity
        return False, owned_torch_dist

    owned_nvshmem = _init_nvshmem_after_dist(bootstrap)
    from ...core.validation.common import validate_bootstrap_world_size

    validate_bootstrap_world_size(bootstrap)
    _STATE.nvshmem_identity = identity
    return owned_nvshmem, owned_torch_dist


def bootstrap_moe_ep_runtime(
    bootstrap: BootstrapConfig,
    requirements: FrozenSet[str],
) -> MoEEpRuntimeHandle:
    """Acquire shared moe_ep runtime resources required by a backend."""
    if not requirements:
        return MoEEpRuntimeHandle(requirements=frozenset())

    if NVSHMEM in requirements:
        owned_nvshmem, owned_torch_dist = _ensure_nvshmem(bootstrap)
        _STATE.owned_nvshmem = _STATE.owned_nvshmem or owned_nvshmem
        _STATE.owned_torch_dist = _STATE.owned_torch_dist or owned_torch_dist
    elif TORCH_DIST in requirements:
        owned_torch_dist = _ensure_torch_dist(bootstrap)
        _STATE.owned_torch_dist = _STATE.owned_torch_dist or owned_torch_dist

    _STATE.ref_count += 1
    _STATE.active_requirements |= requirements
    return MoEEpRuntimeHandle(requirements=frozenset(requirements))


def finalize_moe_ep_runtime(handle: MoEEpRuntimeHandle | None) -> None:
    """Release runtime resources acquired via :func:`bootstrap_moe_ep_runtime`."""
    if handle is None or handle.closed or not handle.requirements:
        return
    if _STATE.ref_count <= 0:
        return

    import torch

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "moe_ep runtime finalization cannot run during CUDA graph capture"
        )
    handle.closed = True
    _STATE.ref_count -= 1
    if _STATE.ref_count > 0:
        return

    if _STATE.owned_nvshmem:
        try:
            import nvshmem.core

            nvshmem.core.finalize()
        except Exception as exc:  # noqa: BLE001
            _logger.warning("moe_ep NVSHMEM finalize failed: %s", exc, exc_info=True)
        _STATE.owned_nvshmem = False
        _STATE.nvshmem_identity = None

    if _STATE.owned_torch_dist and not _launched_via_torchrun():
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "moe_ep torch.distributed teardown failed: %s", exc, exc_info=True
            )
        _STATE.owned_torch_dist = False
    elif _STATE.owned_torch_dist and _launched_via_torchrun():
        # torchrun / pytest-xdist owns the process group for the whole job.
        _STATE.owned_torch_dist = False

    _STATE.active_requirements = frozenset()


def split_comm_runtime_requirements(comm_backend_name: str) -> FrozenSet[str]:
    """Runtime needs for a split-path comm backend.

    The NVLink backends exchange their symmetric-memory handles over
    torch.distributed.
    """
    if comm_backend_name in (
        "nccl_ep",
        "nixl_ep",
        "nvlink_one_sided",
        "cake",
        "nvlink_two_sided",
    ):
        return frozenset({TORCH_DIST})
    return frozenset()


def cutedsl_runtime_requirements(bootstrap: BootstrapConfig) -> FrozenSet[str]:
    """Runtime needs for the CuTeDSL mega kernels."""
    if _mega_no_dist():
        return frozenset()
    return frozenset({TORCH_DIST, NVSHMEM})


def nvfp4_cutedsl_runtime_requirements(bootstrap: BootstrapConfig) -> FrozenSet[str]:
    """Runtime needs for the CuTeDSL NVFP4 mega kernel."""
    return cutedsl_runtime_requirements(bootstrap)


def mxfp8_cutedsl_runtime_requirements(bootstrap: BootstrapConfig) -> FrozenSet[str]:
    """Runtime needs for the CuTeDSL MXFP8 mega kernel."""
    return cutedsl_runtime_requirements(bootstrap)


def bf16_mxfp8_cutedsl_runtime_requirements(
    bootstrap: BootstrapConfig,
) -> FrozenSet[str]:
    """Runtime needs for the CuTeDSL mixed MXFP8/BF16 mega kernel."""
    return cutedsl_runtime_requirements(bootstrap)


def bf16_cutedsl_runtime_requirements(bootstrap: BootstrapConfig) -> FrozenSet[str]:
    """Runtime needs for the CuTeDSL BF16 mega kernel."""
    return cutedsl_runtime_requirements(bootstrap)


def sm90_pull_fp8_runtime_requirements(bootstrap: BootstrapConfig) -> FrozenSet[str]:
    """Runtime needs for the SM90 (Hopper) FP8 pull-style mega kernel.

    Same NVSHMEM symmetric-heap model as the SM100 cutedsl kernels.
    """
    return nvfp4_cutedsl_runtime_requirements(bootstrap)


def sm90_pull_bf16_runtime_requirements(bootstrap: BootstrapConfig) -> FrozenSet[str]:
    """Runtime needs for the SM90 (Hopper) BF16 pull-style mega kernel.

    Same kernel tree and NVSHMEM symmetric-heap model as the FP8 twin.
    """
    return sm90_pull_fp8_runtime_requirements(bootstrap)


def sm107_block_scaled_runtime_requirements(
    bootstrap: BootstrapConfig,
) -> FrozenSet[str]:
    """Runtime needs for the SM107 (Rubin) block-scaled inference mega kernel.

    Same NVSHMEM symmetric-heap model as the SM100 cutedsl kernels.
    """
    if _mega_no_dist() and bootstrap.world_size != 1:
        raise ValueError("MEGA_NO_DIST=1 supports only world_size=1 for SM107")
    return nvfp4_cutedsl_runtime_requirements(bootstrap)


def sm120_mxfp8_cutedsl_runtime_requirements(
    bootstrap: BootstrapConfig,
) -> FrozenSet[str]:
    """Runtime needs for the SM120 MXFP8 x MXFP8 split mega kernel.

    Each workspace creates its own NCCL 2.30.7 symmetric-memory session from
    the EP process group; NVSHMEM is not used.
    """
    del bootstrap
    if _mega_no_dist():
        return frozenset()
    return frozenset({TORCH_DIST})


def sm120_w4a8_cutedsl_runtime_requirements(
    bootstrap: BootstrapConfig,
) -> FrozenSet[str]:
    """Runtime needs for the SM120 MXFP4 x MXFP8 split mega kernel.

    Each workspace creates its own NCCL 2.30.7 symmetric-memory session from
    the EP process group; NVSHMEM is not used.
    """
    del bootstrap
    if _mega_no_dist():
        return frozenset()
    return frozenset({TORCH_DIST})


__all__ = [
    "MoEEpRuntimeHandle",
    "NVSHMEM",
    "TORCH_DIST",
    "bootstrap_moe_ep_runtime",
    "ensure_moe_ep_cuda_device",
    "finalize_moe_ep_runtime",
    "bf16_cutedsl_runtime_requirements",
    "bf16_mxfp8_cutedsl_runtime_requirements",
    "mxfp8_cutedsl_runtime_requirements",
    "nvfp4_cutedsl_runtime_requirements",
    "sm90_pull_bf16_runtime_requirements",
    "sm90_pull_fp8_runtime_requirements",
    "sm120_mxfp8_cutedsl_runtime_requirements",
    "sm120_w4a8_cutedsl_runtime_requirements",
    "split_comm_runtime_requirements",
]
