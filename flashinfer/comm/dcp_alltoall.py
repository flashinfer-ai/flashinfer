"""
DCP All-to-All Operations for DCP Attention Reduction

Provides the DCP LL128 FIFO-based all-to-all kernel for context-parallel
attention reduction. Uses SM90+ features (TMA, mbarrier).

The kernel addresses peer FIFOs via ``params.workspace + peer_rank * stride``,
so it requires a single unified VA spanning all CP ranks — i.e. MNNVL
fabric memory (currently provided by GB200-NVL72 systems). Non-MNNVL
allocations cannot satisfy this layout and would deadlock at runtime.

Usage protocol::

    # 1. Query workspace size
    ws_bytes = decode_cp_a2a_workspace_size(cp_size)

    # 2. Allocate MNNVL-backed workspace (Mapping is required and carries cp_size/cp_rank)
    workspace = decode_cp_a2a_allocate_mnnvl_workspace(mapping)

    # 3. Initialize workspace (synchronous — includes stream sync)
    decode_cp_a2a_init_workspace(workspace, cp_rank, cp_size)

    # 4. Cross-rank barrier (REQUIRED before first alltoall)
    dist.barrier(group)

    # 5. Run all-to-all
    recv_o, recv_stats = decode_cp_a2a_alltoall(
        partial_o, softmax_stats, workspace, cp_rank, cp_size
    )

.. important::
    All ranks MUST complete ``decode_cp_a2a_init_workspace`` and execute a
    cross-rank barrier before ANY rank calls ``decode_cp_a2a_alltoall``.
    Failure to do so causes a deadlock.

Tensor specifications:

- ``partial_o``: ``[..., cp_size, D]`` — half or bfloat16,
  ``D * element_size`` must be 16-byte aligned.
- ``softmax_stats``: ``[..., cp_size, S]`` — float32, ``S >= 2`` and even.
  Batch dims must match ``partial_o``.
- ``workspace``: ``[cp_size, ws_elems_per_rank]`` — int64, from
  :func:`decode_cp_a2a_allocate_mnnvl_workspace`.
"""

import functools
import logging
from types import SimpleNamespace
from typing import Dict, Optional

import torch

from ..api_logging import flashinfer_api
from ..jit.comm import gen_dcp_alltoall_module
from ..trace.templates.comm import decode_cp_a2a_alltoall_trace
from ..utils import device_support_pdl, register_custom_op
from .comm_backend import MpiComm, _release_owned_split
from .mapping import Mapping
from .mnnvl import MnnvlConfig, MnnvlMemory

logger = logging.getLogger(__name__)


# ─── Cached JIT Loader ───────────────────────────────────────────────────


@functools.cache
def get_dcp_alltoall_module():
    """Build (once) and return the DCP A2A JIT module with custom op wrappers."""
    module = gen_dcp_alltoall_module().build_and_load()

    @register_custom_op(
        "flashinfer::decode_cp_a2a_init_workspace",
        mutates_args=("workspace",),
    )
    def decode_cp_a2a_init_workspace(
        workspace: torch.Tensor,
        cp_rank: int,
        cp_size: int,
    ):
        module.initialize_dcp_workspace(workspace, cp_rank, cp_size)

    @register_custom_op(
        "flashinfer::decode_cp_a2a_alltoall",
        mutates_args=("workspace",),
    )
    def decode_cp_a2a_alltoall(
        partial_o: torch.Tensor,
        softmax_stats: torch.Tensor,
        workspace: torch.Tensor,
        cp_rank: int,
        cp_size: int,
        enable_pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return module.alltoall_dcp_native(
            partial_o, softmax_stats, workspace, cp_rank, cp_size, enable_pdl
        )

    @register_custom_op(
        "flashinfer::decode_cp_a2a_alltoall_into",
        mutates_args=("partial_o_out", "softmax_stats_out", "workspace"),
    )
    def decode_cp_a2a_alltoall_into(
        partial_o: torch.Tensor,
        softmax_stats: torch.Tensor,
        partial_o_out: torch.Tensor,
        softmax_stats_out: torch.Tensor,
        workspace: torch.Tensor,
        cp_rank: int,
        cp_size: int,
        enable_pdl: bool = True,
    ) -> None:
        module.alltoall_dcp_native_into(
            partial_o,
            softmax_stats,
            partial_o_out,
            softmax_stats_out,
            workspace,
            cp_rank,
            cp_size,
            enable_pdl,
        )

    return SimpleNamespace(
        get_workspace_size_per_rank=module.get_dcp_workspace_size_per_rank,
        initialize_workspace=decode_cp_a2a_init_workspace,
        alltoall=decode_cp_a2a_alltoall,
        alltoall_into=decode_cp_a2a_alltoall_into,
    )


# ─── Public API ───────────────────────────────────────────────────────────


# Module-level keep-alive for MNNVL workspace handles. The kernel uses raw
# pointers from the strided tensor, but the underlying fabric memory is owned
# by the MnnvlMemory wrapper — when its refcount hits zero, ``__del__`` calls
# ``close_mnnvl_memory`` and unmaps the VA. Without a stable reference outside
# the returned tensor, any caller-side ``view`` / ``slice`` / ``clone`` that
# drops the original tensor would silently free the workspace under the kernel.
_workspace_keepalive: Dict[int, MnnvlMemory] = {}


@flashinfer_api
def decode_cp_a2a_workspace_size(cp_size: int) -> int:
    r"""Return the workspace size (in bytes) per rank for the given CP group size.

    Parameters
    ----------
    cp_size : int
        Context-parallel group size (number of ranks).

    Returns
    -------
    int
        Workspace size in bytes per rank.

    Examples
    --------
    >>> decode_cp_a2a_workspace_size(4)
    16778240
    """
    return get_dcp_alltoall_module().get_workspace_size_per_rank(cp_size)


@flashinfer_api
def decode_cp_a2a_allocate_mnnvl_workspace(
    mapping: Mapping,
    *,
    mnnvl_config: Optional[MnnvlConfig] = None,
) -> torch.Tensor:
    r"""Allocate an MNNVL-backed workspace of shape ``[cp_size, ws_elems_per_rank]``.

    The DCP A2A kernel requires a single unified VA spanning all CP ranks
    (see module docstring), so workspace allocation must go through MNNVL
    fabric memory.  This function is the only supported allocator.

    After allocation, call :func:`decode_cp_a2a_init_workspace` followed by
    a cross-rank barrier before the first :func:`decode_cp_a2a_alltoall`
    call.

    Parameters
    ----------
    mapping : Mapping
        The workspace spans ``mapping.cp_group`` in CP rank order. By default
        these ranks are relative to the active MPI communicator; only members
        of the CP group need to participate.
    mnnvl_config : MnnvlConfig, optional
        An explicit backend is split collectively by PP and TP rank. All
        ranks required by its ``Split`` must participate. For torch.distributed
        pass ``MnnvlConfig(comm_backend=TorchDistBackend(group))``.

    Returns
    -------
    torch.Tensor
        ``torch.int64`` tensor of shape ``[cp_size, ws_elems_per_rank]``.
    """
    ws_bytes = decode_cp_a2a_workspace_size(mapping.cp_size)

    MnnvlMemory.initialize()
    backend = mnnvl_config.comm_backend if mnnvl_config is not None else None
    if backend is None:
        # Unlike Split, Create_group is collective only over the CP peers.
        parent = MpiComm()
        group = parent.Get_group()
        try:
            peers = group.Incl(mapping.cp_group)
        finally:
            group.Free()
        try:
            cp_comm = parent.Create_group(peers)
        finally:
            peers.Free()
    else:
        cp_comm = backend.Split(
            mapping.pp_rank * mapping.tp_size + mapping.tp_rank, mapping.cp_rank
        )

    # Both allocation and view construction consult shared MNNVL state.
    prev_comm, prev_config = MnnvlMemory.comm, MnnvlMemory.config
    try:
        MnnvlMemory.comm, MnnvlMemory.config = cp_comm, mnnvl_config
        mnnvl_mem = MnnvlMemory(mapping, ws_bytes)
        workspace = mnnvl_mem.as_torch_strided_tensor(torch.int64)
    finally:
        MnnvlMemory.comm, MnnvlMemory.config = prev_comm, prev_config
        # The DCP kernel and buffer teardown use the mapping, not collectives.
        # Release here on all ranks rather than in a tensor finalizer.
        if backend is None:
            cp_comm.Free()
        else:
            _release_owned_split(backend, cp_comm)
    _workspace_keepalive[workspace.data_ptr()] = mnnvl_mem
    logger.info(
        "Rank %d: DCP MNNVL workspace allocated — shape=%s, stride=%s",
        mapping.cp_rank,
        list(workspace.shape),
        list(workspace.stride()),
    )
    return workspace


@flashinfer_api
def decode_cp_a2a_init_workspace(
    workspace: torch.Tensor,
    cp_rank: int,
    cp_size: int,
) -> None:
    r"""Initialize the workspace FIFO buffers (call once before the first alltoall).

    Resets the FIFO buffers in the **local** workspace row
    (``workspace[cp_rank]``).  This function is **synchronous**: when it
    returns, the GPU memset is guaranteed to have completed.

    .. important::
        With MNNVL workspaces, **all ranks** must complete
        ``decode_cp_a2a_init_workspace`` and execute a cross-rank barrier
        (e.g. ``dist.barrier(group)``) before **any** rank calls
        :func:`decode_cp_a2a_alltoall`.  Without the barrier, a rank may
        start writing to a peer's FIFO before that peer has finished
        initializing - deadlock.

    Parameters
    ----------
    workspace : torch.Tensor
        ``[cp_size, ws_elems_per_rank]`` ``int64`` tensor from
        :func:`decode_cp_a2a_allocate_mnnvl_workspace`.
    cp_rank : int
        This rank's position in the CP group.
    cp_size : int
        Context-parallel group size.
    """
    get_dcp_alltoall_module().initialize_workspace(workspace, cp_rank, cp_size)
    # CRITICAL: The C++ op uses cudaMemsetAsync. Without this sync, a
    # subsequent cross-GPU alltoall can race with the unfinished memset
    # on MNNVL memory, causing a deadlock.
    torch.cuda.current_stream().synchronize()


@flashinfer_api(trace=decode_cp_a2a_alltoall_trace)
def decode_cp_a2a_alltoall(
    partial_o: torch.Tensor,
    softmax_stats: torch.Tensor,
    workspace: torch.Tensor,
    cp_rank: int,
    cp_size: int,
    enable_pdl: Optional[bool] = None,
    out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Perform the DCP all-to-all exchange.

    Each rank sends its ``partial_o[..., peer, :]`` slice to the
    corresponding peer and receives all peers' contributions into the
    output tensors.

    Parameters
    ----------
    partial_o : torch.Tensor
        ``[..., cp_size, D]`` ``half`` or ``bfloat16`` tensor.
        ``D * element_size`` must be 16-byte aligned.
    softmax_stats : torch.Tensor
        ``[..., cp_size, S]`` ``float32`` tensor with ``S >= 2`` and even.
        Batch dimensions must match ``partial_o``.
    workspace : torch.Tensor
        ``[cp_size, ws_elems_per_rank]`` ``int64`` tensor from
        :func:`decode_cp_a2a_allocate_mnnvl_workspace`, already
        initialized.
    cp_rank : int
        This rank's position in the CP group.
    cp_size : int
        Context-parallel group size.
    enable_pdl : bool, optional
        Enable Programmatic Dependent Launch (SM90+).  Defaults to ``True``
        on SM90+ GPUs and ``False`` otherwise.
    out : Tuple[torch.Tensor, torch.Tensor], optional
        Preallocated ``(partial_o_out, softmax_stats_out)`` with the same
        shapes, dtypes and device as the inputs. When given, the exchange
        writes into these tensors and returns them, so CUDA-graph captures
        and steady-state decode loops do not allocate per call.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(partial_o_out, softmax_stats_out)`` with the same shapes and
        dtypes as the inputs.  Each output contains the gathered data from
        all peers for this rank.

    Note
    ----
    On SM100 / SM103 targets built with an exact ``FLASHINFER_CUDA_ARCH_LIST``
    (``10.0a`` or ``10.3a``), the BF16/FP16 ``D=128``, ``S=2`` CP2/CP4 routes
    run a generated kernel that shares this workspace layout; every other
    shape or target runs the portable helix kernel. Both paths produce the
    same outputs.
    """
    if enable_pdl is None:
        enable_pdl = device_support_pdl(partial_o.device)
    module = get_dcp_alltoall_module()
    if out is None:
        return module.alltoall(
            partial_o, softmax_stats, workspace, cp_rank, cp_size, enable_pdl
        )
    partial_o_out, softmax_stats_out = out
    module.alltoall_into(
        partial_o,
        softmax_stats,
        partial_o_out,
        softmax_stats_out,
        workspace,
        cp_rank,
        cp_size,
        enable_pdl,
    )
    return partial_o_out, softmax_stats_out


__all__ = [
    "decode_cp_a2a_workspace_size",
    "decode_cp_a2a_allocate_mnnvl_workspace",
    "decode_cp_a2a_init_workspace",
    "decode_cp_a2a_alltoall",
]
