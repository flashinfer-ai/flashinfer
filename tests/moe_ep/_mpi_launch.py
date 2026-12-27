"""Launch helper shared by the multi-rank moe_ep tests."""

from __future__ import annotations

import os
import socket

from tests.comm.test_helpers.distributed import connect_tcp_store, start_tcp_store

_mpi_comm = None

# Set by Open MPI, MPICH/Hydra and PMIx launchers respectively.
_MPI_LAUNCH_VARS = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")


def adopt_mpi_launch() -> None:
    """Set rank metadata when MPI launched this process."""
    global _mpi_comm
    if "WORLD_SIZE" in os.environ or not any(
        var in os.environ for var in _MPI_LAUNCH_VARS
    ):
        return
    from mpi4py import MPI

    _mpi_comm = MPI.COMM_WORLD
    local_rank = _mpi_comm.Split_type(MPI.COMM_TYPE_SHARED).Get_rank()
    os.environ.update(
        RANK=str(_mpi_comm.Get_rank()),
        WORLD_SIZE=str(_mpi_comm.Get_size()),
        LOCAL_RANK=str(local_rank),
    )


def init_mpi_or_torchrun_process_group(*, backend, device_id, timeout):
    import torch.distributed as dist

    kwargs = {}
    if _mpi_comm is not None:
        rank = _mpi_comm.Get_rank()
        address = None
        store = None
        if rank == 0:
            host = socket.gethostname()
            store = start_tcp_store(host, timeout=timeout)
            address = (host, store.port)
        host, port = _mpi_comm.bcast(address, root=0)
        if store is None:
            store = connect_tcp_store(host, port, timeout=timeout)
        kwargs = {"store": store, "rank": rank, "world_size": _mpi_comm.Get_size()}
    dist.init_process_group(
        backend=backend, device_id=device_id, timeout=timeout, **kwargs
    )
