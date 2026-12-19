"""Single-node test workers with private rendezvous and bounded cleanup."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import timedelta
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import tempfile
import time


@contextmanager
def file_rendezvous():
    # Keep the private directory alive until every rank has stopped.
    with tempfile.TemporaryDirectory(prefix="flashinfer-process-group-") as directory:
        yield (Path(directory) / "rendezvous").as_uri()


def start_tcp_store(host, *, timeout=timedelta(minutes=5)):
    """Bind a server immediately and keep it alive while peers connect."""
    import torch.distributed as dist

    return dist.TCPStore(
        host, 0, is_master=True, timeout=timeout, wait_for_workers=False
    )


def connect_tcp_store(host, port, *, timeout=timedelta(minutes=5)):
    import torch.distributed as dist

    return dist.TCPStore(host, port, timeout=timeout)


def connect_launcher_store(prefix):
    """Connect to the launcher-owned store under a test-specific prefix."""
    import torch.distributed as dist

    store = connect_tcp_store(
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]),
        timeout=timedelta(seconds=180),
    )
    return dist.PrefixStore(prefix, store)


def new_rank_tcp_store():
    """Share a fresh store with an already initialized process group."""
    import torch.distributed as dist

    addresses = [None]
    store = None
    if dist.get_rank() == 0:
        host = os.environ.get("MASTER_ADDR", "127.0.0.1")
        store = start_tcp_store(host)
        addresses[0] = (host, store.port)
    dist.broadcast_object_list(addresses, src=0)
    return store if store is not None else connect_tcp_store(*addresses[0])


def run_processes(target, arguments, *, timeout: float = 300) -> None:
    if timeout <= 0:
        raise ValueError("worker timeout must be positive")
    context = mp.get_context("spawn")
    processes = []
    deadline = time.monotonic() + timeout
    try:
        for rank, args in enumerate(arguments):
            process = context.Process(target=target, args=args, name=f"rank-{rank}")
            process.start()
            processes.append(process)
        pending = {process.sentinel: process for process in processes}
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"ranks did not finish within {timeout}s; possible distributed deadlock"
                )
            for sentinel in wait(pending, timeout=remaining):
                process = pending.pop(sentinel)
                process.join()
                if process.exitcode != 0:
                    raise AssertionError(
                        f"{process.name} failed with exit code {process.exitcode}"
                    )
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            process.close()


def gpu_cases(values, *, index=None, launcher="self"):
    """Declare each parameter's physical world size without duplicating case lists."""
    import pytest
    from _pytest.mark.structures import ParameterSet

    result = []
    for value in values:
        if isinstance(value, ParameterSet):
            arguments, marks, identifier = value.values, value.marks, value.id
            count = arguments[0 if index is None else index]
        else:
            arguments = (value,) if index is None else value
            marks, identifier = (), None
            count = value if index is None else value[index]
        resources = dict(count=count, launcher=launcher)
        if launcher != "self":
            resources["ranks"] = count
        result.append(
            pytest.param(
                *arguments,
                marks=[*marks, pytest.mark.gpu_resources(**resources)],
                id=identifier,
            )
        )
    return result
