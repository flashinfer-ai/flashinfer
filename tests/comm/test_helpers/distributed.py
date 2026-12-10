"""Single-node test workers with private rendezvous and bounded cleanup."""

from __future__ import annotations

from contextlib import contextmanager
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import tempfile
import time


@contextmanager
def file_rendezvous():
    # Keep the private directory alive until every rank has stopped.
    with tempfile.TemporaryDirectory(prefix="flashinfer-process-group-") as directory:
        yield (Path(directory) / "rendezvous").as_uri()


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
