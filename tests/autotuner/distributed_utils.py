"""Subprocess launcher for distributed autotuner tests."""

import os
import subprocess
import time


def run_rank_workers(tmp_path, commands, *, timeout, cwd=None, **worker_env):
    """Run one command per rank and return its output and a combined diagnostic."""
    world_size = len(commands)
    paths = [tmp_path / f"rank-{rank}.log" for rank in range(world_size)]
    processes = []
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        for rank, (command, path) in enumerate(zip(commands, paths, strict=True)):
            env = dict(
                os.environ,
                **worker_env,
                RANK=str(rank),
                WORLD_SIZE=str(world_size),
                PYTHONUNBUFFERED="1",
            )
            # Every rank must be able to log while its peers enter collectives.
            # Reading one pipe at a time can block a peer before its barrier.
            with path.open("wb") as output:
                processes.append(
                    subprocess.Popen(
                        command,
                        cwd=cwd,
                        env=env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                )
        for process in processes:
            process.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
        for process in processes:
            process.wait()

    outputs = [path.read_text(errors="replace") for path in paths]
    diagnostic = "\n".join(
        f"rank {rank} (exit {process.returncode}):\n{output}"
        for rank, (process, output) in enumerate(zip(processes, outputs, strict=True))
    )
    assert not timed_out, (
        f"workers exceeded the shared {timeout}-second deadline\n{diagnostic}"
    )
    assert all(process.returncode == 0 for process in processes), diagnostic
    return outputs, diagnostic
