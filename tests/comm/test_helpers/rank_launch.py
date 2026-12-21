"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# A launcher for multi-rank comm tests that needs no GPU itself, so that its cleanup can be
# tested on a CPU-only host (tests/cpu/comm/test_allreduce_fusion_ws2_specialized_host.py).

import multiprocessing as mp
import socket
import time

import pytest


def get_open_port() -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    except OSError:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
            return s.getsockname()[1]


def launch_ranks(target, rank_args, world_size=2, timeout_s=600, name="rank"):
    """Run ``target(*rank_args(rank, port))`` on ``world_size`` spawned ranks, where
    ``port`` is a free port for the process group. Fails as soon as one rank fails, after
    terminating its peers (a rank that fails while its peer waits in a collective or a
    kernel must not hang the test), and fails when the ranks are not done within
    ``timeout_s`` (a hang)."""
    ctx = mp.get_context("spawn")
    port = get_open_port()
    procs = [
        ctx.Process(target=target, args=rank_args(rank, port), name=f"{name}{rank}")
        for rank in range(world_size)
    ]
    # Only started processes are terminated and joined (one that never started cannot be
    # joined); a start failure propagates after the ranks already started are stopped.
    started = []
    failure = None
    try:
        for proc in procs:
            proc.start()
            started.append(proc)
        deadline = time.monotonic() + timeout_s
        while failure is None:
            codes = [proc.exitcode for proc in procs]
            failed = [(rank, code) for rank, code in enumerate(codes) if code]
            if failed:
                failure = f"rank {failed[0][0]} failed (exit code {failed[0][1]})"
            elif all(code == 0 for code in codes):
                return
            elif time.monotonic() > deadline:
                running = [rank for rank, code in enumerate(codes) if code is None]
                failure = f"ranks {running} still running after {timeout_s} s (hang)"
            else:
                time.sleep(0.2)
    finally:
        for proc in started:
            if proc.is_alive():
                proc.terminate()
        for proc in started:
            proc.join(30)
            if proc.is_alive():
                proc.kill()
                proc.join(30)
    pytest.fail(failure)
