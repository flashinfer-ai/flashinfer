"""Exercise the shared worker launcher with output larger than a pipe buffer."""

import sys

import pytest

from tests.autotuner.distributed_utils import run_rank_workers


_WORKER = """
import os, time
from pathlib import Path
rank = int(os.environ["RANK"])
root = Path(os.environ["CASE_ROOT"])
print("x" * (1024 * 1024), flush=True)
(root / str(rank)).touch()
deadline = time.monotonic() + 5
while not all((root / str(i)).exists() for i in range(2)):
    assert time.monotonic() < deadline, "peer blocked before barrier"
    time.sleep(0.01)
print("rendezvous OK", rank, flush=True)
"""


@pytest.mark.cpu_only
def test_rank_workers_can_write_before_peer_barrier(tmp_path):
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _WORKER]] * 2,
        timeout=120,
        CASE_ROOT=str(tmp_path),
    )
    for rank, output in enumerate(outputs):
        assert f"rendezvous OK {rank}" in output, diagnostic
