"""Exercise the real worker launcher with output larger than a pipe buffer."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def worker_module():
    path = Path(__file__).with_name("test_autotuner_distributed.py")
    spec = importlib.util.spec_from_file_location("cache_worker_output_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cache_workers_can_write_before_peer_barrier(
    tmp_path, monkeypatch, worker_module
):
    module = worker_module
    monkeypatch.setattr(
        module,
        "_FINAL_SELECTION_WORKER_SRC",
        """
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
print("cache agreement OK", rank, flush=True)
""",
    )
    module.test_cache_hit_disagreement_reprofiles_together(
        tmp_path, "final_rejected_no_borrow_and_retune", 2
    )
