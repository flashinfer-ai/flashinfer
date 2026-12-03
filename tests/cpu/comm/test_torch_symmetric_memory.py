# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Isolated process-group lifetime tests using real CPU stores, without CUDA."""

from datetime import timedelta
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
import torch.multiprocessing as mp

pytestmark = pytest.mark.cpu_only


def _load_symmetric_memory():
    # Avoid initializing FlashInfer's GPU backends in these CPU-only workers.
    path = (
        Path(__file__).resolve().parents[3]
        / "flashinfer/comm/torch_symmetric_memory.py"
    )
    spec = importlib.util.spec_from_file_location("torch_symmetric_memory_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_recreated_world(explicit_world):
    symmetric_memory = _load_symmetric_memory()
    store = dist.HashStore()
    group_names = []
    for _ in range(2):
        dist.init_process_group("gloo", store=store, rank=0, world_size=1)
        group = dist.group.WORLD
        group_names.append(group.group_name)
        symmetric_memory._enable_symm_mem_for_group(group.group_name)
        group_store = c10d._get_process_group_store(group)
        # Old rendezvous records must not satisfy reads in a recreated group.
        assert not group_store.check(["allocation-request"]), group_names
        group_store.set("allocation-request", b"old allocation handle")
        if explicit_world:
            dist.destroy_process_group(group)
        else:
            dist.destroy_process_group()
    assert len(set(group_names)) == 2


def _check_subgroup_teardown():
    symmetric_memory = _load_symmetric_memory()
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    world = dist.group.WORLD
    symmetric_memory._enable_symm_mem_for_group(world.group_name)
    subgroup = dist.new_group([0], backend="gloo")
    count = c10d._world.group_count
    dist.destroy_process_group(subgroup)
    assert dist.group.WORLD is world
    assert c10d._world.group_count == count
    dist.barrier()
    dist.destroy_process_group()


def _subgroup_only_worker(rank, store_directory):
    symmetric_memory = _load_symmetric_memory()
    for generation in range(2):
        dist.init_process_group(
            "gloo",
            init_method=(Path(store_directory) / str(generation)).as_uri(),
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=15),
        )
        names = [None, None]
        dist.all_gather_object(names, dist.group.WORLD.group_name)
        assert names[0] == names[1], names
        subgroup = dist.new_group([0], backend="gloo")
        if rank == 0:
            symmetric_memory._enable_symm_mem_for_group(subgroup.group_name)
        # Rank 1 never allocates symmetric memory, but must retain the same
        # group counter as rank 0 when both tear down WORLD.
        dist.barrier()
        count = c10d._world.group_count
        dist.destroy_process_group(dist.group.WORLD)
        assert c10d._world.group_count == count, (rank, count, c10d._world.group_count)


@pytest.mark.parametrize(
    "case", ["implicit-world", "explicit-world", "subgroup", "subgroup-only"]
)
def test_process_group_lifetime(case):
    # Legacy symmetric-memory registration retains Python and C++ stores and
    # has no unregister API. A child also isolates the global teardown hook.
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    case = sys.argv[1]
    if case == "subgroup-only":
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_subgroup_only_worker, args=(directory,), nprocs=2, join=True)
    elif case == "subgroup":
        _check_subgroup_teardown()
    else:
        _check_recreated_world(explicit_world=case == "explicit-world")
