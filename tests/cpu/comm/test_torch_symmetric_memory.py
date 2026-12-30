# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Isolated process-group lifetime tests using real CPU stores, without CUDA."""

from datetime import timedelta
import importlib.util
from pathlib import Path
import tempfile

import pytest
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
import torch.multiprocessing as mp

pytestmark = pytest.mark.cpu_only


def _load_module(relative_path):
    # Avoid initializing FlashInfer's GPU backends in these CPU-only workers.
    path = Path(__file__).resolve().parents[3] / relative_path
    spec = importlib.util.spec_from_file_location("comm_lifetime_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_recreated_world(rank):
    helpers = _load_module("tests/comm/test_helpers/comm.py")
    store = dist.HashStore()
    group_names = []
    for _ in range(2):
        dist.init_process_group("gloo", store=store, rank=rank, world_size=1)
        group = dist.group.WORLD
        group_names.append(group.group_name)
        group_store = c10d._get_process_group_store(group)
        # Old rendezvous records must not satisfy reads in a recreated group.
        assert not group_store.check(["allocation-request"]), group_names
        group_store.set("allocation-request", b"old allocation handle")
        helpers.cleanup_torch_distributed()
    assert len(set(group_names)) == 2
    helpers.cleanup_torch_distributed()  # Also safe after teardown.


def _subgroup_only_worker(rank, store_directory):
    helpers = _load_module("tests/comm/test_helpers/comm.py")
    symmetric_memory = _load_module("flashinfer/comm/torch_symmetric_memory.py")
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
        helpers.cleanup_torch_distributed()
        assert c10d._world.group_count == count, (rank, count, c10d._world.group_count)


def test_recreated_world():
    mp.spawn(_check_recreated_world, nprocs=1, join=True)


def test_subgroup_only_allocations():
    # Isolate legacy symmetric-memory registrations, which have no unregister API.
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_subgroup_only_worker, args=(directory,), nprocs=2, join=True)
