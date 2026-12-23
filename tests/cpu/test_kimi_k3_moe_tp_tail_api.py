# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Experimental tail entry points do not import the architecture backend."""

import os
import subprocess
import sys


def test_kimi_k3_moe_tp_tail_import_is_lazy():
    program = """
import importlib
import sys
api = importlib.import_module('flashinfer.kimi_k3_moe_tp_tail')
for name in api.__all__:
    assert getattr(api, name).is_experimental
assert not any(name.startswith('flashinfer.experimental.kimi_k3_moe_tp_tail') for name in sys.modules)
try:
    api.create_kimi_k3_moe_tp_tail_workspace(None, 8, 128, 128, enable_chunking=False, backend='invalid')
except ValueError:
    pass
else:
    raise AssertionError('invalid backend was accepted')
assert not any(name.startswith('flashinfer.experimental.kimi_k3_moe_tp_tail') for name in sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", program],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        check=True,
        timeout=120,
    )


def _backend_mismatch_worker(rank, address):
    import importlib
    from datetime import timedelta
    from types import SimpleNamespace
    import pytest
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=address,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        api = importlib.import_module("flashinfer.kimi_k3_moe_tp_tail")
        backend = "invalid" if rank == 0 else "sm12x"
        workspace = SimpleNamespace(group=dist.group.WORLD)
        for function, args, options in (
            (
                api.create_kimi_k3_moe_tp_tail_workspace,
                (dist.group.WORLD, 8, 128, 128),
                {},
            ),
            (api.prepare_kimi_k3_moe_tp_tail, (None,) * 5, {"workspace": workspace}),
            (api.kimi_k3_moe_tp_tail, (None,) * 5, {"workspace": workspace}),
        ):
            with pytest.raises(ValueError, match="validating backend"):
                function(*args, **options, backend=backend)
        assert not any(
            name.startswith("flashinfer.experimental.kimi_k3_moe_tp_tail")
            for name in sys.modules
        )
    finally:
        dist.destroy_process_group()


def test_kimi_k3_moe_tp_tail_backend_mismatch_is_collective(tmp_path):
    from tests.comm.test_helpers.distributed import run_processes

    address = "file://" + str(tmp_path / "group")
    run_processes(
        _backend_mismatch_worker, [(rank, address) for rank in range(2)], timeout=60
    )
