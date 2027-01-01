# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Shared device-test checks, independent of MegaMoE's arithmetic helpers."""


def fail_stop_distributed(error, world):
    """Let torchrun terminate peers before failed collective cleanup can hang."""
    import os
    import sys
    import traceback

    import pytest

    if (
        world <= 1
        or int(os.environ.get("WORLD_SIZE", "1")) <= 1
        or isinstance(error, (pytest.skip.Exception, pytest.xfail.Exception))
    ):
        return
    try:
        traceback.print_exception(
            type(error), error, error.__traceback__, file=sys.stderr
        )
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(1)


def require_cuda():
    import pytest
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("MegaMoE batch invariance requires SM100, SM103 or SM107")
    if (major, minor) == (10, 7):
        from flashinfer.cute_dsl.availability import is_cute_dsl_arch_supported

        if not is_cute_dsl_arch_supported(10, 7, native_only=True):
            pytest.skip("installed CuTe DSL cannot natively target SM107")


def assert_collectively(condition, device, context):
    """Fail every rank before the next fused collective can hang."""
    import torch
    import torch.distributed as dist

    ok = torch.tensor(int(bool(condition)), device=device, dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    assert ok.item(), context


def assert_bits(actual, expected, context):
    import torch

    assert_collectively(
        torch.equal(
            actual.contiguous().view(torch.int16),
            expected.contiguous().view(torch.int16),
        ),
        actual.device,
        context,
    )
