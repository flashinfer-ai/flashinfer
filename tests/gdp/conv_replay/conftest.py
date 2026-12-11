# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0, str(HERE)
)  # tests/gdp/conv_replay/ (reference, fixtures, dispatch_registry)


def pytest_addoption(parser):
    """--full: upstream FlashInfer's tier option (scripts/infra/test_sharding/pytest_options.py registers it, with this
    guard, for the FlashInfer tree); registered here only if nothing registered it yet, so the tests run the same
    standalone and in the FlashInfer tree."""
    if getattr(parser, "_flashinfer_full_registered", False):
        return
    parser.getgroup("flashinfer").addoption(
        "--full",
        dest="full",
        action="store_true",
        default=False,
        help="run full parameter matrices instead of regular subsets",
    )
    parser._flashinfer_full_registered = True


def full_tier(config):
    """The full tier: --full."""
    return bool(config.getoption("--full", default=False))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "full: a case outside the default tier (a dispatch row, dtype or layout variant "
        "the default tier covers with a representative); runs with --full",
    )
    config.addinivalue_line(
        "markers", "slow: a large-memory or long case; runs with --full"
    )


def pytest_collection_modifyitems(config, items):
    """The default tier deselects the full and slow cases; --full runs every case."""
    if full_tier(config):
        return
    # Session-wide hook: only this directory's tests are deselected (other tests/gdp tests are untouched).
    keep, drop = [], []
    for item in items:
        mine = HERE in Path(str(item.fspath)).resolve().parents
        tier = item.get_closest_marker("full") or item.get_closest_marker("slow")
        (drop if mine and tier else keep).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(autouse=True)
def _host_threads():
    """Limit torch's intra-op threads during each of these tests (GDP_TESTS_THREADS, default 8) and restore the
    previous setting afterward, so other test directories in the same session keep theirs. The host-side work (input
    draws, the FP64 reference) gains little beyond a few threads, and torch's default of one thread per core
    oversubscribes the host when several test processes share it. Inter-op threads are not used here."""
    threads = int(os.environ.get("GDP_TESTS_THREADS", "8"))
    if threads < 1:
        raise ValueError(f"GDP_TESTS_THREADS must be >= 1, got {threads}")
    try:
        import torch
    except ImportError:  # collection without torch
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def _hist_layout_claim():
    """The op allows one history layout per process (gdp_conv_replay_kernels.op._claim_hist_layout); the suite runs both
    layouts, each on its own history buffers, so every test starts unclaimed."""
    try:
        from flashinfer.gdp_conv_replay_kernels import op
    except Exception:  # noqa: BLE001 (collection without the package's dependencies)
        yield
        return
    op._reset_hist_layout_claim()
    yield
    op._reset_hist_layout_claim()
