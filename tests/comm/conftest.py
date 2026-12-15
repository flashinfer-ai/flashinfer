# Copyright (c) 2024 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys

# Multiprocessing workers (spawn/forkserver) in this directory re-import their
# test module by dotted path (e.g. ``tests.comm.test_comm_backend``) to unpickle
# their target, which needs the repo root on ``sys.path``. This repo runs pytest
# with ``--import-mode=importlib`` (pytest.ini), which does not add it, and plain
# ``pytest`` (unlike ``python -m pytest``) doesn't put CWD there either -- so the
# workers fail with ``ModuleNotFoundError: No module named 'tests'``. Put the repo
# root on the parent's path here; spawn/forkserver capture the parent's sys.path
# and restore it in the child before unpickling.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch.distributed as dist

from tests.comm.test_helpers.ulysses import rendezvous_path


@pytest.fixture
def gloo_pg():
    """Single-rank gloo group: no GPU or NCCL needed."""
    with rendezvous_path() as rendezvous:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{rendezvous}",
            rank=0,
            world_size=1,
        )
        try:
            yield dist.group.WORLD
        finally:
            dist.destroy_process_group()


def pytest_sessionfinish(session, exitstatus):
    """Cleanup torch.distributed at the end of pytest session.

    This runs after all tests complete but before Python shutdown,
    avoiding the "destroy_process_group() was not called" warning.
    """
    if dist.is_initialized():
        dist.destroy_process_group()


"""
Shared test utilities for comm tests.
"""

import contextlib

import pynvml
import torch

from flashinfer.comm.mnnvl import MnnvlMemory

# What NVML raises on a host without an NVIDIA driver.
_NO_NVIDIA_DRIVER = (
    pynvml.NVMLError_LibraryNotFound,
    pynvml.NVMLError_DriverNotLoaded,
)


def init_nvml() -> None:
    """Initialize NVML for a test module, unless the host has no NVIDIA driver.

    pytest imports a module to collect its tests, and CI may collect on a
    host without a GPU (a plan job on a CPU node). There nvmlInit() raises
    and the whole module fails to collect; mnnvl_available() reports no MNNVL
    instead, which skips its tests.
    """
    with contextlib.suppress(*_NO_NVIDIA_DRIVER):
        pynvml.nvmlInit()


def mnnvl_available() -> bool:
    """Check if MNNVL memory is available (all NVLink links up).

    Handle exchange uses either FABRIC handles or POSIX fds over SCM_RIGHTS
    sockets, so no extra container capability (e.g. SYS_PTRACE) is required.
    """
    if not torch.cuda.is_available():
        return False
    try:
        return MnnvlMemory.supports_mnnvl()
    except _NO_NVIDIA_DRIVER:
        return False


def _default_dist_init_method() -> str:
    value = os.environ.get("MASTER_PORT", "29500")
    try:
        master_port = int(value)
    except ValueError as error:
        raise pytest.UsageError(
            f"MASTER_PORT must be an integer between 1 and 65534; got {value!r}"
        ) from error
    if not 1 <= master_port < 65535:
        raise pytest.UsageError(
            "MASTER_PORT must be between 1 and 65534 because tests/comm also "
            f"uses MASTER_PORT + 1; got {master_port}"
        )
    return f"tcp://localhost:{master_port + 1}"


def pytest_addoption(parser):
    parser.addoption("--num_nodes", type=int, default=1)
    parser.addoption("--node_id", type=int, default=0)
    parser.addoption(
        "--dist_init_method",
        type=str,
        default=None,
    )


def pytest_configure(config):
    if config.getoption("dist_init_method") is None:
        config.option.dist_init_method = _default_dist_init_method()


@pytest.fixture
def num_nodes(request):
    return request.config.getoption("--num_nodes")


@pytest.fixture
def node_id(request):
    return request.config.getoption("--node_id")


@pytest.fixture
def dist_init_method(request):
    return request.config.getoption("--dist_init_method")
