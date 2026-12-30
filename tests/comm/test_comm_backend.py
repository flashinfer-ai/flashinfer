# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the CommBackend adapters (MPIBackend, TorchDistBackend).

TorchDistBackend is exercised for real over the gloo backend across processes
(CPU only, no GPU). MPIBackend needs an MPI runtime for real use, so its adapter
logic is unit-tested against an injected fake mpi4py communicator.
"""

import importlib.util
import multiprocessing as mp
import os
import queue
import shutil
import signal
import tempfile
import time
from typing import Any

import pytest
import torch.distributed as dist

from flashinfer.comm.comm_backend import (
    MPIBackend,
    TorchDistBackend,
    _split_partition,  # pyright: ignore[reportPrivateUsage]
)

_TIMEOUT_S = 120.0
# Per-rank output kept in a failure message; enough for a gloo/c10d error plus
# the traceback that follows it, without burying the report.
_LOG_TAIL_LINES = 40


def _backend_checks(rank: int) -> dict[str, Any]:
    """Run every CommBackend method once and return the observed results.

    All ranks issue the same sequence of collectives, so the calls stay matched.
    The world size is read from the process group, not passed in.
    """
    b = TorchDistBackend()
    res: dict[str, Any] = {}
    res["rank"] = b.Get_rank()
    res["size"] = b.Get_size()

    gathered = b.allgather(rank)
    res["allgather"] = gathered
    res["allgather_type"] = type(gathered).__name__

    # Only the root supplies a value; every rank must receive it.
    res["bcast"] = b.bcast(12345 if rank == 0 else None, root=0)

    b.barrier()

    # Split by parity, ordered within each sub-group by key=rank.
    sub = b.Split(rank % 2, key=rank)
    res["sub_type"] = type(sub).__name__
    res["sub_rank"] = sub.Get_rank()
    res["sub_size"] = sub.Get_size()
    # Collectives must work on the sub-group, not just report the right shape.
    sub.barrier()
    res["sub_allgather"] = sub.allgather(rank)
    return res


def _dist_entry(
    rank: int, world_size: int, store_path: str, q: Any, log_dir: str
) -> None:
    # Give this worker its own stdout/stderr file, redirected at the *fd* level:
    # gloo and c10d log from C++ straight to fd 2, so a Python-level redirect
    # would miss exactly the messages worth having, and N workers sharing the
    # parent's stderr interleave into something unattributable. Per-rank files
    # are what let the parent report which rank died first, and why (#4193).
    fd = os.open(
        os.path.join(log_dir, f"rank{rank}.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    )
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    # Pin gloo to loopback; otherwise it may pick a real NIC and fail to connect
    # the full mesh between local processes.
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        q.put((rank, _backend_checks(rank)))
    finally:
        dist.destroy_process_group()


def _describe_exit(code: int | None) -> str:
    """Human-readable worker status, naming the signal when one killed it."""
    if code is None:
        return "STILL RUNNING (timed out)"
    if code == 0:
        return "exited 0"
    if code < 0:
        try:
            return f"KILLED by {signal.Signals(-code).name}"
        except ValueError:
            return f"KILLED by signal {-code}"
    return f"exited {code}"


def _worker_report(
    procs: list[Any],
    codes: list[int | None],
    log_dir: str,
    results: dict[int, dict[str, Any]],
) -> str:
    """Per-rank status and captured output, for the assertion messages.

    A worker that dies takes the interesting evidence with it: a signal kill
    prints no traceback at all, and the old "assert on the first bad exitcode"
    stopped before it ever looked at the later ranks. So report *every* rank --
    status, whether it produced a result, and its captured output -- rather than
    only the first one that tripped the assert.
    """
    lines: list[str] = []
    for rank, (p, code) in enumerate(zip(procs, codes, strict=True)):
        got = "result received" if rank in results else "NO RESULT"
        lines.append(f"  rank {rank} (pid {p.pid}): {_describe_exit(code)}, {got}")
        if code == 0 and rank in results:
            continue  # healthy rank, its output is noise
        try:
            with open(os.path.join(log_dir, f"rank{rank}.log")) as f:
                tail = f.read().strip().splitlines()[-_LOG_TAIL_LINES:]
        except OSError as err:  # pragma: no cover - only on a broken worker
            tail = [f"<could not read rank {rank} log: {err}>"]
        lines.extend(f"    | {line}" for line in tail or ["<no output>"])
    return "\n".join(lines)


def _run_dist(world_size: int) -> dict[int, dict[str, Any]]:
    # spawn (not fork/forkserver): starts fresh interpreters, so it stays safe
    # even if an MPI test in the same session has already called MPI_Init.
    ctx = mp.get_context("spawn")
    tmpdir = tempfile.mkdtemp(prefix="tdb_store_")
    store_path = os.path.join(tmpdir, "store")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_dist_entry, args=(r, world_size, store_path, q, tmpdir))
        for r in range(world_size)
    ]
    try:
        for p in procs:
            p.start()
        # Drain the queue *before* join: a worker blocks on exit until its queue
        # feeder thread has flushed, so join-then-read can deadlock. q.empty() is
        # also unreliable, hence counting results instead of polling it.
        results: dict[int, dict[str, Any]] = {}
        deadline = time.monotonic() + _TIMEOUT_S
        while len(results) < world_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                rank, res = q.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                # Nothing more is coming once every worker is gone; fall through
                # to the exitcode assert below, which gives the better message.
                if all(p.exitcode is not None for p in procs):
                    break
                continue
            results[rank] = res
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        # Snapshot the exit codes *before* cleaning up, so the report describes
        # how each worker actually ended rather than how we ended it.
        codes = [p.exitcode for p in procs]
        # A worker that lost a peer sits in a collective until gloo's own
        # timeout (30 min by default), which would turn a failure into a CI
        # hang. Bound it: past the deadline, the survivors get killed and are
        # reported as timed out.
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        # Build the report before asserting: the finally below deletes the
        # directory holding the per-rank logs.
        bad = [r for r, c in enumerate(codes) if c != 0]
        if bad or len(results) != world_size:
            report = _worker_report(procs, codes, tmpdir, results)
            assert not bad, f"workers {bad} did not exit cleanly:\n{report}"
            raise AssertionError(
                f"expected {world_size} results, got {sorted(results)}:\n{report}"
            )
        return results
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


_gloo_unavailable = not dist.is_available() or not dist.is_gloo_available()


@pytest.mark.skipif(_gloo_unavailable, reason="torch.distributed gloo backend required")
@pytest.mark.parametrize("world_size", [2, 4])
def test_torch_dist_backend_collectives(world_size: int) -> None:
    results = _run_dist(world_size)

    for rank in range(world_size):
        res = results[rank]
        assert res["rank"] == rank
        assert res["size"] == world_size

        # allgather returns a per-rank tuple, indexed by rank.
        assert res["allgather"] == tuple(range(world_size))
        assert res["allgather_type"] == "tuple"

        # every rank received the root's value.
        assert res["bcast"] == 12345

        # Split by parity: same-parity ranks form a sub-group, ordered by rank.
        peers = [r for r in range(world_size) if r % 2 == rank % 2]
        assert res["sub_type"] == "TorchDistBackend"
        assert res["sub_size"] == len(peers)
        assert res["sub_rank"] == peers.index(rank)
        # Collectives on the sub-group see only the same-parity ranks.
        assert res["sub_allgather"] == tuple(peers)


class _FakeGroup:
    def __init__(self, ranks: tuple[int, ...]) -> None:
        self.ranks = ranks


class _FakeDist:
    """Single-process stand-in for torch.distributed, driving one logical rank."""

    def __init__(
        self, rank: int, world_size: int, all_info: list[tuple[int, int, int]]
    ) -> None:
        self._rank = rank
        self._world = world_size
        self._all_info = all_info
        self.created: list[tuple[int, ...]] = []  # sub-groups created, in order
        self.barriers: list[Any] = []  # groups barriered on, in order

    def get_rank(self, group: Any = None) -> int:
        return self._rank if group is None else group.ranks.index(self._rank)

    def get_world_size(self, group: Any = None) -> int:
        return self._world if group is None else len(group.ranks)

    def all_gather_object(
        self, out_list: list[Any], data: Any, group: Any = None
    ) -> None:
        # Simulate the collective: every rank observes all ranks' contributions,
        # and its own slot must match what it put in.
        assert data == self._all_info[self._rank]
        for i, info in enumerate(self._all_info):
            out_list[i] = info

    def new_subgroups_by_enumeration(
        self, ranks_per_subgroup_list: list[list[int]]
    ) -> tuple[Any, list[Any]]:
        subs = [_FakeGroup(tuple(r)) for r in ranks_per_subgroup_list]
        self.created.extend(g.ranks for g in subs)
        cur = next((g for g in subs if self._rank in g.ranks), None)
        return cur, subs

    def barrier(self, group: Any = None) -> None:
        self.barriers.append(group)

    def new_group(self, ranks: list[int]) -> Any:
        # Unused by the fixed Split, but recorded so a regression to the buggy
        # "create only my own color" implementation is caught by the same
        # created-sequence assertion below.
        g = _FakeGroup(tuple(ranks))
        self.created.append(g.ranks)
        return g


def _drive_split(
    colors_keys: list[tuple[int, int]],
) -> list[tuple[_FakeDist, TorchDistBackend]]:
    """Run Split once per logical rank against a fake torch.distributed.

    Caller must stub ``dist.is_initialized`` -- the child TorchDistBackend that
    Split constructs goes through the real ``__init__`` guard.
    """
    world_size = len(colors_keys)
    all_info = [(c, k, r) for r, (c, k) in enumerate(colors_keys)]
    out: list[tuple[_FakeDist, TorchDistBackend]] = []
    for rank, (color, key) in enumerate(colors_keys):
        fake = _FakeDist(rank, world_size, all_info)
        b = object.__new__(TorchDistBackend)
        b._group = None  # pyright: ignore[reportPrivateUsage]
        b._dist = fake  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
        out.append((fake, b.Split(color, key)))
    return out


def test_torch_dist_backend_split_creates_every_subgroup_on_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 4 ranks, 2 colors, 2 ranks each
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    driven = _drive_split([(r % 2, r) for r in range(4)])

    # Full color partition, ranks ordered by (key, rank) within each color.
    expected = [(0, 2), (1, 3)]
    for rank, (fake, sub) in enumerate(driven):
        # Every rank creates the SAME sequence of sub-groups (all colors, in
        # order) -- the invariant new_group requires; "own color only" breaks it.
        assert fake.created == expected, f"rank {rank}: {fake.created}"
        # ...and gets back a backend scoped to its own color's sub-group.
        assert sub._group.ranks == expected[rank % 2]  # pyright: ignore[reportPrivateUsage, reportOptionalMemberAccess]
        # Split must synchronize on the *parent* group before returning, or a
        # rank can race ahead and tear down while a peer is still inside the
        # sub-group rendezvous (gloo then fails connectFullMesh -- see #4193).
        assert fake.barriers == [None], f"rank {rank}: {fake.barriers}"


def test_split_partition_covers_all_colors_ordered_by_key() -> None:
    # The rank-independent core of Split, tested directly (no dist needed).
    # allgathered (color, key, global_rank) from 4 ranks, 2 colors.
    all_info = [(0, 0, 0), (1, 1, 1), (0, 2, 2), (1, 3, 3)]
    # Full partition, colors ascending; within a color, ranks by (key, rank).
    assert _split_partition(all_info) == [[0, 2], [1, 3]]

    # Single color, keys reverse the natural order: lower key -> lower rank,
    # ties broken by global rank -- matching MPI_Comm_split.
    reversed_keys = [(0, 10, 0), (0, 5, 1), (0, 20, 2), (0, 0, 3)]
    assert _split_partition(reversed_keys) == [[3, 1, 0, 2]]


class _FakeMpiComm:
    """Records calls and returns canned values, standing in for mpi4py's comm."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def Get_rank(self) -> int:
        self.calls.append(("Get_rank",))
        return 3

    def Get_size(self) -> int:
        self.calls.append(("Get_size",))
        return 8

    def allgather(self, data: Any) -> list[Any]:
        self.calls.append(("allgather", data))
        return [data, data]  # a list -- the adapter must freeze it to a tuple

    def bcast(self, data: Any, root: int) -> Any:
        self.calls.append(("bcast", data, root))
        return data

    def Barrier(self) -> None:
        self.calls.append(("Barrier",))

    def Split(self, color: int, key: int) -> "_FakeMpiComm":
        self.calls.append(("Split", color, key))
        return _FakeMpiComm()


def _fake_backend() -> tuple[MPIBackend, _FakeMpiComm]:
    b = MPIBackend()  # MpiComm() is created but mpi4py is only imported on use
    fake = _FakeMpiComm()
    b._mpicomm = fake  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    return b, fake


def test_mpi_backend_rank_and_size_delegate() -> None:
    b, fake = _fake_backend()
    assert b.Get_rank() == 3
    assert b.Get_size() == 8
    assert ("Get_rank",) in fake.calls and ("Get_size",) in fake.calls


def test_mpi_backend_allgather_returns_tuple() -> None:
    b, fake = _fake_backend()
    result = b.allgather(7)
    assert result == (7, 7)
    assert isinstance(result, tuple)  # adapter freezes mpi4py's list
    assert ("allgather", 7) in fake.calls


def test_mpi_backend_bcast_forwards_data_and_root() -> None:
    b, fake = _fake_backend()
    assert b.bcast("payload", root=2) == "payload"
    assert ("bcast", "payload", 2) in fake.calls


def test_mpi_backend_barrier_calls_uppercase_Barrier() -> None:
    b, fake = _fake_backend()
    b.barrier()
    assert ("Barrier",) in fake.calls


def test_mpi_backend_split_returns_subgroup_without_mutating_self() -> None:
    b, fake = _fake_backend()
    b2 = b.Split(1, 5)
    assert ("Split", 1, 5) in fake.calls
    assert isinstance(b2, MPIBackend) and b2 is not b
    # self must be left unchanged (still delegating to the original comm),
    # mirroring TorchDistBackend.Split. A regression to "mutate self into the
    # sub-group" would route this call to the split child instead.
    fake.calls.clear()
    b.Get_rank()
    assert ("Get_rank",) in fake.calls


@pytest.mark.skipif(
    importlib.util.find_spec("mpi4py") is None, reason="mpi4py required"
)
def test_mpi_backend_real_collectives() -> None:
    """Real mpi4py collectives over COMM_WORLD.

    Runs at world_size 1 under plain pytest (real delegation + tuple wrapping)
    and at world_size N under ``mpirun -np N pytest <this file>``.
    """
    b = MPIBackend()
    world_size = b.Get_size()
    rank = b.Get_rank()
    assert 0 <= rank < world_size

    gathered = b.allgather(rank)
    assert isinstance(gathered, tuple)
    assert gathered == tuple(range(world_size))

    assert b.bcast(12345 if rank == 0 else None, root=0) == 12345

    b.barrier()

    # Split by parity, ordered within each sub-group by key=rank.
    sub = b.Split(rank % 2, key=rank)
    assert isinstance(sub, MPIBackend)
    peers = [r for r in range(world_size) if r % 2 == rank % 2]
    assert sub.Get_size() == len(peers)
    assert sub.Get_rank() == peers.index(rank)
    # Split must not mutate the parent communicator.
    assert b.Get_size() == world_size


def _nested_split_checks(rank: int) -> dict[str, Any]:
    """Split WORLD into two disjoint subgroups, then Split each subgroup again."""
    b = TorchDistBackend()
    # First split: ranks [0, 1] (color 0) and ranks [2, 3] (color 1).
    sub1 = b.Split(rank // 2, key=rank)
    # Second split keeping each subgroup intact with the SAME color=0 on both
    # parent subgroups: ranks [2, 3] must stay in [2, 3], not collide with [0, 1]
    # or fall back to WORLD (group=None).
    sub2_same = sub1.Split(0, key=sub1.Get_rank())
    sub2_same.barrier()
    # Third split subdividing each parent subgroup by local rank parity.
    sub2_div = sub1.Split(sub1.Get_rank() % 2, key=sub1.Get_rank())
    sub2_div.barrier()
    return {
        "sub1_peers": sub1.allgather(rank),
        "sub2_same_is_none": sub2_same._group is None,
        "sub2_same_size": sub2_same.Get_size(),
        "sub2_same_rank": sub2_same.Get_rank(),
        "sub2_same_peers": sub2_same.allgather(rank),
        "sub2_div_is_none": sub2_div._group is None,
        "sub2_div_size": sub2_div.Get_size(),
        "sub2_div_rank": sub2_div.Get_rank(),
        "sub2_div_peers": sub2_div.allgather(rank),
    }


def _nested_dist_entry(
    rank: int, world_size: int, store_path: str, q: Any, log_dir: str
) -> None:
    fd = os.open(
        os.path.join(log_dir, f"rank{rank}.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    )
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        q.put((rank, _nested_split_checks(rank)))
    finally:
        dist.destroy_process_group()


def _run_nested_dist(world_size: int) -> dict[int, dict[str, Any]]:
    ctx = mp.get_context("spawn")
    tmpdir = tempfile.mkdtemp(prefix="tdb_nested_")
    store_path = os.path.join(tmpdir, "store")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_nested_dist_entry, args=(r, world_size, store_path, q, tmpdir)
        )
        for r in range(world_size)
    ]
    try:
        for p in procs:
            p.start()
        results: dict[int, dict[str, Any]] = {}
        deadline = time.monotonic() + 30.0
        while len(results) < world_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                rank, res = q.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if all(p.exitcode is not None for p in procs):
                    break
                continue
            results[rank] = res
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        codes = [p.exitcode for p in procs]
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        bad = [r for r, c in enumerate(codes) if c != 0]
        if bad or len(results) != world_size:
            report = _worker_report(procs, codes, tmpdir, results)
            assert not bad, f"workers {bad} did not exit cleanly:\n{report}"
            raise AssertionError(
                f"expected {world_size} results, got {sorted(results)}:\n{report}"
            )
        return results
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.skipif(_gloo_unavailable, reason="torch.distributed gloo backend required")
def test_torch_dist_backend_nested_split_on_disjoint_subgroups() -> None:
    results = _run_nested_dist(4)
    for rank in range(4):
        res = results[rank]
        expected_parent = (0, 1) if rank < 2 else (2, 3)
        assert res["sub1_peers"] == expected_parent
        assert not res["sub2_same_is_none"]
        assert res["sub2_same_size"] == 2
        assert res["sub2_same_rank"] == expected_parent.index(rank)
        assert res["sub2_same_peers"] == expected_parent
        assert not res["sub2_div_is_none"]
        assert res["sub2_div_size"] == 1
        assert res["sub2_div_rank"] == 0
        assert res["sub2_div_peers"] == (rank,)
