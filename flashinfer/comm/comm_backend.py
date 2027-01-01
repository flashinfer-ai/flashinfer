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
"""Concrete ``CommBackend`` adapters.

``MPIBackend`` and ``TorchDistBackend`` are adapters that satisfy the
``CommBackend`` structural interface (see ``abstractions``) without inheritance,
so any object exposing the same methods (rank/size/allgather/bcast/barrier/
Split) is a valid backend. Nothing here depends on CUDA.
"""

from collections.abc import Sequence
from datetime import timedelta
import pickle
from typing import Any
import uuid


def lazy_import_mpi() -> Any:
    """Lazy import for mpi4py."""
    try:
        from mpi4py import MPI

        return MPI
    except ImportError as err:
        raise ImportError("mpi4py is not installed") from err  # type: ignore[no-redef]


class MpiComm:  # type: ignore[no-redef]
    _comm: Any = None
    _MPI: Any = None

    @classmethod
    def _get_mpi(cls):
        if cls._MPI is None:
            cls._MPI = lazy_import_mpi()
            cls._comm = cls._MPI.COMM_WORLD
        return cls._MPI

    @classmethod
    def set_mpi_comm(cls, new_comm: Any):
        cls._get_mpi()
        # Optional: add type checking here
        cls._comm = new_comm

    def __getattr__(self, name: str) -> Any:
        if self._comm is None:
            self._get_mpi()
        return getattr(self._comm, name)


class MPIBackend:
    """``CommBackend`` adapter over mpi4py."""

    def __init__(self):
        self._mpicomm = MpiComm()

    def Get_rank(self) -> int:
        return self._mpicomm.Get_rank()

    def Get_size(self) -> int:
        return self._mpicomm.Get_size()

    def allgather(self, data: Any) -> tuple[Any, ...]:
        return tuple(self._mpicomm.allgather(data))

    def bcast(self, data: Any, root: int) -> Any:
        return self._mpicomm.bcast(data, root)

    def barrier(self) -> None:
        self._mpicomm.Barrier()

    def Split(self, color: int, key: int) -> "MPIBackend":
        # Return the sub-group as a new adapter and leave self unchanged,
        # consistent with TorchDistBackend.Split.
        split = MPIBackend()
        split._mpicomm = self._mpicomm.Split(color, key)
        return split


def _split_partition(all_info: Sequence[tuple[int, int, int]]) -> list[list[int]]:
    """Full color partition for an MPI-style ``Split``.

    ``all_info`` is the allgathered ``(color, key, global_rank)`` ordered by the
    calling communicator's logical rank. Returns one rank-list per color (colors
    sorted ascending); within each color, ranks are ordered by
    ``(key, parent_rank)`` -- lower key first, ties broken by parent rank,
    matching ``MPI_Comm_split``. The result is independent of the calling
    rank: every rank must build the *same* partition, because
    ``torch.distributed.new_group`` names each sub-group by a global counter (not
    by its member ranks), so ranks that create only their own sub-group get
    colliding rendezvous keys and deadlock.
    """
    colors = sorted({c for c, _, _ in all_info})
    return [
        [
            r
            for _, _, r in sorted(
                (k, parent_rank, r)
                for parent_rank, (c, k, r) in enumerate(all_info)
                if c == col
            )
        ]
        for col in colors
    ]


def _get_default_store(c10d: Any) -> Any:
    if hasattr(c10d, "_get_default_store"):
        return c10d._get_default_store()
    default_pg = c10d._get_default_group()
    return c10d._world.pg_map[default_pg][1]


def _gloo_allgather(gloo_pg: Any, data: Any, group_size: int) -> tuple[Any, ...]:
    import torch

    payload = pickle.dumps(data)
    local_size = torch.tensor([len(payload)], dtype=torch.int64)
    size_tensors = [torch.empty(1, dtype=torch.int64) for _ in range(group_size)]
    gloo_pg.allgather([size_tensors], [local_size]).wait()
    sizes = [int(t.item()) for t in size_tensors]
    max_size = max(sizes, default=0)
    in_tensor = torch.zeros(max(max_size, 1), dtype=torch.uint8)
    if payload:
        in_tensor[: len(payload)].copy_(
            torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        )
    out_tensors = [
        torch.empty(max(max_size, 1), dtype=torch.uint8) for _ in range(group_size)
    ]
    gloo_pg.allgather([out_tensors], [in_tensor]).wait()
    return tuple(
        pickle.loads(bytes(t[:sz].tolist()))
        for t, sz in zip(out_tensors, sizes, strict=True)
    )


def _gloo_bcast(gloo_pg: Any, c10d: Any, data: Any, local_rank: int, root: int) -> Any:
    import torch

    payload = pickle.dumps(data) if local_rank == root else b""
    size_tensor = torch.tensor(
        [len(payload) if local_rank == root else 0], dtype=torch.int64
    )
    opts = c10d.BroadcastOptions()
    opts.rootRank = root
    opts.rootTensor = 0
    gloo_pg.broadcast([size_tensor], opts).wait()
    size = int(size_tensor.item())
    buf_tensor = (
        torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        if local_rank == root and size > 0
        else torch.empty(max(size, 1), dtype=torch.uint8)
    )
    if size > 0:
        gloo_pg.broadcast([buf_tensor], opts).wait()
    return pickle.loads(bytes(buf_tensor[:size].tolist()))


class TorchDistBackend:
    """``CommBackend`` adapter over torch.distributed."""

    _ordered_ranks: tuple[int, ...] | None = None
    _logical_rank: int | None = None
    _logical_to_pg: tuple[int, ...] | None = None
    _gloo_pg: Any = None

    def __init__(
        self,
        group: Any | None = None,
        *,
        _ordered_ranks: Sequence[int] | None = None,
        _gloo_pg: Any = None,
        _dist_mod: Any = None,
    ):
        """
        Initialize TorchDistBackend.

        Args:
            group: Optional process group. If None, uses the default process group.
        """
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed is not initialized. "
                "Please call torch.distributed.init_process_group() first."
            )
        self._group = group
        self._dist = _dist_mod if _dist_mod is not None else dist
        self._gloo_pg = _gloo_pg
        if _ordered_ranks is not None:
            ordered = tuple(_ordered_ranks)
            self._ordered_ranks = ordered
            global_rank = self._dist.get_rank(None)
            self._logical_rank = ordered.index(global_rank)
            if _gloo_pg is None and group is not None:
                pg_ranks = tuple(
                    self._dist.get_global_rank(group, i) for i in range(len(ordered))
                )
                if pg_ranks != ordered:
                    pg_index_by_global = {g: i for i, g in enumerate(pg_ranks)}
                    self._logical_to_pg = tuple(pg_index_by_global[g] for g in ordered)

    def Get_rank(self) -> int:
        if self._logical_rank is not None:
            return self._logical_rank
        return self._dist.get_rank(self._group)

    def Get_size(self) -> int:
        if self._gloo_pg is not None:
            return self._gloo_pg.size()
        return self._dist.get_world_size(self._group)

    def allgather(self, data: Any) -> tuple[Any, ...]:
        """All-gather arbitrary Python objects across all ranks."""
        if self._gloo_pg is not None:
            return _gloo_allgather(self._gloo_pg, data, self.Get_size())
        output_list = [None] * self.Get_size()
        self._dist.all_gather_object(output_list, data, group=self._group)  # pyright: ignore[reportUnknownMemberType]
        if self._logical_to_pg is not None:
            return tuple(output_list[i] for i in self._logical_to_pg)
        return tuple(output_list)

    def bcast(self, data: Any, root: int) -> Any:
        """Broadcast a Python object from root to all ranks.

        Args:
            data: object to broadcast (only used on the root rank).
            root: group-local rank of the sender (consistent with MPI).
        """
        if self._gloo_pg is not None:
            import torch.distributed.distributed_c10d as c10d

            return _gloo_bcast(self._gloo_pg, c10d, data, self.Get_rank(), root)
        object_list = [data]
        global_root = (
            self._ordered_ranks[root]
            if self._ordered_ranks is not None
            else (
                self._dist.get_global_rank(self._group, root)
                if self._group is not None
                else root
            )
        )
        self._dist.broadcast_object_list(
            object_list, src=global_root, group=self._group
        )
        return object_list[0]

    def barrier(self) -> None:
        if self._gloo_pg is not None:
            self._gloo_pg.barrier().wait()
            return
        self._dist.barrier(group=self._group)  # pyright: ignore[reportUnknownMemberType]

    def Split(self, color: int, key: int) -> "TorchDistBackend":
        """
        Split the communicator into sub-groups based on color.

        All processes with the same color will be in the same new group.
        The key determines the rank ordering within the new group.

        Strict subgroup splits (when ``self._group`` is a subset of ``WORLD``
        or already a Gloo sub-group) require PyTorch's Gloo backend
        (``torch.distributed.is_gloo_available()``) and establish a direct
        ``ProcessGroupGloo`` rendezvous over the default store.

        Args:
            color: Processes with the same color are placed in the same group
            key: Determines rank ordering within the new group (lower key = lower rank)

        Returns:
            New TorchDistBackend with the split process group
        """
        # Gather (color, key, global_rank) from every rank. For a subgroup,
        # Get_rank() is group-local while global-rank partitions require the
        # global rank.
        global_rank = (
            self._ordered_ranks[self.Get_rank()]
            if self._ordered_ranks is not None
            else (
                self._dist.get_global_rank(self._group, self.Get_rank())
                if self._group is not None
                else self.Get_rank()
            )
        )
        all_info = self.allgather((color, key, global_rank))
        partition = _split_partition(all_info)
        my_ranks = next(r for r in partition if global_rank in r)
        is_full_world = self._gloo_pg is None and (
            self._group is None or self.Get_size() == self._dist.get_world_size()
        )
        if is_full_world:
            # All WORLD ranks enter Split(), so create the full color partition
            # on every rank (see _split_partition) and let
            # new_subgroups_by_enumeration return this rank's sub-group.
            # PyTorch sorts ranks inside new_group, so _ordered_ranks preserves
            # the caller's logical key order in Get_rank/allgather/bcast.
            cur_group, _ = self._dist.new_subgroups_by_enumeration(partition)  # pyright: ignore
            self.barrier()
            return TorchDistBackend(
                group=cur_group,
                _ordered_ranks=my_ranks,
                _dist_mod=self._dist,
            )  # pyright: ignore

        # Strict subgroup: non-members do not enter Split().
        # Calling new_group(..., use_local_synchronization=True) has two pitfalls:
        # 1) When WORLD is NCCL with bound_device_id, new_group triggers an
        #    implicit ncclCommSplit across WORLD and hangs waiting for non-members.
        # 2) PyTorch names locally synced groups from len(_world.pg_names) /
        #    _world.group_count, which diverge across members with asymmetric
        #    prior Split() histories.
        # Instead, agree on a unique split token via the parent group and create
        # a direct Gloo subgroup keyed in exact logical key order.
        import torch.distributed as dist
        import torch.distributed.distributed_c10d as c10d

        is_gloo_avail = getattr(self._dist, "is_gloo_available", dist.is_gloo_available)
        if not is_gloo_avail():
            raise RuntimeError(
                "TorchDistBackend.Split() on a strict subgroup requires "
                "PyTorch's Gloo backend (torch.distributed.is_gloo_available() is False)."
            )

        split_token = self.bcast(
            uuid.uuid4().hex if self.Get_rank() == 0 else "", root=0
        )
        color_idx = partition.index(my_ranks)
        local_rank = my_ranks.index(global_rank)
        setup_error: str | None = None
        gloo_pg: Any = None
        try:
            store = c10d.PrefixStore(
                f"flashinfer_split_{split_token}_{color_idx}/",
                _get_default_store(c10d),
            )
            timeout = (
                c10d._get_default_timeout(c10d.Backend.GLOO)
                if hasattr(c10d, "_get_default_timeout")
                else timedelta(minutes=30)
            )
            gloo_pg = c10d.ProcessGroupGloo(
                store, local_rank, len(my_ranks), timeout=timeout
            )
            gloo_pg.barrier().wait()
        except Exception as exc:
            gloo_pg = None
            setup_error = (
                f"rank {global_rank} (color_idx={color_idx}): "
                f"{type(exc).__name__}: {exc}"
            )

        # Synchronize the parent group and propagate any setup failure before
        # returning (matching MPI_Comm_split) so peers cannot tear down while
        # sibling colors finish rendezvous and failures are reported together.
        setup_errors = self.allgather(setup_error)
        if any(err is not None for err in setup_errors):
            details = "; ".join(err for err in setup_errors if err is not None)
            raise RuntimeError(
                f"TorchDistBackend.Split() Gloo subgroup setup failed: {details}"
            )
        return TorchDistBackend(
            group=None,
            _ordered_ranks=my_ranks,
            _gloo_pg=gloo_pg,
            _dist_mod=self._dist,
        )  # pyright: ignore
