"""Validated GPU and process requirements shared by collection and execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Any


RESOURCE_SKIP_PREFIX = "GPU resource requirement unmet: "


@dataclass(frozen=True)
class GpuResources:
    count: int
    launcher: str = "self"
    ranks: int | None = None
    architecture: int | None = None
    nodes: tuple[int, ...] = (1,)

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        if not nodes or any(type(value) is not int or value < 1 for value in nodes):
            raise ValueError("gpu_resources nodes must be positive node counts")
        object.__setattr__(self, "nodes", tuple(sorted(set(nodes))))
        if self.architecture is not None and (
            type(self.architecture) is not int or self.architecture < 10
        ):
            raise ValueError(
                "gpu_resources architecture must be a compute capability such as 90 or 107"
            )
        if type(self.count) is not int or self.count < 1:
            raise ValueError("gpu_resources count must be a positive integer")
        if any(self.count % value for value in self.nodes):
            raise ValueError("gpu_resources count must divide evenly across nodes")
        if self.launcher not in {"self", "torchrun", "mpi"}:
            raise ValueError("gpu_resources launcher must be self, torchrun, or mpi")
        if self.launcher == "self":
            if self.nodes != (1,):
                raise ValueError("self-managed groups support one node only")
            if self.ranks is not None:
                raise ValueError("self-managed gpu_resources must not specify ranks")
        elif type(self.ranks) is not int or self.ranks < 1:
            raise ValueError("external gpu_resources requires positive integer ranks")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> GpuResources | None:
        return None if value is None else cls(**value)

    @property
    def serial(self) -> bool:
        return self.count > 1 or self.launcher != "self"


def architecture_environment(architecture: int | None) -> dict[str, str]:
    if architecture is None:
        return {}
    return dict(
        CUTE_DSL_ARCH=f"sm_{architecture}a",
        FAIL_ON_DISTRIBUTED_SKIP="1",
        FLASHINFER_STRICT_MOE_EP_TESTS="1",
    )


def resources_for_item(item: Any) -> GpuResources | None:
    """Read one declaration consistently in native and direct pytest runs."""
    marker = item.get_closest_marker("gpu_resources")
    if marker is None:
        return None
    try:
        if marker.args:
            raise ValueError("gpu_resources accepts keyword arguments only")
        return GpuResources(**marker.kwargs)
    except (TypeError, ValueError) as error:
        import pytest

        raise pytest.UsageError(f"{item.nodeid}: {error}") from error


def matches_gpu_mode(item: Any, mode: str) -> bool:
    if mode == "all":
        return True
    resources = resources_for_item(item)
    distributed = resources is not None and resources.serial
    return distributed == (mode == "multi")


def launched_rank_count(launcher: str) -> int:
    """MPI and torchrun expose different launch-size variables."""
    names = (
        ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "WORLD_SIZE")
        if launcher == "mpi"
        else ("WORLD_SIZE",)
    )
    return next((int(os.environ[name]) for name in names if name in os.environ), 0)
