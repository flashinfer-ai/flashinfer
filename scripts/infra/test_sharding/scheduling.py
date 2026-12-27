from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from .models import Unit
from .workers import write_console


def _next_worker_unit(
    work_by_worker: list[list[Unit]],
    worker_index: int,
    can_run: Callable[[Unit], bool] = lambda unit: True,
) -> Unit | None:
    # The resource queue holds its condition while selecting and reserving work.
    donors = sorted(
        (
            (len(work), index, work)
            for index, work in enumerate(work_by_worker)
            if index != worker_index
        ),
        key=lambda item: (-item[0], item[1]),
    )
    for work in [work_by_worker[worker_index], *(work for _, _, work in donors)]:
        for position, unit in enumerate(work):
            if can_run(unit):
                return work.pop(position)
    return None


@dataclass
class ResourceQueue:
    """Dispatch queued units under categorical host/GPU isolation rules.

    Reservations cover setup through process cleanup. These rules prevent
    selected overlaps; they do not measure or enforce memory capacity.
    """

    devices: list[str | None]
    long_work_by_worker: list[list[Unit]]
    normal_work_by_worker: list[list[Unit]]
    gpu_exclusive_sources: frozenset[str] = frozenset()
    host_memory_heavy_sources: frozenset[str] = frozenset()
    stop: threading.Event = field(default_factory=threading.Event)
    condition: threading.Condition = field(default_factory=threading.Condition)
    active: dict[int, Unit] = field(default_factory=dict)
    draining: dict[str | None, Unit] = field(default_factory=dict)

    def request_stop(self) -> None:
        """Wake idle workers so shutdown does not depend on active work finishing."""
        with self.condition:
            self.stop.set()
            self.condition.notify_all()

    def _gpu_exclusive(self, unit: Unit) -> bool:
        return any(b.source_file in self.gpu_exclusive_sources for b in unit.batches)

    def _host_heavy(self, unit: Unit) -> bool:
        return any(
            b.source_file in self.host_memory_heavy_sources for b in unit.batches
        )

    def _take(self, worker: int) -> Unit | None:
        device = self.devices[worker]
        gpu_active = [
            unit for index, unit in self.active.items() if self.devices[index] == device
        ]
        host_busy = any(self._host_heavy(unit) for unit in self.active.values())
        self.draining = {
            gpu: unit
            for gpu, unit in self.draining.items()
            if not (host_busy and self._host_heavy(unit))
        }
        if any(self._gpu_exclusive(unit) for unit in gpu_active):
            return None

        def can_run(unit: Unit) -> bool:
            if host_busy and self._host_heavy(unit):
                return False
            if self._gpu_exclusive(unit):
                if not gpu_active:
                    return True
                # Drain one GPU for this file; other GPUs can still take light work.
                if unit not in self.draining.values():
                    self.draining.setdefault(device, unit)
                return False
            return device not in self.draining

        for queues in (self.long_work_by_worker, self.normal_work_by_worker):
            unit = _next_worker_unit(queues, worker, can_run)
            if unit is not None:
                self.active[worker] = unit
                self.draining = {
                    gpu: waiting
                    for gpu, waiting in self.draining.items()
                    if waiting.id != unit.id
                }
                self.condition.notify_all()
                return unit
        return None

    @contextmanager
    def reserve(self, worker: int) -> Iterator[Unit | None]:
        unit = None
        waited = 0.0
        with self.condition:
            while not self.stop.is_set():
                unit = self._take(worker)
                if unit is not None or not any(
                    self.long_work_by_worker + self.normal_work_by_worker
                ):
                    break
                started = time.monotonic()
                self.condition.wait()
                waited += time.monotonic() - started
        try:
            if waited >= 1:
                write_console(
                    f"RESOURCE WAIT worker={worker} device={self.devices[worker]} "
                    f"elapsed={waited:.3f}s"
                )
            yield unit
        finally:
            if unit is not None:
                with self.condition:
                    del self.active[worker]
                    self.condition.notify_all()


@dataclass
class GPUGroupQueue:
    """Reserve disjoint GPU subsets for complete distributed units.

    Explicit node-exclusive units are barriers. Oversized groups reserve an
    otherwise idle allocation so execute_batch can record unavailable coverage.
    Barriers are queued after packable groups, so they drain the allocation
    once instead of once per barrier. Reservations last until rank/process
    cleanup has finished.
    """

    devices: tuple[str, ...]
    pending: list[Unit]
    exclusive_sources: frozenset[str] = frozenset()
    host_heavy_sources: frozenset[str] = frozenset()
    stop: threading.Event = field(default_factory=threading.Event)
    condition: threading.Condition = field(default_factory=threading.Condition)
    active: dict[int, tuple[Unit, tuple[str, ...]]] = field(default_factory=dict)
    device_architectures: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        def rank(unit: Unit) -> int:
            if self._marked(unit, self.exclusive_sources):
                return 2
            count, eligible = self._placement(unit)
            return 1 if count > len(eligible) else 0

        # Stable: each class keeps the caller's longest-first order.
        self.pending.sort(key=rank)

    def request_stop(self) -> None:
        with self.condition:
            self.stop.set()
            self.condition.notify_all()

    def _marked(self, unit: Unit, sources: frozenset[str]) -> bool:
        return any(batch.source_file in sources for batch in unit.batches)

    def _placement(self, unit: Unit) -> tuple[int, tuple[str, ...]]:
        count = max(
            (
                batch.gpu_resources.count if batch.gpu_resources else 1
                for batch in unit.batches
            ),
            default=1,
        )
        # Batches in a unit share their resource declaration.
        resources = unit.batches[0].gpu_resources if unit.batches else None
        architecture = resources.architecture if resources else None
        eligible = (
            self.devices
            if architecture is None
            else tuple(
                device
                for device in self.devices
                if self.device_architectures.get(device) == architecture
            )
        )
        return count, eligible

    def _take(self, worker: int) -> tuple[Unit, tuple[str, ...]] | None:
        if any(
            self._marked(unit, self.exclusive_sources)
            for unit, _ in self.active.values()
        ):
            return None
        busy = {device for _, devices in self.active.values() for device in devices}
        host_busy = any(
            self._marked(unit, self.host_heavy_sources)
            for unit, _ in self.active.values()
        )
        for index, unit in enumerate(self.pending):
            exclusive = self._marked(unit, self.exclusive_sources)
            count, eligible = self._placement(unit)
            if exclusive or count > len(eligible):
                # Do not backfill beyond a whole-node barrier.
                if self.active:
                    return None
                # With no compatible subset, keep the serial placement so the
                # worker can report the existing resource or architecture skip.
                devices = (
                    eligible
                    + tuple(device for device in self.devices if device not in eligible)
                    if len(eligible) >= count
                    else self.devices
                )
            else:
                free = tuple(device for device in eligible if device not in busy)
                if count > len(free) or (
                    host_busy and self._marked(unit, self.host_heavy_sources)
                ):
                    continue
                devices = free[:count]
            self.pending.pop(index)
            reservation = (unit, devices)
            self.active[worker] = reservation
            return reservation
        return None

    @contextmanager
    def reserve(self, worker: int) -> Iterator[tuple[Unit, tuple[str, ...]] | None]:
        reservation = None
        with self.condition:
            while not self.stop.is_set() and self.pending:
                reservation = self._take(worker)
                if reservation is not None:
                    break
                self.condition.wait()
        try:
            yield reservation
        except BaseException:
            # Stop waiters before exceptional cleanup releases these devices.
            self.request_stop()
            raise
        finally:
            if reservation is not None:
                with self.condition:
                    del self.active[worker]
                    self.condition.notify_all()
