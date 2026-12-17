from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.infra.test_sharding.models import Batch, Unit
from scripts.infra.test_sharding.scheduling import ResourceQueue, _next_worker_unit


def _queue_test_unit(identifier: str) -> Unit:
    return Unit(
        id=identifier,
        batches=(
            Batch(
                identifier, f"{identifier}.py", (f"{identifier}.py::test",), 1, 0, False
            ),
        ),
        estimated_ms=1,
        oversized=False,
    )


def test_worker_unit_selection_prefers_local_queue_before_stealing() -> None:
    work_by_worker = [[_queue_test_unit("donor")], [_queue_test_unit("local")]]
    assert _next_worker_unit(work_by_worker, 1).id == "local"
    assert _next_worker_unit(work_by_worker, 1).id == "donor"


def test_worker_unit_stealing_drains_queued_units_exactly_once() -> None:
    work_by_worker = [[] for _ in range(4)]
    expected = [f"unit-{index}" for index in range(40)]
    for index, identifier in enumerate(expected):
        work_by_worker[index % 2].append(_queue_test_unit(identifier))
    resources = ResourceQueue(
        devices=["4", "6", "4", "6"],
        long_work_by_worker=[[] for _ in range(4)],
        normal_work_by_worker=work_by_worker,
        gpu_exclusive_sources=frozenset(f"unit-{i}.py" for i in range(0, 40, 5)),
        host_memory_heavy_sources=frozenset(f"unit-{i}.py" for i in range(0, 40, 7)),
    )

    def drain(worker_index: int) -> list[str]:
        completed = []
        while True:
            with resources.reserve(worker_index) as unit:
                if unit is None:
                    return completed
                completed.append(unit.id)
                time.sleep(0.001)

    with ThreadPoolExecutor(max_workers=4) as executor:
        completed = [
            identifier
            for worker_units in executor.map(drain, range(4))
            for identifier in worker_units
        ]

    assert sorted(completed) == sorted(expected)
    assert not any(work_by_worker)
    assert not resources.active
    assert not resources.draining


def test_resource_reservation_releases_after_failure() -> None:
    resources = ResourceQueue(
        devices=["4"],
        long_work_by_worker=[[_queue_test_unit("heavy"), _queue_test_unit("next")]],
        normal_work_by_worker=[[]],
        gpu_exclusive_sources=frozenset({"heavy.py"}),
        host_memory_heavy_sources=frozenset({"heavy.py", "next.py"}),
    )
    with pytest.raises(RuntimeError), resources.reserve(0) as unit:
        assert unit.id == "heavy"
        raise RuntimeError("batch failed")
    assert not resources.active
    with resources.reserve(0) as unit:
        assert unit.id == "next"


def test_shutdown_wakes_worker_waiting_for_host_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resources = ResourceQueue(
        devices=["4", "6"],
        long_work_by_worker=[
            [_queue_test_unit("active")],
            [_queue_test_unit("blocked")],
        ],
        normal_work_by_worker=[[], []],
        host_memory_heavy_sources=frozenset({"active.py", "blocked.py"}),
    )
    waiting = threading.Event()
    original_wait = resources.condition.wait

    def wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(resources.condition, "wait", wait)

    def reserve_blocked():
        with resources.reserve(1) as unit:
            return unit

    # Release the reservation before executor shutdown if an assertion fails.
    with ThreadPoolExecutor(max_workers=1) as executor, resources.reserve(0):
        future = executor.submit(reserve_blocked)
        try:
            assert waiting.wait(5), "worker did not wait for host capacity"
        finally:
            resources.request_stop()
        # The active reservation is still held: only stop+notify can wake it.
        assert future.result(timeout=5) is None
        assert resources.long_work_by_worker[1][0].id == "blocked"


def test_gpu_wait_does_not_reserve_host_capacity() -> None:
    resources = ResourceQueue(
        devices=["4", "4", "6"],
        long_work_by_worker=[[], [], []],
        normal_work_by_worker=[
            [_queue_test_unit("light")],
            [_queue_test_unit("both")],
            [],
        ],
        gpu_exclusive_sources=frozenset({"both.py"}),
        host_memory_heavy_sources=frozenset({"both.py", "heavy.py"}),
    )
    with resources.reserve(0):
        with resources.condition:
            assert resources._take(1) is None
            resources.long_work_by_worker[2].append(_queue_test_unit("heavy"))
        with resources.reserve(2) as unit:
            assert unit.id == "heavy"
            with resources.condition:
                resources.normal_work_by_worker[1].append(
                    _queue_test_unit("next-light")
                )
            with resources.reserve(1) as light:
                assert light.id == "next-light"
    with resources.reserve(1) as unit:
        assert unit.id == "both"


def test_exclusive_file_drains_one_gpu_and_can_be_stolen() -> None:
    resources = ResourceQueue(
        devices=["4", "4", "6", "6"],
        long_work_by_worker=[[], [], [], []],
        normal_work_by_worker=[
            [_queue_test_unit("active")],
            [_queue_test_unit("exclusive"), _queue_test_unit("waiting")],
            [_queue_test_unit("other")],
            [],
        ],
        gpu_exclusive_sources=frozenset({"exclusive.py"}),
    )
    with resources.reserve(0), resources.reserve(2):
        with resources.condition:
            assert resources._take(1) is None
            assert set(resources.draining) == {"4"}
        with resources.reserve(3) as unit:
            assert unit.id == "waiting"
    # GPU 6 takes the exclusive file and clears GPU 4's drain request.
    with resources.reserve(2) as unit:
        assert unit.id == "exclusive"
        assert not resources.draining


def _gpu_group(identifier, count, architecture=None):
    from dataclasses import replace
    from scripts.infra.test_sharding.gpu_resources import GpuResources

    unit = _queue_test_unit(identifier)
    return replace(
        unit,
        batches=(
            replace(
                unit.batches[0],
                gpu_resources=GpuResources(count, architecture=architecture),
            ),
        ),
    )


def test_gpu_groups_reserve_disjoint_subsets_and_release_after_failure():
    from scripts.infra.test_sharding.scheduling import GPUGroupQueue

    queue = GPUGroupQueue(
        tuple("4567"), [_gpu_group("first", 2), _gpu_group("second", 2)]
    )
    with (
        pytest.raises(RuntimeError),
        queue.reserve(0) as (first, first_devices),
        queue.reserve(1) as (second, second_devices),
    ):
        assert first.id == "first" and second.id == "second"
        assert first_devices == ("4", "5")
        assert second_devices == ("6", "7")
        raise RuntimeError("rank group crashed")
    assert not queue.active


def test_gpu_groups_reserve_matching_architectures_concurrently():
    from scripts.infra.test_sharding.scheduling import GPUGroupQueue

    queue = GPUGroupQueue(
        tuple("4567"),
        [_gpu_group("sm107", 2, 107), _gpu_group("sm90", 2, 90)],
        device_architectures={"4": 90, "5": 107, "6": 90, "7": 107},
    )
    with (
        queue.reserve(0) as (first, first_devices),
        queue.reserve(1) as (
            second,
            second_devices,
        ),
    ):
        assert (first.id, first_devices) == ("sm107", ("5", "7"))
        assert (second.id, second_devices) == ("sm90", ("4", "6"))


@pytest.mark.parametrize("barrier", ["explicit", "oversized", "unknown-architecture"])
def test_gpu_group_barrier_waits_for_packable_groups_then_drains(barrier):
    from scripts.infra.test_sharding.scheduling import GPUGroupQueue

    queue = GPUGroupQueue(
        tuple("4567"),
        [
            _gpu_group("first", 2),
            _gpu_group(
                "barrier",
                8 if barrier == "oversized" else 2,
                107 if barrier == "unknown-architecture" else None,
            ),
            _gpu_group("last", 2),
        ],
        exclusive_sources=frozenset({"barrier.py"})
        if barrier == "explicit"
        else frozenset(),
    )
    assert [unit.id for unit in queue.pending] == ["first", "last", "barrier"]
    with queue.reserve(0), queue.reserve(1) as (unit, devices):
        assert (unit.id, devices) == ("last", ("6", "7"))
        with queue.condition:
            assert queue._take(2) is None
    with queue.reserve(1) as (unit, devices):
        assert unit.id == "barrier"
        assert devices == tuple("4567")
        with queue.condition:
            assert queue._take(0) is None


def test_gpu_group_queue_orders_unplaceable_then_explicit_barriers_last():
    from scripts.infra.test_sharding.scheduling import GPUGroupQueue

    queue = GPUGroupQueue(
        tuple("4567"),
        [
            _gpu_group("exclusive", 2),
            _gpu_group("oversized", 8),
            _gpu_group("long", 4),
            _gpu_group("sm107", 2, 107),
            _gpu_group("short", 2),
        ],
        exclusive_sources=frozenset({"exclusive.py"}),
        device_architectures={device: 90 for device in "4567"},
    )
    assert [unit.id for unit in queue.pending] == [
        "long",
        "short",
        "oversized",
        "sm107",
        "exclusive",
    ]


def test_gpu_group_queue_preserves_host_heavy_serialization():
    from scripts.infra.test_sharding.scheduling import GPUGroupQueue

    queue = GPUGroupQueue(
        tuple("4567"),
        [_gpu_group("first", 2), _gpu_group("heavy", 2), _gpu_group("light", 2)],
        host_heavy_sources=frozenset({"first.py", "heavy.py"}),
    )
    with queue.reserve(0), queue.reserve(1) as (unit, devices):
        assert unit.id == "light"
        assert devices == ("6", "7")
    with queue.reserve(0) as (unit, _):
        assert unit.id == "heavy"


@pytest.mark.parametrize("execution_error", [False, True])
def test_gpu_group_stop_wakes_waiters_before_device_reuse(execution_error):
    from scripts.infra.test_sharding.scheduling import GPUGroupQueue

    queue = GPUGroupQueue(
        tuple("45"), [_gpu_group("active", 2), _gpu_group("waiting", 2)]
    )
    waiting = threading.Event()
    original_wait = queue.condition.wait

    def wait(*args, **kwargs):
        waiting.set()
        return original_wait(*args, **kwargs)

    queue.condition.wait = wait

    def worker():
        with queue.reserve(1) as reservation:
            return reservation

    futures = []

    def execute():
        with queue.reserve(0):
            futures.append(executor.submit(worker))
            assert waiting.wait(5)
            if execution_error:
                raise OSError("cannot terminate test process group")
            queue.request_stop()

    with ThreadPoolExecutor(max_workers=1) as executor:
        if execution_error:
            with pytest.raises(OSError, match="cannot terminate"):
                execute()
        else:
            execute()
        assert futures[0].result(timeout=5) is None
    assert not queue.active
