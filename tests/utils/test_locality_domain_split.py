"""Split allocations and the SM-to-die map of ``flashinfer.locality_domain``.

The release queue and the undo of a failed allocation run against a fake driver
(no GPU needed); the placement and the probe run on GPUs whose driver reports two
locality domains (SM107, and SM100 / SM103 parts such as B300).
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import warnings

import pytest
import torch

from tests.utils.test_helpers.locality import two_locality_domains


def _cuda(i: int) -> torch.device:
    # explicit descriptors: an integer device needs an accelerator backend
    return torch.device("cuda", i)


def _queued(locality, device_index=None) -> list:
    """The queued mappings (of one device, or of every device)."""
    return [
        p
        for i, q in locality._DEFERRED.items()
        if device_index is None or i == device_index
        for p in q
    ]


def _probe_runs() -> bool:
    """The probe's optional dependencies: the CuTe DSL (its kernel) and
    cuda-bindings (its stream handle)."""
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    try:
        bindings = importlib.util.find_spec("cuda.bindings.driver") is not None
    except ImportError:
        bindings = False
    return bindings and is_cute_dsl_available()


class _FakeDriver:
    """The driver calls of the split allocation and the release, recorded in
    ``calls``: ``(call, handle)`` for create, map and release, ``(call,
    address, size)`` for unmap and free, ``("reserve", size)``. A call whose
    record is in ``failing`` raises, as a driver error does. The address range
    reserved is ``va``; the handles created are 10, 11, ..."""

    _NAMES = {"cuMemUnmap": "unmap", "cuMemAddressFree": "free"}

    def __init__(self, va: int = 1 << 40):
        self.va, self.calls, self.failing, self.syncs = va, [], set(), []

    def _record(self, call: tuple) -> None:
        self.calls.append(call)
        if call in self.failing:
            raise RuntimeError(f"driver error in {call}")

    def out(self, name, ctype, *args):
        if name == "cuMemAddressReserve":
            self._record(("reserve", args[0]))
            return self.va
        assert name == "cuMemCreate"
        h = 10 + sum(c[0] == "create" for c in self.calls)
        self._record(("create", h))
        return h

    def call(self, name, *args):
        if name == "cuMemMap":
            self._record(("map", args[3]))
        elif name == "cuMemRelease":
            self._record(("release", args[0]))
        elif name in self._NAMES:
            self._record((self._NAMES[name], *args))
        else:
            assert name == "cuMemSetAccess"


@pytest.fixture
def fake_driver(monkeypatch):
    """``flashinfer.locality_domain`` on a :class:`_FakeDriver`, with empty
    release queues, no capture and device synchronizes recorded in ``syncs``."""
    from flashinfer import locality_domain as locality

    fake = _FakeDriver()
    monkeypatch.setattr(locality, "_driver", lambda: fake)
    monkeypatch.setattr(locality, "_DEFERRED", {})
    monkeypatch.setattr(locality, "_capturing", lambda device_index: False)
    monkeypatch.setattr(
        locality.torch.cuda,
        "synchronize",
        lambda device=None: fake.syncs.append(device),
    )
    return fake


def test_locality_domain_deferred_release(fake_driver):
    """A mapping's finalizer only queues it (no synchronize, no driver call: it
    may run while another stream captures); ``release_deferred`` releases the
    queue. One whose release fails keeps its remaining steps in the queue (with
    a warning, also when warnings are errors) and is retried; the others are
    released."""
    from flashinfer import locality_domain as locality

    calls, syncs = fake_driver.calls, fake_driver.syncs
    fake_driver.failing.add(("release", 11))
    locality._free(0, 100, 64, [10, 11])
    locality._free(0, 200, 64, [20])
    assert not calls and not syncs and [p.va for p in _queued(locality)] == [100, 200]
    with pytest.warns(UserWarning, match="kept for a retry"):
        locality.release_deferred()
    # the second released; the first unmapped, its handle 10 released, 11 and the
    # address range left
    assert ("free", 200, 64) in calls and ("free", 100, 64) not in calls
    assert [p.va for p in _queued(locality)] == [100]
    pending = _queued(locality)[0]
    assert not pending.ranges and pending.handles == [11] and pending.reserved
    # warnings as errors: the warning does not escape, the mapping stays queued
    calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        locality.release_deferred()
    assert calls == [("release", 11)] and [p.va for p in _queued(locality)] == [100]
    fake_driver.failing.clear()
    calls.clear()
    locality.release_deferred()
    assert calls == [("release", 11), ("free", 100, 64)] and not _queued(locality)


def test_locality_domain_queue_takes_no_lock(monkeypatch):
    """A finalizer can run on a thread in the middle of the queue's own
    operations (a garbage collection at any bytecode): a ``_free`` nested in
    ``_free`` or in ``release_deferred`` neither deadlocks nor is lost."""
    import threading

    from flashinfer import locality_domain as locality

    monkeypatch.setattr(locality, "_DEFERRED", {})
    init, nested = locality._Pending.__init__, []

    def init_collecting(self, *args, **kwargs):  # a collection inside _free
        init(self, *args, **kwargs)
        if not nested:
            nested.append(300)
            locality._free(1, 300, 64, [30])

    def capturing_collecting(device_index):  # one inside release_deferred
        if len(nested) == 1:
            nested.append(400)
            locality._free(2, 400, 64, [40])
        return True  # every mapping stays queued

    monkeypatch.setattr(locality._Pending, "__init__", init_collecting)
    monkeypatch.setattr(locality, "_capturing", capturing_collecting)

    def run():
        locality._free(0, 100, 64, [10])
        locality.release_deferred()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=30)
    assert not t.is_alive(), "deadlocked"
    assert sorted(p.va for p in _queued(locality)) == [100, 300, 400]


def test_locality_domain_release_per_device(fake_driver, monkeypatch):
    """``release_deferred(device)`` releases only that device's mappings
    (another device may be capturing); without a device, every device's. While
    one device's drain waits in its synchronize, the other device's mappings
    stay queued, where a drain of that device finds them."""
    from flashinfer import locality_domain as locality

    calls, syncs = fake_driver.calls, fake_driver.syncs
    seen_during_sync = []

    def synchronize(device=None):
        syncs.append(device)
        seen_during_sync.append([p.va for p in _queued(locality, 0)])

    monkeypatch.setattr(locality.torch.cuda, "synchronize", synchronize)
    locality._free(0, 100, 64, [10])
    locality._free(1, 200, 64, [20])
    locality.release_deferred(_cuda(1))
    assert syncs == [1]
    assert calls == [("unmap", 200, 64), ("release", 20), ("free", 200, 64)]
    assert seen_during_sync == [[100]]
    assert [p.va for p in _queued(locality)] == [100]
    locality.release_deferred()
    assert syncs == [1, 0] and not _queued(locality)


def test_split_empty_undo_failure_is_queued(fake_driver, monkeypatch):
    """A failed ``split_empty`` is undone in steps (no synchronize: nothing
    used the memory); a step whose driver call fails is queued with the ones
    after it, and ``release_deferred`` finishes them without repeating the
    done ones."""
    from flashinfer import locality_domain as locality

    g, va = 1 << 21, fake_driver.va
    calls = fake_driver.calls
    # mapping the second part fails, then a step of the undo
    fake_driver.failing |= {("map", 11), ("release", 10)}
    monkeypatch.setattr(locality, "_granularity", lambda device_index: g)
    assert locality.split_empty(g, g, _cuda(0)) is None
    made = [("reserve", 2 * g), ("create", 10), ("map", 10), ("create", 11)]
    assert calls == made + [("map", 11), ("unmap", va, g), ("release", 10)]
    (pending,) = _queued(locality, 0)
    assert not pending.ranges and pending.handles == [10, 11] and pending.reserved
    calls.clear()
    fake_driver.failing.clear()
    locality.release_deferred(_cuda(0))
    assert calls == [("release", 10), ("release", 11), ("free", va, 2 * g)]
    assert not fake_driver.syncs and not _queued(locality)


def test_sm_die_map_checks_capture_on_its_device(monkeypatch):
    """``sm_die_map(idx)`` does not probe while device idx's current stream
    captures (the probe synchronizes that device), whatever the current
    device; nothing is cached then, so a later call probes."""
    from flashinfer import locality_domain as locality

    idx = 3
    capturing, probed = [True], []
    table = locality.SmDieMap((0, 1), (1, 1), 1.0, 2.0)
    monkeypatch.setattr(locality, "_SM_DIE_MAPS", {})
    monkeypatch.setattr(locality, "_domain_count", lambda i: 2)
    monkeypatch.setattr(locality, "_capturing", lambda i: capturing[0] and i == idx)
    monkeypatch.setattr(locality, "_probe", lambda i: probed.append(i) or table)
    monkeypatch.setattr(
        locality.torch.cuda, "device", lambda i: contextlib.nullcontext()
    )
    assert locality.sm_die_map(_cuda(idx)) is None and not probed
    assert idx not in locality._SM_DIE_MAPS
    capturing[0] = False
    assert locality.sm_die_map(_cuda(idx)) is table and probed == [idx]
    # one domain: None, cached, no probe
    monkeypatch.setattr(locality, "_domain_count", lambda i: 1)
    assert locality.sm_die_map(_cuda(idx + 1)) is None and probed == [idx]
    assert locality._SM_DIE_MAPS[idx + 1] is None


def test_sm_die_map_retries_a_probe_that_cannot_run(monkeypatch):
    """A probe that raises (e.g. its memory cannot be allocated) is not cached:
    a later call probes again. A probe that runs but does not classify every SM
    is cached as None."""
    from flashinfer import locality_domain as locality

    table = locality.SmDieMap((0, 1), (1, 1), 1.0, 2.0)
    results = [RuntimeError("no memory for the probe's chains"), table]

    def probe(i):
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    released: list = []
    monkeypatch.setattr(locality, "_SM_DIE_MAPS", {})
    monkeypatch.setattr(locality, "_domain_count", lambda i: 2)
    monkeypatch.setattr(locality, "_capturing", lambda i: False)
    monkeypatch.setattr(locality, "_probe", probe)
    monkeypatch.setattr(locality, "release_deferred", released.append)
    monkeypatch.setattr(
        locality.torch.cuda, "device", lambda i: contextlib.nullcontext()
    )
    # the probe's memory is released after it, whether it ran or raised
    assert locality.sm_die_map(_cuda(0)) is None and 0 not in locality._SM_DIE_MAPS
    assert released == [0]
    assert locality.sm_die_map(_cuda(0)) is table and not results
    assert released == [0, 0]
    assert locality.sm_die_map(_cuda(0)) is table  # cached
    assert released == [0, 0]
    monkeypatch.setattr(locality, "_probe", lambda i: None)
    assert locality.sm_die_map(_cuda(1)) is None and locality._SM_DIE_MAPS[1] is None
    assert released == [0, 0, 1]


def test_sm_die_map_retries_a_failed_domain_query(monkeypatch):
    """A domain count that cannot be queried is not taken for one domain: the
    map is None for now and not cached, so a later call queries again."""
    from flashinfer import locality_domain as locality

    table = locality.SmDieMap((0, 1), (1, 1), 1.0, 2.0)
    counts = [None, 2]
    monkeypatch.setattr(locality, "_SM_DIE_MAPS", {})
    monkeypatch.setattr(locality, "_domain_count", lambda i: counts.pop(0))
    monkeypatch.setattr(locality, "_capturing", lambda i: False)
    monkeypatch.setattr(locality, "_probe", lambda i: table)
    monkeypatch.setattr(locality, "release_deferred", lambda device: None)
    monkeypatch.setattr(
        locality.torch.cuda, "device", lambda i: contextlib.nullcontext()
    )
    assert locality.sm_die_map(_cuda(0)) is None and 0 not in locality._SM_DIE_MAPS
    assert locality.sm_die_map(_cuda(0)) is table and not counts


def test_locality_domain_rejects_non_cuda_devices():
    """A device that is not CUDA is an error, not the CUDA device of its index;
    CUDA ordinals and descriptors name their device."""
    from flashinfer import locality_domain as locality

    assert locality._index(1) == 1
    assert locality._index("cuda:1") == 1
    assert locality._index(_cuda(1)) == 1
    for call in (
        lambda d: locality.split_empty(4096, 4096, d),
        locality.release_deferred,
        locality.sm_die_map,
    ):
        for device in ("cpu", "cpu:0", torch.device("cpu", 0)):
            with pytest.raises(locality.LocalityDomainError, match="CUDA device"):
                call(device)


def test_split_empty_without_the_driver_library(monkeypatch):
    """Without the CUDA driver library, ``split_empty`` gives None for a CUDA or
    the default device (the caller's ordinary path), ``pointer_domain`` -1 and
    the domain count None (unknown), not an OSError; a device that is not CUDA
    is still an error."""
    from flashinfer import locality_domain as locality

    def no_driver():
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(locality, "_driver", no_driver)
    assert locality.split_empty(64, 64, _cuda(0)) is None
    assert locality.split_empty(64, 64) is None
    for device in ("cpu", "cpu:0", torch.device("cpu", 0)):
        with pytest.raises(locality.LocalityDomainError, match="CUDA device"):
            locality.split_empty(64, 64, device)
    assert locality.pointer_domain(1 << 40) == -1
    assert locality._domain_count(0) is None


def test_split_empty_undoes_a_failed_tensor_creation(fake_driver, monkeypatch):
    """A failure to create the tensor over a mapped allocation undoes the
    allocation once, and gives None; no finalizer queues it again."""
    from flashinfer import locality_domain as locality

    g, va = 1 << 21, fake_driver.va

    def as_tensor(*args, **kwargs):
        raise RuntimeError("wrapping failed")

    monkeypatch.setattr(locality, "_granularity", lambda device_index: g)
    monkeypatch.setattr(
        locality, "pointer_domain", lambda ptr: 0 if ptr < va + g else 1
    )
    monkeypatch.setattr(locality.torch, "as_tensor", as_tensor)
    assert locality.split_empty(g, g, _cuda(0)) is None
    gc.collect()
    undone = [c for c in fake_driver.calls if c[0] not in ("reserve", "create", "map")]
    assert undone == [
        ("unmap", va, g),
        ("unmap", va + g, g),
        ("release", 10),
        ("release", 11),
        ("free", va, 2 * g),
    ]
    assert not _queued(locality)


def test_sm_die_map_encodings():
    """``die``, ``rank`` and ``mask`` of a map with an SM id no SM has."""
    from flashinfer.locality_domain import SM_ID_LIMIT, SmDieMap

    dies = (0, 1, 1, -1, 0, 1) + (0,) * 30 + (1,)
    m = SmDieMap(dies, (dies.count(0), dies.count(1)), 1.0, 2.0)
    assert [m.die(sm) for sm in (0, 2, 3, 36, 37, -1)] == [0, 1, -1, 1, -1, -1]
    assert [m.rank(sm) for sm in (0, 1, 2, 4, 5, 36)] == [0, 0, 1, 1, 2, 3]
    with pytest.raises(ValueError):
        m.rank(3)
    mask = m.mask()
    assert len(mask) == SM_ID_LIMIT // 32
    assert mask[0] == 0b100110 and mask[1] == 1 << 4 and not any(mask[2:])


@pytest.mark.skipif(
    not two_locality_domains(), reason="needs a GPU with two locality domains"
)
@pytest.mark.parametrize(
    "first,second", [(1, 0), (0, 5), (3 << 20, 1000), (12345, 1 << 22)]
)
def test_split_empty_placement(first, second):
    """``split_empty(first, second)``: the first and last byte of each part,
    both sides of the cut, are in their domain's memory; one contiguous tensor
    for any cut; once the tensor is gone its mapping is queued, and the drain
    releases it."""
    from flashinfer import locality_domain as ld

    idx = torch.cuda.current_device()
    t = ld.split_empty(first, second, idx)
    assert t is not None and t.dtype == torch.uint8 and t.numel() == first + second
    p = t.data_ptr()
    for off in (0, first - 1, first, first + second - 1):
        if 0 <= off < first + second:
            assert ld.pointer_domain(p + off) == (0 if off < first else 1), off
    t.fill_(7)
    assert int(t.sum()) == 7 * (first + second)
    assert ld.pointer_domain(torch.empty(1 << 20, device="cuda").data_ptr()) == -1
    queued = len(_queued(ld, idx))
    del t
    gc.collect()
    assert len(_queued(ld, idx)) == queued + 1
    ld.release_deferred(idx)
    assert not _queued(ld, idx)


@pytest.mark.skipif(
    not two_locality_domains(), reason="needs a GPU with two locality domains"
)
def test_locality_domain_needs_no_driver_bindings(monkeypatch):
    """The domain count, the split allocation, the pointer query and the
    release call the CUDA driver directly: they work where cuda-bindings cannot
    be imported, as where it predates the locality-domain enums."""
    import sys

    from flashinfer import locality_domain as ld

    for name in ("cuda.bindings", "cuda.bindings.driver"):
        monkeypatch.setitem(sys.modules, name, None)
    ld._driver.cache_clear()
    idx = torch.cuda.current_device()
    assert ld._domain_count(idx) == 2
    t = ld.split_empty(4096, 4096, idx)
    assert t is not None
    assert [ld.pointer_domain(t.data_ptr() + off) for off in (0, 8191)] == [0, 1]
    del t
    gc.collect()
    ld.release_deferred(idx)
    assert not _queued(ld, idx)


@pytest.mark.skipif(
    not two_locality_domains(), reason="needs a GPU with two locality domains"
)
@pytest.mark.skipif(not _probe_runs(), reason="needs the CuTe DSL and cuda-bindings")
def test_sm_die_map_probe():
    """The probe classifies every SM, both dies have SMs, the other die is
    slower, and the map is cached per device."""
    from flashinfer import locality_domain as ld

    idx = torch.cuda.current_device()
    m = ld.sm_die_map(idx)
    assert m is not None, (
        "the SM -> locality domain probe failed on a GPU with two domains"
    )
    sms = torch.cuda.get_device_properties(idx).multi_processor_count
    assert sum(m.counts) == sms and min(m.counts) > 0
    assert sum(d >= 0 for d in m.dies) == sms
    assert m.far_cycles > ld._PROBE_MIN_RATIO * m.near_cycles
    assert ld.sm_die_map(idx) is m
