"""Managed-store operations under cross-process interleavings.

Processes share the managed v2 store, and each keeps its own lookup memos.
Most autotuner tests model another process sequentially (reset or recreate
the tuner, then read), and the gloo tests model one tuning group, so another
process acting between one process's read and its write is rarely exercised.

Here each process is a thread with its own ``ManagedAutotuneCache``, so it
has its own memos and its own lock file descriptions. ``Interleaver`` runs
one thread at a time and switches only around a step on a shared file:

- before ``open``, ``os.open``, ``os.stat``, ``os.replace``, ``os.rename``,
  ``os.link``, ``os.unlink`` or ``os.remove`` of an entry file, which every
  pathlib and ``os.path`` spelling of these goes through;
- after an entry file is opened for writing, before anything is written;
- before ``flock`` of an entry's lock file, or of the cache file's. A thread
  waiting for a held lock does not run. Its first attempt fails, so the store's waiting path runs.

Every schedule of a scenario is run, and each must be linearizable: some
order of the operations that keeps each process's program order, and the
real-time order of operations that did not overlap, gives the reads that
were seen and the record left on disk. An operation counts from its first
step on a shared file, before which it cannot take effect. So the last
published winner stays
unless a retirement that may remove it overlaps or follows it, and a record
that no operation may remove never disappears, even for a moment. A schedule
also fails if it leaves a temporary file, if the store logs a warning, or if
an operation takes no step the Interleaver sees. Lookups through memos may
be stale by design and are not checked.

The v1 cache file (``load_configs``/``save_configs``) is checked the same
way, with one AutoTuner per process. ``save_configs`` holds the lock of the
file's lock file from its read to its replace, so no save may be lost.

To check a new operation, give it a serial meaning like the operation classes
below and add it to a scenario.
"""

import builtins
import contextlib
import errno
import functools
import io
import itertools
import json
import os
import pathlib
import shutil
import tempfile
import threading
from typing import NamedTuple

import pytest
import torch

import flashinfer.autotune_cache as store_module
from flashinfer.autotune_cache import ManagedAutotuneCache, autotune_v2
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig

fcntl = pytest.importorskip("fcntl")

pytestmark = pytest.mark.cpu_only

KEY = "('op', 'Runner', ((1,),), ())"
OP = "test::store_interleavings"
LISTED, ALLOWED = 1, 2  # the tactics blocklist lists tactic 1
ANY = object()  # a result that is not checked
MAX_SCHEDULES = 5_000
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_APPEND


class Runner(TunableRunner):
    def __init__(self, instance=0):
        # Instances that differ here share a file key but not a cache key.
        self.instance = instance

    def get_valid_tactics(self, inputs, profile):
        return [0, LISTED, ALLOWED]

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return inputs[0]


RUNNER = Runner()
INPUTS = [torch.zeros(4, 8)]
SHAPES = (tuple(INPUTS[0].shape),)


class Op:
    """An operation. ``apply`` gives its serial meaning: the record (its
    tactic, or None) after it, and the result it must return. An operation
    with state of its own overrides ``outcomes`` instead, which also takes
    and returns its process's ``local`` state, and may take effect in more
    than one ``part``."""

    visible = True  # takes a step the Interleaver sees
    parts = 1

    def outcomes(self, record, local, part):
        after, expected = self.apply(record)
        return [(after, local, expected)]


class Publish(Op):
    def __init__(self, tactic):
        self.tactic = tactic

    def __repr__(self):
        return f"publish({self.tactic})"

    def __call__(self, actor):
        actor.store.publish(actor.key, "Runner", self.tactic)

    def apply(self, record):
        return self.tactic, ANY


class Retire(Op):
    """``discard(keep=...)`` that keeps a record whose tactic is in *kept*."""

    def __init__(self, *kept):
        self.kept = frozenset(kept)

    def __repr__(self):
        return f"retire(keep={sorted(self.kept)})"

    def __call__(self, actor):
        actor.store.discard(actor.key, keep=lambda record: record.tactic in self.kept)

    def apply(self, record):
        return (record if record in self.kept else None), ANY


class Drop(Op):
    """``discard()`` without a check."""

    def __repr__(self):
        return "drop()"

    def __call__(self, actor):
        actor.store.discard(actor.key)

    def apply(self, record):
        return None, ANY


class Read(Op):
    """What this process loads right now, without its memos."""

    def __repr__(self):
        return "read()"

    def __call__(self, actor):
        actor.store.clear_memo()
        entry = actor.store.lookup(actor.key)
        return None if entry is None else entry.tactic

    def apply(self, record):
        return record, record


class Lookup(Op):
    """A lookup through this process's memos, which may be stale."""

    visible = False  # a remembered answer touches no file

    def __repr__(self):
        return "lookup()"

    def __call__(self, actor):
        actor.store.lookup(actor.key)

    def apply(self, record):
        return record, ANY


class TunerRetire(Op):
    """``AutoTuner._discard_profile_cache``, which keeps a listed record."""

    def __init__(self, blocklist):
        self.kept = {LISTED} if blocklist else set()

    def __repr__(self):
        return "tuner retire"

    def __call__(self, actor):
        actor.tuner._discard_profile_cache(OP, [RUNNER], SHAPES, TuningConfig(), INPUTS)

    def apply(self, record):
        return (record if record in self.kept else None), ANY


class Actor:
    """One process: runs *ops* in order on its own store."""

    def __init__(self, name, ops, store=None, key=KEY, setup=None):
        self.name, self.ops, self.store, self.key = name, ops, store, key
        self.setup = setup  # runs on the actor's thread before its first step
        self.tuner = None
        self.history = []  # (index, op, start, end, result)
        self.local = None  # its own state at the start, for the serial meaning
        self.unseen = []  # operations that took no step the Interleaver saw
        self.steps = 0  # steps taken by the running operation
        self.waited = False  # its first attempt at a held lock failed
        self.first = None  # the tick of the running operation's first step
        self.step = self.lock = self.run = None
        self.go = threading.Semaphore(0)  # released when this actor may step
        self.done = False
        self.error = None


class _Run:
    """What one run shares with its actor threads."""

    def __init__(self):
        self.settled = threading.Semaphore(0)  # an actor paused or ended
        self.stopped = False


class _Abort(BaseException):
    """Unwinds an actor whose schedule cannot go on."""


class _Log:
    """The store's logger, also recording what it warns about."""

    def __init__(self, logger):
        self._logger = logger
        self.warnings = []

    def warning(self, msg, *args, **kwargs):
        self.warnings.append(msg % args if args else msg)
        self._logger.warning(msg, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._logger, name)


def _fd_path(fd):
    fd = fd if isinstance(fd, int) else fd.fileno()
    if os.path.isdir("/proc/self/fd"):
        return os.readlink(f"/proc/self/fd/{fd}")
    return fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0").decode()


class Interleaver:
    """Run actors one at a time, switching only around a shared step.

    Where more than one actor can take its next step, ``choices`` gives the
    index of the one that does; past the end of ``choices`` the first does.
    ``decisions`` records ``(choice, options)`` at each such point, and
    ``trace`` each step taken.
    """

    def __init__(self, monkeypatch):
        self.entries_dir = None
        self._actors = {}  # thread ident -> Actor
        self._inside = threading.local()
        self._real_flock = fcntl.flock
        self._real_open = os.open
        self._log = _Log(store_module.logger)
        monkeypatch.setattr(store_module, "logger", self._log)

        def before(step, real, count):
            def watched(*args, **kwargs):
                if self._watching() and any(map(self._shared, args[:count])):
                    self._pause(step)
                return self._call(real, *args, **kwargs)

            return watched

        def opener(real, writes):
            def watched(file, *args, **kwargs):
                shared = self._watching() and self._shared(file)
                if shared:
                    self._pause("open")
                opened = self._call(real, file, *args, **kwargs)
                if shared and writes(args, kwargs):
                    self._pause("write")  # open for writing, nothing written yet
                return opened

            return watched

        def file_writes(args, kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            return any(c in mode for c in "wax+")

        def fd_writes(args, kwargs):
            return (args[0] if args else kwargs["flags"]) & WRITE_FLAGS

        for name, count in [
            ("stat", 1),
            ("replace", 2),
            ("rename", 2),
            ("link", 2),
            ("unlink", 1),
            ("remove", 1),
        ]:
            monkeypatch.setattr(os, name, before(name, getattr(os, name), count))
        file_open = opener(builtins.open, file_writes)
        monkeypatch.setattr(builtins, "open", file_open)
        monkeypatch.setattr(io, "open", file_open)
        monkeypatch.setattr(os, "open", opener(os.open, fd_writes))
        monkeypatch.setattr(fcntl, "flock", self._flock)

    @property
    def warnings(self):
        return self._log.warnings

    def _watching(self):
        return threading.get_ident() in self._actors and not getattr(
            self._inside, "on", False
        )

    def _call(self, real, *args, **kwargs):
        outer = getattr(self._inside, "on", False)
        self._inside.on = True
        try:
            return real(*args, **kwargs)
        finally:
            self._inside.on = outer

    def _shared(self, path):
        try:
            path = pathlib.Path(os.fspath(path))
        except TypeError:
            return False
        return (
            path.parent == self.entries_dir
            and not path.name.startswith(".")
            and path.suffix != ".lock"
        )

    def _lock_of(self, fd):
        try:
            path = pathlib.Path(_fd_path(fd))
        except (OSError, ValueError, AttributeError):
            return None
        dirs = self.entries_dir, self.entries_dir.parent / "locks"
        return path if path.suffix == ".lock" and path.parent in dirs else None

    def _flock(self, fd, operation):
        mode = operation & (fcntl.LOCK_SH | fcntl.LOCK_EX)
        lock = self._lock_of(fd) if mode and self._watching() else None
        if lock is None:
            return self._real_flock(fd, operation)
        actor = self._actors[threading.get_ident()]
        if (
            operation & fcntl.LOCK_NB
            and not actor.waited
            and not self._free(lock, mode)
        ):
            actor.waited = True  # the store sees the lock held once
            raise BlockingIOError(errno.EWOULDBLOCK, os.strerror(errno.EWOULDBLOCK))
        actor.waited = False
        while True:
            self._pause("lock", (lock, mode))
            try:
                return self._real_flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                pass

    def _free(self, lock, mode):
        fd = self._real_open(lock, os.O_RDWR)
        try:
            self._real_flock(fd, mode | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)  # also releases the probe's own lock

    def _pause(self, step, lock=None):
        actor = self._actors[threading.get_ident()]
        actor.step, actor.lock = step, lock
        actor.steps += 1
        actor.run.settled.release()
        actor.go.acquire()
        if actor.run.stopped:
            raise _Abort
        if actor.first is None and step != "start":
            actor.first = self.tick  # the tick this step runs in

    def run(self, actors, choices=()):
        """Run *actors* to the end under *choices*."""
        self.choices, self.decisions, self.trace = list(choices), [], []
        self.tick, self._all, self._run = 0, actors, _Run()
        self.warnings.clear()
        for actor in actors:
            actor.run = self._run
        threads = [
            threading.Thread(target=self._main, args=(actor,), daemon=True)
            for actor in actors
        ]
        for thread in threads:
            thread.start()
        try:
            for _ in actors:
                self._wait()  # each actor reaches its first step or ends
            self._schedule()
        finally:
            self._run.stopped = True
            for actor in actors:
                if not actor.done:
                    actor.go.release()  # unwinds a paused actor
            for thread in threads:
                thread.join(10)

    def _main(self, actor):
        me = threading.get_ident()
        try:
            with contextlib.ExitStack() as stack:
                if actor.setup is not None:
                    actor.setup(actor, stack)
                self._actors[me] = actor
                try:
                    self._pause("start")
                    for index, op in enumerate(actor.ops):
                        called, actor.first = self.tick, None
                        actor.steps, actor.waited = 0, False
                        result = op(actor)
                        start = called if actor.first is None else actor.first
                        actor.history.append((index, op, start, self.tick, result))
                        if op.visible and not actor.steps:
                            actor.unseen.append(op)
                finally:
                    del self._actors[me]
        except _Abort:
            pass
        except BaseException as e:  # reported with the schedule
            actor.error = e
        finally:
            actor.done = True
            actor.run.settled.release()

    def _wait(self):
        settled = self._run.settled.acquire(timeout=30)
        assert settled, f"stuck outside the schedule: {self._where()}"

    def _where(self):
        live = ", ".join(f"{a.name} at {a.step}" for a in self._all if not a.done)
        return f"{live} after {' '.join(self.trace)} (choices {self.choices})"

    def _schedule(self):
        while True:
            live = [a for a in self._all if not a.done]
            if not live:
                return
            starting = [a for a in live if a.step == "start"]
            if starting:  # nothing shared happens before an actor's first step
                actor = starting[0]
            else:
                ready = [a for a in live if a.lock is None or self._free(*a.lock)]
                assert ready, f"deadlock: {self._where()}"
                choice = 0
                if len(ready) > 1:
                    made = len(self.decisions)
                    choice = self.choices[made] if made < len(self.choices) else 0
                    self.decisions.append((choice, len(ready)))
                actor = ready[choice]
                self.tick += 1
                self.trace.append(f"{actor.name}:{actor.step}")
            actor.go.release()
            self._wait()


def linearizable(initial, actors, final):
    """Whether some order of the actors' operations that keeps each actor's
    program order, and the real-time order of operations that did not
    overlap, gives every checked result and leaves *final*. The parts of an
    operation take effect in order, within its interval."""
    steps = [
        (me, index, part, op, start, end, result)
        for me, actor in enumerate(actors)
        for index, op, start, end, result in actor.history
        for part in range(op.parts)
    ]

    def before(x, y):
        return (x[0] == y[0] and x[1:3] < y[1:3]) or x[5] < y[4]

    preceding = [
        frozenset(j for j, y in enumerate(steps) if before(y, x)) for x in steps
    ]

    @functools.lru_cache(maxsize=None)
    def search(done, record, local):
        if len(done) == len(steps):
            return record == final
        for i, (me, _, part, op, _, _, result) in enumerate(steps):
            if i in done or not preceding[i] <= done:
                continue
            for after, mine, expected in op.outcomes(record, local[me], part):
                if expected is not ANY and result != expected:
                    continue
                if search(done | {i}, after, (*local[:me], mine, *local[me + 1 :])):
                    return True
        return False

    return search(frozenset(), initial, tuple(actor.local for actor in actors))


STORE_LAYOUT = ("manifest.json", "entries", "locks")


def _on_disk(entry):
    """The record at *entry*, and any other file beside it or the manifest."""
    try:
        with open(entry, encoding="utf-8") as f:
            record = json.load(f)["tactic"]
    except FileNotFoundError:
        record = None
    entries, env = entry.parent, entry.parent.parent
    others = os.listdir(entries) if entries.is_dir() else []
    others = [name for name in others if name != entry.name]
    if env.is_dir():
        others += [name for name in os.listdir(env) if name not in STORE_LAYOUT]
    return record, sorted(others)


def explore(tmp_path, interleaver, make, initial):
    """Run every schedule of the actors that *make* builds on a fresh root.

    Returns the number of schedules and what each broken schedule broke.
    """
    pending, count, broken = [((), ())], 0, []
    while pending:
        choices, options = pending.pop()
        root = pathlib.Path(tempfile.mkdtemp(dir=tmp_path))
        interleaver.warnings.clear()
        actors, shared, on_disk = make(root, initial)
        seeded = on_disk(), interleaver.warnings
        assert seeded == ((initial, []), []), f"the seed left {seeded}"
        interleaver.entries_dir = shared
        interleaver.run(actors, choices)
        count += 1
        assert count <= MAX_SCHEDULES, "too many schedules; narrow the scenario"
        made = interleaver.decisions
        replayed = made[: len(choices)] == list(zip(choices, options, strict=True))
        assert replayed, f"a replay of {choices} diverged: {interleaver.trace}"
        final, leftovers = on_disk()
        found = [f"{a.name} raised {a.error!r}" for a in actors if a.error]
        found += [f"{a.name}'s {op} took no step" for a in actors for op in a.unseen]
        found += [f"the store logged {w!r}" for w in interleaver.warnings]
        if leftovers:
            found.append(f"left {leftovers}")
        if not found and not linearizable(initial, actors, final):
            found.append(f"no serial order gives record {final} and the reads")
        broken += [f"{what} after {' '.join(interleaver.trace)}" for what in found]
        shutil.rmtree(root)
        for depth in range(len(choices), len(made)):
            above = tuple(choice for choice, _ in made[:depth])
            counts = tuple(n for _, n in made[: depth + 1])
            pending += [((*above, c), counts) for c in range(1, made[depth][1])]
    return count, broken


@pytest.fixture
def interleaver(tmp_path, monkeypatch):
    """An Interleaver, where flock excludes another open file description."""
    probe = tmp_path / "probe.lock"
    with contextlib.ExitStack() as stack:
        fds = [os.open(probe, os.O_RDWR | os.O_CREAT, 0o644) for _ in range(2)]
        for fd in fds:
            stack.callback(os.close, fd)
        try:
            fcntl.flock(fds[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fds[1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass  # threads with their own descriptions take turns
        except OSError as e:
            pytest.skip(f"flock does not work here: {e}")
        else:
            pytest.skip("flock here does not exclude another open file description")
        try:
            _fd_path(fds[0])
        except (OSError, AttributeError) as e:
            pytest.skip(f"cannot find the path of a lock fd: {e}")
    return Interleaver(monkeypatch)


def store_actors(programs):
    """Actors that run *programs* on their own stores of one root."""

    def make(root, initial):
        if initial is not None:
            ManagedAutotuneCache({"gpu": "test"}, root).publish(KEY, "Runner", initial)
        actors = [
            Actor(name, ops, ManagedAutotuneCache({"gpu": "test"}, root))
            for name, ops in programs.items()
        ]
        entry = actors[0].store._entry_path(KEY)
        return actors, entry.parent, lambda: _on_disk(entry)

    return make


STORE_SCENARIOS = {
    # From review on #10016: retirements that keep different winners while
    # another process publishes both.
    "two_retirements_keep_different_winners": (
        ALLOWED,
        {"A": [Retire(1)], "B": [Retire(3)], "W": [Publish(1), Publish(3)]},
    ),
    # The same with one winner list, as in the #10016 regression.
    "two_retirements_keep_the_same_winners": (
        ALLOWED,
        {
            "A": [Retire(1, 3)],
            "B": [Retire(1, 3)],
            "W": [Publish(1), Publish(3), Read()],
        },
    ),
    # A kept record never disappears, even for a moment.
    "publisher_reads_back_a_kept_winner": (
        ALLOWED,
        {"A": [Retire(1)], "W": [Publish(1), Read()]},
    ),
    # discard() without a check takes no lock and still takes its turn.
    "retirement_next_to_an_unchecked_discard": (
        LISTED,
        {"A": [Retire(1)], "B": [Drop()], "W": [Publish(2), Read()]},
    ),
}


@pytest.mark.parametrize("scenario", list(STORE_SCENARIOS))
def test_store_operations_are_linearizable(tmp_path, interleaver, scenario):
    initial, programs = STORE_SCENARIOS[scenario]
    count, broken = explore(tmp_path, interleaver, store_actors(programs), initial)
    assert not broken, f"{len(broken)} of {count} schedules:\n" + "\n".join(broken[:20])


def tuner_actors(blocklist, warm, foreign):
    """A retires the key through the autotuner, after a lookup if *warm*;
    B runs *foreign* on its own store. The tuner is a process singleton, so
    a scenario has one tuner actor."""

    def make(root, initial):
        AutoTuner._instance = None
        tuner = AutoTuner.get()
        key = tuner._get_cache_key(
            OP, RUNNER, SHAPES, TuningConfig(), RUNNER.get_cache_key_extras(INPUTS)
        ).file_key
        with autotune_v2(cache_root=root):
            manifest = tuner._active_managed_store.manifest
        if initial is not None:
            ManagedAutotuneCache(manifest, root).publish(key, "Runner", initial)

        def attach(actor, stack):
            stack.enter_context(autotune_v2(cache_root=root))
            actor.store = tuner._active_managed_store
            actor.store.clear_memo()

        ops = [Lookup(), TunerRetire(blocklist)] if warm else [TunerRetire(blocklist)]
        a = Actor("A", ops, key=key)
        a.setup, a.tuner = attach, tuner
        b = Actor("B", [foreign], ManagedAutotuneCache(manifest, root), key=key)
        entry = b.store._entry_path(key)
        return [a, b], entry.parent, lambda: _on_disk(entry)

    return make


@pytest.mark.parametrize("blocklist", [True, False])
def test_tuner_retirement_is_linearizable(
    tmp_path, monkeypatch, interleaver, blocklist
):
    listing = tmp_path / "blocklist.json"
    listing.write_text(json.dumps({"invalid_tactics": {f"{OP}::Runner": [LISTED]}}))
    if blocklist:
        monkeypatch.setenv("FLASHINFER_TACTICS_BLOCKLIST", str(listing))
    else:
        monkeypatch.delenv("FLASHINFER_TACTICS_BLOCKLIST", raising=False)
    monkeypatch.setattr(AutoTuner, "_instance", None)
    total, broken = 0, []
    for initial, warm, foreign in itertools.product(
        [None, ALLOWED, LISTED],
        [False, True],
        [Publish(LISTED), Publish(ALLOWED), Drop()],
    ):
        count, found = explore(
            tmp_path, interleaver, tuner_actors(blocklist, warm, foreign), initial
        )
        total += count
        memo = "warm" if warm else "cold"
        broken += [f"before={initial} memo={memo} B {foreign}: {f}" for f in found]
    assert not broken, f"{len(broken)} of {total} schedules:\n" + "\n".join(broken[:20])


# The v1 cache file. Its record is the set of (key name, tactic) it holds.


def _cache_key(name):
    return AutoTuner._get_cache_key(
        f"test::cache_file_{name}",
        RUNNER,
        SHAPES,
        TuningConfig(),
        RUNNER.get_cache_key_extras(INPUTS),
    )


CACHE_FILE_KEYS = {_cache_key(name).file_key: name for name in "ab"}


class _Process(NamedTuple):
    """What one process holds of the cache file, for the serial meaning."""

    loaded: frozenset = frozenset()  # (name, tactic) loaded and still held
    tuned: frozenset = frozenset()  # (name, tactic) tuned in memory
    invalidated: frozenset = frozenset()  # names retired
    unsaved: frozenset = frozenset()  # names tuned since its last save
    seen: frozenset = frozenset()  # (name, tactic) it last loaded or saved there


class LoadConfigs(Op):
    """``load_configs``, returning the entries the process then holds."""

    def __repr__(self):
        return "load_configs()"

    def __call__(self, actor):
        actor.tuner.load_configs(actor.path)
        held = actor.tuner._file_configs.items()
        return frozenset((CACHE_FILE_KEYS[k], tactic) for k, (_, tactic) in held)

    def outcomes(self, record, local, part):
        names = {name for name, _ in record}
        held = record | frozenset(e for e in local.loaded if e[0] not in names)
        seen = frozenset({**dict(local.seen), **dict(record)}.items())
        return [(record, local._replace(loaded=held, seen=seen), held)]


class Tuned(Op):
    """A winner the process tuned, held in memory."""

    visible = False

    def __init__(self, name, tactic):
        self.name, self.tactic = name, tactic

    def __repr__(self):
        return f"tuned({self.name}={self.tactic})"

    def __call__(self, actor):
        actor.tuner.profiling_cache[_cache_key(self.name)] = (self.tactic, None)
        actor.tuner._dirty = True

    def outcomes(self, record, local, part):
        tuned = {**dict(local.tuned), self.name: self.tactic}
        local = local._replace(
            tuned=frozenset(tuned.items()), unsaved=local.unsaved | {self.name}
        )
        return [(record, local, ANY)]


class RetireKey(Op):
    """``_discard_profile_cache`` of one key outside any v2 context."""

    visible = False

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"retire({self.name})"

    def __call__(self, actor):
        actor.tuner._discard_profile_cache(
            f"test::cache_file_{self.name}", [RUNNER], SHAPES, TuningConfig(), INPUTS
        )

    def outcomes(self, record, local, part):
        def held(entries):
            return frozenset(e for e in entries if e[0] != self.name)

        local = local._replace(
            loaded=held(local.loaded),
            tuned=held(local.tuned),
            invalidated=local.invalidated | {self.name},
        )
        return [(record, local, ANY)]


class RejectGroup(RetireKey):
    """A tuning group's rejection of one key, through another instance of
    the runner: it retires the process's winners under every instance."""

    def __repr__(self):
        return f"reject({self.name})"

    def __call__(self, actor):
        actor.tuner._discard_profile_cache(
            f"test::cache_file_{self.name}",
            [Runner(instance=1)],
            SHAPES,
            TuningConfig(),
            INPUTS,
            record_group_rejection=True,
        )


class SaveConfigs(Op):
    """``save_configs``: merges its entries into the file."""

    def __repr__(self):
        return "save_configs()"

    def __call__(self, actor):
        actor.tuner.save_configs(actor.path)

    def outcomes(self, record, local, part):
        merged, seen = dict(record), dict(local.seen)
        for name in local.invalidated:
            merged.pop(name, None)  # a superseded runner's key, whatever it holds
        for name, tactic in {**dict(local.loaded), **dict(local.tuned)}.items():
            if (
                name not in local.unsaved
                and name not in local.invalidated
                and name in seen
                and merged.get(name) != seen[name]
            ):
                continue  # another process changed or removed it since
            merged[name] = seen[name] = tactic
        local = local._replace(unsaved=frozenset(), seen=frozenset(seen.items()))
        return [(frozenset(merged.items()), local, ANY)]


def _cache_file_on_disk(path):
    try:
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
    except FileNotFoundError:
        entries = {}
    record = frozenset(
        (CACHE_FILE_KEYS[k], v[1]) for k, v in entries.items() if not k.startswith("_")
    )
    others = set(os.listdir(path.parent)) - {path.name, f"{path.name}.lock"}
    return record, sorted(others)


def _process():
    AutoTuner._instance = None
    return AutoTuner.get()


def cache_file_actors(programs):
    """Actors that run *programs*, each with its own AutoTuner, on one file."""

    def make(root, initial):
        path = root / "cache.json"
        if initial:
            seed = _process()
            for name, tactic in initial:
                seed.profiling_cache[_cache_key(name)] = (tactic, None)
            seed.save_configs(str(path))
        actors = []
        for name, ops in programs.items():
            actor = Actor(name, ops)
            actor.tuner, actor.path, actor.local = _process(), str(path), _Process()
            actors.append(actor)
        return actors, root, lambda: _cache_file_on_disk(path)

    return make


CACHE_FILE_SCENARIOS = {
    # Another process saves a newer winner for a key this one loaded.
    "loaded_entry_next_to_a_newer_save": (
        {"a": 1},
        {
            "P": [LoadConfigs(), Tuned("b", 5), SaveConfigs()],
            "Q": [Tuned("a", 2), SaveConfigs()],
        },
    ),
    # Each process saves a winner the other one does not know.
    "two_new_winners": (
        {},
        {
            "P": [Tuned("a", 1), SaveConfigs()],
            "Q": [Tuned("b", 1), SaveConfigs()],
        },
    ),
    # Another process removes a key this one loaded.
    "loaded_entry_next_to_a_removal": (
        {"a": 1},
        {
            "P": [LoadConfigs(), Tuned("b", 5), SaveConfigs()],
            "Q": [LoadConfigs(), RetireKey("a"), SaveConfigs()],
        },
    ),
    # A retired key is removed whatever the file holds (backend_notes.md).
    "retired_key_next_to_a_newer_save": (
        {"a": 1},
        {
            "P": [LoadConfigs(), RetireKey("a"), SaveConfigs()],
            "Q": [Tuned("a", 2), SaveConfigs()],
        },
    ),
    # A tuning group rejects a key that this process tuned and saved, through
    # another instance of the runner, while another process saves the key.
    "group_rejection_through_another_runner": (
        {},
        {
            "P": [Tuned("a", 1), SaveConfigs(), RejectGroup("a"), SaveConfigs()],
            "Q": [Tuned("a", 2), SaveConfigs()],
        },
    ),
    # Both load; one retires a key the other re-tunes, and each tunes another.
    "two_processes_retire_and_retune": (
        {"a": 1, "b": 1},
        {
            "P": [LoadConfigs(), RetireKey("a"), Tuned("b", 2), SaveConfigs()],
            "Q": [LoadConfigs(), Tuned("a", 3), SaveConfigs()],
        },
    ),
}


@pytest.mark.parametrize("scenario", list(CACHE_FILE_SCENARIOS))
def test_cache_file_saves_are_linearizable(
    tmp_path, monkeypatch, interleaver, scenario
):
    monkeypatch.delenv("FLASHINFER_TACTICS_BLOCKLIST", raising=False)
    monkeypatch.setattr(AutoTuner, "_instance", None)
    initial, programs = CACHE_FILE_SCENARIOS[scenario]
    count, broken = explore(
        tmp_path, interleaver, cache_file_actors(programs), frozenset(initial.items())
    )
    assert not broken, f"{len(broken)} of {count} schedules:\n" + "\n".join(broken[:20])
