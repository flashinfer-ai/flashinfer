"""Managed-store retirement with more than one writer.

Processes share the managed v2 store, and each keeps its own lookup memos.
A process that retires an entry must decide on the file on disk, because
another process may have published after this one last looked, and writers
of one entry must take turns. These tests model the other processes with
more ``ManagedAutotuneCache`` instances on the same root. The
``blocklisted_record_*`` cases in ``test_autotuner_distributed.py`` cover
the same rule in a gloo tuning group.
"""

import errno
import json
import os
import threading
import time

import pytest
import torch

import flashinfer.autotune_cache as autotune_cache_module
from flashinfer.autotune_cache import ManagedAutotuneCache, autotune_v2
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig

pytestmark = pytest.mark.cpu_only

KEY = "('op', 'Runner', ((1,),), ())"


def _keep_tactic_1(record):
    return record.tactic == 1


def _protect_1_and_3(record):
    return record.tactic in (1, 3)


@pytest.fixture
def stores(tmp_path):
    """Three processes' stores on one root."""
    return tuple(ManagedAutotuneCache({"gpu": "test"}, tmp_path) for _ in range(3))


def _on_disk(store):
    entry = store._entry_path(KEY)
    assert [p.name for p in store.entries_dir.iterdir()] == [entry.name]
    return store._read_record(entry, KEY).tactic


@pytest.mark.parametrize(
    "remembered, on_disk, kept",
    [(None, 1, True), (2, 1, True), (1, 2, False)],
)
def test_discard_keep_decides_on_the_record_on_disk(stores, remembered, on_disk, kept):
    """*keep* sees the persisted record, not what this store remembered."""
    cache, other, _ = stores
    if remembered is not None:
        cache.publish(KEY, "Runner", remembered)
    cache.lookup(KEY)
    other.publish(KEY, "Runner", on_disk)
    cache.discard(KEY, keep=_keep_tactic_1)
    assert cache._entry_path(KEY).exists() == kept


def _start(target, *args):
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


def _finish(*threads):
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive(), "a writer is stuck"


class _PausingRetirement:
    """discard(keep=...) that pauses at every check until told to go on."""

    def __init__(self, store):
        self.arrived = [threading.Event() for _ in range(2)]
        self.go = [threading.Event() for _ in range(2)]
        self.checks = 0
        self.thread = _start(store.discard, KEY, self._keep)

    def _keep(self, record):
        i = self.checks
        self.checks += 1
        self.arrived[i].set()
        self.go[i].wait(10)
        return _protect_1_and_3(record)

    def release(self, i):
        self.go[i].set()

    def paused_at(self, i, timeout=10):
        """Wait until check *i* starts or the retirement finishes."""
        end = time.monotonic() + timeout
        while self.thread.is_alive() and not self.arrived[i].is_set():
            assert time.monotonic() < end, "the retirement is stuck"
            time.sleep(0.01)
        return self.arrived[i].is_set()


@pytest.fixture
def flock_supported(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    with (tmp_path / "probe.lock").open("w") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP):
                pytest.skip(f"fixture filesystem lacks flock: {exc}")
            raise


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_fork_does_not_close_reused_fd(stores, flock_supported):
    cache, _, _ = stores
    with cache._writer_lock(KEY):
        (lock_fd,) = autotune_cache_module._held_lock_fds
        pid = os.fork()
        if pid == 0:
            try:
                # The fork hook already closed the inherited lock descriptor.
                try:
                    os.fstat(lock_fd)
                except OSError as exc:
                    assert exc.errno == errno.EBADF
                else:
                    raise AssertionError("child kept the lock descriptor")
                replacement = os.open(os.devnull, os.O_RDONLY)
                if replacement != lock_fd:
                    os.dup2(replacement, lock_fd)
                # Exercise the inherited context manager's finally below.
            except BaseException:
                os._exit(1)
    if pid == 0:
        try:
            os.fstat(lock_fd)
        except OSError:
            os._exit(1)
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0


def test_two_retirements_keep_the_last_published_winner(stores, flock_supported):
    """The order from review on #10016. Retirements A and B protect tactics 1
    and 3, and writer W publishes 1, 2 and 3 in between. Before writers took
    turns, A put 1 back over the newer 3 and B then dropped 3."""
    a, b, w = stores
    w.publish(KEY, "Runner", 2)
    ra = _PausingRetirement(a)
    assert ra.paused_at(0)  # A checks the allowed tactic 2
    w1 = _start(w.publish, KEY, "Runner", 1)
    w1.join(0.2)
    ra.release(0)  # A removes 2, or moves 1 aside
    a_moved = ra.paused_at(1)
    _finish(w1)
    w.publish(KEY, "Runner", 2)
    rb = _PausingRetirement(b)
    assert rb.paused_at(0)  # B checks 2
    w3 = _start(w.publish, KEY, "Runner", 3)
    w3.join(0.2)
    rb.release(0)  # B removes 2, or moves 3 aside
    b_moved = rb.paused_at(1)
    if a_moved:
        ra.release(1)  # A puts 1 back
    _finish(ra.thread)
    if b_moved:
        rb.release(1)  # B tries to put 3 back
    _finish(rb.thread, w3)
    assert _on_disk(w) == 3, "the last published winner was lost"


@pytest.mark.parametrize("error", [RecursionError, KeyboardInterrupt])
def test_discard_keeps_a_record_it_cannot_check(stores, error):
    """A check that raises keeps the record and releases the entry."""
    cache, other, _ = stores
    other.publish(KEY, "Runner", 2)

    def keep(record):
        raise error("cannot check this record")

    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            cache.discard(KEY, keep=keep)
    else:
        cache.discard(KEY, keep=keep)
    assert _on_disk(cache) == 2
    _finish(_start(other.publish, KEY, "Runner", 1))  # the lock was released
    assert _on_disk(cache) == 1


def test_writers_proceed_without_flock(stores, monkeypatch):
    """A filesystem without flock leaves writers unlocked but working."""
    cache, other, _ = stores
    if getattr(autotune_cache_module, "fcntl", None) is not None:

        def no_flock(fd, operation):
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr(autotune_cache_module.fcntl, "flock", no_flock)
    other.publish(KEY, "Runner", 1)
    cache.discard(KEY, keep=_keep_tactic_1)
    assert _on_disk(cache) == 1
    cache.discard(KEY)
    assert not cache._entry_path(KEY).exists()


def test_discard_without_keep_takes_no_lock(stores):
    """Unconditional retirement is one unlink and creates no lock file."""
    cache, other, _ = stores
    other.publish(KEY, "Runner", 2)
    locks = cache.env_dir / "locks"
    before = sorted(locks.iterdir()) if locks.is_dir() else []
    cache.discard(KEY)
    assert not cache._entry_path(KEY).exists()
    assert (sorted(locks.iterdir()) if locks.is_dir() else []) == before
    cache.discard("('absent', 'Runner', ((1,),), ())", keep=_keep_tactic_1)
    assert (sorted(locks.iterdir()) if locks.is_dir() else []) == before


class Runner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [0, 1, 2]

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return inputs[0]


@pytest.mark.parametrize("memo", ["miss", "allowed_hit"])
def test_retiring_a_key_reads_the_record_on_disk(tmp_path, monkeypatch, memo):
    """Another process may publish a listed winner after this process
    remembered a miss, or an allowed winner, for the same key."""
    op = "test::managed_store_multiwriter"
    blocklist = tmp_path / "blocklist.json"
    # No metadata section: the list applies in any environment.
    blocklist.write_text(json.dumps({"invalid_tactics": {f"{op}::Runner": [1]}}))
    monkeypatch.setenv("FLASHINFER_TACTICS_BLOCKLIST", str(blocklist))
    monkeypatch.setattr(AutoTuner, "_instance", None)
    tuner = AutoTuner.get()
    assert tuner._blocklist.is_blocked(op, "Runner", 1)
    runner = Runner()
    inputs = [torch.zeros(4, 8)]
    shapes = (tuple(inputs[0].shape),)
    key = tuner._get_cache_key(
        op, runner, shapes, TuningConfig(), runner.get_cache_key_extras(inputs)
    )
    root = tmp_path / "store"
    with autotune_v2(cache_root=root):
        store = tuner._active_managed_store
        if memo == "allowed_hit":
            store.publish(key.file_key, "Runner", 2)
        assert (store.lookup(key.file_key) is None) == (memo == "miss")
        ManagedAutotuneCache(store.manifest, root).publish(key.file_key, "Runner", 1)
        tuner._discard_profile_cache(op, [runner], shapes, TuningConfig(), inputs)
        with open(store._entry_path(key.file_key)) as f:
            assert json.load(f)["tactic"] == 1
