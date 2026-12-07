"""Managed-store retirement with more than one writer.

Processes share the managed v2 store, and each keeps its own lookup memos.
A process that retires an entry must decide on the file on disk, because
another process may have published after this one last looked. These tests
model that other process with a second ``ManagedAutotuneCache`` on the same
root. The ``blocklisted_record_*`` cases in ``test_autotuner_distributed.py``
cover the same rule in a gloo tuning group.
"""

import contextlib
import json
import os

import pytest
import torch

import flashinfer.autotune_cache as autotune_cache_module
from flashinfer.autotune_cache import ManagedAutotuneCache, autotune_v2
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig

pytestmark = pytest.mark.cpu_only

KEY = "('op', 'Runner', ((1,),), ())"


def _keep_tactic_1(record):
    return record.tactic == 1


@pytest.fixture
def stores(tmp_path):
    """This process's store and another process's store on the same root."""
    manifest = {"gpu": "test"}
    return (
        ManagedAutotuneCache(manifest, tmp_path),
        ManagedAutotuneCache(manifest, tmp_path),
    )


@pytest.mark.parametrize(
    "remembered, on_disk, kept",
    [(None, 1, True), (2, 1, True), (1, 2, False)],
)
def test_discard_keep_decides_on_the_record_on_disk(stores, remembered, on_disk, kept):
    """*keep* sees the persisted record, not what this store remembered."""
    cache, other = stores
    if remembered is not None:
        cache.publish(KEY, "Runner", remembered)
    cache.lookup(KEY)
    other.publish(KEY, "Runner", on_disk)
    cache.discard(KEY, keep=_keep_tactic_1)
    assert cache._entry_path(KEY).exists() == kept


@pytest.mark.parametrize(
    "before, after, hard_links, final",
    [
        (1, None, True, 1),  # the record moved aside is kept: it goes back
        (1, None, False, 1),  # the same without hard links
        (None, 1, True, 1),  # a record published after the move stays
        (1, 2, True, 2),  # a restore never replaces a newer record
    ],
)
def test_discard_keep_with_a_publish_around_the_move(
    stores, monkeypatch, before, after, hard_links, final
):
    """Records published right before or after the move are never lost."""
    cache, other = stores
    other.publish(KEY, "Runner", 2)  # not kept: the discard moves it aside
    rename = os.rename
    renames = []

    def racing_rename(src, dst):
        renames.append(dst)
        if len(renames) == 1 and before is not None:
            other.publish(KEY, "Runner", before)
        rename(src, dst)
        if len(renames) == 1 and after is not None:
            other.publish(KEY, "Runner", after)

    def no_link(src, dst):
        raise PermissionError("hard links are not supported")

    with monkeypatch.context() as m:
        m.setattr(autotune_cache_module.os, "rename", racing_rename)
        if not hard_links:
            m.setattr(autotune_cache_module.os, "link", no_link)
        cache.discard(KEY, keep=_keep_tactic_1)
    entry = cache._entry_path(KEY)
    assert cache._read_record(entry, KEY).tactic == final
    assert [p.name for p in cache.entries_dir.iterdir()] == [entry.name]


@pytest.mark.parametrize("failing_check", [1, 2])
@pytest.mark.parametrize("error", [RecursionError, KeyboardInterrupt])
def test_discard_keeps_a_record_it_cannot_check(stores, failing_check, error):
    """A check that raises keeps the record, also once it was moved aside."""
    cache, other = stores
    other.publish(KEY, "Runner", 2)
    checks = []

    def keep(record):
        checks.append(record.tactic)
        if len(checks) == failing_check:
            raise error("cannot check this record")
        return False

    with (
        pytest.raises(error) if error is KeyboardInterrupt else contextlib.nullcontext()
    ):
        cache.discard(KEY, keep=keep)
    entry = cache._entry_path(KEY)
    assert cache._read_record(entry, KEY).tactic == 2
    assert [p.name for p in cache.entries_dir.iterdir()] == [entry.name]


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
