from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts.infra.test_sharding import io


def test_concurrent_atomic_writes_use_distinct_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "state.json"
    replace_barrier = threading.Barrier(2)
    real_replace = os.replace
    met_at_barrier: set[Path] = set()

    def synchronized_replace(source: Path, target: Path) -> None:
        # The writers meet once; a retry of a refused replace does not wait again.
        if source not in met_at_barrier:
            met_at_barrier.add(source)
            replace_barrier.wait(timeout=5)
        real_replace(source, target)

    monkeypatch.setattr(io.os, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(io.atomic_write_bytes, destination, content)
            for content in (b"first", b"second")
        ]
        for future in futures:
            future.result(timeout=5)

    assert destination.read_bytes() in {b"first", b"second"}


def test_atomic_write_retries_a_refused_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "state.json"
    real_replace = os.replace
    attempts: list[Path] = []

    def refuse_twice(source: Path, target: Path) -> None:
        attempts.append(source)
        if len(attempts) < 3:
            raise PermissionError(13, "Access is denied")
        real_replace(source, target)

    monkeypatch.setattr(io.os, "replace", refuse_twice)
    monkeypatch.setattr(io, "_REPLACE_ATTEMPTS", 3)
    monkeypatch.setattr(io, "_REPLACE_RETRY_SECONDS", 0)
    io.atomic_write_bytes(destination, b"content")

    assert len(attempts) == 3
    assert destination.read_bytes() == b"content"
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_write_raises_after_the_last_refused_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[Path] = []

    def refuse(source: Path, target: Path) -> None:
        attempts.append(source)
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(io.os, "replace", refuse)
    monkeypatch.setattr(io, "_REPLACE_ATTEMPTS", 2)
    monkeypatch.setattr(io, "_REPLACE_RETRY_SECONDS", 0)
    with pytest.raises(PermissionError):
        io.atomic_write_bytes(tmp_path / "state.json", b"content")

    assert len(attempts) == 2
    assert list(tmp_path.iterdir()) == []
