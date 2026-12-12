# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests: JitSpec.load() must run outside the build FileLock.

Fixes flashinfer-ai/flashinfer#10500: build_and_load() held the
per-module FileLock while calling load(), and load() can block on GPU
work owned by another rank while that rank waits on the same lock,
deadlocking multi-GPU jobs. The lock must cover only the build; loading
a module must never wait on another process.
"""

import os
import sys
from pathlib import Path
from typing import Optional

import pytest

if sys.platform == "win32":
    pytest.skip("lock-scope probe uses fcntl.flock", allow_module_level=True)

import fcntl

from flashinfer.jit.core import JitSpec, JitSpecNvcc


def _file_lock_is_held(path: Path) -> bool:
    """True if an exclusive flock is currently held on ``path``.

    Opens the lock file a second time and tries a non-blocking exclusive
    flock: it fails exactly while the build_and_load lock holder keeps
    its own open file description locked, so the result does not depend
    on filelock's thread-local bookkeeping.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


class _ProbeSpec(JitSpec):
    """Minimal JitSpec whose build()/load() are pure Python."""

    def __init__(self, lock_path: Path, library_path: Path) -> None:
        self._lock_path = lock_path
        self._library_path = library_path
        self.name = "probe-spec"
        self.try_load_calls = 0
        self.build_calls = 0
        self.load_calls = 0
        self.load_saw_lock_held: Optional[bool] = None
        self._cached = None

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    @property
    def is_compiled(self) -> bool:
        return self._library_path.exists()

    def get_library_path(self) -> Path:
        return self._library_path

    def try_load(self):
        self.try_load_calls += 1
        return self._cached

    def build(self) -> None:
        self.build_calls += 1

    def load(self):
        self.load_calls += 1
        self.load_saw_lock_held = _file_lock_is_held(self._lock_path)
        return object()


@pytest.mark.cpu_only
def test_build_and_load_calls_load_without_holding_lock(tmp_path):
    spec = _ProbeSpec(tmp_path / "probe.lock", tmp_path / "probe.so")
    loaded = spec.build_and_load()
    assert loaded is not None
    assert spec.build_calls == 1
    assert spec.load_calls == 1
    assert spec.load_saw_lock_held is False


@pytest.mark.cpu_only
def test_build_and_load_returns_cached_module_without_locking(tmp_path):
    sentinel = object()
    spec = _ProbeSpec(tmp_path / "probe.lock", tmp_path / "probe.so")
    spec._cached = sentinel
    assert spec.build_and_load() is sentinel
    assert spec.build_calls == 0
    assert spec.load_calls == 0
    assert not (tmp_path / "probe.lock").exists()


@pytest.mark.cpu_only
def test_jit_fallback_calls_load_without_holding_lock(tmp_path, monkeypatch):
    monkeypatch.setattr("flashinfer.jit.core.get_tmpdir", lambda: tmp_path)
    spec = JitSpecNvcc(
        name="probe-fallback",
        sources=[Path("probe.cu")],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )
    seen: dict = {}

    def _fake_build() -> None:
        seen["built"] = True

    def _fake_load(so_path=None):
        seen["load_saw_lock_held"] = _file_lock_is_held(spec.lock_path)
        return object()

    monkeypatch.setattr(spec, "_timed_build", _fake_build)
    monkeypatch.setattr(spec, "load", _fake_load)
    assert spec._build_and_load_jit_fallback() is not None
    assert seen["built"] is True
    assert seen["load_saw_lock_held"] is False


class _LatePublishingSpec(JitSpec):
    """try_load() returns a cached module only on its second call.

    Models a second rank publishing the artifact while this process
    waits on the build lock: the re-check must load it WITHOUT the
    lock held (CuTe-DSL reloads the artifact from disk here).
    """

    def __init__(self, lock_path: Path, library_path: Path) -> None:
        self._lock_path = lock_path
        self._library_path = library_path
        self.name = "late-publishing-spec"
        self.try_load_calls = 0
        self.build_calls = 0
        self.load_calls = 0
        self.double_check_load_saw_lock_held: Optional[bool] = None

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    @property
    def is_compiled(self) -> bool:
        # The artifact was already published: no build is needed.
        return True

    def get_library_path(self) -> Path:
        return self._library_path

    def try_load(self):
        self.try_load_calls += 1
        if self.try_load_calls == 2:
            # The artifact appeared while we waited: loading it is a
            # real module load, so the lock must not be held here.
            self.double_check_load_saw_lock_held = _file_lock_is_held(self._lock_path)
            return object()
        return None

    def build(self) -> None:
        self.build_calls += 1

    def load(self):
        self.load_calls += 1
        return object()


@pytest.mark.cpu_only
def test_build_and_load_double_check_loads_without_holding_lock(tmp_path):
    spec = _LatePublishingSpec(tmp_path / "probe.lock", tmp_path / "probe.so")
    loaded = spec.build_and_load()
    assert loaded is not None
    assert spec.build_calls == 0
    assert spec.try_load_calls == 2
    assert spec.double_check_load_saw_lock_held is False


class _CorruptAotSpec(JitSpec):
    """try_load() never succeeds; load() fails until build() has run.

    Models a corrupt AOT artifact with no JIT .so yet: the first
    load() raises, build() produces the artifact, and the retry
    load() succeeds.
    """

    def __init__(self, lock_path: Path, library_path: Path) -> None:
        self._lock_path = lock_path
        self._library_path = library_path
        self.name = "corrupt-aot-spec"
        self.try_load_calls = 0
        self.build_calls = 0
        self.load_calls = 0
        self._built = False

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    @property
    def is_compiled(self) -> bool:
        # The (corrupt) AOT artifact exists on disk.
        return True

    def get_library_path(self) -> Path:
        return self._library_path

    def try_load(self):
        self.try_load_calls += 1
        return None

    def build(self) -> None:
        self.build_calls += 1
        self._built = True

    def load(self):
        self.load_calls += 1
        if not self._built:
            raise RuntimeError("no JIT artifact yet")
        return object()


@pytest.mark.cpu_only
def test_build_and_load_retries_load_after_build(tmp_path):
    spec = _CorruptAotSpec(tmp_path / "probe.lock", tmp_path / "probe.so")
    loaded = spec.build_and_load()
    assert loaded is not None
    assert spec.build_calls == 1
    assert spec.load_calls == 2


@pytest.mark.cpu_only
def test_build_and_load_nvcc_still_builds_when_compiled(tmp_path, monkeypatch):
    """nvcc must still run build() when the .so exists.

    is_compiled() only reports that the .so exists; a stale .so after
    a source change is refreshed only by ninja's dependency scan
    inside build(), so skipping it would load a stale kernel instead
    of rebuilding (the JIT path delegates .so freshness entirely to
    ninja — see test_bgmv_moe_jit_cache.py).
    """
    monkeypatch.setattr("flashinfer.jit.core.get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(
        "flashinfer.jit.core.jit_env.FLASHINFER_JIT_DIR", tmp_path / "jit"
    )
    spec = JitSpecNvcc(
        name="probe-nvcc",
        sources=[Path("probe.cu")],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )
    # The JIT .so exists (possibly stale after a source change).
    spec.jit_library_path.parent.mkdir(parents=True, exist_ok=True)
    spec.jit_library_path.write_bytes(b"")
    seen: dict = {}

    def _fake_build() -> None:
        seen["built"] = True

    def _fake_load(so_path=None):
        return object()

    monkeypatch.setattr(spec, "_timed_build", _fake_build)
    monkeypatch.setattr(spec, "load", _fake_load)
    assert spec.build_and_load() is not None
    assert seen["built"] is True
