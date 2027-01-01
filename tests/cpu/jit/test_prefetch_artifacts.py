# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""prefetch_artifacts: bounded parallel download of missing artifacts, best effort."""

import threading

import pytest

import flashinfer.jit.cubin_loader as cl

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def fetched(monkeypatch, tmp_path):
    calls = []
    lock = threading.Lock()
    active = [0, 0]  # current, peak

    def fake_get_artifact(name, sha, session=None):
        with lock:
            active[0] += 1
            active[1] = max(active[1], active[0])
            calls.append((name, sha, session))
        try:
            if name.endswith("bad.cubin"):
                raise RuntimeError("network down")
            return b"x"
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(cl, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(cl, "get_artifact", fake_get_artifact)
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    return calls, active, tmp_path


def test_only_missing_artifacts_are_fetched_once_each(fetched):
    calls, _, root = fetched
    (root / "d").mkdir()
    (root / "d" / "have.cubin").write_bytes(b"x")
    cl.prefetch_artifacts(
        [
            ("d/have.cubin", "h"),
            ("d/a.cubin", "a"),
            ("d/a.cubin", "a"),
            ("d/b.cubin", "b"),
        ]
    )
    assert sorted((n, s) for n, s, _ in calls) == [
        ("d/a.cubin", "a"),
        ("d/b.cubin", "b"),
    ]
    assert all(session is not None for *_, session in calls)


def test_concurrency_is_bounded(fetched):
    calls, active, _ = fetched
    cl.prefetch_artifacts([(f"d/{i}.cubin", str(i)) for i in range(64)])
    assert len(calls) == 64
    assert active[1] <= cl.PREFETCH_MAX_WORKERS


def test_a_failed_download_does_not_raise(fetched):
    calls, _, _ = fetched
    cl.prefetch_artifacts([("d/bad.cubin", "x"), ("d/ok.cubin", "y")])
    assert {n for n, *_ in calls} == {"d/bad.cubin", "d/ok.cubin"}


def test_no_download_env_skips_prefetch(fetched, monkeypatch):
    calls, _, _ = fetched
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    cl.prefetch_artifacts([("d/a.cubin", "a")])
    assert calls == []


def test_on_demand_hint_is_logged_once(monkeypatch, tmp_path):
    messages = []
    monkeypatch.setattr(cl, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(cl, "download_file", lambda *a, **k: False)
    monkeypatch.setattr(cl, "_on_demand_hint_logged", False)
    monkeypatch.setattr(cl.logger, "info", lambda msg, *a, **k: messages.append(msg))
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    cl.get_artifact("d/a.cubin", "0" * 64)
    cl.get_artifact("d/b.cubin", "0" * 64)
    assert sum("flashinfer download-kernels" in m for m in messages) == 1
