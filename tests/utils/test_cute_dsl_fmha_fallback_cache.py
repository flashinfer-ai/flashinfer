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
"""Unit tests for CuTe DSL FMHA checksum miss / JIT fallback caching and FLASHINFER_NO_DOWNLOAD."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
import time
from unittest import mock

import filelock
import pytest
import torch

from flashinfer.jit import cubin_loader


def test_download_file_honors_no_download_for_urls(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    dest = tmp_path / "checksums.txt"
    session = mock.MagicMock()

    ok = cubin_loader.download_file(
        "https://example.invalid/checksums.txt",
        str(dest),
        session=session,
    )

    assert ok is False
    assert not dest.exists()
    assert not (tmp_path / "checksums.txt.lock").exists()
    session.get.assert_not_called()


def test_download_file_no_download_does_not_wait_for_filelock(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    dest = tmp_path / "artifact.cubin"
    lock_path = f"{dest}.lock"

    # Hold the file lock externally; download_file must still return immediately.
    with filelock.FileLock(lock_path):
        t0 = time.monotonic()
        ok = cubin_loader.download_file(
            "https://example.invalid/artifact.cubin",
            str(dest),
            lock_timeout=5.0,
        )
        elapsed = time.monotonic() - t0

    assert ok is False
    assert elapsed < 1.0


def test_download_file_no_download_reuses_matching_local_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    dest = tmp_path / "cached.cubin"
    payload = b"cached-cubin-bytes"
    dest.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    ok = cubin_loader.download_file(
        "https://example.invalid/cached.cubin",
        str(dest),
        expected_sha256=digest,
    )

    assert ok is True
    assert not (tmp_path / "cached.cubin.lock").exists()


def test_download_file_still_copies_local_files_with_no_download(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    src = tmp_path / "src.txt"
    src.write_bytes(b"abc123  kernel.so\n")
    dest = tmp_path / "dst.txt"

    ok = cubin_loader.download_file(str(src), str(dest))

    assert ok is True
    assert dest.read_bytes() == b"abc123  kernel.so\n"


def test_get_checksums_skips_fetch_when_no_download_set(tmp_path, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.attention.cute_dsl import fmha
    import flashinfer.jit.env as fi_env

    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    monkeypatch.setattr(fi_env, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(fmha, "_checksums_cache", {})

    with mock.patch.object(cubin_loader, "download_file") as m_dl:
        res1 = fmha._get_checksums("sm_test_nodl")
        res2 = fmha._get_checksums("sm_test_nodl")

    assert res1 == {}
    assert res2 == {}
    assert fmha._checksums_cache["sm_test_nodl"] == {}
    m_dl.assert_not_called()


def test_get_checksums_caches_empty_manifest_on_download_failure(tmp_path, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.attention.cute_dsl import fmha
    import flashinfer.jit.env as fi_env

    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    monkeypatch.setattr(fi_env, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(fmha, "_checksums_cache", {})

    with mock.patch.object(cubin_loader, "download_file", return_value=False) as m_dl:
        res1 = fmha._get_checksums("sm_test_fail")
        res2 = fmha._get_checksums("sm_test_fail")

    assert res1 == {}
    assert res2 == {}
    assert fmha._checksums_cache["sm_test_fail"] == {}
    assert m_dl.call_count == 1


def test_get_checksums_concurrent_cold_start_downloads_once(tmp_path, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.attention.cute_dsl import fmha
    import flashinfer.jit.env as fi_env

    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    monkeypatch.setattr(fi_env, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(fmha, "_checksums_cache", {})
    monkeypatch.setattr(fmha, "_checksums_locks", {})

    num_threads = 8
    barrier = threading.Barrier(num_threads)
    calls = 0

    def fake_download(uri, dest):
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return False

    def worker():
        barrier.wait()
        return fmha._get_checksums("sm_test_concurrent")

    with (
        mock.patch.object(cubin_loader, "download_file", side_effect=fake_download),
        ThreadPoolExecutor(max_workers=num_threads) as pool,
    ):
        results = list(pool.map(lambda _: worker(), range(num_threads)))

    assert results == [{} for _ in range(num_threads)]
    assert calls == 1
    assert fmha._checksums_cache["sm_test_concurrent"] == {}


def test_resolve_ragged_kernel_caches_jit_fallback(tmp_path, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.attention.cute_dsl import fmha
    import flashinfer.cute_dsl.attention.fmha.compile as fmha_compile
    import flashinfer.jit.env as fi_env

    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    monkeypatch.setattr(fi_env, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(fmha, "_checksums_cache", {})
    fmha._resolve_cute_dsl_fmha_ragged_kernel.cache_clear()
    fmha.get_cute_dsl_fmha_kernel.cache_clear()

    sentinel = object()
    args = (
        "sm_test_jit",
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.bfloat16,
        64,
        64,
        192,
        128,
        False,
        True,
        False,
        False,
        False,
        torch.device("cpu"),
        False,
        False,
        False,
        True,
    )

    try:
        with mock.patch.object(
            fmha_compile, "compile_cute_dsl_fmha_kernel", return_value=sentinel
        ) as m_compile:
            fn1, tvm1 = fmha._resolve_cute_dsl_fmha_ragged_kernel(*args)
            fn2, tvm2 = fmha._resolve_cute_dsl_fmha_ragged_kernel(*args)

        assert fn1 is sentinel
        assert fn2 is sentinel
        assert tvm1 is True
        assert tvm2 is True
        assert m_compile.call_count == 1
        assert fmha._resolve_cute_dsl_fmha_ragged_kernel.cache_info().hits == 1
    finally:
        fmha._resolve_cute_dsl_fmha_ragged_kernel.cache_clear()
        fmha.get_cute_dsl_fmha_kernel.cache_clear()


def test_resolve_blockscaled_kernel_caches_jit_fallback(tmp_path, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.attention.cute_dsl import fmha, fmha_blockscaled
    import flashinfer.jit.env as fi_env

    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    monkeypatch.setattr(fi_env, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(fmha, "_checksums_cache", {})
    fmha_blockscaled._resolve_cute_dsl_fmha_blockscaled_kernel.cache_clear()
    fmha_blockscaled.get_cute_dsl_fmha_blockscaled_kernel.cache_clear()

    sentinel = object()
    args = (
        "sm_test_bs",
        "mxfp8",
        torch.bfloat16,
        torch.bfloat16,
        64,
        64,
        192,
        False,
        True,
        False,
        False,
        torch.device("cpu"),
        "exp2",
        False,
        False,
        False,
    )

    try:
        with mock.patch.object(
            fmha_blockscaled,
            "compile_cute_dsl_fmha_blockscaled_kernel",
            return_value=sentinel,
        ) as m_compile:
            fn1 = fmha_blockscaled._resolve_cute_dsl_fmha_blockscaled_kernel(*args)
            fn2 = fmha_blockscaled._resolve_cute_dsl_fmha_blockscaled_kernel(*args)

        assert fn1 is sentinel
        assert fn2 is sentinel
        assert m_compile.call_count == 1
        assert (
            fmha_blockscaled._resolve_cute_dsl_fmha_blockscaled_kernel.cache_info().hits
            == 1
        )
    finally:
        fmha_blockscaled._resolve_cute_dsl_fmha_blockscaled_kernel.cache_clear()
        fmha_blockscaled.get_cute_dsl_fmha_blockscaled_kernel.cache_clear()
