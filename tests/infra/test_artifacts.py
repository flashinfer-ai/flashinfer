import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, local

from flashinfer.artifacts import (
    ArtifactPath,
    get_available_cubin_files,
    get_available_header_files,
    get_subdir_file_list,
)

import pytest
import requests
import responses

from flashinfer.jit.cubin_loader import safe_urljoin
from flashinfer.jit import cubin_loader


@pytest.mark.parametrize("cached_content", [None, b"stale header"])
@pytest.mark.parametrize(
    "content", [b"", b"#pragma once\nenum class Layout { Linear };\n"]
)
def test_concurrent_get_artifact_downloads_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cached_content: bytes | None,
    content: bytes,
) -> None:
    """Concurrent cache misses must not replace an already verified artifact."""
    checksum = hashlib.sha256(content).hexdigest()
    destination = tmp_path / "header.h"
    if cached_content is not None:
        destination.write_bytes(cached_content)
    monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(
        cubin_loader, "FLASHINFER_CUBINS_REPOSITORY", "https://example.test/"
    )
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED", raising=False)

    workers = 4
    first_reads = Barrier(workers, timeout=10)
    state = local()
    load_cubin = cubin_loader.load_cubin

    def synchronized_first_read(path: str, sha256: str) -> bytes | None:
        """Wait for every worker's initial cache read before allowing downloads."""
        data = load_cubin(path, sha256)
        if not getattr(state, "read_once", False):
            state.read_once = True
            # Every worker sees a miss before any worker can start downloading.
            first_reads.wait()
        return data

    monkeypatch.setattr(cubin_loader, "load_cubin", synchronized_first_read)
    with responses.RequestsMock() as http:
        http.add(
            responses.GET, "https://example.test/header.h", body=content, status=200
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(cubin_loader.get_artifact, "header.h", checksum)
                for _ in range(workers)
            ]
            assert [future.result(timeout=15) for future in futures] == [
                content
            ] * workers
        assert len(http.calls) == 1
    assert destination.read_bytes() == content


def test_get_artifact_reuses_empty_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checksum-valid empty file is a cache hit even when downloads are disabled."""
    (tmp_path / "empty.h").write_bytes(b"")
    monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    monkeypatch.delenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED", raising=False)

    assert cubin_loader.get_artifact("empty.h", hashlib.sha256(b"").hexdigest()) == b""


def _race_get_artifact(monkeypatch, tmp_path, lock_timeout_seconds, hold_seconds):
    """Run a writer that holds the download lock for ``hold_seconds`` while a
    reader misses the cache; return each one's result and the reader's wait."""
    content = b"#pragma once\n"
    checksum = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(
        cubin_loader, "FLASHINFER_CUBINS_REPOSITORY", "https://example.test/"
    )
    monkeypatch.setattr(
        cubin_loader, "DOWNLOAD_LOCK_TIMEOUT_SECONDS", lock_timeout_seconds
    )
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED", raising=False)

    real_file_lock = cubin_loader.filelock.FileLock
    reader_waiting = Event()

    def signalling_lock(path, timeout=-1, **kwargs):
        if threading.current_thread().name == "reader":
            reader_waiting.set()
        return real_file_lock(path, timeout=timeout, **kwargs)

    monkeypatch.setattr(cubin_loader.filelock, "FileLock", signalling_lock)

    in_download = Event()
    finish_download = Event()

    class BlockingSession:
        def get(self, url, timeout=None):
            in_download.set()
            assert finish_download.wait(30)
            response = requests.Response()
            response.status_code = 200
            response._content = content
            return response

    class NoDownloadSession:
        def get(self, url, timeout=None):
            raise AssertionError("waiter must reuse the holder's download")

    results = {}
    reader_wait = {}

    def fetch(name, session):
        begin = time.monotonic()
        results[name] = cubin_loader.get_artifact("header.h", checksum, session)
        reader_wait[name] = time.monotonic() - begin

    writer = threading.Thread(target=fetch, args=("writer", BlockingSession()))
    writer.start()
    assert in_download.wait(10)
    reader = threading.Thread(
        target=fetch, args=("reader", NoDownloadSession()), name="reader"
    )
    reader.start()
    assert reader_waiting.wait(10)
    reader.join(hold_seconds)
    finish_download.set()
    writer.join(30)
    reader.join(30)
    assert not reader.is_alive()
    return content, results, reader_wait["reader"]


def test_get_artifact_waits_for_slow_concurrent_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process that misses the cache while another downloads must get the file.

    Reproduces the flashinferMetaInfo.h failure of
    test_gen_module_symlink_race_condition: the download holding the lock took
    longer than the waiters' lock timeout, so they gave up and found no file.
    """
    content, results, _ = _race_get_artifact(
        monkeypatch, tmp_path, lock_timeout_seconds=10.0, hold_seconds=0.5
    )
    assert results == {"writer": content, "reader": content}


def test_get_artifact_lock_wait_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A holder stuck past the lock timeout makes the waiter fail, not hang."""
    content, results, reader_wait = _race_get_artifact(
        monkeypatch, tmp_path, lock_timeout_seconds=0.2, hold_seconds=5.0
    )
    assert results == {"writer": content, "reader": b""}
    assert reader_wait < 5.0


def test_download_lock_timeout_default_is_bounded() -> None:
    assert 300 <= cubin_loader.DOWNLOAD_LOCK_TIMEOUT_SECONDS < float("inf")


def test_sanity_check_urllib_behavior():
    """Check directory and absolute-path handling when joining artifact URLs."""
    # We use safe_urljoin which ensures the base is always treated as a directory
    # by adding a trailing slash if needed before calling urljoin.
    base_with_trailing_slash = "https://example.com/some/path/"
    base_without_trailing_slash = "https://example.com/some/path"
    single_segment = "file.txt"
    single_segment_with_leading_slash = "/file.txt"
    multiple_segments = "more/path/file.txt"
    intermediate_segments = "more/path/"

    joined = safe_urljoin(base_with_trailing_slash, single_segment)
    assert joined == "https://example.com/some/path/file.txt"

    # safe_urljoin adds trailing slash, so base is treated as directory
    joined = safe_urljoin(base_without_trailing_slash, single_segment)
    assert joined == "https://example.com/some/path/file.txt"

    joined = safe_urljoin(base_with_trailing_slash, single_segment_with_leading_slash)
    assert joined == "https://example.com/file.txt"

    joined = safe_urljoin(
        base_without_trailing_slash, single_segment_with_leading_slash
    )
    assert joined == "https://example.com/file.txt"

    joined = safe_urljoin(base_with_trailing_slash, multiple_segments)
    assert joined == "https://example.com/some/path/more/path/file.txt"

    joined = safe_urljoin(
        safe_urljoin(base_with_trailing_slash, intermediate_segments), single_segment
    )
    assert joined == "https://example.com/some/path/more/path/file.txt"

    joined = safe_urljoin(intermediate_segments, single_segment)
    assert joined == "more/path/file.txt"


# Fake but real-enough looking URL, these tests should not actually try to reach it.
test_cubin_repository = "https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-unit-test"

artifact_paths = ArtifactPath()

success_gemm_response = """
<!DOCTYPE html>
<html>
    <head>
        <meta name="robots" content="noindex"/>
        <title>Index of sw-kernelinferencelibrary-public-generic-local/037e528e719ec3456a7d7d654f26b805e44c63b1/gemm-8704aa4-f91dc9e</title>
    </head>
    <body>
        <h1>Index of sw-kernelinferencelibrary-public-generic-local/037e528e719ec3456a7d7d654f26b805e44c63b1/gemm-8704aa4-f91dc9e</h1>
        <pre>Name                                                                                                                                   Last modified      Size</pre>
        <hr/>
        <pre>
            <a href="../">../</a>
            <a href="include/">include/</a>
            03-Sep-2025 03:44    -
<a href="Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin">Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin</a>
            03-Sep-2025 03:44  60.79 KB
<a href="Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s6_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin">Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s6_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin</a>
            03-Sep-2025 03:44  63.70 KB
<a href="Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128u2_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin">Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128u2_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin</a>
            03-Sep-2025 03:44  63.08 KB
<a href="LICENSE">LICENSE</a>
            03-Sep-2025 03:44  11.09 KB
<a href="target_path.txt">target_path.txt</a>
            03-Sep-2025 03:44  21 bytes

        </pre>
        <hr/>
        <address style="font-size:small;">Artifactory/7.117.14 Server</address>
    </body>
</html>
"""

# Expected GEMM cubin files from the mock response
expected_gemm_cubin_files = {
    "Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin",
    "Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s6_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin",
    "Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128u2_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin",
}

success_fmha_response = """
<!DOCTYPE html>
<html>
    <head>
        <meta name="robots" content="noindex"/>
        <title>Index of sw-kernelinferencelibrary-public-generic-local/037e528e719ec3456a7d7d654f26b805e44c63b1/fmha/trtllm-gen</title>
    </head>
    <body>
        <h1>Index of sw-kernelinferencelibrary-public-generic-local/037e528e719ec3456a7d7d654f26b805e44c63b1/fmha/trtllm-gen</h1>
        <pre>Name                                                                                                                                   Last modified      Size</pre>
        <hr/>
        <pre>
            <a href="../">../</a>
            <a href="include/">include/</a>
            03-Sep-2025 03:45    -
<a href="fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128PersistentContext.cubin">fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128PersistentContext.cubin</a>
            03-Sep-2025 03:45  106.09 KB
<a href="fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128StaticContext.cubin">fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128StaticContext.cubin</a>
            03-Sep-2025 03:45  99.89 KB
<a href="fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP64VarSeqQ128Kv128PersistentContext.cubin">fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP64VarSeqQ128Kv128PersistentContext.cubin</a>
            03-Sep-2025 03:45  102.89 KB
<a href="LICENSE">LICENSE</a>
            03-Sep-2025 03:45  11.09 KB

        </pre>
        <hr/>
        <address style="font-size:small;">Artifactory/7.117.14 Server</address>
    </body>
</html>

"""

# Expected FMHA cubin files from the mock response
expected_fmha_cubin_files = {
    "fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128PersistentContext.cubin",
    "fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128StaticContext.cubin",
    "fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP64VarSeqQ128Kv128PersistentContext.cubin",
}

success_bmm_response = """
<!DOCTYPE html>
<html>
    <head>
        <meta name="robots" content="noindex"/>
        <title>Index of sw-kernelinferencelibrary-public-generic-local/037e528e719ec3456a7d7d654f26b805e44c63b1/batched_gemm-8704aa4-ba3b00d</title>
    </head>
    <body>
        <h1>Index of sw-kernelinferencelibrary-public-generic-local/037e528e719ec3456a7d7d654f26b805e44c63b1/batched_gemm-8704aa4-ba3b00d</h1>
        <pre>Name                                                                                                                                                                                    Last modified      Size</pre>
        <hr/>
        <pre>
            <a href="../">../</a>
            <a href="include/">include/</a>
            03-Sep-2025 03:44    -
<a href="Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin">Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin</a>
            03-Sep-2025 03:44  108.73 KB
<a href="Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedS_bN_clmp_dynBatch_sm100f.cubin">Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedS_bN_clmp_dynBatch_sm100f.cubin</a>
            03-Sep-2025 03:44  89.20 KB
<a href="Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256u2_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin">Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256u2_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin</a>
            03-Sep-2025 03:44  112.02 KB
<a href="LICENSE">LICENSE</a>
            03-Sep-2025 03:44  11.09 KB
<a href="target_path.txt">target_path.txt</a>
            03-Sep-2025 03:44  29 bytes

        </pre>
        <hr/>
        <address style="font-size:small;">Artifactory/7.117.14 Server</address>
    </body>
</html>

"""

# Expected BMM cubin files from the mock response
expected_bmm_cubin_files = {
    "Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin",
    "Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedS_bN_clmp_dynBatch_sm100f.cubin",
    "Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256u2_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin",
}

success_deepgemm_response = """
<!DOCTYPE html>
<html>
    <head>
        <meta name="robots" content="noindex"/>
        <title>Index of sw-kernelinferencelibrary-public-generic-local/51d730202c9eef782f06ecc950005331d85c5d4b/deep-gemm</title>
    </head>
    <body>
        <h1>Index of sw-kernelinferencelibrary-public-generic-local/51d730202c9eef782f06ecc950005331d85c5d4b/deep-gemm</h1>
        <pre>Name                                          Last modified      Size</pre>
        <hr/>
        <pre>
            <a href="../">../</a>
            <a href="kernel.fp8_m_grouped_gemm.007404769193.cubin">kernel.fp8_m_grouped_gemm.007404769193.cubin</a>
            15-Sep-2025 23:32  54.94 KB
<a href="kernel.fp8_m_grouped_gemm.007d9ebdca7e.cubin">kernel.fp8_m_grouped_gemm.007d9ebdca7e.cubin</a>
            15-Sep-2025 23:32  103.99 KB
<a href="kernel.fp8_m_grouped_gemm.02acb2ba71fd.cubin">kernel.fp8_m_grouped_gemm.02acb2ba71fd.cubin</a>
            15-Sep-2025 23:32  256.61 KB
<a href="kernel.fp8_m_grouped_gemm.0457375eb02f.cubin">kernel.fp8_m_grouped_gemm.0457375eb02f.cubin</a>
            15-Sep-2025 23:32  75.47 KB
<a href="kernel_map.json">kernel_map.json</a>
            15-Sep-2025 23:32  107.83 KB
<a href="LICENSE">LICENSE</a>
            15-Sep-2025 23:32  11.09 KB

        </pre>
        <hr/>
        <address style="font-size:small;">Artifactory/7.117.14 Server</address>
    </body>
</html>

"""

# Expected BMM cubin files from the mock response
expected_deepgemm_cubin_files = {
    "kernel.fp8_m_grouped_gemm.007d9ebdca7e.cubin",
    "kernel.fp8_m_grouped_gemm.02acb2ba71fd.cubin",
    "kernel.fp8_m_grouped_gemm.0457375eb02f.cubin",
}


def _mock_file_index_responses():
    gemm_source = safe_urljoin(test_cubin_repository, artifact_paths.TRTLLM_GEN_GEMM)
    responses.add(responses.GET, gemm_source, body=success_gemm_response, status=200)
    fmha_source = safe_urljoin(test_cubin_repository, artifact_paths.TRTLLM_GEN_FMHA)
    responses.add(responses.GET, fmha_source, body=success_fmha_response, status=200)
    bmm_source = safe_urljoin(test_cubin_repository, artifact_paths.TRTLLM_GEN_BMM)
    responses.add(responses.GET, bmm_source, body=success_bmm_response, status=200)
    deepgemm_source = safe_urljoin(test_cubin_repository, artifact_paths.DEEPGEMM)
    responses.add(
        responses.GET, deepgemm_source, body=success_deepgemm_response, status=200
    )
    for source in (fmha_source, gemm_source, bmm_source):
        responses.add(
            responses.GET,
            safe_urljoin(source, "include/"),
            body='<a href="../">../</a>',
            status=200,
        )


@responses.activate
def test_get_available_cubin_files():
    _mock_file_index_responses()
    source = safe_urljoin(test_cubin_repository, artifact_paths.TRTLLM_GEN_GEMM)
    available_cubin_files = get_available_cubin_files(
        source, retries=3, delay=0, timeout=5
    )
    assert len(available_cubin_files) == 3

    # Check that all expected files are present
    actual_cubin_files = set(available_cubin_files)
    assert actual_cubin_files == expected_gemm_cubin_files, (
        f"Expected files: {expected_gemm_cubin_files}, but got: {actual_cubin_files}"
    )

    # Check that each individual expected file is in the results
    for expected_file in expected_gemm_cubin_files:
        assert expected_file in available_cubin_files, (
            f"Expected cubin file '{expected_file}' not found in results"
        )


@responses.activate
def test_get_available_cubin_files_non_200_response():
    """Artifact index HTTP failures must stop the build after retries."""
    gemm_path = "037e528e719ec3456a7d7d654f26b805e44c63b1/gemm-8704aa4-f91dc9e/"
    source = safe_urljoin(test_cubin_repository, gemm_path)

    for status in (404, 500, 403):
        responses.reset()
        responses.add(responses.GET, source, status=status)
        with pytest.raises(RuntimeError, match="Failed to fetch the cubin artifact"):
            get_available_cubin_files(source, retries=1, delay=0, timeout=5)


@responses.activate
def test_get_available_header_files_rejects_partial_index():
    """A failed child directory must not return an incomplete header list."""
    source = "https://example.test/artifacts/"
    child_source = safe_urljoin(source, "nested/")
    responses.add(
        responses.GET,
        source,
        body='<a href="root.h">root.h</a><a href="nested/">nested/</a>',
        status=200,
    )
    responses.add(responses.GET, child_source, status=500)

    with pytest.raises(RuntimeError, match="Failed to fetch the header artifact"):
        get_available_header_files(source, retries=1, delay=0, timeout=5)


@pytest.mark.parametrize(
    "level, dumped", [(logging.DEBUG, True), (logging.INFO, False)]
)
def test_download_file_logs_error_response_only_at_debug(
    monkeypatch, caplog, tmp_path, level, dumped
):
    """HTTP error headers and body are logged for CI, but not in client logs.

    Akamai's 403 page carries the "Reference #" the edge team needs to identify
    the rule that rejected a request; CI runs at DEBUG to keep it.
    """
    from flashinfer.jit import cubin_loader

    # The JIT logger is not registered with logging's manager, so caplog cannot
    # reach it; route the module's logging through one that it can.
    test_logger = logging.getLogger("test_cubin_loader")
    monkeypatch.setattr(cubin_loader, "logger", test_logger)
    caplog.set_level(level, logger=test_logger.name)

    url = "https://example.test/artifacts/kernel.cubin"
    body = "<H1>Access Denied</H1>Reference&#32;&#35;18&#46;4d2f1502&#46;1694779729"
    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.GET,
            url,
            body=body,
            status=403,
            headers={"Server": "AkamaiGHost"},
        )
        assert not cubin_loader.download_file(
            url, str(tmp_path / "kernel.cubin"), retries=1
        )

    assert "attempt 1 failed: 403" in caplog.text
    assert ("Server: AkamaiGHost" in caplog.text) == dumped
    assert (body in caplog.text) == dumped


@pytest.mark.parametrize("source_kind", ["url", "local"])
def test_download_file_publishes_only_verified_bytes(tmp_path, source_kind):
    """With expected_sha256, a mismatching download never replaces the cache."""
    from flashinfer.jit import cubin_loader

    good, bad = b"verified kernel", b"tampered kernel"
    destination = tmp_path / "kernel.so"
    destination.write_bytes(good)
    expected = hashlib.sha256(b"published kernel").hexdigest()

    if source_kind == "local":
        source = tmp_path / "source.so"
        source.write_bytes(bad)
        assert not cubin_loader.download_file(
            str(source), str(destination), expected_sha256=expected
        )
    else:
        url = "https://example.test/artifacts/kernel.so"
        with responses.RequestsMock() as rsps:
            rsps.add(responses.GET, url, body=bad, status=200)
            rsps.add(responses.GET, url, body=bad, status=200)
            assert not cubin_loader.download_file(
                url, str(destination), retries=2, delay=0, expected_sha256=expected
            )
            assert len(rsps.calls) == 2  # a mismatch is retried like a failure

    # The previous file stays in place and no temporary file is left behind.
    assert destination.read_bytes() == good
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".tmp") == []

    url = "https://example.test/artifacts/kernel.so"
    with responses.RequestsMock() as rsps:
        rsps.add(responses.GET, url, body=b"published kernel", status=200)
        assert cubin_loader.download_file(
            url, str(destination), delay=0, expected_sha256=expected
        )
    assert destination.read_bytes() == b"published kernel"


def test_download_artifacts_passes_checksums_to_download_file(monkeypatch, tmp_path):
    """Bulk prefetch verifies each file before it becomes visible (#11074)."""
    from flashinfer import artifacts

    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBINS_REPOSITORY", "https://example/")
    payload = b"native kernel"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        artifacts, "get_subdir_file_list", lambda *_: iter([("pin/k.so", digest)])
    )
    seen = []

    def fake_download(source, destination, **kwargs):
        seen.append(kwargs.get("expected_sha256"))
        Path(destination).write_bytes(payload)
        return True

    monkeypatch.setattr(artifacts, "download_file", fake_download)
    artifacts.download_artifacts()
    assert seen == [digest]


def test_get_checksums_unreachable_pin_raises(monkeypatch, tmp_path):
    """An artifact pin whose checksums.txt cannot be fetched must fail loudly.

    Guards the diagnosis path exercised by #4280: a pin added to `cubin_dirs`
    without a published (or, in tests, mocked) manifest used to surface as a bare
    FileNotFoundError on a local cache path, which reads like a corrupt cache
    rather than an unreachable pin. `download_file` is stubbed rather than mocked
    over HTTP so the test does not pay its 4 retries of exponential backoff.
    """
    from flashinfer import artifacts

    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", tmp_path / "cubins")
    monkeypatch.setattr(artifacts, "download_file", lambda *args, **kwargs: False)

    with pytest.raises(RuntimeError) as excinfo:
        artifacts.get_checksums([artifact_paths.DEEPGEMM])
    # The pin must be named -- that is the whole point of the error.
    assert artifact_paths.DEEPGEMM in str(excinfo.value)


def test_get_checksums_falls_back_to_cached_manifest(monkeypatch, tmp_path):
    """A failed refresh must not invalidate an already-cached manifest.

    Offline / FLASHINFER_NO_DOWNLOAD setups rely on the on-disk copy.
    """
    from flashinfer import artifacts

    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setattr(artifacts, "download_file", lambda *args, **kwargs: False)

    cached = cubin_dir / safe_urljoin(artifact_paths.DEEPGEMM, "checksums.txt")
    cached.parent.mkdir(parents=True)
    cached.write_text("abc123 kernel.fp8_m_grouped_gemm.007d9ebdca7e.cubin\n")

    checksums = artifacts.get_checksums([artifact_paths.DEEPGEMM])
    assert checksums == {
        safe_urljoin(
            artifact_paths.DEEPGEMM,
            "kernel.fp8_m_grouped_gemm.007d9ebdca7e.cubin",
        ): "abc123"
    }


@responses.activate
def test_get_subdir_file_list(monkeypatch, tmp_path):
    from flashinfer import artifacts

    # Set up temporary directory for downloading checksums
    temp_cubin_dir = tmp_path / "cubins"
    temp_cubin_dir.mkdir(exist_ok=True)

    monkeypatch.setattr(
        artifacts, "FLASHINFER_CUBINS_REPOSITORY", test_cubin_repository
    )
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", temp_cubin_dir)

    # Mock checksums.txt files for each subdirectory
    checksums_fmha = """d26dbf837f40ff2dcd964094ab6e1b3f2424edda5979c313f5262655161fce98 include/flashInferMetaInfo.h
a1b2c3d4e5f6 fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128PersistentContext.cubin
b2c3d4e5f6a7 fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128StaticContext.cubin
c3d4e5f6a7b8 fmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP64VarSeqQ128Kv128PersistentContext.cubin
"""

    checksums_gemm = """bd5c3227bec4f8d7a7d3a27fd7628e010d99a5c42651d0a6b97e146803e63340 include/flashinferMetaInfo.h
d1e2f3a4b5c6 Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin
e2f3a4b5c6d7 Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128_s6_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin
f3a4b5c6d7e8 Gemm_Bfloat16_E2m1E2m1_Fp32_t128x128x128u2_s3_et128x128_m128x128x64_cga1x1x1_16dp256b_TN_transOut_schedS_sm100f.cubin
"""

    checksums_bmm = """4a8ceeb356fc5339021acf884061e97e49e01da5c75dbf0f7cf4932c37a70152 include/flashinferMetaInfo.h
a4b5c6d7e8f9 Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin
b5c6d7e8f9a0 Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedS_bN_clmp_dynBatch_sm100f.cubin
c6d7e8f9a0b1 Bmm_Bfloat16_E2m1E2m1_Fp32_t128x16x256u2_s6_et128x16_m128x16x64_cga1x1x1_16dp256b_TN_transOut_schedP2x1x2x3_bN_clmp_dynBatch_sm100f.cubin
"""

    checksums_deepgemm = """b4374f857c3066089c4ec6b5e79e785559fa2c05ce2623710b0b04bf86414a48 kernel_map.json
a0b1c2d3e4f5 kernel.fp8_m_grouped_gemm.007404769193.cubin
d7e8f9a0b1c2 kernel.fp8_m_grouped_gemm.007d9ebdca7e.cubin
e8f9a0b1c2d3 kernel.fp8_m_grouped_gemm.02acb2ba71fd.cubin
f9a0b1c2d3e4 kernel.fp8_m_grouped_gemm.0457375eb02f.cubin
"""

    # Add mock responses for checksums.txt files
    fmha_checksums_url = safe_urljoin(
        test_cubin_repository,
        safe_urljoin(artifact_paths.TRTLLM_GEN_FMHA, "checksums.txt"),
    )
    responses.add(responses.GET, fmha_checksums_url, body=checksums_fmha, status=200)

    gemm_checksums_url = safe_urljoin(
        test_cubin_repository,
        safe_urljoin(artifact_paths.TRTLLM_GEN_GEMM, "checksums.txt"),
    )
    responses.add(responses.GET, gemm_checksums_url, body=checksums_gemm, status=200)

    bmm_checksums_url = safe_urljoin(
        test_cubin_repository,
        safe_urljoin(artifact_paths.TRTLLM_GEN_BMM, "checksums.txt"),
    )
    responses.add(responses.GET, bmm_checksums_url, body=checksums_bmm, status=200)

    deepgemm_checksums_url = safe_urljoin(
        test_cubin_repository, safe_urljoin(artifact_paths.DEEPGEMM, "checksums.txt")
    )
    responses.add(
        responses.GET, deepgemm_checksums_url, body=checksums_deepgemm, status=200
    )

    # Mock DSL_FMHA checksums for the host cpu_arch.
    # Pin to x86_64 so the test is deterministic regardless of the runner arch.
    monkeypatch.setattr(artifacts, "_get_host_cpu_arch", lambda: "x86_64")
    checksums_dsl_fmha = "aabbccdd11223344 cute_dsl_fmha_bf16_h128_causal_nonpersistent_varlen_tvmffi.so\n"
    for sm_arch in artifact_paths.DSL_FMHA_ARCHS:
        subdir = safe_urljoin(artifact_paths.DSL_FMHA, f"x86_64/{sm_arch}/")
        responses.add(
            responses.GET,
            safe_urljoin(test_cubin_repository, safe_urljoin(subdir, "checksums.txt")),
            body=checksums_dsl_fmha,
            status=200,
        )

    # Pin each mocked manifest: get_checksums() verifies a manifest against
    # its pin before publishing it to the cache.
    bodies = {
        artifact_paths.TRTLLM_GEN_FMHA: checksums_fmha,
        artifact_paths.TRTLLM_GEN_GEMM: checksums_gemm,
        artifact_paths.TRTLLM_GEN_BMM: checksums_bmm,
        artifact_paths.DEEPGEMM: checksums_deepgemm,
        **{
            safe_urljoin(artifact_paths.DSL_FMHA, f"x86_64/{sm_arch}/"): (
                checksums_dsl_fmha
            )
            for sm_arch in artifact_paths.DSL_FMHA_ARCHS
        },
    }
    for subdir, body in bodies.items():
        monkeypatch.setitem(
            artifacts.CheckSumHash.map_checksums,
            safe_urljoin(subdir, "checksums.txt"),
            hashlib.sha256(body.encode()).hexdigest(),
        )

    cubin_files = list(get_subdir_file_list())

    # Extract just the file paths from the (path, checksum) tuples
    cubin_file_paths = [path for path, _ in cubin_files]

    # Check that all the cubin's are in there.
    for expected_file_name in expected_gemm_cubin_files:
        expected_file_path = safe_urljoin(
            artifact_paths.TRTLLM_GEN_GEMM, expected_file_name
        )
        assert any(expected_file_path in url for url in cubin_file_paths), (
            f"Expected cubin file '{expected_file_path}' not found in cubin file list"
        )

    for expected_file_name in expected_fmha_cubin_files:
        expected_file_path = safe_urljoin(
            artifact_paths.TRTLLM_GEN_FMHA, expected_file_name
        )
        assert any(expected_file_path in url for url in cubin_file_paths), (
            f"Expected cubin file '{expected_file_path}' not found in cubin file list"
        )

    for expected_file_name in expected_bmm_cubin_files:
        expected_file_path = safe_urljoin(
            artifact_paths.TRTLLM_GEN_BMM, expected_file_name
        )
        assert any(expected_file_path in url for url in cubin_file_paths), (
            f"Expected cubin file '{expected_file_path}' not found in cubin file list"
        )

    for expected_file_name in expected_deepgemm_cubin_files:
        expected_file_path = safe_urljoin(artifact_paths.DEEPGEMM, expected_file_name)
        assert any(expected_file_path in url for url in cubin_file_paths), (
            f"Expected cubin file '{expected_file_path}' not found in cubin file list"
        )

    # Check that the meta info headers are included (note the inconsistent casing in the actual function)
    # Capitalization is inconsistent in the actual filenames, so we check for both variants.
    meta_info_headers = [
        url
        for url in cubin_file_paths
        if "include/flashInferMetaInfo.h" in url
        or "include/flashinferMetaInfo.h" in url
    ]
    # FMHA, GEMM, BMM.
    assert len(meta_info_headers) == 3, (
        f"Meta info headers count mismatch. Expected 3, got {len(meta_info_headers)}. Headers found: {meta_info_headers}"
    )

    by_path = dict(cubin_files)
    assert len(by_path) == len(cubin_files), "duplicate paths in cubin file list"

    # The list comes from the manifests alone: no HTML directory index is
    # fetched, and only .cubin/.h/.so entries (plus the manifests) are listed.
    requested = [call.request.url for call in responses.calls]
    assert all(url.endswith("checksums.txt") for url in requested), requested
    assert safe_urljoin(artifact_paths.DEEPGEMM, "kernel_map.json") not in by_path

    # cute-dsl FMHA kernels are .so files (#4432): listed for every arch of the
    # host CPU, and left out for the OS-independent flashinfer-cubin wheel.
    dsl_so = "cute_dsl_fmha_bf16_h128_causal_nonpersistent_varlen_tvmffi.so"
    expected_so = {
        safe_urljoin(artifact_paths.DSL_FMHA, f"x86_64/{sm_arch}/{dsl_so}")
        for sm_arch in artifact_paths.DSL_FMHA_ARCHS
    }
    assert {path for path in by_path if path.endswith(".so")} == expected_so
    assert all(by_path[path] == "aabbccdd11223344" for path in expected_so)
    without_so = dict(get_subdir_file_list(include_shared_objects=False))
    assert not any(path.endswith(".so") for path in without_so)
    assert set(by_path) - set(without_so) == expected_so
    fmha_cubins = {
        path.rsplit("/", 1)[1]
        for path in by_path
        if path.startswith(artifact_paths.TRTLLM_GEN_FMHA) and path.endswith(".cubin")
    }
    assert fmha_cubins == expected_fmha_cubin_files


@responses.activate
def test_get_checksums_reuses_pinned_cached_manifest(monkeypatch, tmp_path):
    """A cached manifest whose sha256 matches its pin is used without a request."""
    from flashinfer import artifacts

    subdir = "pin-a/"
    manifest = b"abc123 kernel.cubin\n"
    cubin_dir = tmp_path / "cubins"
    cached = cubin_dir / safe_urljoin(subdir, "checksums.txt")
    cached.parent.mkdir(parents=True)
    cached.write_bytes(manifest)
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBINS_REPOSITORY", "https://example/")
    monkeypatch.setitem(
        artifacts.CheckSumHash.map_checksums,
        safe_urljoin(subdir, "checksums.txt"),
        hashlib.sha256(manifest).hexdigest(),
    )

    checksums = artifacts.get_checksums([subdir])
    assert checksums == {safe_urljoin(subdir, "kernel.cubin"): "abc123"}
    assert len(responses.calls) == 0


def test_get_checksums_keys_by_full_path(monkeypatch, tmp_path):
    """Two pins shipping the same kernel filename must keep separate hashes.

    Keying the checksum map by bare filename let whichever subdir was processed
    last overwrite the earlier one, which then failed verification for every
    shared name.
    """
    from flashinfer import artifacts

    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setattr(artifacts, "download_file", lambda *args, **kwargs: False)

    shared_name = "kernel.fp8_m_grouped_gemm.007d9ebdca7e.cubin"
    for subdir, sha in (("pin-a/", "aaaa1111"), ("pin-b/", "bbbb2222")):
        cached = cubin_dir / safe_urljoin(subdir, "checksums.txt")
        cached.parent.mkdir(parents=True)
        cached.write_text(f"{sha} {shared_name}\n")

    checksums = artifacts.get_checksums(["pin-a/", "pin-b/"])
    assert checksums == {
        safe_urljoin("pin-a/", shared_name): "aaaa1111",
        safe_urljoin("pin-b/", shared_name): "bbbb2222",
    }


def test_download_artifacts_reuses_checksum_verified_cache(monkeypatch, tmp_path):
    """Valid cached artifacts are reused; missing or corrupt files are fetched."""
    from flashinfer import artifacts

    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBINS_REPOSITORY", "https://example/")

    payloads = {
        "pin/cached.cubin": b"already cached",
        "pin/corrupt.cubin": b"replacement",
        "pin/missing.cubin": b"downloaded",
    }
    cubin_files = [
        (name, hashlib.sha256(payload).hexdigest())
        for name, payload in payloads.items()
    ]
    monkeypatch.setattr(artifacts, "get_subdir_file_list", lambda *_: iter(cubin_files))

    cached_path = cubin_dir / "pin/cached.cubin"
    cached_path.parent.mkdir(parents=True)
    cached_path.write_bytes(payloads["pin/cached.cubin"])
    (cubin_dir / "pin/corrupt.cubin").write_bytes(b"bad cache entry")
    stale_path = cubin_dir / "old-pin/stale.cubin"
    stale_path.parent.mkdir(parents=True)
    stale_path.write_bytes(b"stale cache entry")

    downloads = []

    def fake_download(source, destination, **_kwargs):
        name = source.removeprefix("https://example/")
        downloads.append(name)
        destination_path = Path(destination)
        destination_path.write_bytes(payloads[name])
        return True

    monkeypatch.setattr(artifacts, "download_file", fake_download)

    artifacts.download_artifacts()

    assert downloads == ["pin/corrupt.cubin", "pin/missing.cubin"]
    for name, payload in payloads.items():
        assert (cubin_dir / name).read_bytes() == payload
    assert not stale_path.exists()
    assert not stale_path.parent.exists()


def _single_artifact(monkeypatch, artifacts, tmp_path, payload=b"downloaded"):
    """Point download_artifacts at one fake artifact under tmp_path."""
    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBINS_REPOSITORY", "https://example/")
    monkeypatch.setenv("FLASHINFER_CUBIN_DOWNLOAD_THREADS", "1")
    monkeypatch.setattr(
        artifacts,
        "get_subdir_file_list",
        lambda *_: iter([("pin/file.cubin", hashlib.sha256(payload).hexdigest())]),
    )
    return cubin_dir


def test_download_artifacts_retries_within_retry_window(monkeypatch, tmp_path):
    """Retry window keeps retrying failed downloads until one succeeds."""
    from flashinfer import artifacts

    payload = b"downloaded"
    cubin_dir = _single_artifact(monkeypatch, artifacts, tmp_path, payload)
    monkeypatch.setenv("FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS", "60")
    monkeypatch.setattr(artifacts.time, "sleep", lambda _seconds: None)

    attempts = {"count": 0}

    def flaky_download(_source, destination, **kwargs):
        attempts["count"] += 1
        if attempts["count"] < 3:
            return False
        Path(destination).write_bytes(payload)
        assert kwargs["session"] is not None
        return True

    monkeypatch.setattr(artifacts, "download_file", flaky_download)

    artifacts.download_artifacts()

    assert attempts["count"] == 3
    assert (cubin_dir / "pin/file.cubin").read_bytes() == payload


def test_download_artifacts_backs_off_exponentially_between_retries(
    monkeypatch, tmp_path
):
    """Retries back off exponentially and saturate at the cap.

    A long retry window must not become a high-frequency poll of an endpoint we
    already believe is congested, so pin the cadence rather than just the fact
    that a retry happens.
    """
    from flashinfer import artifacts

    payload = b"downloaded"
    _single_artifact(monkeypatch, artifacts, tmp_path, payload)
    monkeypatch.setenv("FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS", "86400")

    sleeps: list[float] = []
    monkeypatch.setattr(artifacts.time, "sleep", sleeps.append)
    # Drop the jitter so the exponential schedule is exact; jitter only widens
    # each delay to uniform[cap, 2*cap].
    monkeypatch.setattr(artifacts.random, "uniform", lambda _a, _b: 0.0)

    attempts = {"count": 0}

    def flaky_download(_source, destination, **_kwargs):
        attempts["count"] += 1
        if attempts["count"] < 8:
            return False
        Path(destination).write_bytes(payload)
        return True

    monkeypatch.setattr(artifacts, "download_file", flaky_download)

    artifacts.download_artifacts()

    assert sleeps == [5.0, 10.0, 20.0, 40.0, 80.0, 150.0, 150.0]


def test_download_artifacts_does_not_retry_without_retry_window(monkeypatch, tmp_path):
    """Without a window, a failed download is reported immediately."""
    from flashinfer import artifacts

    _single_artifact(monkeypatch, artifacts, tmp_path)
    monkeypatch.delenv("FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS", raising=False)

    attempts = {"count": 0}

    def failing_download(_source, _destination, **_kwargs):
        attempts["count"] += 1
        return False

    monkeypatch.setattr(artifacts, "download_file", failing_download)
    monkeypatch.setattr(
        artifacts.time, "sleep", lambda _s: pytest.fail("slept without a retry window")
    )

    with pytest.raises(RuntimeError, match="Failed to download cubins"):
        artifacts.download_artifacts()

    assert attempts["count"] == 1


def test_download_artifacts_fails_when_retry_window_expires(monkeypatch, tmp_path):
    """Download fails once the retry window deadline is exceeded."""
    from flashinfer import artifacts

    _single_artifact(monkeypatch, artifacts, tmp_path)
    monkeypatch.setenv("FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS", "600")
    monkeypatch.setattr(artifacts.time, "sleep", lambda _seconds: None)

    # Advance a fake clock past the window instead of sleeping through it.
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        now = clock["now"]
        clock["now"] += 300.0
        return now

    monkeypatch.setattr(artifacts.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(artifacts, "download_file", lambda *_args, **_kwargs: False)

    with pytest.raises(RuntimeError, match="Failed to download cubins: pin/file.cubin"):
        artifacts.download_artifacts()


def test_download_artifacts_invalid_retry_window_env_raises(monkeypatch, tmp_path):
    """Invalid retry-window env values fail with a clear config error."""
    from flashinfer import artifacts

    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setenv("FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS", "abc")
    monkeypatch.setattr(artifacts, "get_subdir_file_list", lambda *_: iter([]))

    with pytest.raises(
        RuntimeError, match="Invalid FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS value"
    ):
        artifacts.download_artifacts()


def test_download_artifacts_negative_retry_window_env_raises(monkeypatch, tmp_path):
    """Negative retry-window values are rejected."""
    from flashinfer import artifacts

    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setenv("FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS", "-1")
    monkeypatch.setattr(artifacts, "get_subdir_file_list", lambda *_: iter([]))

    with pytest.raises(
        RuntimeError, match="Invalid FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS value"
    ):
        artifacts.download_artifacts()


def test_download_artifacts_reports_worker_exception_with_artifact_name(
    monkeypatch, tmp_path
):
    """Unexpected worker exceptions are reported as failed artifact names."""
    from flashinfer import artifacts

    _single_artifact(monkeypatch, artifacts, tmp_path)
    monkeypatch.delenv("FLASHINFER_CUBIN_RETRY_WINDOW_SECONDS", raising=False)

    def raising_download(_source, _destination, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(artifacts, "download_file", raising_download)

    with pytest.raises(
        RuntimeError, match=r"Failed to download cubins: pin/file\.cubin \(RuntimeError"
    ):
        artifacts.download_artifacts()


def test_download_artifacts_rejects_bad_download_after_cache_miss(
    monkeypatch, tmp_path
):
    """A successful HTTP result still must match the expected checksum."""
    from flashinfer import artifacts

    cubin_dir = tmp_path / "cubins"
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBIN_DIR", cubin_dir)
    monkeypatch.setattr(artifacts, "FLASHINFER_CUBINS_REPOSITORY", "https://example/")
    monkeypatch.setattr(
        artifacts,
        "get_subdir_file_list",
        lambda *_: iter([("pin/file.cubin", hashlib.sha256(b"expected").hexdigest())]),
    )

    def fake_download(_source, destination, **_kwargs):
        Path(destination).write_bytes(b"unexpected")
        return True

    monkeypatch.setattr(artifacts, "download_file", fake_download)

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        artifacts.download_artifacts()
