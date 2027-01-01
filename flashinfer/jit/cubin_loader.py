"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import ctypes
import hashlib
import logging
import os
import pathlib
import random
from urllib.parse import urljoin
import shutil
import time
from typing import TYPE_CHECKING, Sequence, Union
import uuid

import filelock

if TYPE_CHECKING:
    import requests  # type: ignore[import-untyped]

from . import env as jit_env
from .core import logger
from .env import FLASHINFER_CUBIN_DIR
from .windows_header_overlay import get_windows_header_overlay

# This is the storage path for the cubins, it can be replaced
# with a local path for testing.
FLASHINFER_CUBINS_REPOSITORY = os.environ.get(
    "FLASHINFER_CUBINS_REPOSITORY",
    "https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local/",
)


def safe_urljoin(base, path):
    """Join URLs ensuring base is treated as a directory."""
    if not base.endswith("/"):
        base += "/"
    return urljoin(base, path)


def _log_error_response(response) -> None:
    """Log an HTTP error response's headers and body at DEBUG level.

    edge.urm.nvidia.com sits behind Akamai, which can reject a request (e.g. on
    a rate or bot rule) before it reaches Artifactory. Its error page carries a
    "Reference #" that the edge team needs to find the rule that fired, and the
    response is gone once the retry loop moves on. This stays at DEBUG so it is
    kept out of normal client logs; CI runs set FLASHINFER_LOGGING_LEVEL=DEBUG
    and archive flashinfer_jit.log to retain it.
    """
    if response is None or not logger.isEnabledFor(logging.DEBUG):
        return
    headers = "".join(f"\n  {k}: {v}" for k, v in response.headers.items())
    logger.debug(
        "HTTP %d response from %s\nheaders:%s\nbody:\n%s",
        response.status_code,
        response.url,
        headers,
        response.text,
    )


# How long a process waits for another process downloading the same artifact.
# The slowest downloads seen in CI took about 3 minutes; this leaves headroom
# while a holder that is stuck (not dead) still ends in an error, not a hang.
DOWNLOAD_LOCK_TIMEOUT_SECONDS = 900.0

# (connect, read) seconds. The read timeout bounds a stall between chunks, not
# the whole transfer: the CDN edge pauses large files (tens of MB) for more than
# 10 s under CI load, which failed all retries of a 10 s timeout.
DOWNLOAD_TIMEOUT_SECONDS = (10.0, 60.0)


def download_file(
    source: str,
    destination: str,
    retries: int = 4,
    delay: int = 5,
    timeout: float | tuple[float, float] = DOWNLOAD_TIMEOUT_SECONDS,
    lock_timeout: float | None = None,
    session: "requests.Session | None" = None,
    *,
    expected_sha256: str | None = None,
) -> bool | None:
    """
    Downloads a file from a URL or copies from a local path to a destination.
    If the filesystem supports atomic file rename operations, the destination file is
    either written completely or not at all with respect to concurrent access.

    Parameters:
    - source (str): The URL or local file path of the file to download.
    - destination (str): The local file path to save the downloaded/copied file.
    - retries (int): Number of retry attempts for URL downloads (default: 3).
    - delay (int): Initial delay in seconds for exponential backoff (default: 5).
    - timeout (float | tuple[float, float]): requests timeout in seconds, a
      single value or (connect, read) (default: DOWNLOAD_TIMEOUT_SECONDS).
    - lock_timeout (float | None): Timeout in seconds for the file lock. None
      uses DOWNLOAD_LOCK_TIMEOUT_SECONDS (900): long enough for a concurrent
      download of a large artifact, bounded so a stuck holder cannot hang
      the waiter. A negative value waits indefinitely.
    - expected_sha256 (str | None): Reuse a matching cached file after acquiring
      the lock. None preserves unconditional download/copy behavior.

    Returns:
    - bool: True if download or copy is successful, False otherwise.
    """

    import requests  # type: ignore[import-untyped]

    if session is None:
        session = requests.Session()

    if lock_timeout is None:
        lock_timeout = DOWNLOAD_LOCK_TIMEOUT_SECONDS
    lock_path = f"{destination}.lock"  # Lock file path
    lock = filelock.FileLock(lock_path, timeout=lock_timeout)

    try:
        with lock:
            logger.info(f"Acquired lock for {destination}")

            # Another worker may have populated the cache while we waited.
            # Preserve that file's identity for readers such as the compiler.
            if (
                expected_sha256 is not None
                and load_cubin(destination, expected_sha256) is not None
            ):
                return True

            temp_path = f"{destination}.{uuid.uuid4().hex}.tmp"

            # Handle local file copy
            if os.path.exists(source):
                try:
                    shutil.copy(source, temp_path)
                    os.replace(temp_path, destination)  # Atomic rename
                    logger.info(f"File copied successfully: {destination}")
                    return True
                except Exception as e:
                    logger.error(f"Failed to copy local file: {e}")
                    return False
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            # Handle URL downloads with exponential backoff
            for attempt in range(retries):
                try:
                    response = session.get(source, timeout=timeout)
                    response.raise_for_status()

                    with open(temp_path, "wb") as file:
                        file.write(response.content)

                    # Atomic rename to prevent readers from seeing partial writes
                    os.replace(temp_path, destination)

                    logger.info(
                        f"File downloaded successfully: {source} -> {destination}"
                    )
                    return True

                except requests.exceptions.RequestException as e:
                    logger.warning(
                        f"Downloading {source}: attempt {attempt + 1} failed: {e}"
                    )
                    _log_error_response(e.response)

                    if attempt < retries - 1:
                        # Equal jitter: uniform[cap, 2*cap] with cap=base*2^attempt.
                        # Preserves an exponentially-growing lower bound on the delay
                        # so retries adapt to sustained congestion, while still
                        # decorrelating the 4 parallel download threads (and many CI
                        # runners) hitting the same CDN edge.
                        backoff_cap = delay * (2**attempt)
                        backoff_delay = backoff_cap + random.uniform(0, backoff_cap)  # noqa: S311
                        logger.info(f"Retrying in {backoff_delay:.2f} seconds...")
                        time.sleep(backoff_delay)
                    else:
                        logger.error("Max retries reached. Download failed.")
                        return False
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

    except filelock.Timeout:
        logger.error(
            f"Failed to acquire lock for {destination} within {lock_timeout} seconds."
        )
        return False

    return None


def get_meta_hash(
    checksums_bytes: bytes, target_file: str = "flashinferMetaInfo.h"
) -> str:
    """
    Parse the checksums.txt file and get the hash of corresponding flashinferMetaInfo.h file
    """
    checksums_lines = checksums_bytes.decode("utf-8").splitlines()
    for line in checksums_lines:
        sha256, filename = line.strip().split()
        # Match on path segment boundary to avoid substring collisions
        # (e.g. "Enums.h" must not match "BatchedGemmEnums.h")
        if filename.lower() == target_file.lower() or filename.lower().endswith(
            "/" + target_file.lower()
        ):
            return sha256
    raise ValueError("Invalid checksums.txt, no flashinferMetaInfo.h found")


def verify_cubin(cubin_path: str, expected_sha256: str) -> bool:
    """
    Verify the cubin file against the sha256 checksum.
    """
    with open(cubin_path, "rb") as f:
        data = f.read()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != expected_sha256:
        logger.warning(
            f"sha256 mismatch (expected {expected_sha256} actual {actual_sha256}) for {cubin_path}"
        )
        return False
    return True


def load_cubin(cubin_path: str, sha256: str) -> bytes | None:
    """
    Load a cubin from the provided local path and
    ensure that the sha256 signature matches.

    Return its bytes (which may be empty) on success, or None on failure.
    """
    logger.debug(f"Loading from {cubin_path}")
    try:
        with open(cubin_path, mode="rb") as f:
            cubin = f.read()
            if os.getenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED"):
                return cubin
            m = hashlib.sha256()
            m.update(cubin)
            actual_sha = m.hexdigest()
            if sha256 == actual_sha:
                return cubin
            logger.warning(
                f"sha256 mismatch (expected {sha256} actual {actual_sha}) for {cubin_path}"
            )
    except Exception as e:
        logger.debug(f"Cannot read {cubin_path}: {e}")
    return None


def get_artifact(
    file_name: str, sha256: str, session: "requests.Session | None" = None
) -> bytes:
    """Load an artifact (cubin, header, checksum, etc.) from the local cache.

    Checks ``FLASHINFER_CUBIN_DIR / file_name`` first.  If the file is missing
    or its SHA-256 doesn't match, it is downloaded from
    ``FLASHINFER_CUBINS_REPOSITORY``.

    Returns the file contents as bytes, or empty bytes on failure.
    """
    local_path = str(FLASHINFER_CUBIN_DIR / file_name)
    data = load_cubin(local_path, sha256)
    if data is not None:
        return data

    if os.getenv("FLASHINFER_NO_DOWNLOAD"):
        raise RuntimeError(
            f"Artifact not found locally: {file_name} "
            f"(looked at {local_path}). "
            f"FLASHINFER_NO_DOWNLOAD is set — refusing to download. "
            f"This means flashinfer-cubin is missing this file."
        )

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    uri = safe_urljoin(FLASHINFER_CUBINS_REPOSITORY, file_name)
    logger.info(f"Fetching {file_name} from {uri}")
    download_file(uri, local_path, session=session, expected_sha256=sha256)
    return load_cubin(local_path, sha256) or b""


# Backward-compatible alias
get_cubin = get_artifact


def ensure_symlink(
    link: Union[str, pathlib.Path], target: Union[str, pathlib.Path]
) -> None:
    """Create or update a symlink, removing any stale file/directory at *link*.

    This is used to map C++ include paths (e.g.
    ``GEN_SRC_DIR/flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export``) to the
    staged headers or the canonical artifact directory.
    """
    link = pathlib.Path(link)
    target = pathlib.Path(target)

    link.parent.mkdir(parents=True, exist_ok=True)
    lock_path = str(link) + ".lock"
    lock = filelock.FileLock(lock_path, timeout=60)
    with lock:
        if link.is_symlink() and link.resolve() == target.resolve():
            return  # already correct
        # Replace existing symlinks/files atomically via a temporary sibling
        # symlink + os.replace so concurrent readers never observe ENOENT.
        # Only a pre-existing real directory must be removed first because
        # os.replace cannot overwrite a directory with a symlink.
        if not link.is_symlink() and link.is_dir():
            shutil.rmtree(link)
        tmp_link = link.parent / f".{link.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            tmp_link.symlink_to(target)
            os.replace(tmp_link, link)
        except BaseException:
            tmp_link.unlink(missing_ok=True)
            raise


def _staged_headers_match(
    staged_dir: pathlib.Path, entries: list[tuple[pathlib.PurePosixPath, bytes]]
) -> bool:
    """Return True if *staged_dir* already holds exact bytes for all *entries*."""
    if not staged_dir.is_dir():
        return False
    for rel, expected in entries:
        dst = staged_dir.joinpath(*rel.parts)
        try:
            if not dst.is_file() or dst.read_bytes() != expected:
                return False
        except OSError:
            return False
    return True


def stage_export_headers(
    source_dir: Union[str, pathlib.Path],
    headers: Sequence[str],
    gen_src_dir: Union[str, pathlib.Path],
    *,
    include_prefix: str = "",
) -> pathlib.Path:
    """Return a content-addressed include root with headers under *include_prefix*.

    Staging into the shared workspace decouples workspace symlinks from
    process-local ``FLASHINFER_CUBIN_DIR`` paths (such as short-lived
    virtualenvs), so exiting environments cannot leave dangling symlinks.
    """
    source_dir = pathlib.Path(source_dir)
    prefix = pathlib.PurePosixPath(include_prefix)
    if prefix.is_absolute() or ".." in prefix.parts:
        raise ValueError(f"Invalid export header include prefix: {include_prefix!r}")
    # A relative symlink target would be interpreted from the include directory,
    # not the caller's working directory when FLASHINFER_WORKSPACE_BASE is relative.
    staging_base = pathlib.Path(gen_src_dir).resolve() / "_export_headers"
    staging_base.mkdir(parents=True, exist_ok=True)

    entries: list[tuple[pathlib.PurePosixPath, bytes]] = []
    hasher = hashlib.sha256()
    for header in sorted(set(headers)):
        rel = pathlib.PurePosixPath(header)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"Invalid export header relative path: {header!r}")
        src_file = source_dir.joinpath(*rel.parts)
        if not src_file.is_file():
            raise RuntimeError(
                f"Header {header} not found at {src_file}. "
                f"Try clearing the cache: rm -rf {FLASHINFER_CUBIN_DIR}"
            )
        data = src_file.read_bytes()
        dest = prefix / rel
        entries.append((dest, data))
        hasher.update(dest.as_posix().encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(len(data).to_bytes(8, "little"))
        hasher.update(data)

    digest = hasher.hexdigest()[:32]
    staged_dir = staging_base / digest
    if _staged_headers_match(staged_dir, entries):
        return staged_dir

    lock = filelock.FileLock(str(staged_dir) + ".lock", timeout=60)
    with lock:
        if _staged_headers_match(staged_dir, entries):
            return staged_dir
        tmp_dir = staging_base / f".{digest}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            tmp_dir.mkdir(parents=True, exist_ok=False)
            for rel, data in entries:
                dst_file = tmp_dir.joinpath(*rel.parts)
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                dst_file.write_bytes(data)
            if staged_dir.is_symlink() or staged_dir.is_file():
                staged_dir.unlink()
            elif staged_dir.is_dir():
                shutil.rmtree(staged_dir)
            os.replace(tmp_dir, staged_dir)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
    return staged_dir


def verify_symlinked_headers(
    symlink_path: Union[str, pathlib.Path],
    headers: Sequence[str],
    checksums: bytes,
) -> None:
    """Verify that headers accessible through the symlink match expected checksums.

    This catches stale cached headers after e.g. ``git checkout`` to a branch
    with a different artifact version. Resolving the link once pins this
    verification pass only. Later compiler lookups can follow a new target.
    """
    symlink_path = pathlib.Path(symlink_path)
    # Resolve once so all headers in a verification pass come from a single
    # snapshot even if another process atomically updates the symlink.
    resolved_root = symlink_path.resolve()
    for header in headers:
        display_path = symlink_path / header
        header_path = resolved_root / header
        expected_hash = get_meta_hash(checksums, header)
        if not header_path.exists():
            raise RuntimeError(
                f"Header {header} not found at {display_path}. "
                f"Try clearing the cache: rm -rf {FLASHINFER_CUBIN_DIR}"
            )
        actual_hash = hashlib.sha256(header_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Header {header} at {display_path} has wrong checksum "
                f"(expected {expected_hash}, got {actual_hash}). "
                f"This can happen after switching branches. "
                f"Try clearing the cache: rm -rf {FLASHINFER_CUBIN_DIR}"
            )


def prepare_export_headers(
    export_path: str,
    headers: Sequence[str],
    include_prefix: str,
    *,
    checksum: bytes,
    module_name: str,
    gen_root: pathlib.Path,
) -> pathlib.Path:
    """Fetch and verify TRT-LLM export headers and return their compiler include root."""
    for header in headers:
        h = get_artifact(f"{export_path}/{header}", get_meta_hash(checksum, header))
        assert h, f"{header} not found"
    source = jit_env.FLASHINFER_CUBIN_DIR / export_path
    verify_symlinked_headers(source, headers, checksum)
    overlay = get_windows_header_overlay(
        source, module_name, headers, pathlib.Path(include_prefix).parts, checksum
    )
    if overlay is not None:
        return overlay

    # Put the digest on the compiler command line so Ninja rebuilds on A -> B -> A.
    include_root = stage_export_headers(
        source, headers, jit_env.FLASHINFER_GEN_SRC_DIR, include_prefix=include_prefix
    )
    verify_symlinked_headers(include_root / include_prefix, headers, checksum)
    # Keep the existing link for readers outside this build.
    ensure_symlink(gen_root / include_prefix, include_root / include_prefix)
    return include_root


def convert_to_ctypes_char_p(data: bytes):
    return ctypes.c_char_p(data)


# Keep a reference to the callback for each loaded library to prevent GC
dll_cubin_handlers = {}


def setup_cubin_loader(dll_path: str) -> None:
    """Register the Python cubin callback with a loaded native module.

    Parameters
    ----------
    dll_path : str
        Path of the native module that exports FlashInferSetCubinCallback.
    """
    if dll_path in dll_cubin_handlers:
        return

    _LIB = ctypes.CDLL(dll_path)

    # Define the correct callback type
    CALLBACK_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p)

    def get_cubin_callback(name: bytes, sha256: bytes):
        """Deliver the cubin bytes for ``name`` to the native side; never raises into native code."""
        # Both name and sha256 are bytes (c_char_p). A ctypes callback cannot
        # propagate an exception, so always hand the native side a buffer:
        # empty bytes mean the cubin is unavailable (a failed download or
        # checksum, logged by get_artifact), and the consumer's checked driver
        # load decides whether that is fatal or skippable.
        try:
            cubin = get_artifact(name.decode("utf-8"), sha256.decode("utf-8"))
        except Exception as e:
            logger.error(f"Failed to load cubin {name.decode('utf-8', 'replace')}: {e}")
            cubin = b""
        _LIB.FlashInferSetCurrentCubin(
            convert_to_ctypes_char_p(cubin), ctypes.c_int(len(cubin))
        )

    # Create the callback and keep a reference to prevent GC
    cb = CALLBACK_TYPE(get_cubin_callback)
    dll_cubin_handlers[dll_path] = cb

    _LIB.FlashInferSetCubinCallback(cb)
