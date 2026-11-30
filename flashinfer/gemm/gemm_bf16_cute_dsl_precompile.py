"""Precompile BF16 CuTe-DSL GEMM tactics into the CuTe-DSL disk cache.

The ``backend="cute-dsl"`` runners of ``mm_bf16`` (direct, warp split-K and
cluster split-K) compile one kernel per tactic, so the first autotune of a
shape spends most of its time in ``cute.compile``. Before the sequential GPU
profiling loop, :func:`precompile_bf16_cute_dsl_tactics` compiles the tactics
that are not on disk yet in worker interpreters. The parent then loads them
from the disk cache on first use, as a later process would.

Like the mm_fp4 precompiler's pool, the workers belong to the outermost
autotune context (``get_tuning_resource``), so a tuning pass starts them once.
Like the MXFP8 precompiler, each worker is a fresh interpreter started through
a dedicated entry point: a spawn ``multiprocessing`` pool would reexecute the
application's ``__main__`` in every worker. TP ranks on one host compile under
one file lock: the first rank compiles, the others find the published kernels
on disk and start no workers.
"""

import collections
import contextlib
import hashlib
import logging
import os
import pickle
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
from filelock import FileLock

from ..utils import get_device_index
from .gemm_mm_fp4_cute_dsl import _available_host_memory_bytes

logger = logging.getLogger(__name__)

#: Kernel modules by family, as named in the precompile payloads.
_FAMILY_MODULES = {
    "direct": "flashinfer.gemm.kernels.dense_bf16_gemm_direct",
    "warp_splitk": "flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk",
    "splitk": "flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk",
}


def _get_bf16_cute_dsl_compile_workers() -> int:
    """Compile workers: FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS (default 4),
    capped by the usable CPUs and by host memory at 1 GiB per worker."""
    workers = int(os.environ.get("FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS", "4"))
    if workers <= 1:
        return workers
    cpu_count = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    available = _available_host_memory_bytes()
    memory_cap = workers if available is None else available // (1 << 30)
    return min(workers, cpu_count, memory_cap)


def _module_args(family: str, params: dict):
    """The family's kernel module and ``params`` with dtype and tactic typed."""
    import importlib

    module = importlib.import_module(_FAMILY_MODULES[family])
    args = dict(params, dtype=getattr(torch, params["dtype"].removeprefix("torch.")))
    if family == "direct":
        args["tactic"] = module.DirectTactic(*params["tactic"])
    elif family == "warp_splitk":
        args["tactic"] = module.WarpSplitKTactic(*params["tactic"])
    else:
        args["tactic"] = module.SplitKTactic(*params["tactic"])
        args["leading_dims"] = tuple(params["leading_dims"])
    return module, args


def _bf16_cute_dsl_precompile_worker(payload):
    name = payload["kernel_name"]
    try:
        torch.cuda.set_device(payload["device_index"])
        from ..jit.cute_dsl_core import JitSpecCuteDsl

        module, args = _module_args(payload["family"], payload["params"])

        spec = JitSpecCuteDsl(
            payload["module_name"],
            name,
            module._make_compile_fn(**args),
            payload["source_sha256"],
            enable_tvm_ffi=False,
        )
        spec.compile_and_persist(force=False)
        return name, None
    except Exception as exc:  # noqa: BLE001 -- forward compiles missing kernels
        return name, f"{type(exc).__name__}: {exc}"


#: Set in a worker's environment to the file descriptor of its result pipe;
#: precompilation is a no-op in workers.
_WORKER_ENV = "FLASHINFER_BF16_CUTE_DSL_PRECOMPILE_WORKER_FD"


def _worker_main() -> None:
    """Compile the payloads read from stdin; write each result to the pipe."""
    with os.fdopen(int(os.environ[_WORKER_ENV]), "wb") as results:
        while True:
            try:
                payload = pickle.load(sys.stdin.buffer)
            except EOFError:
                return
            pickle.dump(_bf16_cute_dsl_precompile_worker(payload), results)
            results.flush()


class _CompileWorkers:
    """Worker interpreters fed one payload at a time from a shared queue."""

    _ENTRY = (
        "import pickle, sys; sys.path = pickle.load(sys.stdin.buffer); "
        "from flashinfer.gemm.gemm_bf16_cute_dsl_precompile import _worker_main; "
        "_worker_main()"
    )

    def __init__(self, workers: int) -> None:
        logger.info("[bf16 cute-dsl] starting %d compile workers", workers)
        self._workers = []
        try:
            for _ in range(workers):
                read_fd, write_fd = os.pipe()
                try:
                    # The caller's import paths: editable/source installs load
                    # the same FlashInfer in the workers.
                    proc = subprocess.Popen(
                        [sys.executable, "-c", self._ENTRY],
                        stdin=subprocess.PIPE,
                        pass_fds=(write_fd,),
                        env=dict(os.environ, **{_WORKER_ENV: str(write_fd)}),
                    )
                finally:
                    os.close(write_fd)
                self._workers.append((proc, os.fdopen(read_fd, "rb")))
                pickle.dump(sys.path, proc.stdin)
                proc.stdin.flush()
        except BaseException:
            self.close()
            raise

    def map(self, payloads: list) -> list:
        queue = collections.deque(payloads)
        lock = threading.Lock()
        results: list = []

        def drive(proc, out):
            while True:
                with lock:
                    if not queue:
                        return
                    payload = queue.popleft()
                pickle.dump(payload, proc.stdin)
                proc.stdin.flush()
                result = pickle.load(out)  # EOFError if the worker died
                with lock:
                    results.append(result)

        with ThreadPoolExecutor(max_workers=len(self._workers)) as pool:
            for future in [pool.submit(drive, *worker) for worker in self._workers]:
                future.result()
        return results

    def close(self) -> None:
        for proc, out in self._workers:
            with contextlib.suppress(OSError):
                proc.stdin.close()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            out.close()
        self._workers = []


@contextlib.contextmanager
def _compile_workers(workers: int):
    pool = _CompileWorkers(workers)
    try:
        yield pool
    finally:
        pool.close()


def _run_bf16_cute_dsl_precompile_pool(payloads, workers: int, device_index: int):
    from ..autotuner._resources import get_tuning_resource

    logger.info("[bf16 cute-dsl] precompiling %d kernels", len(payloads))
    pool = get_tuning_resource(
        ("bf16_cute_dsl_compile_workers", device_index),
        lambda: _compile_workers(workers),
    )
    if pool is None:  # outside an autotune context: workers for this call only
        with _compile_workers(min(workers, len(payloads))) as pool:
            results = pool.map(payloads)
    else:
        results = pool.map(payloads)
    for name, error in results:
        if error is not None:
            logger.warning(
                "[bf16 cute-dsl] precompile failed for %s: %s; compiling on demand",
                name,
                error,
            )


def precompile_bf16_cute_dsl_tactics(requests, device) -> None:
    """Compile the not-yet-cached kernels of ``requests`` in parallel.

    ``requests`` lists ``(family, params)`` pairs: ``params`` are the keyword
    arguments of the family module's ``_make_compile_fn`` without
    ``device_index`` (dtype as its name, tactic as a tuple). Requests that map
    to the same on-disk kernel are compiled once. Failures are not fatal: a
    kernel missing from the disk cache compiles in-process on first use.
    """
    from ..jit.core import get_tmpdir
    from ..jit.cute_dsl_core import (
        JitSpecCuteDsl,
        _hash_source_files,
        cute_dsl_cache_disabled,
    )

    if (
        os.environ.get("FLASHINFER_DISABLE_JIT")
        or os.environ.get(_WORKER_ENV)
        or cute_dsl_cache_disabled()
        or _get_bf16_cute_dsl_compile_workers() <= 1
    ):
        return
    device_index = get_device_index(device)
    # The module directories and the compilation target follow the current device.
    with torch.cuda.device(device_index):
        candidates = {}
        source_hashes = {}
        modules = set()
        for family, params in requests:
            module, name_args = _module_args(family, params)
            if family not in source_hashes:
                source_hashes[family] = _hash_source_files(module._cache_key_files())
            if family == "splitk":
                name_args["arch"] = module._arch(device_index)
            name = module._disk_kernel_name(**name_args)
            spec = JitSpecCuteDsl(
                module._DISK_MODULE,
                name,
                None,
                source_hashes[family],
                enable_tvm_ffi=False,
            )
            modules.add(str(spec.module_dir))
            candidates[(module._DISK_MODULE, name)] = dict(
                family=family,
                module_name=module._DISK_MODULE,
                kernel_name=name,
                device_index=device_index,
                params=dict(params, device_index=device_index),
                source_sha256=source_hashes[family],
            )

        def uncached():
            return [
                payload
                for payload in candidates.values()
                if not JitSpecCuteDsl(
                    payload["module_name"],
                    payload["kernel_name"],
                    None,
                    payload["source_sha256"],
                    enable_tvm_ffi=False,
                ).is_compiled
            ]

        # One new kernel is cheaper to compile in the caller.
        if len(uncached()) < 2:
            return
        cache_identity = hashlib.sha256(
            "\n".join(sorted(modules)).encode()
        ).hexdigest()[:16]
        # TP ranks on one host compile one at a time. Disk entries are checked
        # again after acquiring the lock, so waiting ranks neither compile the
        # kernels another rank has just published nor start a pool for them.
        with FileLock(
            get_tmpdir() / f"bf16_cute_dsl_{cache_identity}.precompile.lock",
            thread_local=False,
        ):
            payloads = uncached()
            if len(payloads) > 1:
                _run_bf16_cute_dsl_precompile_pool(
                    payloads, _get_bf16_cute_dsl_compile_workers(), device_index
                )
