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
application's ``__main__`` in every worker.

Resources: the kernels compile from fake tensors, so the workers run with no
visible GPU (no CUDA context, no device memory). One set of workers exists per
FlashInfer cache directory, i.e. across the TP ranks of a host: the process
that starts workers holds a file lock until they exit. A process that cannot
take it waits for the kernels the workers publish, compiles what it still
misses in process, and tries the lock again on its next request.

Failures are not fatal: a worker that crashes or does not answer within
``FLASHINFER_BF16_CUTE_DSL_COMPILE_TIMEOUT`` seconds is stopped, and its
kernels compile in the caller on first use. Workers exit when the caller does.
"""

import collections
import contextlib
import logging
import os
import pickle
import subprocess
import sys
import threading
import time
from concurrent.futures import Future

import _flashinfer_filelock as _native_lock
import torch
from filelock import FileLock, Timeout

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
    return cap_cute_dsl_compile_workers(
        int(os.environ.get("FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS", "4"))
    )


def cap_cute_dsl_compile_workers(workers: int, worker_gib: int = 1) -> int:
    """``workers`` capped by the usable CPUs and by host memory at ``worker_gib`` each."""
    if workers <= 0:
        return workers
    cpu_count = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    available = _available_host_memory_bytes()
    memory_cap = workers if available is None else available // (worker_gib << 30)
    return min(workers, cpu_count, memory_cap)


def _compile_timeout() -> float:
    """Seconds a worker may take for one kernel (including its start-up)."""
    return float(os.environ.get("FLASHINFER_BF16_CUTE_DSL_COMPILE_TIMEOUT", "300"))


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
        from ..jit.cute_dsl_core import JitSpecCuteDsl

        if "builder" in payload:
            # Other CuTe-DSL families: "module:function" returning compile_fn.
            import importlib

            module_path, function = payload["builder"].split(":")
            builder = getattr(importlib.import_module(module_path), function)
            compile_fn = builder(*payload["builder_args"])
            enable_tvm_ffi = payload["enable_tvm_ffi"]
        else:
            module, args = _module_args(payload["family"], payload["params"])
            compile_fn = module._make_compile_fn(**args)
            enable_tvm_ffi = False
        spec = JitSpecCuteDsl(
            payload["module_name"],
            name,
            compile_fn,
            payload["source_sha256"],
            enable_tvm_ffi=enable_tvm_ffi,
        )
        # Without a GPU the module directory follows the inherited target
        # arch; publishing anywhere else would be invisible to the caller.
        if str(spec.module_dir) != payload["module_dir"]:
            raise RuntimeError(
                f"worker cache directory {spec.module_dir} is not "
                f"{payload['module_dir']}"
            )
        spec.compile_and_persist(force=False)
        return name, None
    except Exception as exc:  # noqa: BLE001 -- forward compiles missing kernels
        return name, f"{type(exc).__name__}: {exc}"


#: Set in a worker's environment to the file descriptor of its result pipe;
#: precompilation is a no-op in workers.
_WORKER_ENV = "FLASHINFER_BF16_CUTE_DSL_PRECOMPILE_WORKER_FD"
#: Set in a worker's environment to the PID of the process that started it.
_PARENT_ENV = "FLASHINFER_BF16_CUTE_DSL_PRECOMPILE_PARENT"


def _exit_with_parent() -> None:
    """End this worker once the process that started it is gone (also if it
    was already gone when the worker started)."""
    if os.name not in ("nt", "posix"):
        return
    parent = int(os.environ[_PARENT_ENV])
    if os.name == "nt":
        import ctypes

        dll = getattr(ctypes, "WinDLL", ctypes.CDLL)
        kernel32 = dll("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            ctypes.c_uint32,
            ctypes.c_bool,
            ctypes.c_uint32,
        ]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_bool
        handle = kernel32.OpenProcess(0x00100000, False, parent)  # SYNCHRONIZE
        if not handle:
            os._exit(1)

        def watch_windows():
            try:
                kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE
            finally:
                kernel32.CloseHandle(handle)
            os._exit(1)

        threading.Thread(target=watch_windows, daemon=True).start()
        return
    if os.getppid() != parent:
        os._exit(1)

    def watch():
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _worker_main() -> None:
    """Compile the payloads read from stdin; write each result to the pipe."""
    _exit_with_parent()
    with os.fdopen(int(os.environ[_WORKER_ENV]), "wb") as results:
        while True:
            try:
                payload = pickle.load(sys.stdin.buffer)
            except EOFError:
                return
            pickle.dump(_bf16_cute_dsl_precompile_worker(payload), results)
            results.flush()


def _remove_export_temporaries(payload: dict, pid: int) -> None:
    """Remove the export temporaries a killed worker left for ``payload``
    (``JitSpecCuteDsl._export`` names them after the writing process)."""
    module_dir = payload.get("module_dir")
    if module_dir is None:
        return
    for name in (f"{payload['kernel_name']}.o.tmp.{pid}", f"meta.json.tmp.{pid}"):
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(module_dir, name))


class _CompileWorkers:
    """Worker interpreters fed one payload at a time from one shared queue.

    ``submit`` queues payloads without waiting and returns a future per
    payload; a kernel is queued once per pool, so a later request for it
    shares the first future. While work is queued or running, the pool holds
    ``busy_lock`` (if given), which other processes on the cache wait on.
    """

    _ENTRY = (
        "import os, pickle, site, sys; "
        f"os.name == 'nt' and os.environ.get({_WORKER_ENV!r}) == '1' and ("
        "sys.stdout and sys.stdout.flush(), "
        f"os.environ.__setitem__({_WORKER_ENV!r}, str(os.dup(1))), "
        "os.dup2(2, 1), "
        "site.main()"
        "); "
        "sys.path = pickle.load(sys.stdin.buffer); "
        "from flashinfer.gemm.gemm_bf16_cute_dsl_precompile import _worker_main; "
        "_worker_main()"
    )

    def __init__(self, workers: int, env: dict, busy_lock=None) -> None:
        logger.info("[bf16 cute-dsl] starting %d compile workers", workers)
        self._workers: list = []
        self._threads: list = []
        self._cond = threading.Condition()
        self._queue: collections.deque = collections.deque()
        self._futures: dict = {}
        self._outstanding = 0
        self._closing = False
        self._busy_lock = busy_lock
        try:
            for _ in range(workers):
                if os.name == "nt":
                    # Windows Popen does not support pass_fds; carry the result
                    # stream on stdout, defer site startup with -S until _ENTRY
                    # has moved fd 1 to stderr, then restore site.
                    proc = subprocess.Popen(
                        [sys.executable, "-S", "-c", self._ENTRY],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        env=dict(
                            env,
                            **{
                                _WORKER_ENV: "1",
                                _PARENT_ENV: str(os.getpid()),
                            },
                        ),
                    )
                    out = proc.stdout
                else:
                    read_fd, write_fd = os.pipe()
                    try:
                        proc = subprocess.Popen(
                            [sys.executable, "-c", self._ENTRY],
                            stdin=subprocess.PIPE,
                            pass_fds=(write_fd,),
                            env=dict(
                                env,
                                **{
                                    _WORKER_ENV: str(write_fd),
                                    _PARENT_ENV: str(os.getpid()),
                                },
                            ),
                        )
                    except BaseException:
                        os.close(read_fd)
                        raise
                    finally:
                        os.close(write_fd)
                    out = os.fdopen(read_fd, "rb")
                self._workers.append((proc, out))
                # The caller's import paths: editable/source installs load the
                # same FlashInfer in the workers. A worker that already exited
                # is noticed by its driver thread.
                with contextlib.suppress(OSError):
                    pickle.dump(sys.path, proc.stdin)
                    proc.stdin.flush()
            for worker in self._workers:
                thread = threading.Thread(target=self._drive, args=worker, daemon=True)
                thread.start()
                self._threads.append(thread)
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self._workers)

    @property
    def alive(self) -> bool:
        """Whether a worker is left to take payloads."""
        with self._cond:
            return bool(self._threads) and not self._closing

    def submit(self, payloads: list, *, urgent: bool = False) -> list:
        """Queue ``payloads``; ``urgent`` puts them, queued or new, first."""
        futures = []
        with self._cond:
            if self._closing or not self._threads:
                raise RuntimeError("the BF16 CuTe-DSL compile workers are closed")
            keys = [(p["module_name"], p["kernel_name"]) for p in payloads]
            unseen = {
                key: payload
                for key, payload in zip(keys, payloads, strict=True)
                if key not in self._futures
            }
            # Before registering futures: if this raises, none is left undriven.
            if unseen and self._outstanding == 0 and self._busy_lock is not None:
                self._busy_lock.acquire()
            new = []
            for key, payload in unseen.items():
                self._futures[key] = Future()
                new.append((payload, self._futures[key]))
            futures = [self._futures[key] for key in keys]
            self._outstanding += len(new)
            if urgent:
                wanted = set(map(id, futures))
                first = [item for item in self._queue if id(item[1]) in wanted]
                rest = [item for item in self._queue if id(item[1]) not in wanted]
                self._queue = collections.deque([*first, *new, *rest])
            else:
                self._queue.extend(new)
            self._cond.notify_all()
        return futures

    def _finish(self, items: list) -> None:
        """Resolve ``items`` (``(future, result)``); release the busy lock when idle."""
        for future, result in items:
            future.set_result(result)
            name, error = result
            if error is not None:
                logger.warning(
                    "[bf16 cute-dsl] precompile failed for %s: %s; compiling on demand",
                    name,
                    error,
                )
        with self._cond:
            self._outstanding -= len(items)
            if self._outstanding == 0 and self._busy_lock is not None:
                self._busy_lock.release()

    def _drive(self, proc, out) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closing:
                    self._cond.wait()
                if not self._queue:
                    return
                payload, future = self._queue.popleft()
            # The whole exchange has a deadline: killing the worker ends a
            # blocked write or a (partial) read with an error.
            deadline = threading.Timer(_compile_timeout(), proc.kill)
            deadline.start()
            try:
                pickle.dump(payload, proc.stdin)
                proc.stdin.flush()
                result = pickle.load(out)
            except Exception as exc:  # noqa: BLE001 -- the worker died or hangs
                proc.kill()
                proc.wait()
                _remove_export_temporaries(payload, proc.pid)
                self._finish(
                    [(future, (payload["kernel_name"], f"worker failed: {exc!r}"))]
                )
                with self._cond:
                    self._threads.remove(threading.current_thread())
                    # The last worker gone: nothing would take the rest.
                    orphans = list(self._queue) if not self._threads else []
                    if orphans:
                        self._queue.clear()
                if orphans:
                    self._finish(
                        [
                            (f, (p["kernel_name"], "no compile worker left"))
                            for p, f in orphans
                        ]
                    )
                return
            finally:
                deadline.cancel()
            self._finish([(future, result)])

    def close(self) -> None:
        """Drop queued payloads, let running ones finish, stop the workers."""
        with self._cond:
            self._closing = True
            dropped = list(self._queue)
            self._queue.clear()
            self._cond.notify_all()
            threads = list(self._threads)
        if dropped:
            self._finish([(f, (p["kernel_name"], None)) for p, f in dropped])
        for thread in threads:
            thread.join()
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


def _worker_env(device_index: int) -> dict:
    """Environment of GPU-less workers that build what this process would."""
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL

    from ..compilation_context import CompilationContext
    from ..jit.cute_dsl_core import _WORKER_TARGET_ARCH_ENV

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    # The module target follows the requested device. The effective DSL
    # architectures can differ because CUTLASS defaults to visible device 0.
    arch = env.get(_WORKER_TARGET_ARCH_ENV) or env.get("CUTE_DSL_ARCH")
    if not arch:
        major, minor = torch.cuda.get_device_capability(device_index)
        arch = f"sm_{major}{minor}{'a' if major >= 9 else ''}"
    env[_WORKER_TARGET_ARCH_ENV] = arch
    env["CUTE_DSL_ARCH"] = CuTeDSL._get_dsl().envar.arch
    env["CUTE_EXPERIMENTAL_DSL_ARCH"] = CuteExperimentalDSL._get_dsl().envar.arch
    if "FLASHINFER_CUDA_ARCH_LIST" not in env:
        env["FLASHINFER_CUDA_ARCH_LIST"] = " ".join(
            f"{major}.{minor}"
            for major, minor in sorted(CompilationContext().TARGET_CUDA_ARCHS)
        )
    return env


def _precompile_lock_path(name: str = "bf16_cute_dsl"):
    from ..jit.core import get_tmpdir

    return get_tmpdir() / f"{name}.precompile.lock"


def _precompile_lock(name: str = "bf16_cute_dsl") -> FileLock:
    """Held while a process compiles ``name`` kernels for this cache; other
    processes wait on it and then reuse what it published."""
    return FileLock(_precompile_lock_path(name), thread_local=False)


class _BusyLock:
    """``_precompile_lock()`` as a plain descriptor lock, for the workers' busy
    lock: it is taken in the submitting thread and released in a driver thread.
    filelock 3.24.0-4.0.1 records holders per thread, so a cross-thread release
    leaves the submitting thread marked as holder and that thread's next
    blocking acquire of the path raises "Deadlock"."""

    def __init__(self) -> None:
        self._path = _precompile_lock_path()
        self._fd: int | None = None

    def acquire(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o666)
            try:
                _native_lock.lock(fd)
                held = os.fstat(fd)
                try:
                    current = os.stat(self._path)
                except FileNotFoundError:
                    current = None
            except BaseException:
                os.close(fd)
                raise
            # Some filelock releases unlink the path: a lock on the old inode
            # would not exclude a process that opens the path afresh.
            if current is not None and (held.st_dev, held.st_ino) == (
                current.st_dev,
                current.st_ino,
            ):
                self._fd = fd
                return
            _native_lock.unlock(fd)
            os.close(fd)

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                _native_lock.unlock(fd)
            finally:
                os.close(fd)


class _WorkerSlot:
    """This cache's compile workers for one autotune context, if this process
    holds the cache's worker slot.

    The slot lock is taken without waiting (waiting could deadlock ranks that
    synchronize while tuning) and held until the workers exit, so idle workers
    count too. A process that finds the slot busy tries again on its next
    request, so it starts workers once the slot owner's context has ended.
    """

    def __init__(self, workers: int, device_index: int, busy_lock=None) -> None:
        from ..jit.core import get_tmpdir

        self._lock = FileLock(
            get_tmpdir() / "bf16_cute_dsl_compile_workers.lock", thread_local=False
        )
        self._args = (workers, device_index, busy_lock)
        self._pool = None
        self._failed = False
        self._reported_busy = False
        #: Requests already queued for the background (see
        #: ``bf16_cute_dsl_scheduled``).
        self.scheduled: set = set()

    def pool(self):
        """The workers, or None while another process holds the slot or after
        the workers failed to start or all exited."""
        if self._pool is None and not self._failed:
            try:
                self._lock.acquire(timeout=0)
            except Timeout:
                if not self._reported_busy:
                    self._reported_busy = True
                    logger.info(
                        "[bf16 cute-dsl] another process runs the compile workers; "
                        "compiling missing kernels in process"
                    )
                return None
            workers, device_index, busy_lock = self._args
            try:
                self._pool = _CompileWorkers(
                    workers, _worker_env(device_index), busy_lock
                )
            except Exception as exc:  # noqa: BLE001 -- compile in process instead
                self._failed = True
                self._lock.release()
                logger.warning(
                    "[bf16 cute-dsl] cannot start compile workers (%s); "
                    "compiling in process",
                    exc,
                )
        if self._pool is not None and not self._pool.alive:
            return None
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            finally:
                self._pool = None
                self._lock.release()


@contextlib.contextmanager
def _worker_slot(workers: int, device_index: int, busy_lock=None):
    slot = _WorkerSlot(workers, device_index, busy_lock)
    try:
        yield slot
    finally:
        slot.close()


def _bf16_cute_dsl_payloads(requests, device_index: int) -> list:
    """One payload per on-disk kernel of ``requests`` that is not cached yet."""
    from ..jit.cute_dsl_core import JitSpecCuteDsl, _hash_source_files

    # The module directories and the compilation target follow the current device.
    with torch.cuda.device(device_index):
        candidates: dict[tuple[str, str], dict | None] = {}
        source_hashes = {}
        for family, params in requests:
            module, name_args = _module_args(family, params)
            if family not in source_hashes:
                source_hashes[family] = _hash_source_files(module._cache_key_files())
            name = module._disk_kernel_name(**name_args)
            key = (module._DISK_MODULE, name)
            if key in candidates:
                continue
            spec = JitSpecCuteDsl(
                module._DISK_MODULE,
                name,
                None,
                source_hashes[family],
                enable_tvm_ffi=False,
            )
            candidates[key] = None
            if spec.is_compiled:
                continue
            candidates[key] = dict(
                family=family,
                module_name=module._DISK_MODULE,
                kernel_name=name,
                module_dir=str(spec.module_dir),
                params=params,
                source_sha256=source_hashes[family],
            )
    return [payload for payload in candidates.values() if payload is not None]


def precompile_bf16_cute_dsl_tactics(requests, device, *, wait: bool = True) -> None:
    """Compile the not-yet-cached kernels of ``requests`` in parallel.

    ``requests`` lists ``(family, params)`` pairs: ``params`` are the keyword
    arguments of the family module's ``_make_compile_fn`` (dtype as its name,
    tactic as a tuple). Requests that map to the same on-disk kernel are
    compiled once. Failures are not fatal: a kernel missing from the disk cache
    compiles in-process on first use.

    Inside an autotune context the kernels go to the context's workers, which
    compile them in submission order while the caller goes on; with
    ``wait=False`` this returns once they are queued, otherwise once those of
    ``requests`` are on disk.
    """
    from ..autotuner._resources import get_tuning_resource
    from ..jit.cute_dsl_core import cute_dsl_cache_disabled

    if (
        os.environ.get("FLASHINFER_DISABLE_JIT")
        or os.environ.get(_WORKER_ENV)
        or cute_dsl_cache_disabled()
    ):
        return
    workers = _get_bf16_cute_dsl_compile_workers()
    if workers <= 1:
        return
    device_index = get_device_index(device)
    payloads = _bf16_cute_dsl_payloads(requests, device_index)
    # One new kernel is cheaper to compile in the caller.
    if len(payloads) < 2:
        return
    slot = get_tuning_resource(
        ("bf16_cute_dsl_compile_workers", device_index),
        lambda: _worker_slot(workers, device_index, _BusyLock()),
    )
    if slot is None:
        if not wait:  # only the worker scope compiles in the background
            return
        precompile_cute_dsl_payloads(
            lambda: _bf16_cute_dsl_payloads(requests, device_index),
            device_index,
            workers,
        )
        return
    pool = slot.pool()
    if pool is None:
        # Another process runs the workers and holds the lock while they
        # compile; afterwards the forward loads what they published.
        if wait:
            with _precompile_lock():
                pass
        return
    # A waiting caller's kernels go first: it profiles them next.
    futures = pool.submit(payloads, urgent=wait)
    logger.debug("[bf16 cute-dsl] queued %d kernels", len(payloads))
    if wait:
        for future in futures:
            future.result()


def precompile_cute_dsl_payloads(
    make_payloads, device_index: int, workers: int, *, lock_name: str = "bf16_cute_dsl"
) -> int:
    """Compile ``make_payloads()`` in workers started for this call only.

    Processes filling one cache for ``lock_name`` compile one at a time:
    ``make_payloads`` runs again after the lock, so a process that waited
    reuses what another published. All callers share the cache's worker slot.
    Returns the number of kernels the workers published (0 when fewer than two
    were missing, or no worker could start: the caller then compiles them).
    """
    with _precompile_lock(lock_name):
        payloads = make_payloads()
        # One new kernel is cheaper to compile in the caller.
        if len(payloads) < 2 or workers <= 1:
            return 0
        with _worker_slot(min(workers, len(payloads)), device_index) as own:
            pool = own.pool()
            if pool is None:
                return 0
            results = [future.result() for future in pool.submit(payloads)]
        # A worker can return normally without publishing (best-effort export).
        missing = {(p["module_name"], p["kernel_name"]) for p in make_payloads()}
        return sum(
            error is None and (p["module_name"], p["kernel_name"]) not in missing
            for p, (_, error) in zip(payloads, results, strict=True)
        )


def bf16_cute_dsl_scheduled(device):
    """The set of request signatures already queued in the background during
    the current autotune context for ``device``, or None outside one (nothing
    is queued in the background there)."""
    from ..autotuner._resources import get_tuning_resource

    if _get_bf16_cute_dsl_compile_workers() <= 1:
        return None
    device_index = get_device_index(device)
    slot = get_tuning_resource(
        ("bf16_cute_dsl_compile_workers", device_index),
        lambda: _worker_slot(
            _get_bf16_cute_dsl_compile_workers(), device_index, _BusyLock()
        ),
    )
    return None if slot is None else slot.scheduled
