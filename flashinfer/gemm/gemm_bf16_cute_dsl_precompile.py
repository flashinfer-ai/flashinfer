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
that starts workers holds a file lock until they exit, and a process that
cannot take it starts none and compiles what it still misses in process.
Ranks also compile under a common lock, so waiting ranks reuse the kernels
another rank has just published instead of compiling them again.
"""

import collections
import contextlib
import logging
import os
import pickle
import signal
import subprocess
import sys
import threading
from concurrent.futures import Future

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
        from ..jit.cute_dsl_core import JitSpecCuteDsl

        module, args = _module_args(payload["family"], payload["params"])
        spec = JitSpecCuteDsl(
            payload["module_name"],
            name,
            module._make_compile_fn(**args),
            payload["source_sha256"],
            enable_tvm_ffi=False,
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


#: Set in the compile processes' environment (to the workers' pipe file
#: descriptors); precompilation is a no-op there.
_WORKER_ENV = "FLASHINFER_BF16_CUTE_DSL_PRECOMPILE_WORKER_FD"


def _serve(payloads_fd: int, results_fd: int) -> None:
    """Compile the payloads read from one pipe; write each result to the other."""
    with os.fdopen(payloads_fd, "rb") as payloads, os.fdopen(results_fd, "wb") as out:
        while True:
            try:
                payload = pickle.load(payloads)
            except EOFError:
                return
            pickle.dump(_bf16_cute_dsl_precompile_worker(payload), out)
            out.flush()


def _worker_main() -> None:
    """Import the compiler once, then fork one worker per pipe pair.

    The workers share the imported modules' pages copy-on-write instead of
    each importing torch, CuTe DSL and the kernel modules on its own. Writes
    the worker PIDs to the PID pipe and exits once every worker has.
    """
    import gc
    import importlib

    import cutlass.cute  # noqa: F401

    from ..jit import cute_dsl_core  # noqa: F401

    for module in _FAMILY_MODULES.values():
        importlib.import_module(module)
    spec, pid_fd = os.environ[_WORKER_ENV].split(":")
    pairs = [tuple(map(int, pair.split(","))) for pair in spec.split(";")]
    # Keep the imported objects out of the collector, so it does not write to
    # (and unshare) their pages in the workers.
    gc.freeze()
    pids = []
    for index, (payloads_fd, results_fd) in enumerate(pairs):
        pid = os.fork()
        if pid == 0:
            code = 0
            try:
                os.close(int(pid_fd))
                for other, fds in enumerate(pairs):
                    if other != index:
                        for fd in fds:
                            os.close(fd)
                _serve(payloads_fd, results_fd)
            except BaseException:  # noqa: BLE001 -- the parent sees the pipe close
                code = 1
            os._exit(code)
        pids.append(pid)
    for fds in pairs:
        for fd in fds:
            os.close(fd)
    with os.fdopen(int(pid_fd), "wb") as out:
        pickle.dump(pids, out)
    for pid in pids:
        os.waitpid(pid, 0)


class _CompileWorkers:
    """Worker processes fed one payload at a time from one shared queue.

    One interpreter imports the compiler and forks the workers
    (``_worker_main``). ``submit`` queues payloads without waiting and returns
    a future per payload; a kernel is queued once per pool, so a later request
    for it shares the first future. While work is queued or running, the pool
    holds ``busy_lock`` (if given), which other processes on the cache wait on.
    """

    _ENTRY = (
        "import pickle, sys; sys.path = pickle.load(sys.stdin.buffer); "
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
        self._process = None
        self._pids_file = None
        child_fds: list = []
        try:
            spec = []
            for _ in range(workers):
                payloads_r, payloads_w = os.pipe()
                results_r, results_w = os.pipe()
                child_fds += [payloads_r, results_w]
                self._workers.append(
                    (os.fdopen(payloads_w, "wb"), os.fdopen(results_r, "rb"))
                )
                spec.append(f"{payloads_r},{results_w}")
            pids_r, pids_w = os.pipe()
            child_fds.append(pids_w)
            self._pids_file = os.fdopen(pids_r, "rb")
            self._process = subprocess.Popen(
                [sys.executable, "-c", self._ENTRY],
                stdin=subprocess.PIPE,
                pass_fds=child_fds,
                env=dict(env, **{_WORKER_ENV: f"{';'.join(spec)}:{pids_w}"}),
                # Its own process group, so close() can stop the workers too.
                start_new_session=True,
            )
            # The caller's import paths: editable/source installs load the
            # same FlashInfer in the workers.
            pickle.dump(sys.path, self._process.stdin)
            self._process.stdin.close()
            for worker in self._workers:
                thread = threading.Thread(target=self._drive, args=worker, daemon=True)
                thread.start()
                self._threads.append(thread)
        except BaseException:
            self.close()
            raise
        finally:
            for fd in child_fds:
                os.close(fd)

    def worker_pids(self) -> list:
        """PIDs of the workers; waits until they are forked."""
        if self._pids_file is None:
            return []
        try:
            return pickle.load(self._pids_file)
        except EOFError:
            return []

    def __len__(self) -> int:
        return len(self._workers)

    def submit(self, payloads: list, *, urgent: bool = False) -> list:
        """Queue ``payloads``; ``urgent`` puts them, queued or new, first."""
        futures = []
        with self._cond:
            if self._closing or not self._threads:
                raise RuntimeError("the BF16 CuTe-DSL compile workers are closed")
            new = []
            for payload in payloads:
                key = (payload["module_name"], payload["kernel_name"])
                future = self._futures.get(key)
                if future is None:
                    future = self._futures[key] = Future()
                    new.append((payload, future))
                futures.append(future)
            if new:
                if self._outstanding == 0 and self._busy_lock is not None:
                    self._busy_lock.acquire()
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

    def _drive(self, payloads, results) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closing:
                    self._cond.wait()
                if not self._queue:
                    return
                payload, future = self._queue.popleft()
            try:
                pickle.dump(payload, payloads)
                payloads.flush()
                result = pickle.load(results)
            except Exception as exc:  # noqa: BLE001 -- the worker died
                self._finish(
                    [(future, (payload["kernel_name"], f"worker exited: {exc}"))]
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
        for payloads, _ in self._workers:
            with contextlib.suppress(OSError):
                payloads.close()
        if self._process is not None:
            try:
                self._process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    os.killpg(self._process.pid, signal.SIGKILL)
                self._process.wait()
        for _, results in self._workers:
            results.close()
        if self._pids_file is not None:
            self._pids_file.close()
        self._workers = []


def _worker_env(device_index: int) -> dict:
    """Environment of GPU-less workers that build what this process would."""
    from ..compilation_context import CompilationContext

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    # The CuTe-DSL target and the FlashInfer cache directory otherwise follow
    # the current device, which the workers do not have. Each CuTe DSL reads
    # its own variable (these kernels use the experimental one); without a
    # device, arch detection probes the driver for about 30 s per process
    # before it falls back.
    arch = env.get("CUTE_DSL_ARCH")
    if arch is None:
        major, minor = torch.cuda.get_device_capability(device_index)
        arch = f"sm_{major}{minor}{'a' if major >= 9 else ''}"
    env.setdefault("CUTE_DSL_ARCH", arch)
    env.setdefault("CUTE_EXPERIMENTAL_DSL_ARCH", arch)
    if "FLASHINFER_CUDA_ARCH_LIST" not in env:
        env["FLASHINFER_CUDA_ARCH_LIST"] = " ".join(
            f"{major}.{minor}"
            for major, minor in sorted(CompilationContext().TARGET_CUDA_ARCHS)
        )
    return env


def _precompile_lock() -> FileLock:
    """Held while a process compiles for this cache; other processes wait on it
    and then reuse what it published."""
    from ..jit.core import get_tmpdir

    return FileLock(get_tmpdir() / "bf16_cute_dsl.precompile.lock", thread_local=False)


@contextlib.contextmanager
def _compile_workers(workers: int, device_index: int, busy_lock=None):
    """Start workers if no other process on this cache runs them, else none.

    The slot lock is held until the workers exit, so idle workers count too.
    It is taken without waiting: waiting here could deadlock ranks that
    synchronize while tuning.
    """
    from ..jit.core import get_tmpdir

    slot = FileLock(
        get_tmpdir() / "bf16_cute_dsl_compile_workers.lock", thread_local=False
    )
    try:
        slot.acquire(timeout=0)
    except Timeout:
        logger.info(
            "[bf16 cute-dsl] another process runs the compile workers; "
            "compiling missing kernels in process"
        )
        yield []
        return
    try:
        pool = _CompileWorkers(workers, _worker_env(device_index), busy_lock)
        try:
            yield pool
        finally:
            pool.close()
    finally:
        slot.release()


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
    pool = get_tuning_resource(
        ("bf16_cute_dsl_compile_workers", device_index),
        lambda: _compile_workers(workers, device_index, _precompile_lock()),
    )
    if pool is None:
        # Outside an autotune context: workers for this call only. Processes
        # on one cache compile one at a time; disk entries are checked again
        # after the lock, so a waiting process reuses what another published.
        with _precompile_lock():
            payloads = _bf16_cute_dsl_payloads(requests, device_index)
            if len(payloads) < 2:
                return
            with _compile_workers(min(workers, len(payloads)), device_index) as pool:
                if len(pool):
                    for future in pool.submit(payloads):
                        future.result()
        return
    if not len(pool):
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
