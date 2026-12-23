"""Precompile SM100-family MXFP8 tactics into the CuTe-DSL disk cache."""

import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import pickle
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

import torch
from filelock import FileLock

from ..utils import get_device_index, get_sm_budget
from .gemm_mm_fp4_cute_dsl import (
    _available_host_memory_bytes,
    _block_scaled_kernel_cache_key,
    _blockscaled_mxfp8_gemm_cache_key_files,
    _make_blockscaled_gemm_compile_fn,
    _mm_mxfp8_cache_key,
    _mm_mxfp8_use_clc_scheduler,
    _mxfp8_blockscaled_kernel_disk_name,
)

logger = logging.getLogger(__name__)


def _get_mm_mxfp8_compile_workers():
    workers = int(os.environ.get("FLASHINFER_MM_MXFP8_CUTE_DSL_COMPILE_WORKERS", "4"))
    if workers <= 1:
        return workers
    cpu_count = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    available = _available_host_memory_bytes()
    # Match the FP4 compiler's conservative per-worker RAM allowance.
    memory_cap = workers if available is None else available // (1 << 30)
    return min(workers, cpu_count, memory_cap)


def make_mm_mxfp8_compile_fn(cache_key):
    """``cute.compile`` closure for one SM100 mm_mxfp8 specialization.

    M/N/K, the scale-factor extents and the occupancy are launch arguments, so
    no GPU is needed and the result serves every shape and SKU.
    """
    import cutlass

    from ..cute_dsl.utils import torch_to_cutlass_dtype
    from .kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )
    from .kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel,
    )

    sf_vec_size, tile, cluster, swap, prefetch, pdl, dtype, slices, clc = cache_key
    kernel = (
        Sm100BlockScaledSplitKGemmKernel(sf_vec_size, tile, slices, pdl)
        if slices > 1
        else Sm100BlockScaledPersistentDenseGemmKernel(
            sf_vec_size, tile, cluster, prefetch, pdl, use_clc_scheduler=clc
        )
    )
    return _make_blockscaled_gemm_compile_fn(
        kernel,
        ab_cutlass_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_cutlass_dtype=torch_to_cutlass_dtype(dtype),
        ab_assumed_align=16,
        swap_ab=swap,
        sf_m=1,
        sf_n=1,
        sf_k=1,
        batch_size=1,
        max_active_clusters=1,
        dynamic_max_active_clusters=True,
    )


def _mm_mxfp8_precompile_worker(payload):
    name = payload["kernel_name"]
    try:
        torch.cuda.set_device(payload["device_index"])
        from ..jit.cute_dsl_core import JitSpecCuteDsl

        compile_fn = make_mm_mxfp8_compile_fn(payload["cache_key"])
        spec = JitSpecCuteDsl("mm_mxfp8", name, compile_fn, payload["source_sha256"])
        spec.compile_and_persist(force=False)
        return name, None
    except Exception as exc:  # noqa: BLE001 -- forward retries missing artifacts
        return name, f"{type(exc).__name__}: {exc}"


def _mm_mxfp8_precompile_main(builds_dir=None):
    from ..jit.core import _set_build_listener

    def send(build):
        path = os.path.join(builds_dir, f"{os.getpid()}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(dataclasses.asdict(build)) + "\n")

    if builds_dir:
        _set_build_listener(send)
    for payload in pickle.load(sys.stdin.buffer):
        name, error = _mm_mxfp8_precompile_worker(payload)
        if error is not None:
            logger.warning(
                "[mm_mxfp8 cute-dsl] precompile failed for %s: %s; retrying on demand",
                name,
                error,
            )


def _get_mm_mxfp8_compile_timeout():
    timeout = float(
        os.environ.get("FLASHINFER_MM_MXFP8_CUTE_DSL_COMPILE_TIMEOUT", "600")
    )
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("MXFP8 compile timeout must be finite and nonnegative")
    return timeout or None


def _run_mm_mxfp8_precompile_chunk(payloads, builds_args):
    # A spawn Pool reexecutes the application's __main__ while the parent holds
    # the cache lock. An unguarded calling script then deadlocks on that lock.
    # Start a dedicated interpreter entry point and preserve the caller's import
    # paths so editable/source installs load the same FlashInfer implementation.
    entry = (
        "import pickle, sys; sys.path = pickle.load(sys.stdin.buffer); "
        "from flashinfer.gemm.gemm_mm_mxfp8_precompile "
        "import _mm_mxfp8_precompile_main; _mm_mxfp8_precompile_main(*sys.argv[1:])"
    )
    subprocess.run(
        [sys.executable, "-c", entry, *builds_args],
        input=pickle.dumps(sys.path) + pickle.dumps(payloads),
        check=True,
        timeout=_get_mm_mxfp8_compile_timeout(),
    )


def _run_mm_mxfp8_precompile_pool(payloads, workers):
    from ..jit.core import (
        JitBuildEvent,
        _has_build_listeners,
        _notify_build_listeners,
        get_tmpdir,
    )

    logger.info(
        "[mm_mxfp8 cute-dsl] precompiling %d tactics with %d workers",
        len(payloads),
        workers,
    )
    chunks = [payloads[i::workers] for i in range(min(workers, len(payloads)))]
    builds_dir = None
    if _has_build_listeners():
        builds_dir = get_tmpdir() / f"mm_mxfp8.builds.{uuid.uuid4().hex}"
        builds_dir.mkdir()
    builds_args = [str(builds_dir)] if builds_dir else []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(
                pool.map(
                    _run_mm_mxfp8_precompile_chunk, chunks, [builds_args] * len(chunks)
                )
            )
    finally:
        lines = []
        if builds_dir:
            for path in builds_dir.glob("*.jsonl"):
                with contextlib.suppress(OSError):
                    lines += path.read_bytes().splitlines()
            shutil.rmtree(builds_dir, ignore_errors=True)
        for line in lines:
            try:
                build = JitBuildEvent(**json.loads(line))
            except (ValueError, TypeError):
                continue  # a worker killed mid-write leaves a partial line
            _notify_build_listeners(build)


def precompile_mm_mxfp8_tactics(
    tactics, m, n, k, enable_pdl, out_dtype, kernel_cache, device
):
    from ..cute_dsl.utils import get_max_active_clusters
    from ..jit.core import get_tmpdir
    from ..jit.cute_dsl_core import (
        JitSpecCuteDsl,
        _hash_source_files,
        cute_dsl_cache_disabled,
    )

    if (
        os.environ.get("FLASHINFER_DISABLE_JIT")
        or cute_dsl_cache_disabled()
        or _get_mm_mxfp8_compile_workers() <= 1
    ):
        return
    device_index = get_device_index(device)
    budget = get_sm_budget()
    # Compilation-target lookup depends on the current device.
    with torch.cuda.device(device_index):
        source_hash = _hash_source_files(_blockscaled_mxfp8_gemm_cache_key_files())
        module = JitSpecCuteDsl("mm_mxfp8", "precompile", None, source_hash)
        cache_identity = hashlib.sha256(str(module.module_dir).encode()).hexdigest()[
            :16
        ]
        # TP ranks share one pool at a time on a host/cache. Recheck disk entries
        # after acquiring the lock, so waiting ranks do not compile them again.
        with FileLock(
            get_tmpdir() / f"mm_mxfp8_{cache_identity}.precompile.lock",
            thread_local=False,
        ):
            workers = _get_mm_mxfp8_compile_workers()
            if workers <= 1:
                return
            payloads = {}
            for tile, cluster, swap, prefetch, slices in tactics:
                kernel_m, kernel_n = (n, m) if swap else (m, n)
                # Autotune buckets round M up, so a smaller M in this bucket
                # may run the static kernel: compile it even when M picks CLC.
                clc_options = [False]
                if _mm_mxfp8_use_clc_scheduler(
                    tile,
                    cluster,
                    kernel_m,
                    kernel_n,
                    slices,
                    get_max_active_clusters(cluster[0] * cluster[1]),
                ):
                    clc_options.append(True)
                for clc in clc_options:
                    key = _mm_mxfp8_cache_key(
                        32,
                        tile,
                        cluster,
                        swap,
                        prefetch,
                        enable_pdl,
                        out_dtype,
                        slices,
                        clc,
                    )
                    if (
                        _block_scaled_kernel_cache_key(device_index, key, budget)
                        in kernel_cache
                    ):
                        continue
                    name = _mxfp8_blockscaled_kernel_disk_name(key, 1, None)
                    spec = JitSpecCuteDsl("mm_mxfp8", name, None, source_hash)
                    if spec.is_compiled:
                        continue
                    payloads[name] = dict(
                        kernel_name=name,
                        cache_key=key,
                        device_index=device_index,
                        source_sha256=source_hash,
                    )
            # One new specialization is cheaper to compile in the caller.
            if len(payloads) > 1:
                _run_mm_mxfp8_precompile_pool(
                    list(payloads.values()), min(workers, len(payloads))
                )
