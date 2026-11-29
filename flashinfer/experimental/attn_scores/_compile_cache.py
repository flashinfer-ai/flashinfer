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

"""Persistent on-disk cache for the selective TopK CuTe-DSL compile entry points.

The prefill sampler, filter, selector and recovery kernels compile against
fake tensors, so an entry point's arguments fully determine its kernel.
`functools.cache` alone keeps them only for the process; this decorator also
stores each compiled kernel through `JitSpecCuteDsl`, so a new process loads
it instead of compiling again.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import threading
from pathlib import Path
from typing import Callable, Tuple

from filelock import FileLock

from ...jit._cute_dsl_source import _hash_source_files
from ...jit.core import MissingJITCacheError, logger
from ...jit.cute_dsl_core import JitSpecCuteDsl, cute_dsl_cache_disabled

_MODULE = "attn_scores_selective"
_COMPILE_LOCK = threading.RLock()


def _compile_serialized(compile_fn):
    """CuTe compilation shares process-local MLIR session and location state.

    Serialize compiler calls across selective stages, while other
    processes compile independently and cached module loads remain concurrent.
    """
    with _COMPILE_LOCK:
        return compile_fn()


@functools.cache
def _source_files() -> Tuple[str, ...]:
    """Every Python source of the selective package.

    The kernels import helpers across the package, so editing any file
    invalidates every cached kernel of this module rather than risking a stale
    one.
    """
    root = Path(__file__).resolve().parent
    return tuple(sorted(str(path) for path in root.rglob("*.py")))


def disk_cached_compile(
    entry: str, *, omit_defaults: tuple[str, ...] = ()
) -> Callable[[Callable], Callable]:
    """Cache a compile entry point's kernel on disk, keyed by all its arguments.

    Place it under the entry point's `functools.cache`. Arguments are bound to
    the signature with defaults applied, so equivalent call shapes share one
    entry. An argument whose repr is not stable across processes (an object
    address) cannot key a persistent cache; such a call compiles in process.
    ``omit_defaults`` preserves an existing key when optional scheduling fields
    are added: only their exact default values may be omitted.
    """

    def decorate(compile_entry: Callable) -> Callable:
        signature = inspect.signature(compile_entry)

        @functools.wraps(compile_entry)
        def wrapper(*args, **kwargs):
            compiled_kernel = None
            spec = None

            def compile_kernel():
                nonlocal compiled_kernel
                if os.environ.get("FLASHINFER_DISABLE_JIT"):
                    raise MissingJITCacheError(
                        "JIT compilation is disabled via FLASHINFER_DISABLE_JIT "
                        "environment variable, but the required kernel is not "
                        "found in the JIT cache.",
                        spec=spec,
                    )
                compiled_kernel = _compile_serialized(
                    lambda: compile_entry(*args, **kwargs)
                )
                return compiled_kernel

            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            key = repr(
                tuple(
                    (name, value)
                    for name, value in bound.arguments.items()
                    if name not in omit_defaults
                    or value != signature.parameters[name].default
                )
            )
            if " at 0x" in key or cute_dsl_cache_disabled():
                return compile_kernel()
            digest = hashlib.sha256(f"{entry}:{key}".encode()).hexdigest()[:32]
            try:
                source_sha256 = _hash_source_files(_source_files())
            except (OSError, TypeError, SyntaxError, ValueError) as exc:
                logger.warning(
                    f"Cannot hash CuTe-DSL kernel sources for {_MODULE}/{entry} "
                    f"({exc}); bypassing the disk cache for this kernel."
                )
                return compile_kernel()
            spec = JitSpecCuteDsl(
                _MODULE,
                f"{entry}_{digest}",
                compile_kernel,
                source_sha256,
            )
            # Hold the module lock through metadata validation and artifact loading.
            with FileLock(spec.lock_path, thread_local=False):
                compiled = spec.try_load()
            if compiled is None:
                # Compile independently; serialize only the atomic artifact commit.
                spec.compile_and_persist()
                with FileLock(spec.lock_path, thread_local=False):
                    # Reload our artifact strictly so load/architecture errors surface here.
                    if spec.is_compiled:
                        compiled = spec.load()
                    else:
                        # A foreign-source commit or failed export leaves our kernel valid.
                        compiled = compiled_kernel
            return compiled

        return wrapper

    return decorate
