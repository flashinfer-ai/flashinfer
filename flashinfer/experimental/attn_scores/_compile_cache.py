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
from pathlib import Path
from typing import Callable, Optional, Tuple

from ...jit._cute_dsl_source import _hash_source_files
from ...jit.cute_dsl_core import _compile_in_process, build_and_load_cute_dsl_kernel

_MODULE = "attn_scores_selective"


@functools.cache
def _source_files() -> Tuple[str, ...]:
    """Every Python source of the selective package.

    The kernels import helpers across the package, so editing any file
    invalidates every cached kernel of this module rather than risking a stale
    one.
    """
    root = Path(__file__).resolve().parent
    return tuple(sorted(str(path) for path in root.rglob("*.py")))


@functools.cache
def _source_sha256() -> Optional[str]:
    """Hash the package sources once per process; None lets the loader retry and warn."""
    try:
        return _hash_source_files(_source_files())
    except (OSError, TypeError, SyntaxError, ValueError):
        return None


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
            def compile_kernel():
                return compile_entry(*args, **kwargs)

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
            if " at 0x" in key:
                return _compile_in_process(compile_kernel)
            digest = hashlib.sha256(f"{entry}:{key}".encode()).hexdigest()[:32]
            return build_and_load_cute_dsl_kernel(
                _MODULE,
                f"{entry}_{digest}",
                compile_kernel,
                _source_files(),
                source_sha256=_source_sha256(),
            )

        return wrapper

    return decorate
