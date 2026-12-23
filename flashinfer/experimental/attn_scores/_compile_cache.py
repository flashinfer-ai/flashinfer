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
    """Selective CuTe-DSL sources and dependencies used by this cache.

    The kernels import helpers across the package (plus GvrMainKernel for FP32
    block publication), so editing any of those files invalidates every cached
    kernel of this module rather than risking a stale one. PrimsTS tracks
    its own kernel sources separately.
    """
    root = Path(__file__).resolve().parent
    files = [
        str(path)
        for path in root.rglob("*.py")
        if path.relative_to(root).parts[0] != "prims_ts"
    ]
    gvr = root.parents[1] / "topk_varlen" / "kernels" / "gvr2_topk_decode.py"
    if gvr.is_file():
        files.append(str(gvr))
    return tuple(sorted(files))


@functools.cache
def _source_sha256() -> Optional[str]:
    """Hash the package sources once per process; None lets the loader retry and warn."""
    try:
        return _hash_source_files(_source_files())
    except (OSError, TypeError, SyntaxError, ValueError):
        return None


def _positional_launch(kernel, call: Callable) -> Callable:
    """Bind keyword launch arguments to the positions of the kernel's ``__call__``.

    A kernel loaded from disk is a positional TVM-FFI function, while one compiled
    in process also accepts keywords and fills trailing defaults. Binding here
    gives both the same calling convention.
    """
    parameters = [
        parameter
        for parameter in list(inspect.signature(call).parameters.values())[1:]
        if "Constexpr" not in str(parameter.annotation)
    ]
    names = [parameter.name for parameter in parameters]
    defaults = {
        parameter.name: parameter.default
        for parameter in parameters
        if parameter.default is not inspect.Parameter.empty
    }

    def launch(*args, **kwargs):
        values = list(args)
        for name in names[len(args) :]:
            if name in kwargs:
                values.append(kwargs.pop(name))
            elif name in defaults:
                values.append(defaults[name])
            else:
                raise TypeError(f"missing kernel argument {name!r}")
        if kwargs:
            raise TypeError(f"unexpected kernel arguments {sorted(kwargs)}")
        return kernel(*values)

    return launch


def _build_or_compile_in_process(
    module: str,
    name: str,
    compile_fn: Callable[[], object],
    sources: Tuple[str, ...],
    *,
    enable_tvm_ffi: bool = True,
    source_sha256: Optional[str] = None,
):
    """Load/store through the disk cache, falling back on cache/lock setup OSError."""
    compiled = False

    def run_compile():
        nonlocal compiled
        compiled = True
        return compile_fn()

    try:
        return build_and_load_cute_dsl_kernel(
            module,
            name,
            run_compile,
            sources,
            enable_tvm_ffi=enable_tvm_ffi,
            source_sha256=source_sha256,
        )
    except OSError:
        if compiled:
            raise
        return _compile_in_process(compile_fn)


def disk_cached_compile(
    entry: str,
    *,
    omit_defaults: tuple[str, ...] = (),
    call: Optional[Callable] = None,
) -> Callable[[Callable], Callable]:
    """Cache a compile entry point's kernel on disk, keyed by all its arguments.

    Place it under the entry point's `functools.cache`. Arguments are bound to
    the signature with defaults applied, so equivalent call shapes share one
    entry. An argument whose repr is not stable across processes (an object
    address) cannot key a persistent cache; such a call compiles in process.
    ``omit_defaults`` preserves an existing key when optional scheduling fields
    are added: only their exact default values may be omitted. ``call`` is the
    kernel's ``__call__`` when launches pass keyword or defaulted arguments.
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
                kernel = _compile_in_process(compile_kernel)
            else:
                digest = hashlib.sha256(f"{entry}:{key}".encode()).hexdigest()[:32]
                kernel = _build_or_compile_in_process(
                    _MODULE,
                    f"{entry}_{digest}",
                    compile_kernel,
                    _source_files(),
                    source_sha256=_source_sha256(),
                )
            return kernel if call is None else _positional_launch(kernel, call)

        return wrapper

    return decorate


_PACKAGE = __name__.rpartition(".")[0]


def _stable_key(value, runtime: bool, depth: int = 0) -> Optional[str]:
    """Render a compile input as process-independent text, or None if it cannot.

    Kernel attributes are compile-time state and key by value. Launch arguments
    (``runtime=True``) are dynamic scalars and tensors: a scalar keys by its type
    and a tensor by the DSL's pointer-free ``__cache_key__`` (dtype, alignment
    and layout). Objects from outside this package are not covered by the source
    hash, so they do not key a persistent kernel.
    """
    if depth > 8:
        return None
    if value is None or isinstance(value, (bool, str)):
        return repr(value)
    if isinstance(value, (int, float)):
        return type(value).__name__ if runtime else repr(value)
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, (tuple, list)):
        items = [_stable_key(item, runtime, depth + 1) for item in value]
        return None if None in items else f"({','.join(items)})"
    if isinstance(value, dict):
        fields = [
            (str(name), _stable_key(item, runtime, depth + 1))
            for name, item in sorted(value.items())
        ]
        if any(text is None for _, text in fields):
            return None
        return "{" + ",".join(f"{name}:{text}" for name, text in fields) + "}"
    cache_key = getattr(value, "__cache_key__", None)
    if cache_key is not None:
        return _stable_key(cache_key, False, depth + 1)
    cls = type(value)
    name = f"{cls.__module__}.{cls.__qualname__}"
    if runtime:
        from cuda.bindings.driver import CUstream
        from cutlass.base_dsl.typing import Numeric

        # Dynamic DSL scalars and the launch stream contribute only their type;
        # any other DSL object, such as a tensor without a layout key, is unkeyed.
        if isinstance(value, (Numeric, CUstream)):
            return name
    if not cls.__module__.startswith(_PACKAGE) or not hasattr(value, "__dict__"):
        return None
    state = _stable_key(vars(value), False, depth + 1)
    return None if state is None else f"{name}{state}"


def compile_runtime_kernel(
    kernel, args: tuple, options: str, compile_fn: Callable[[], object]
):
    """Cache a kernel compiled against runtime arguments, without TVM-FFI.

    The key is the kernel's class and attributes, the compile options, and the
    type or layout of every launch argument. Inputs that cannot be keyed
    stably compile in process.
    """
    kernel_key = _stable_key(kernel, False)
    args_key = _stable_key(args, True)
    if kernel_key is None or args_key is None:
        return _compile_in_process(compile_fn)
    digest = hashlib.sha256(f"{kernel_key}|{options}|{args_key}".encode()).hexdigest()[
        :32
    ]
    return _build_or_compile_in_process(
        # Raw and TVM-FFI exports must not share a module directory.
        f"{_MODULE}_raw",
        f"{type(kernel).__name__}_{digest}",
        compile_fn,
        _source_files(),
        enable_tvm_ffi=False,
        source_sha256=_source_sha256(),
    )
