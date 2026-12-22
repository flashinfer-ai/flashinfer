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

"""Persistent CuTe-DSL artifacts for Prims-TS batched GEMM."""

from __future__ import annotations

import enum
import functools
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flashinfer.jit.cute_dsl_core import (
    JitSpecCuteDsl,
    _compile_in_process,
    cute_dsl_cache_disabled,
)
from flashinfer.prims_ts.cutlass_dsl import clc_exit_cluster_barrier_required
from flashinfer.prims_ts.utils import get_prims_ts_compile_options


@functools.cache
def _kernel_source_files() -> tuple[str, ...]:
    """Sources whose content invalidates every persisted GEMM.

    Include the kernel modules and their shared helpers, excluding CLI tools.
    """
    root = Path(__file__).resolve().parent
    files = [
        *root.glob("*.py"),
        root.parent / "cutlass_dsl.py",
        root.parent.parent / "cute_dsl" / "fp4_common.py",
        root.parent.parent / "tllm_enums.py",
    ]
    return tuple(sorted(str(path) for path in files))


def _type_key(value: Any) -> Any:
    """JSON-encodable, process-independent form of one compile-time property."""
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}.{value.name}"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [_type_key(item) for item in value]
    return repr(value)


def _arg_type_key(value: Any) -> Any:
    """What ``cute.compile`` specializes on for one launch argument.

    A CuTe pointer contributes its ``__cache_key__`` (element type, address
    space and assumed alignment); Python scalars only their type, since they
    become dynamic kernel arguments; tuples their structure.
    """
    cache_key = getattr(value, "__cache_key__", None)
    if cache_key is not None:
        return [type(value).__qualname__, _type_key(cache_key)]
    if isinstance(value, (tuple, list)):
        return [_arg_type_key(item) for item in value]
    return type(value).__qualname__


def _disk_kernel_name(cfg_key: str, prefix: str, io: dict) -> str:
    """Name of a GEMM in the persistent module: everything its code depends on
    besides the shared cache's module-level sources, compiler and environment.

    Includes the capability of the current device, which must be the device
    the GEMM is compiled for.
    """
    import torch

    from .batched_gemm_kernel import _exhaustive_deadlock_race_check_enabled
    from .batched_gemm_run import (
        _gemm_runtime_args,
        _tma_descriptor_storage,
    )

    # Streams are supplied at launch. Descriptor storage changes the ABI.
    launch_args = (*_gemm_runtime_args(io), _tma_descriptor_storage(io))
    identity = json.dumps(
        {
            "cfg": cfg_key,
            "args": [_arg_type_key(arg) for arg in launch_args],
            "options": get_prims_ts_compile_options(),
            # Read verbatim: the kernel and the compile entry point parse it
            # differently (line info, task-manager verification).
            "debug_checks": os.environ.get("FLASHINFER_PRIMS_TS_DEBUG_CHECKS"),
            "exhaustive_checks": _exhaustive_deadlock_race_check_enabled(),
            "clc_exit_barrier": clc_exit_cluster_barrier_required(),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()
    # A family target such as sm100f covers GPUs with different capabilities.
    major, minor = torch.cuda.get_device_capability()
    return f"{prefix}_sm{major}{minor}_{digest}"


@functools.cache
def _kernel_source_sha256() -> str | None:
    """Hash of :func:`_kernel_source_files`; None when a file cannot be read,
    which disables persistence rather than weakening the key."""
    from flashinfer.jit._cute_dsl_source import _hash_source_files
    from flashinfer.jit.core import logger

    try:
        return _hash_source_files(_kernel_source_files())
    except (OSError, SyntaxError, ValueError) as exc:
        logger.warning(
            f"Cannot hash the Prims-TS GEMM sources ({exc}); compiled GEMMs "
            "are not persisted."
        )
        return None


def build_and_load_gemm(
    module_name: str,
    prefix: str,
    cfg_key: str,
    io: dict,
    compile_fn: Callable[[], Any],
    *,
    require_persistent: bool = False,
    allow_in_process_on_reload_error: bool = False,
) -> Any:
    """Persist only the kernel code. The caller prepares descriptors for each IO."""
    if not cute_dsl_cache_disabled():
        source_sha256 = _kernel_source_sha256()
        if source_sha256 is not None:
            spec = JitSpecCuteDsl(
                module_name,
                _disk_kernel_name(cfg_key, prefix, io),
                compile_fn,
                source_sha256,
                enable_tvm_ffi=False,
                require_persistent=require_persistent,
                allow_in_process_on_reload_error=allow_in_process_on_reload_error,
            )
            return spec.build_and_load()
    if require_persistent:
        raise RuntimeError("Persistent GEMM caching is unavailable")
    return _compile_in_process(compile_fn)
