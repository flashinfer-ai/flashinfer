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

"""
Compile cache helpers for Prims-TS batched GEMM launches.

Compiled GEMMs are kept in an in-process dictionary and persisted under the
FlashInfer JIT directory (module ``prims_ts_moe_gemm``), so another process
loads a GEMM it would otherwise recompile. The on-disk module is invalidated
as a whole when the batched GEMM sources, the CuTe-DSL stack or the compile
architecture change; within it, a kernel is named after everything else its
code depends on (see :func:`_disk_kernel_name`).
"""

from __future__ import annotations

import enum
import functools
import hashlib
import json
import os
from contextvars import ContextVar
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from flashinfer.jit.cute_dsl_core import _get_compile_arch
from flashinfer.prims_ts.cutlass_dsl import clc_exit_cluster_barrier_required
from flashinfer.prims_ts.utils import get_prims_ts_compile_options

_DISK_MODULE_NAME = "prims_ts_moe_gemm"


def stable_config_hash(cfg: Any, **constexpr_args: Any) -> str:
    """Return a stable cache key for compile-time TS kernel arguments."""
    if hasattr(cfg, "compile_signature"):
        payload = cfg.compile_signature()
    elif is_dataclass(cfg):
        payload = asdict(cfg)
    elif hasattr(cfg, "__dict__"):
        payload = dict(cfg.__dict__)
    else:
        payload = repr(cfg)
    return json.dumps(
        {
            "cfg": payload,
            "constexpr_args": constexpr_args,
        },
        sort_keys=True,
        default=str,
    )


@functools.cache
def get_compile_options() -> str:
    return get_prims_ts_compile_options()


@dataclass
class _CompiledGemm:
    kernel: Any
    # Only code is shared. Descriptors and tensor owners stay with each IO.
    prepare_descriptors: Any = None


_GemmKey = tuple[str, str, str, bool, bool, int, str]

_COMPILED_GEMM_CACHE: dict[_GemmKey, _CompiledGemm] = {}
# Compiles fail the same way for the same key within a process, so a failure is
# reported again without recompiling. Only its text is kept: the exception's
# traceback would retain the failed call's IO tensors.
_FAILED_GEMM_COMPILES: dict[_GemmKey, str] = {}
# Key of the GEMM being compiled. Only the kernel compile records failures:
# descriptor preparation and the disk cache can fail for one call's inputs.
_COMPILING_KEY: ContextVar[_GemmKey | None] = ContextVar("_COMPILING_KEY", default=None)


def clear_compiled_gemm_cache() -> None:
    """Release process-local compiled kernels after all launches synchronize."""
    _COMPILED_GEMM_CACHE.clear()
    _FAILED_GEMM_COMPILES.clear()


def _compile_target_key(io: dict) -> tuple[int, str]:
    """Return the CUDA device and CuTe-DSL architecture for this compilation."""
    import torch

    device_index = None
    for value in io.get("_keepalive", ()):
        if isinstance(value, torch.Tensor) and value.device.type == "cuda":
            device_index = value.device.index
            break
    if device_index is None:
        device_index = torch.cuda.current_device()

    # The architecture is resolved from the current device.
    with torch.cuda.device(device_index):
        return int(device_index), _get_compile_arch()


@functools.cache
def _kernel_source_files() -> tuple[str, ...]:
    """Sources whose content invalidates every persisted GEMM.

    The kernel and its ``cute.compile`` entry point live in ``batched_gemm``,
    whose generated code depends outside the package only on the CuTe-DSL
    bootstrap in ``cutlass_dsl.py``, the FP4 conversion helpers in
    ``flashinfer/cute_dsl/fp4_common.py`` and the locality-domain register read
    in ``flashinfer/locality_domain_device.py``. The MoE adapters only choose the
    config and build the launch arguments, both of which are part of each
    kernel's name instead.
    """
    root = Path(__file__).resolve().parents[1]
    files = [
        *(root / "batched_gemm").rglob("*.py"),
        root / "cutlass_dsl.py",
        root.parent / "cute_dsl" / "fp4_common.py",
        root.parent / "locality_domain_device.py",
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


def _disk_kernel_name(cfg_hash: str, fc1_or_fc2: str, io: dict) -> str:
    """Name of a GEMM in the persistent module: everything its code depends on
    besides the module-level sources, CuTe-DSL stack and compile architecture.

    Includes the capability of the current device, which must be the device
    the GEMM is compiled for.
    """
    import torch

    from flashinfer.prims_ts.batched_gemm.batched_gemm_run import (
        _compile_arg_tuple,
        _cute_compile_options,
    )

    # The trailing arguments are cfg, stream, descriptor storage, prepare_only.
    # Key the descriptor pointer type, but omit cfg (covered by cfg_hash), the
    # stream, and prepare_only (always False for a GEMM launch).
    compile_args = _compile_arg_tuple(io, None)
    launch_args = compile_args[:-4] + compile_args[-2:-1]
    identity = json.dumps(
        {
            "cfg": cfg_hash,
            "args": [_arg_type_key(arg) for arg in launch_args],
            "options": _cute_compile_options(),
            # Read verbatim: the kernel and the compile entry point parse it
            # differently (line info, task-manager verification).
            "debug_checks": os.environ.get("FLASHINFER_PRIMS_TS_DEBUG_CHECKS"),
            "clc_exit_barrier": clc_exit_cluster_barrier_required(),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()
    # A family target such as sm100f covers GPUs with different capabilities.
    major, minor = torch.cuda.get_device_capability()
    return f"{fc1_or_fc2}_sm{major}{minor}_{digest}"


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


def _compile_or_load(
    cfg_hash: str,
    fc1_or_fc2: str,
    io: dict,
    stream: Any,
    device_index: int,
    *,
    reencode_tma: bool,
) -> _CompiledGemm:
    """Load the GEMM from the persistent module, compiling it on a miss."""
    import torch

    from flashinfer.jit.cute_dsl_core import (
        JitSpecCuteDsl,
        _compile_in_process,
        cute_dsl_cache_disabled,
    )
    from flashinfer.prims_ts.batched_gemm.batched_gemm_run import (
        _compile_for_launch,
        _prepare_tma_descriptors,
    )

    def compile_fn():
        try:
            return _compile_for_launch(io, stream, reencode_tma=reencode_tma)
        except MemoryError:
            raise
        except Exception as exc:
            key = _COMPILING_KEY.get()
            if key is not None:
                _FAILED_GEMM_COMPILES[key] = f"{type(exc).__name__}: {exc}"
            raise

    source_sha256 = _kernel_source_sha256()
    # ``cute.compile``, the spec's module directory and metadata, and the
    # kernel name all resolve the target architecture from the current device.
    with torch.cuda.device(device_index):
        # Disk hits skip _compile_for_launch, but descriptors still belong to
        # this workspace. Prepare before naming the kernel so its signature
        # includes the descriptor pointer rather than an unprepared None.
        prepare = _prepare_tma_descriptors(io, stream, reencode_tma=reencode_tma)
        if cute_dsl_cache_disabled() or source_sha256 is None:
            return _CompiledGemm(_compile_in_process(compile_fn), prepare)
        spec = JitSpecCuteDsl(
            _DISK_MODULE_NAME,
            _disk_kernel_name(cfg_hash, fc1_or_fc2, io),
            compile_fn,
            source_sha256,
            enable_tvm_ffi=False,
        )
        return _CompiledGemm(spec.build_and_load(), prepare)


def get_compiled_gemm(cfg_hash: str, fc1_or_fc2: str, io: dict, stream: Any) -> Any:
    """Compile and cache a TS GEMM for the supplied launch IO.

    ``cfg_hash`` includes only the normalized config and other constexpr
    operands. Runtime problem shape and IO objects are passed to
    ``cute.compile`` to establish argument types, but the generated kernel body
    does not depend on their values and they must not be part of the cache key.
    """

    import torch

    from flashinfer.prims_ts.batched_gemm.batched_gemm_run import (
        _reencode_tma_on_launch,
    )

    device_index, compile_arch = _compile_target_key(io)
    reencode_tma = _reencode_tma_on_launch(io["cfg"])
    key = (
        cfg_hash,
        fc1_or_fc2,
        get_compile_options(),
        reencode_tma,
        clc_exit_cluster_barrier_required(),
        device_index,
        compile_arch,
    )
    if key in _COMPILED_GEMM_CACHE:
        from flashinfer.prims_ts.batched_gemm.batched_gemm_run import (
            _prepare_tma_descriptors,
        )

        # Fresh IO dictionaries still need descriptors for their addresses,
        # but must not retrace/compile the preparation code on every forward.
        compiled = _COMPILED_GEMM_CACHE[key]
        if reencode_tma:
            io["_reencode_tma"] = True
            return compiled.kernel
        with torch.cuda.device(device_index):
            compiled.prepare_descriptors = _prepare_tma_descriptors(
                io,
                stream,
                prepare=compiled.prepare_descriptors,
                reencode_tma=reencode_tma,
            )
        return compiled.kernel
    if key in _FAILED_GEMM_COMPILES:
        raise RuntimeError(
            f"Prims-TS {fc1_or_fc2} GEMM {cfg_hash} already failed to compile "
            f"in this process: {_FAILED_GEMM_COMPILES[key]}"
        )
    token = _COMPILING_KEY.set(key)
    try:
        compiled = _compile_or_load(
            cfg_hash, fc1_or_fc2, io, stream, device_index, reencode_tma=reencode_tma
        )
    finally:
        _COMPILING_KEY.reset(token)
    _COMPILED_GEMM_CACHE[key] = compiled
    return compiled.kernel
