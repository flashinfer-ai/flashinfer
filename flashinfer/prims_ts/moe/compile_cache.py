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
code depends on.
"""

from __future__ import annotations

import functools
import json
import os
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from flashinfer.jit.cute_dsl_core import _get_compile_arch
from flashinfer.prims_ts.batched_gemm.compile_cache import build_and_load_gemm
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


_COMPILED_GEMM_CACHE: dict[
    tuple[str, str, str, bool, bool, str | None, bool, int, str], _CompiledGemm
] = {}


def clear_compiled_gemm_cache() -> None:
    """Release process-local compiled kernels after all launches synchronize."""
    _COMPILED_GEMM_CACHE.clear()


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

    from flashinfer.prims_ts.batched_gemm.batched_gemm_run import (
        _compile_gemm,
        _prepare_tma_descriptors,
    )

    def compile_fn():
        return _compile_gemm(io, stream)

    # Resolve the target and build descriptors on the device that owns the IO.
    with torch.cuda.device(device_index):
        prepare = _prepare_tma_descriptors(io, stream, reencode_tma=reencode_tma)
        kernel = build_and_load_gemm(
            _DISK_MODULE_NAME, fc1_or_fc2, cfg_hash, io, compile_fn
        )
        return _CompiledGemm(kernel, prepare)


def get_compiled_gemm(cfg_hash: str, fc1_or_fc2: str, io: dict, stream: Any) -> Any:
    """Compile and cache a TS GEMM for the supplied launch IO.

    ``cfg_hash`` includes only the normalized config and other constexpr
    operands. Runtime problem shape and IO objects are passed to
    ``cute.compile`` to establish argument types, but the generated kernel body
    does not depend on their values and they must not be part of the cache key.
    """

    import torch

    from flashinfer.prims_ts.batched_gemm.batched_gemm_kernel import (
        _exhaustive_deadlock_race_check_enabled,
    )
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
        os.environ.get("FLASHINFER_PRIMS_TS_DEBUG_CHECKS"),
        _exhaustive_deadlock_race_check_enabled(),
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
    compiled = _compile_or_load(
        cfg_hash, fc1_or_fc2, io, stream, device_index, reencode_tma=reencode_tma
    )
    _COMPILED_GEMM_CACHE[key] = compiled
    return compiled.kernel
