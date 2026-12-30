# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile settings shared by Prims-TS GEMM cache keys and kernel tracing."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

from ..cutlass_dsl import _CLC_EXIT_BARRIER_ENV, clc_exit_cluster_barrier_required
from ..utils import get_prims_ts_compile_options

_DEBUG_CHECKS = "FLASHINFER_PRIMS_TS_DEBUG_CHECKS"
_EXHAUSTIVE_CHECKS = "FLASHINFER_PRIMS_TS_EXHAUSTIVE_CHECKS"


def _exhaustive_checks_enabled(value: str | None, debug_checks: str | None) -> bool:
    value = debug_checks if value is None else value
    return value is not None and value.lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class GemmCompileSettings:
    options: str
    debug_checks: str | None
    exhaustive_checks: bool
    clc_exit_barrier: bool


_ACTIVE_SETTINGS: ContextVar[GemmCompileSettings | None] = ContextVar(
    "prims_ts_gemm_compile_settings", default=None
)


@lru_cache(maxsize=32)
def _resolve_gemm_compile_settings(
    options: str,
    debug_checks: str | None,
    exhaustive_checks: str | None,
    clc_override: str,
) -> GemmCompileSettings:
    return GemmCompileSettings(
        options,
        debug_checks,
        _exhaustive_checks_enabled(exhaustive_checks, debug_checks),
        clc_exit_cluster_barrier_required(clc_override),
    )


def gemm_compile_settings() -> GemmCompileSettings:
    settings = _ACTIVE_SETTINGS.get()
    if settings is not None:
        return settings
    return _resolve_gemm_compile_settings(
        get_prims_ts_compile_options(),
        os.environ.get(_DEBUG_CHECKS),
        os.environ.get(_EXHAUSTIVE_CHECKS),
        os.environ.get(_CLC_EXIT_BARRIER_ENV, "auto"),
    )


@contextmanager
def gemm_compile_settings_scope(settings: GemmCompileSettings) -> Iterator[None]:
    token = _ACTIVE_SETTINGS.set(settings)
    try:
        yield
    finally:
        _ACTIVE_SETTINGS.reset(token)


def gemm_debug_checks_enabled() -> bool:
    settings = _ACTIVE_SETTINGS.get()
    value = os.environ.get(_DEBUG_CHECKS) if settings is None else settings.debug_checks
    return value is not None and value.lower() in {"1", "true", "yes", "on"}


def gemm_exhaustive_checks_enabled() -> bool:
    settings = _ACTIVE_SETTINGS.get()
    if settings is None:
        return _exhaustive_checks_enabled(
            os.environ.get(_EXHAUSTIVE_CHECKS), os.environ.get(_DEBUG_CHECKS)
        )
    return settings.exhaustive_checks


def gemm_clc_exit_barrier_required() -> bool:
    settings = _ACTIVE_SETTINGS.get()
    if settings is None:
        return clc_exit_cluster_barrier_required()
    return settings.clc_exit_barrier
