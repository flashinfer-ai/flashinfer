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

"""Require the installed CUTLASS DSL wheel for Prims-TS kernels."""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
import functools
import importlib
import inspect
import os
import threading
from typing import Any, Iterator

from packaging.version import InvalidVersion, Version

_BOOTSTRAPPED = False
_BOOTSTRAP_ERROR: BaseException | None = None
_BOOTSTRAP_LOCK = threading.RLock()
_WORK_TILE_INFO_ATTRS = (
    "__init__",
    "__extract_mlir_values__",
    "__new_from_mlir_values__",
    "tile_idx",
    "is_valid_tile",
    "update_from",
)
_MISSING = object()
_ORIGINAL_WORK_TILE_INFO: dict[str, object] | None = None
_TASK_SCHEDULING_WORK_TILE_INFO: dict[str, object] | None = None
_TASK_SCHEDULING_SCOPE_DEPTH = 0
_CLC_EXIT_BARRIER_ENV = "FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER"
_RELEASE_GATED_CONSUMER_ADVANCE = (
    "self._leader_cta_gate(cfg, cfg.consumer_signaling_threads)"
)
_WAIT_CURSOR_SIGNALING: contextvars.ContextVar[tuple[Any, Any] | None] = (
    contextvars.ContextVar("prims_ts_wait_cursor_signaling", default=None)
)
_WAIT_CURSOR_FIX_MARKER = "_flashinfer_wait_cursor_fix"


def _work_tile_info_class():
    from cutlass.utils import static_persistent_tile_scheduler as scheduler

    return scheduler.WorkTileInfo


def _snapshot_work_tile_info() -> dict[str, object]:
    work_tile_info = _work_tile_info_class()
    return {
        name: work_tile_info.__dict__.get(name, _MISSING)
        for name in _WORK_TILE_INFO_ATTRS
    }


def _apply_work_tile_info(snapshot: dict[str, object]) -> None:
    work_tile_info = _work_tile_info_class()
    for name, value in snapshot.items():
        if value is _MISSING:
            if name in work_tile_info.__dict__:
                delattr(work_tile_info, name)
        else:
            setattr(work_tile_info, name, value)


def _parse_dsl_version(dsl_version: str | None) -> Version | None:
    try:
        return Version(dsl_version) if dsl_version is not None else None
    except InvalidVersion:
        return None


def _gates_wait_cursor_by_release(task_cls: Any) -> bool:
    """Whether ``Task._run_state_advance`` contains the release-only gate.

    Older Task implementations have no ``_run_state_advance``; fixed ones gate
    split wait cursors by the wait policy, so neither contains the gate.
    """
    method = task_cls.__dict__.get("_run_state_advance")
    if method is None:
        return False
    try:
        source = inspect.getsource(inspect.unwrap(method))
    except (OSError, TypeError):
        return False
    return _RELEASE_GATED_CONSUMER_ADVANCE in source


def _dsl_gates_wait_cursor_by_release(task_cls: Any, dsl_version: str | None) -> bool:
    """Whether this DSL advances split wait cursors under the release policy.

    CUTLASS DSL 4.9 gates every consumer cursor advance by the release policy.
    A wait-only task that waits on every CTA (the 2-CTA LDGSTS sync relay)
    then keeps its peer-CTA cursor on the first stage and phase while the
    leader releases. The peer passes later waits on an already completed
    phase and hangs once that barrier wraps. 4.8 predates the bug and the 4.9
    release branch was cut before its fix. Internal builds can report
    placeholder versions below 4.7, the first Task Scheduling release; for
    those the installed source decides.
    """
    parsed_version = _parse_dsl_version(dsl_version)
    if parsed_version is None or parsed_version < Version("4.7"):
        return _gates_wait_cursor_by_release(task_cls)
    return Version("4.9.0.dev0") <= parsed_version < Version("4.10.0.dev0")


def _wait_cursor_fix_installed(task_cls: Any) -> bool:
    method = task_cls.__dict__.get("_run_state_advance")
    return getattr(method, _WAIT_CURSOR_FIX_MARKER, False)


def _install_wait_cursor_advance_fix(task_cls: Any, producer_role: Any) -> bool:
    """Gate split wait-cursor advances by the wait policy.

    Returns whether ``task_cls`` was patched by this call. While
    ``_run_state_advance`` lowers a split consumer's wait cursor (slot 0 under
    ``advance_on_wait``), its release-policy gate uses the wait signaling
    instead, matching the fixed DSL. Other cursors and gates keep the installed
    behavior, so patching a fixed ``Task`` changes nothing.
    """
    if _wait_cursor_fix_installed(task_cls):
        return False
    missing = [
        name
        for name in ("_run_state_advance", "_leader_cta_gate")
        if name not in task_cls.__dict__
    ]
    if missing:
        raise RuntimeError(
            f"Cannot apply the Task wait-cursor fix: {task_cls.__qualname__} "
            f"defines no {', '.join(missing)}"
        )
    run_state_advance = task_cls._run_state_advance
    leader_cta_gate = task_cls._leader_cta_gate

    def _run_state_advance(self, node):
        state = node.state
        cfg = getattr(state.resource, "pipeline_config", None)
        wait_signaling = getattr(cfg, "consumer_wait_signaling_threads", None)
        if (
            state.role is producer_role
            or state.slot != 0
            or not getattr(cfg, "advance_on_wait", False)
            or wait_signaling is None
        ):
            return run_state_advance(self, node)
        token = _WAIT_CURSOR_SIGNALING.set((cfg, wait_signaling))
        try:
            return run_state_advance(self, node)
        finally:
            _WAIT_CURSOR_SIGNALING.reset(token)

    def _leader_cta_gate(self, cfg, signaling):
        override = _WAIT_CURSOR_SIGNALING.get()
        if (
            override is not None
            and override[0] is cfg
            and signaling is cfg.consumer_signaling_threads
        ):
            signaling = override[1]
        return leader_cta_gate(self, cfg, signaling)

    setattr(_run_state_advance, _WAIT_CURSOR_FIX_MARKER, True)
    task_cls._run_state_advance = _run_state_advance
    task_cls._leader_cta_gate = _leader_cta_gate
    return True


def _fix_installed_task_wait_cursor_advance() -> None:
    """Apply the wait-cursor fix to the installed ``Task`` for the process.

    Unlike ``WorkTileInfo``, this is not scoped: dense GEMM builds Tasks outside
    ``task_scheduling_scope()``, and the patch only reproduces fixed DSL
    lowering for Task Scheduling kernels.
    """
    import cutlass

    task_module = importlib.import_module("cutlass.experimental.task_scheduling.task")
    task_cls = task_module.Task
    if _dsl_gates_wait_cursor_by_release(
        task_cls, getattr(cutlass, "__version__", None)
    ):
        _install_wait_cursor_advance_fix(task_cls, task_module.StateRole.Producer)


def _has_required_modules() -> bool:
    global _ORIGINAL_WORK_TILE_INFO, _TASK_SCHEDULING_WORK_TILE_INFO

    # Capture CUTLASS' general-purpose implementation before importing Task
    # Scheduling. CUTLASS DSL 4.7 mutates this class at module import time.
    importlib.import_module("cutlass")
    importlib.import_module("cutlass.cute")
    if _ORIGINAL_WORK_TILE_INFO is None:
        _ORIGINAL_WORK_TILE_INFO = _snapshot_work_tile_info()

    required = (
        "cutlass.experimental.primitives",
        "cutlass.experimental.task_scheduling",
    )
    try:
        for name in required:
            importlib.import_module(name)
        _fix_installed_task_wait_cursor_advance()
        if _TASK_SCHEDULING_WORK_TILE_INFO is None:
            _TASK_SCHEDULING_WORK_TILE_INFO = _snapshot_work_tile_info()
    finally:
        # Merely checking/loading Prims-TS must not change unrelated CUTLASS
        # kernels in this process. The TS representation is installed only by
        # task_scheduling_scope() while a Prims-TS kernel is built or compiled.
        _apply_work_tile_info(_ORIGINAL_WORK_TILE_INFO)
    return True


def ensure_cutlass_dsl_experimental() -> bool:
    """Return whether Prims-TS dependencies are importable from installed wheels."""

    global _BOOTSTRAPPED, _BOOTSTRAP_ERROR

    if _BOOTSTRAPPED:
        return True
    if _BOOTSTRAP_ERROR is not None:
        return False

    with _BOOTSTRAP_LOCK:
        if _BOOTSTRAPPED:
            return True
        if _BOOTSTRAP_ERROR is not None:
            return False

        try:
            importlib.invalidate_caches()
            _has_required_modules()
        except BaseException as exc:
            _BOOTSTRAP_ERROR = exc
            return False

        _BOOTSTRAPPED = True
        return True


def require_cutlass_dsl_experimental() -> None:
    if ensure_cutlass_dsl_experimental():
        return
    raise RuntimeError(
        "Prims-TS requires the CUTLASS DSL wheel. Install the pinned "
        "release-branch wheel before using Prims-TS kernels."
    ) from _BOOTSTRAP_ERROR


def _dsl_skips_clc_producer_tail(work_queue_cls: Any, dsl_version: str | None) -> bool:
    """Whether this DSL needs a cluster-exit barrier around CLC teardown."""

    marker = getattr(work_queue_cls, "CLC_PRODUCER_TAIL_DRAINS", None)
    if marker is not None:
        return not bool(marker)

    parsed_version = _parse_dsl_version(dsl_version)

    # Task scheduling first shipped in 4.7. Internal/source builds can report
    # placeholder versions such as 0.3.0 or 0.0.0 while carrying newer code,
    # so only the known-good release window is exempt from the workaround.
    if parsed_version is None:
        return True
    return not (Version("4.7") <= parsed_version < Version("4.9.0.dev0"))


@functools.cache
def _installed_dsl_skips_clc_producer_tail() -> bool:
    require_cutlass_dsl_experimental()

    import cutlass
    from cutlass.experimental.task_scheduling.resources import WorkQueue

    return _dsl_skips_clc_producer_tail(
        WorkQueue, getattr(cutlass, "__version__", None)
    )


def clc_exit_cluster_barrier_required(override: str | None = None) -> bool:
    """Whether Prims-TS kernels need the CLC teardown compatibility barrier."""

    if override is None:
        override = os.environ.get(_CLC_EXIT_BARRIER_ENV, "auto")
    if override == "1":
        return True
    if override == "0":
        return False
    if override != "auto":
        raise ValueError(f"{_CLC_EXIT_BARRIER_ENV} must be one of auto, 0, or 1")
    return _installed_dsl_skips_clc_producer_tail()


@contextmanager
def task_scheduling_scope() -> Iterator[None]:
    """Temporarily install CUTLASS Task Scheduling's ``WorkTileInfo`` methods."""

    global _TASK_SCHEDULING_SCOPE_DEPTH

    require_cutlass_dsl_experimental()
    assert _ORIGINAL_WORK_TILE_INFO is not None
    assert _TASK_SCHEDULING_WORK_TILE_INFO is not None

    # WorkTileInfo is a process-global class, so hold this re-entrant lock for
    # the full scope. Nested compilation in the same thread is supported;
    # concurrent compilation waits rather than observing a half-restored type.
    with _BOOTSTRAP_LOCK:
        if _TASK_SCHEDULING_SCOPE_DEPTH == 0:
            _apply_work_tile_info(_TASK_SCHEDULING_WORK_TILE_INFO)
        _TASK_SCHEDULING_SCOPE_DEPTH += 1
        try:
            yield
        finally:
            _TASK_SCHEDULING_SCOPE_DEPTH -= 1
            if _TASK_SCHEDULING_SCOPE_DEPTH == 0:
                _apply_work_tile_info(_ORIGINAL_WORK_TILE_INFO)


def get_cutlass_dsl_bootstrap_error() -> BaseException | None:
    return _BOOTSTRAP_ERROR
