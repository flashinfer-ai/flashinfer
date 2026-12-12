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
"""Gates shared by the host modules of the generated sm_107a decode GEMM programs
(``cake_mxfp8_decode_gemm``, ``cake_fp8_e4m3_e5m2_decode_gemm`` and
``cake_bf16_lm_head_gemm``).

The programs ship for ``sm_107a`` only, and their cells were measured on 212-SM
devices with a CUDA 13.5 toolkit and the memory at its full clock. A route needs:

- the device: compute capability (10, 7), 212 SMs, a toolkit of at least CUDA
  13.5 (:func:`device_serves`, read once per device);
- for ``backend="auto"``: the memory at its full clock
  (:func:`flashinfer.cake_locality.memory_at_full_clock`), no autotuning context
  (tuning warm-ups populate the cache of the API's other backends exactly as
  before) and ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES`` unset (:func:`auto_open`);
- the program built and loaded (:class:`Programs`). The first call of a program
  builds it through FlashInfer's JIT. ``auto`` builds nothing while the current
  stream of the operands' device captures a CUDA graph (that call takes the
  API's other backends and the next eager call builds it), and a program whose
  build or load raised is not tried again by ``auto`` in this process.

Every check reads host values and tensor metadata only: no tensor contents and
no synchronization.
"""

from __future__ import annotations

import functools
import importlib
import logging
import threading
from typing import Any, Callable, Optional

import torch

from .. import cake_locality
from ..api_logging import cake_auto_candidates_enabled
from ..autotuner import AutoTuner

TARGET = "sm_107a"
CAPABILITY = (10, 7)
SM_COUNT = 212
CUDA_FLOOR = (13, 5)

_LOGGER = logging.getLogger(__name__)


class CakeRouteError(NotImplementedError):
    """An explicit ``backend="cake"`` call the programs cannot serve."""


@functools.cache
def _toolkit_supported() -> bool:
    try:
        from ..jit.cpp_ext import get_cuda_version

        version = get_cuda_version()
        return (int(version.major), int(version.minor)) >= CUDA_FLOOR
    except Exception:  # noqa: BLE001 - no toolkit to build with
        return False


@functools.cache
def _capability(index: int) -> tuple[int, int]:
    return tuple(torch.cuda.get_device_capability(index))  # type: ignore[return-value]


@functools.cache
def _sm_count(index: int) -> int:
    return int(torch.cuda.get_device_properties(index).multi_processor_count)


def is_sm107(device: torch.device) -> bool:
    """Whether ``device`` is an ``sm_107a`` CUDA device (cached capability)."""
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return _capability(index) == CAPABILITY


def device_refusal(device: torch.device) -> Optional[str]:
    """Why the programs cannot serve ``device``, or ``None`` when they can."""
    if device.type != "cuda":
        return f"{device} is not a CUDA device"
    index = torch.cuda.current_device() if device.index is None else device.index
    capability = _capability(index)
    if capability != CAPABILITY:
        return f"the programs ship for {TARGET}; the device is sm_{capability[0]}{capability[1]}"
    if _sm_count(index) != SM_COUNT:
        return (
            f"the routes were measured on {SM_COUNT}-SM devices; the device has "
            f"{_sm_count(index)} SMs"
        )
    if not _toolkit_supported():
        return (
            f"the programs need a CUDA {CUDA_FLOOR[0]}.{CUDA_FLOOR[1]} toolkit or newer"
        )
    return None


def device_serves(device: torch.device) -> bool:
    """Whether the programs can serve ``device`` (:func:`device_refusal`)."""
    return device_refusal(device) is None


def auto_open(device: torch.device) -> bool:
    """Whether ``backend="auto"`` may route a measured cell on ``device`` now."""
    if not cake_auto_candidates_enabled():
        return False
    if AutoTuner.get().is_tuning_mode:
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return cake_locality.memory_at_full_clock(index)


def aligned(*tensors: torch.Tensor) -> bool:
    """Whether every tensor's data pointer is a multiple of 16 bytes."""
    return all(int(t.data_ptr()) % 16 == 0 for t in tensors)


def overlaps(out: torch.Tensor, *inputs: torch.Tensor) -> bool:
    """Whether the bytes of ``out`` overlap the bytes of any input."""
    o = int(out.data_ptr())
    o_end = o + out.numel() * out.element_size()
    for t in inputs:
        s = int(t.data_ptr())
        if o < s + t.numel() * t.element_size() and s < o_end:
            return True
    return False


class Programs:
    """The bindings of one generated loader (``flashinfer.jit.<loader>``), each
    built and loaded once per process. ``args`` maps a program identifier to the
    arguments its host passes; a generated record taking others is refused."""

    def __init__(self, loader: str, args: Callable[[str], tuple[str, ...]]) -> None:
        self._loader = loader
        self._args = args
        self._entries: dict[str, Any] = {}
        self._failed: dict[str, str] = {}
        self._lock = threading.Lock()

    def _load(self, identifier: str) -> Any:
        programs = importlib.import_module(f"flashinfer.jit.{self._loader}")
        record = getattr(programs, identifier)
        expected = self._args(identifier)
        if tuple(record.args) != expected:
            raise RuntimeError(
                f"the generated {record.name} binding takes {list(record.args)}; "
                f"the host passes {list(expected)}"
            )
        return record.entry(TARGET)

    def entry(
        self, identifier: str, *, explicit: bool, device_index: Optional[int] = None
    ) -> Any:
        """The loaded binding of ``identifier``, or ``None`` for ``auto`` when it is
        not available now (a remembered failure, or a first build while the
        current stream of device ``device_index``, the operands' device, captures
        a graph; ``None`` is the current device). An explicit call raises the
        build or load error instead."""
        entry = self._entries.get(identifier)
        if entry is not None:
            return entry
        if not explicit:
            if identifier in self._failed:
                return None
            index = (
                torch.cuda.current_device() if device_index is None else device_index
            )
            if cake_locality._stream_capturing(index):
                return None
        with self._lock:
            entry = self._entries.get(identifier)
            if entry is not None:
                return entry
            # A failure recorded while this call waited for the lock: auto does
            # not build the program again.
            if not explicit and identifier in self._failed:
                return None
            try:
                entry = self._load(identifier)
            except Exception as exc:
                if explicit:
                    raise
                self._failed[identifier] = f"{type(exc).__name__}: {exc}"
                _LOGGER.warning(
                    "[%s] program %s unavailable; backend='auto' keeps the other "
                    "backends for its cells in this process: %s",
                    self._loader,
                    identifier,
                    self._failed[identifier],
                )
                return None
            self._entries[identifier] = entry
            return entry
