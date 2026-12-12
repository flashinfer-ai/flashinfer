"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from typing import List, Optional, Tuple

import torch


class _PinnedPlanBufferPool:
    """Double-buffered pinned host workspace pool for async ``plan()`` H2D copies.

    Each ``plan()`` writes metadata into a pinned host staging buffer and launches
    an asynchronous H2D copy into the device integer workspace. Alternating between
    two host slots with per-slot CUDA events ensures a subsequent ``plan()`` does
    not overwrite a staging buffer whose queued copy has not yet executed.

    The second slot is allocated lazily on the first reuse so single-plan
    wrappers (for example one wrapper per CUDA graph bucket) pin only one buffer.
    """

    def __init__(
        self,
        device: torch.device,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        initial_buffer: Optional[torch.Tensor] = None,
        lazy_events: bool = False,
        alloc_pinned: bool = True,
    ) -> None:
        self._device = torch.device(device)
        self._shape = tuple(shape)
        self._dtype = dtype
        self._idx = 0
        self._active_slot = 0

        if initial_buffer is not None:
            slot0 = initial_buffer
        elif alloc_pinned:
            slot0 = self._alloc()
        else:
            slot0 = torch.empty((0,), dtype=self._dtype, device="cpu")
        self._buffers: List[Optional[torch.Tensor]] = [slot0, None]

        self._events: Optional[List[torch.cuda.Event]] = None
        if not lazy_events and self._device.type == "cuda":
            self._events = self._create_events()

    def _alloc(
        self,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return torch.empty(
            self._shape if shape is None else shape,
            dtype=self._dtype if dtype is None else dtype,
            device="cpu",
            pin_memory=(self._device.type == "cuda"),
        )

    def _create_events(self) -> List[torch.cuda.Event]:
        with torch.cuda.device(self._device):
            return [torch.cuda.Event(enable_timing=False) for _ in range(2)]

    @property
    def active_buffer(self) -> torch.Tensor:
        buf = self._buffers[self._active_slot]
        assert buf is not None
        return buf

    def acquire(self) -> Tuple[int, torch.Tensor]:
        """Return ``(slot_idx, host_buffer)`` safe to overwrite for the next plan."""
        if self._events is None and self._device.type == "cuda":
            self._events = self._create_events()
        slot = self._idx % 2
        if self._events is not None:
            ev = self._events[slot]
            if not ev.query():
                ev.synchronize()
        buf = self._buffers[slot]
        if buf is None:
            buf = self._alloc()
            self._buffers[slot] = buf
        self._active_slot = slot
        return slot, buf

    def record(self, slot: int) -> None:
        """Record completion of the async H2D copy launched on ``slot``."""
        if self._events is not None:
            self._events[slot].record(torch.cuda.current_stream(self._device))
        self._idx += 1

    def wait_all(self) -> None:
        """Synchronize any in-flight pinned host copies across both slots."""
        if self._events is None:
            return
        for ev in self._events:
            if not ev.query():
                ev.synchronize()

    def reset(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        alloc_pinned: bool = True,
    ) -> torch.Tensor:
        """Drain pending copies, reallocate slot 0 for the new workspace, and return it."""
        self.wait_all()
        new_shape = tuple(shape)
        slot0 = (
            self._alloc(new_shape, dtype)
            if alloc_pinned
            else torch.empty((0,), dtype=dtype, device="cpu")
        )
        self._shape = new_shape
        self._dtype = dtype
        self._idx = 0
        self._active_slot = 0
        self._buffers = [slot0, None]
        return slot0

    def cleanup_for_del(self) -> None:
        """Wait for pending H2D copies before GC, skipping during CUDA graph capture."""
        try:
            if (
                hasattr(torch.cuda, "is_current_stream_capturing")
                and torch.cuda.is_current_stream_capturing()
            ):
                return
            if self._events is None or not torch.cuda.is_initialized():
                return
            self.wait_all()
        except Exception:
            pass
