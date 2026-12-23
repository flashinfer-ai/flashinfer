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
"""Address-stable step inputs and pool ownership for MQA TopK."""

from __future__ import annotations
from bisect import bisect_left
from dataclasses import dataclass
import logging
from threading import RLock
from typing import Any
import weakref
import torch


_deferred_metadata_modules: list[Any] = []
_deferred_metadata_lock = RLock()
_logger = logging.getLogger(__name__)


def _retire_metadata_module(module):
    """Queue retirement without calling CUDA from a finalizer thread."""
    with _deferred_metadata_lock:
        _deferred_metadata_modules.append(module)


def _drain_deferred_metadata_modules():
    """Release queued libraries at an eager API boundary.

    Capture status is stream-local; callers must not invoke this boundary while
    another stream is undergoing global capture.
    """
    global _deferred_metadata_modules
    with _deferred_metadata_lock:
        if not _deferred_metadata_modules:
            return
    try:
        if torch.cuda.is_current_stream_capturing():
            return
    except RuntimeError:
        return
    with _deferred_metadata_lock:
        pending, _deferred_metadata_modules = _deferred_metadata_modules, []
    for module in pending:
        try:
            module.unload()
        except Exception:
            _logger.exception("Failed to unload a retired CUDA metadata module")


def _bind_metadata_module_lifetime(compiled):
    """Defer JIT module unloading to an eager boundary.

    A finalizer may run during CUDA graph capture on another thread.
    """
    module = getattr(compiled, "jit_module", None)
    if module is not None:
        weakref.finalize(compiled, _retire_metadata_module, module)
    return compiled


class _BoundPlanTensors(tuple):
    """Keep CuTe launch descriptors for address-stable metadata tensors."""

    def __init__(self, tensors):
        self._pointers = [p for tensor in self for p in tensor.__c_pointers__()]

    def __c_pointers__(self):
        return self._pointers


def _validate_step_shape(capacity, num_query_rows, next_n):
    if (
        type(num_query_rows) is not int
        or not 0 <= num_query_rows <= capacity.max_chunk_size
    ):
        raise ValueError("num_query_rows must fit max_chunk_size")
    if next_n is not None and (type(next_n) is not int or next_n not in (1, 2, 4)):
        raise ValueError("next_n must be None, 1, 2 or 4")


@dataclass(frozen=True)
class _TopKCapacity:
    """Host-side bounds for one planning bucket. Context lengths count original
    tokens. Floor physical lengths per request. The chunk bounds all supplied Q rows.
    """

    num_heads: int
    head_dim: int
    compression_ratio: int
    max_context_length: int
    max_chunk_size: int
    max_batch_size: int

    def __post_init__(self) -> None:
        for name in (
            "num_heads",
            "head_dim",
            "max_context_length",
            "max_chunk_size",
            "max_batch_size",
        ):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value < 2**31:
                raise ValueError(f"{name} must be a positive int32 value")
        if self.head_dim % 32:
            raise ValueError("head_dim must be divisible by 32")
        if type(self.compression_ratio) is not int or self.compression_ratio not in (
            1,
            2,
            4,
        ):
            raise ValueError("compression_ratio must be 1, 2 or 4")


class _CapacityStepInputs:
    """Stage copies or bind caller inputs at stable addresses for graph replay.
    The supplied Q extent bounds live rows. Refresh validates extents, prefixes
    and capacity (bits 1, 2 and 4). Errors publish zero active rows and owner -1.

    Refresh reads the caller's step prefixes in place when its compiled
    operands accept their extent, and stages copies of any other extent.
    """

    def __init__(
        self,
        capacity: _TopKCapacity,
        *,
        device,
        qkv_dtype,
        weights_dtype,
        refresh_type,
        max_query_rows=None,
        num_keys=None,
        uniform_weights=False,
    ):
        from ._topk_runtime import _require_cute

        _require_cute()
        from cutlass.cute.runtime import from_dlpack

        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("capacity device must be CUDA")
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("capacity buffers must be prepared outside capture")
            device = torch.device("cuda", torch.cuda.current_device())
        self.capacity = capacity
        self._num_keys = num_keys
        self.device = device
        self.q = torch.empty(
            (
                capacity.max_chunk_size,
                capacity.num_heads,
                capacity.head_dim // (2 if qkv_dtype == "mxfp4" else 1),
            ),
            dtype=torch.uint8 if qkv_dtype == "mxfp4" else torch.float8_e4m3fn,
            device=self.device,
        )
        self.weights = (
            None
            if uniform_weights
            else torch.empty(
                (capacity.max_chunk_size, capacity.num_heads),
                dtype=weights_dtype,
                device=self.device,
            )
        )
        prefix_shape = (capacity.max_batch_size + 1,)
        self.qo_indptr = torch.zeros(
            prefix_shape, dtype=torch.int32, device=self.device
        )
        self.kv_indptr = torch.zeros_like(self.qo_indptr)
        # The prefixes the next refresh reads: the caller's, or these copies.
        self.step_prefixes = (self.qo_indptr, self.kv_indptr)
        self._prefix_bindings: dict[tuple[int, int], _BoundPlanTensors] = {}
        self.step_shape = torch.zeros(2, dtype=torch.int32, device=self.device)
        self._written_step_shape: tuple[int, int] | None = None
        self._skip_repeated_step_shape = True
        self.safe_qo_indptr = torch.zeros_like(self.qo_indptr)
        self.physical_kv_indptr = torch.zeros_like(self.qo_indptr)
        self.active_shape = torch.zeros_like(self.step_shape)
        self.row_ends = torch.zeros(
            capacity.max_chunk_size, dtype=torch.int32, device=self.device
        )
        self.row_requests = torch.full_like(self.row_ends, -1)
        self.error = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.repair_error = torch.zeros_like(self.error)
        tensors = (
            self.qo_indptr,
            self.kv_indptr,
            self.step_shape,
            self.safe_qo_indptr,
            self.physical_kv_indptr,
            self.active_shape,
            self.row_ends,
            self.row_requests,
            self.error,
            self.repair_error,
        )
        self._args = tuple(from_dlpack(tensor, assumed_align=4) for tensor in tensors)
        self._refresh_kernel = refresh_type(
            capacity.max_context_length,
            capacity.max_chunk_size,
            capacity.max_batch_size,
            capacity.compression_ratio,
            max_query_rows=max_query_rows,
        )
        self.score_windows = ()
        self._stage_prefixes = None
        self._compiled = None
        self._ranges_compiled = None
        self._range_args = None
        self._range_shape: tuple[int, int] | None = None
        self._staging_bounds: tuple[tuple[int, int], ...] | None = None
        self._using_ranges = False
        self._next_n = 0
        from ._topk_host_hints import _HostHintValidation

        self._host_hint_validation = _HostHintValidation(capacity, self.device)

    def bind_score_windows(self, top_k, starts, ends, score_ends):
        from cutlass.cute.runtime import from_dlpack

        self._refresh_kernel.score_top_k = top_k
        self.score_windows = (starts, ends, score_ends)
        self._args += tuple(from_dlpack(t, assumed_align=4) for t in self.score_windows)

    def input_buffers(self) -> dict[str, torch.Tensor]:
        result = {"q": self.q}
        if self.weights is not None:
            result["weights"] = self.weights
        result.update(qo_indptr=self.qo_indptr, kv_indptr=self.kv_indptr)

        if self._range_args is not None:
            result.update(starts=self._range_starts, ends=self._range_ends)
        return result

    def _validate_payload(self, q, weights):
        c = self.capacity
        if not isinstance(q, torch.Tensor) or (
            self.weights is not None and not isinstance(weights, torch.Tensor)
        ):
            raise ValueError("step inputs must be tensors")
        if (
            q.device != self.device
            or q.dtype != self.q.dtype
            or q.ndim != 3
            or q.shape[1:] != self.q.shape[1:]
            or q.shape[0] > c.max_chunk_size
            or not q.is_contiguous()
            or (
                self.weights is not None
                and (
                    weights.device != self.device
                    or weights.dtype != self.weights.dtype
                    or weights.shape != (q.shape[0], c.num_heads)
                    or weights.stride(1) != 1
                    or weights.stride(0) < c.num_heads
                    or (weights.dtype == torch.float32 and not weights.is_contiguous())
                )
            )
        ):
            raise ValueError("Q and weights must match the planned shapes and dtypes")

    def _payload_copies(self, q, weights):
        self._validate_payload(q, weights)
        if q is self.q and weights is self.weights:
            return ()
        copies = ((self.q[: q.shape[0]], q),)
        if self.weights is not None:
            copies += ((self.weights[: q.shape[0]], weights),)
        return copies

    def _prefix_copies(self, qo_indptr, kv_indptr, *, full_destination=False):
        """Validate step prefix layouts without reading their device values."""
        if not all(isinstance(t, torch.Tensor) for t in (qo_indptr, kv_indptr)):
            raise ValueError("step inputs must be tensors")
        if (
            qo_indptr.device != self.device
            or kv_indptr.device != self.device
            or qo_indptr.dtype != torch.int32
            or kv_indptr.dtype != torch.int32
            or qo_indptr.ndim != 1
            or kv_indptr.shape != qo_indptr.shape
            or not 1 <= qo_indptr.numel() <= self.capacity.max_batch_size + 1
            or not qo_indptr.is_contiguous()
            or not kv_indptr.is_contiguous()
        ):
            raise ValueError("indptrs must be matching contiguous CUDA int32 [B+1]")
        if full_destination or qo_indptr.numel() == self.qo_indptr.numel():
            return ((self.qo_indptr, qo_indptr), (self.kv_indptr, kv_indptr))
        return (
            (self.qo_indptr[: qo_indptr.numel()], qo_indptr),
            (self.kv_indptr[: kv_indptr.numel()], kv_indptr),
        )

    def reads_prefixes_in_place(self, qo_indptr) -> bool:
        """Whether refresh reads prefixes of this extent without staging them.

        The static refresh is compiled for the capacity extent ``[B+1]``.
        """
        return qo_indptr.shape == self.qo_indptr.shape

    def _check_staging_aliases(self, copies) -> None:
        """Reject all cross-aliases before enqueuing the first staging copy."""
        from ._topk_runtime import _byte_range

        if self._staging_bounds is None:
            self._staging_bounds = tuple(
                sorted(
                    _byte_range(t) for t in self.input_buffers().values() if t.numel()
                )
            )
        owners = self._staging_bounds
        for destination, source in copies:
            if not source.numel():
                continue
            if source.is_contiguous():
                begin = source.data_ptr()
                end = begin + source.numel() * source.element_size()
            else:
                begin, end = _byte_range(source)
            # The independently allocated staging buffers have disjoint ranges.
            index = bisect_left(owners, (end,))
            if not index or begin >= owners[index - 1][1]:
                continue
            if begin != owners[index - 1][0] or begin != destination.data_ptr():
                raise ValueError("step inputs must not cross-alias staging buffers")
            # A self-alias skips the copy that would materialize the negative view.
            if source.is_neg():
                raise ValueError("a negative view cannot alias its staging buffer")

    def _copy_inputs(self, copies) -> None:
        self._check_staging_aliases(copies)
        for destination, source in copies:
            if destination.data_ptr() != source.data_ptr():
                destination.copy_(source)

    def stage_payload(self, q, weights) -> None:
        """Stage one layer without changing step metadata."""
        self._copy_inputs(self._payload_copies(q, weights))

    def refresh_ranges(self, ranges, copies, capturing):
        num_query_rows = ranges[0].numel()
        _validate_step_shape(self.capacity, num_query_rows, None)
        if self._range_args is None:
            if capturing:
                raise RuntimeError("plan_ranges must be warmed up before capture")
            from cutlass.cute.runtime import from_dlpack

            self._range_starts = torch.empty_like(self.row_ends)
            self._range_ends = torch.empty_like(self.row_ends)
            self._staging_bounds = None
            self._range_flags = self.qo_indptr.new_empty(
                self.capacity.max_batch_size * self._refresh_kernel.validation_ctas
            )
            self._range_args = tuple(
                from_dlpack(t, assumed_align=4)
                for t in (
                    self._range_starts,
                    self._range_ends,
                    self._range_flags,
                )
            )
            self._bound_range_args = _BoundPlanTensors(self._args + self._range_args)
        import cutlass
        from ._topk_runtime import _current_stream

        self._check_staging_aliases(
            copies
            + (
                (self._range_starts, ranges[0]),
                (self._range_ends, ranges[1]),
            )
        )
        batches = copies[0][1].numel() - 1 if copies else 1
        shape = (num_query_rows, batches)
        if shape != self._range_shape:
            self._range_extents = (
                cutlass.Int32(num_query_rows),
                cutlass.Int32(batches),
            )
            self._range_shape = shape
        args = (
            self._bound_range_args,
            cutlass.Int64(copies[0][1].data_ptr() if copies else 0),
            cutlass.Int64(copies[1][1].data_ptr() if copies else 0),
            cutlass.Int64(ranges[0].data_ptr()),
            cutlass.Int64(ranges[1].data_ptr()),
            *self._range_extents,
            _current_stream(self.device),
            self._num_keys,
        )
        if self._ranges_compiled is None:
            from ._topk_runtime import _compile_for_device
            from .kernels.continuous_topk_metadata import RefreshRangeInputs

            self._ranges_compiled = _bind_metadata_module_lifetime(
                _compile_for_device(
                    self.device,
                    RefreshRangeInputs(self._refresh_kernel),
                    tuple(args[0]),
                    *args[1:],
                )
            )
        if not capturing:
            stream = torch.cuda.current_stream(self.device)
            for tensor in ranges:
                tensor.record_stream(stream)
            for _, tensor in copies:
                tensor.record_stream(stream)
        self._ranges_compiled(*args)
        # The range kernel snapshots the caller's prefixes into staging.
        self.step_prefixes = (self.qo_indptr, self.kv_indptr)
        self._using_ranges = True
        self._next_n = 0
        # An explicit-range replay can overwrite step_shape after any eager plan.
        self._written_step_shape = None
        if capturing:
            self._skip_repeated_step_shape = False

    def stage_step(
        self,
        qo_indptr,
        kv_indptr,
        *,
        num_query_rows,
        next_n=None,
        prefix_copies=None,
        _shape_validated=False,
    ):
        """Bind or stage shared prefixes and publish the supplied Q extent."""
        if not _shape_validated:
            _validate_step_shape(self.capacity, num_query_rows, next_n)
        copies = (
            prefix_copies
            if prefix_copies is not None
            else self._prefix_copies(qo_indptr, kv_indptr)
        )
        # DLPack and pointer-based staging both expose raw storage.
        needs_copy = qo_indptr.is_neg() or kv_indptr.is_neg()
        in_place = self.reads_prefixes_in_place(qo_indptr) and not needs_copy
        if in_place:
            copies = ()
        step_shape = (num_query_rows, qo_indptr.numel() - 1)
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            capturing
            and copies
            and self._stage_prefixes is not None
            and not needs_copy
            and (
                qo_indptr.data_ptr() != self.qo_indptr.data_ptr()
                or kv_indptr.data_ptr() != self.kv_indptr.data_ptr()
            )
        ):
            from ._topk_runtime import _current_stream

            self._check_staging_aliases(copies)
            self._stage_prefixes(
                self._prefix_args,
                qo_indptr.data_ptr(),
                kv_indptr.data_ptr(),
                *step_shape,
                _current_stream(self.device),
            )
        else:
            self._copy_inputs(copies)
            if (
                capturing
                or not self._skip_repeated_step_shape
                or step_shape != self._written_step_shape
            ):
                self.step_shape.view(torch.int64).fill_(
                    step_shape[0] | step_shape[1] << 32
                )
        self.step_prefixes = (
            (qo_indptr, kv_indptr) if in_place else (self.qo_indptr, self.kv_indptr)
        )
        self._using_ranges = False
        self._next_n = 0 if next_n is None else next_n
        self._written_step_shape = step_shape
        if capturing:
            self._skip_repeated_step_shape = False

    def refresh(self) -> None:
        self.prepare()
        with torch.cuda.device(self.device):
            self._launch_refresh()
            self._host_hint_validation.check(self)

    def _launch_refresh(self):
        from ._topk_runtime import _current_stream

        assert self._compiled is not None
        args = self._bound_args
        qo_indptr, kv_indptr = self.step_prefixes
        # The static operands read both staging buffers; a caller may pass only one.
        if qo_indptr is not self.qo_indptr or kv_indptr is not self.kv_indptr:
            args = self._bind_prefixes(qo_indptr, kv_indptr)
        self._compiled(
            args, self._next_n, _current_stream(self.device), None, self._num_keys
        )

    def _bind_prefixes(self, qo_indptr, kv_indptr):
        """Refresh operands that read the caller's prefixes in place."""
        from cutlass.cute.runtime import from_dlpack

        key = (qo_indptr.data_ptr(), kv_indptr.data_ptr())
        bound = self._prefix_bindings.get(key)
        if bound is None:
            if len(self._prefix_bindings) >= 8:
                # Steps usually reuse one prefix pair; rebuild the rest.
                self._prefix_bindings.clear()
            prefixes = (from_dlpack(t, assumed_align=4) for t in (qo_indptr, kv_indptr))
            bound = _BoundPlanTensors((*prefixes, *self._args[2:]))
            self._prefix_bindings[key] = bound
        return bound

    def _compile_refresh(self):
        from ._topk_runtime import _compile_for_device, _current_stream

        return _compile_for_device(
            self.device,
            self._refresh_kernel,
            tuple(self._args),
            0,
            _current_stream(self.device),
            None,
            self._num_keys,
        )

    def prepared_for(self, ranges):
        return (self._ranges_compiled if ranges else self._compiled) is not None

    @property
    def is_prepared(self):
        return self.prepared_for(self._using_ranges)

    def prepare(self) -> None:
        """Compile metadata consumers outside capture without moving their buffers."""
        from ._topk_runtime import _compile_for_device, _current_stream

        if self._compiled is not None:
            return
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("metadata must be prepared outside capture")
            compiled = _bind_metadata_module_lifetime(self._compile_refresh())
            from .kernels.continuous_topk_metadata import StagePrefixes

            self._bound_args = _BoundPlanTensors(self._args)
            self._prefix_args = _BoundPlanTensors(self._args[:3])
            self._stage_prefixes = _bind_metadata_module_lifetime(
                _compile_for_device(
                    self.device,
                    StagePrefixes(),
                    tuple(self._prefix_args),
                    self.qo_indptr.data_ptr(),
                    self.kv_indptr.data_ptr(),
                    0,
                    0,
                    _current_stream(self.device),
                )
            )
        # Publish only after compilation succeeds, so a failed first preparation
        # can be retried with the same staging addresses.
        self._compiled = compiled
