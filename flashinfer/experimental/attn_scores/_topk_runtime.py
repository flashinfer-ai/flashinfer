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
"""Shared capture, validation and compilation boundaries for MQA TopK."""

from __future__ import annotations
from bisect import bisect_left
import importlib.util
from typing import Any, Tuple
import torch
from ...utils import get_compute_capability

try:
    from torch._C import _cuda_getCurrentRawStream as _raw_stream
except ImportError:
    _raw_stream = None
_CUTE_DSL_AVAILABLE = (
    importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)


def _validate_topk_device(
    device: torch.device, *, allow_sm107: bool = False
) -> tuple[int, int]:
    """Reject devices outside the selected backend's supported architectures."""
    capability = get_compute_capability(device)
    if capability not in ((10, 0), (10, 3)) and not (
        allow_sm107 and capability == (10, 7)
    ):
        raise ValueError("TopK requires SM100 or SM103")
    return capability


if _CUTE_DSL_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute

    for _definition_module in (".kernels.topk_metadata",):
        importlib.import_module(_definition_module, __package__)
    del _definition_module
_STREAM_CACHE: dict[Tuple[int, int], Any] = {}


def _byte_range(tensor: torch.Tensor) -> Tuple[int, int]:
    """Return the occupied positive-stride byte interval for alias checks."""
    begin = tensor.data_ptr()
    if tensor.is_contiguous():
        return (begin, begin + max(1, tensor.numel()) * tensor.element_size())
    elements = 1
    if tensor.numel() != 0:
        elements += sum(
            (
                (size - 1) * stride
                for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
            )
        )
    return (begin, begin + elements * tensor.element_size())


def _overlap(left: Tuple[int, int], right: Tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def _merge_byte_ranges(tensors: Any) -> Tuple[Tuple[int, int], ...]:
    """Return sorted, merged byte intervals for all non-empty tensors."""
    ranges = sorted(
        _byte_range(t) for t in tensors if isinstance(t, torch.Tensor) and t.numel()
    )
    merged: list[Tuple[int, int]] = []
    for begin, end in ranges:
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((begin, end))
    return tuple(merged)


def _overlaps_ranges(
    bounds: Tuple[int, int], ranges: Tuple[Tuple[int, int], ...]
) -> bool:
    index = bisect_left(ranges, (bounds[1],))
    return index > 0 and _overlap(bounds, ranges[index - 1])


def _device_ordinal(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _current_stream(device: torch.device):
    device_index = _device_ordinal(device)
    raw_stream = (
        _raw_stream(device_index)
        if _raw_stream is not None
        else torch.cuda.current_stream(device_index).cuda_stream
    )
    key = (device_index, raw_stream)
    stream = _STREAM_CACHE.get(key)
    if stream is None:
        stream = cuda.CUstream(raw_stream)
        _STREAM_CACHE[key] = stream
    return stream


def _compile_for_device(device: torch.device, kernel, *args):
    """Keep build context and generated architecture aligned with the tensor key."""
    with torch.cuda.device(device):
        major, minor = torch.cuda.get_device_capability(device)
        options = f"--gpu-arch sm_{major}{minor}a"
        max_registers = getattr(kernel, "ptxas_max_registers", None)
        if max_registers is not None:
            options += f" --ptxas-options=--maxrregcount={max_registers}"
        from ._compile_cache import compile_runtime_kernel

        compiled = compile_runtime_kernel(
            kernel, args, options, lambda: cute.compile(kernel, *args, options=options)
        )
        compiled.to(_device_ordinal(device))
        return compiled


def _require_cute() -> None:
    if not _CUTE_DSL_AVAILABLE:
        raise RuntimeError("MQA TopK requires nvidia-cutlass-dsl")
