# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Kept launch arguments for direct-output launches of the SM90 MXFP4 / NVFP4
MegaMoE.

The frontend keys its launch entry on the output pointer, so a launch into a
caller-owned output marshals every argument again. An entry here keeps, per
compiled kernel and input tensors, the execution arguments of such a launch
and repeats it with the caller's output (and addend) written into memory
descriptors the entry owns. The output and the addend are never kept. Not
thread safe, as the frontend's own entry.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from operator import attrgetter
from typing import Any, Callable, Optional

import torch

_MAX_ENTRIES = 1024
_FP8_INPUTS = attrgetter(
    "activation",
    "activation_sf",
    "topk_idx",
    "topk_weights",
    "fc1_weight",
    "fc1_weight_sf",
    "fc1_activation_dequant_scale",
    "fc1_weight_dequant_scale",
    "fc2_weight",
    "fc2_weight_sf",
    "fc2_activation_dequant_scale",
    "fc2_weight_dequant_scale",
)
_BF16_INPUTS = attrgetter(
    "activation",
    "topk_idx",
    "topk_weights",
    "fc1_weight",
    "fc2_weight",
)


def _input_tensors(inputs: Any) -> tuple:
    if hasattr(inputs, "activation_sf"):
        return _FP8_INPUTS(inputs)
    return _BF16_INPUTS(inputs)


_TAIL_KWARGS = ("topk_idx", "topk_weights", "shared_workspace", "stream")


@dataclass(slots=True)
class _Entry:
    tensors: tuple  # the twelve inputs: alive, so their ids stay the key
    stream: int
    kwargs: dict
    out: Any  # descriptor of the caller's output
    add: Any  # descriptor of the caller's addend
    tails: Optional[list]  # split kernel: reduce tail args [plain, with addend]
    args: Any = None  # megakernel: (execution arguments, their owner)
    verified: bool = False  # the descriptors, against the DSL's at the first hit


def _current_stream() -> int:
    return torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())


# CuTe DSL internals (cutlass-dsl 4.7 / 4.8), used only in the three functions
# below: a compiled function is ``generate_execution_args`` followed by
# ``run_compiled_program``, and a dynamic-layout 2D tensor argument is one
# pointer to {data pointer, int32 rows, int32 columns, int64 row stride}.


def _descriptor(tensor: torch.Tensor) -> Any:
    rows, columns = tensor.shape
    return (ctypes.c_uint64 * 3)(tensor.data_ptr(), rows | (columns << 32), columns)


def _address(value: Any) -> Optional[int]:
    if isinstance(value, ctypes.c_void_p):
        return value.value
    return value if type(value) is int else None


def _descriptor_address(cute_tensor: Any) -> Optional[int]:
    pointers = cute_tensor.__c_pointers__()
    return _address(pointers[0]) if len(pointers) == 1 else None


def _matches(descriptor: Any, cute_tensor: Any) -> bool:
    """Whether ``descriptor`` is the one the DSL built for ``cute_tensor``."""
    address = _descriptor_address(cute_tensor)
    return (
        bool(address)
        and tuple(cute_tensor.dynamic_shapes_mask) == (1, 1)
        and tuple(cute_tensor.dynamic_strides_mask) == (1, 0)
        and ctypes.string_at(address, 24) == bytes(descriptor)
    )


def _marshal(compiled: Any, kwargs: dict, tensors: tuple, descriptors: tuple) -> Any:
    """Execution arguments of ``compiled(**kwargs)`` with ``descriptors`` in
    the slots of the CuTe ``tensors``, or None where that cannot be done."""
    try:
        # Match hopper_fp8.py when replaying packed launch arguments.
        args, owner = compiled.generate_execution_args(**kwargs)
        args = list(args)
        slots = []
        for tensor, descriptor in zip(tensors, descriptors, strict=True):
            if not _matches(descriptor, tensor):
                return None
            address = _descriptor_address(tensor)
            (slot,) = (i for i, arg in enumerate(args) if _address(arg) == address)
            slots.append(slot)
        for slot, descriptor in zip(slots, descriptors, strict=True):
            args[slot] = ctypes.addressof(descriptor)
        return args, owner
    except Exception:
        return None


def _verify(frontend: Any, mega: Any, entry: _Entry, y: Any, addend: Any) -> bool:
    """Compare the entry's descriptors with the DSL's for this launch and, on
    a split kernel, marshal the reduce tail of this launch form once."""
    which = addend is not None
    cute = (frontend._to_cute(y), *((frontend._to_cute(addend),) if which else ()))
    descriptors = (entry.out, entry.add)[: len(cute)]
    if entry.tails is None or entry.tails[which] is not None:
        return all(map(_matches, descriptors, cute))
    kwargs = {name: entry.kwargs[name] for name in _TAIL_KWARGS}
    kwargs["output_activation"] = cute[0]
    kwargs["output_addend"] = cute[1] if which else None
    compiled = mega.reduce_tail_addend if which else mega.reduce_tail
    entry.tails[which] = _marshal(compiled, kwargs, cute, descriptors)
    return entry.tails[which] is not None


def launch_cached(
    frontend: Any,
    inputs: Any,
    output_addend: Optional[torch.Tensor] = None,
    before_reduce: Optional[Callable[[], None]] = None,
) -> bool:
    """Repeat a kept launch into ``inputs.output_activation``; False without
    one. The caller has validated the output and the addend; with an addend
    the launch is megakernel, ``before_reduce()``, reduce tail."""
    mega = frontend._mega
    entries = None if mega is None else mega.direct_launches
    if not entries:
        return False
    key = tuple(map(id, _input_tensors(inputs)))
    entry = entries.get(key)
    if entry is None:
        return False
    if _current_stream() != entry.stream:
        del entries[key]
        return False
    tails = entry.tails
    which = output_addend is not None
    if tails is None and (which or before_reduce is not None):
        return False  # frontend.run raises
    y = inputs.output_activation
    out = entry.out
    out[0] = y.data_ptr()
    out[1] = y.shape[0] | out[2] << 32
    if which:
        add = entry.add
        add[0] = output_addend.data_ptr()
        add[1] = out[1]
    if not entry.verified or (tails is not None and tails[which] is None):
        if not _verify(frontend, mega, entry, y, output_addend):
            del entries[key]
            return False
        entry.verified = True
    mega.compiled.run_compiled_program(entry.args[0])
    if tails is not None:
        if before_reduce is not None:
            before_reduce()
        tail = mega.reduce_tail_addend if which else mega.reduce_tail
        tail.run_compiled_program(tails[which][0])
    return True


def adopt_launch(frontend: Any, inputs: Any) -> None:
    """Keep the arguments of the ``frontend.run`` launch that just returned,
    before the frontend's own entry is dropped."""
    mega = frontend._mega
    kwargs = None if mega is None else mega.launch_kwargs
    y = inputs.output_activation
    if kwargs is None or mega.launch_output is not y:
        return
    entries = mega.direct_launches
    if entries is None:
        entries = mega.direct_launches = {}
    tensors = _input_tensors(inputs)
    key = tuple(map(id, tensors))
    if key in entries:
        return
    if len(entries) >= _MAX_ENTRIES:
        entries.clear()
    entry = _Entry(
        tensors=tensors,
        stream=_current_stream(),
        kwargs=kwargs,
        out=_descriptor(y),
        add=_descriptor(y),
        tails=None if mega.reduce_tail is None else [None, None],
    )
    entry.args = _marshal(
        mega.compiled, kwargs, (kwargs["output_activation"],), (entry.out,)
    )
    kwargs["output_activation"] = None
    if entry.args is not None:
        entries[key] = entry


def forget_launches(frontend: Any) -> None:
    """Drop the kept launches of ``frontend`` (they hold weight tensors)."""
    if frontend._mega is not None:
        frontend._mega.direct_launches = None


__all__ = ["adopt_launch", "forget_launches", "launch_cached"]
