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

"""Shared layout and validation for intermediate GDP recurrent states."""

import torch


def _span_bytes(tensor):
    if tensor.is_contiguous():
        return tensor.nbytes
    span = 1 + sum(
        (d - 1) * s for d, s in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return span * tensor.element_size()


def check_disjoint(
    checkpoints,
    *tensors,
    message="state_checkpoints must be disjoint from all other tensors",
):
    """Reject overlapping byte spans without reading device data."""
    if checkpoints is None or not checkpoints.numel():
        return
    lo = checkpoints.data_ptr()
    hi = lo + _span_bytes(checkpoints)
    for tensor in tensors:
        if tensor is None or tensor.device != checkpoints.device or not tensor.numel():
            continue
        start = tensor.data_ptr()
        if start < hi and lo < start + _span_bytes(tensor):
            raise ValueError(message)


def prepare_checkpoints(q, v, cu_seqlens, n, interval, after, dtype, buffer):
    """Use the cuDNN capacity bound so allocation needs no device-side lengths."""
    if (
        not isinstance(interval, int)
        or isinstance(interval, bool)
        or not 0 <= interval < 2**31
        or interval % 64
    ):
        raise ValueError(
            "checkpoint_every_n_tokens must be zero or a positive int32 multiple of 64"
        )
    if not isinstance(after, bool):
        raise ValueError("checkpoint_after_block must be a bool")
    if interval == 0:
        if after or dtype is not None or buffer is not None:
            raise ValueError("checkpoint options require checkpoint_every_n_tokens > 0")
        return None
    if buffer is not None and not isinstance(buffer, torch.Tensor):
        raise ValueError("state_checkpoints must be a tensor")
    if dtype is None:
        dtype = q.dtype if buffer is None else buffer.dtype
    if dtype not in (q.dtype, torch.float32):
        raise ValueError("checkpoint_dtype must be float32 or q.dtype")
    extra = 0 if after else cu_seqlens.numel() - 1
    capacity = max(q.shape[0] * n // interval + extra, 1)
    shape = (capacity, max(q.shape[1], v.shape[1]), v.shape[2], q.shape[2])
    if buffer is None:
        return torch.empty(shape, dtype=dtype, device=q.device)
    if (
        buffer.device != q.device
        or buffer.dtype != dtype
        or buffer.shape != shape
        or not buffer.is_contiguous()
        or (torch.is_grad_enabled() and buffer.requires_grad)
        or (torch.is_inference(buffer) and not torch.is_inference_mode_enabled())
    ):
        raise ValueError(
            f"state_checkpoints must be writable and contiguous with shape {shape}, dtype {dtype} on {q.device}"
        )
    check_disjoint(buffer, q, v, cu_seqlens)
    return buffer
