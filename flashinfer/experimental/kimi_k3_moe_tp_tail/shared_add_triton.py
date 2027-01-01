# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Combine an FP32 projection with reduced BF16 Shared partials."""

import torch
import triton
import triton.language as tl


@triton.jit
def shared_add_kernel(
    Up, Local, Partial, Out, SIZE, PEERS: tl.constexpr, BLOCK: tl.constexpr
):
    SIZE = tl.cast(SIZE, tl.int64)
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < SIZE
    shared = tl.load(Local + index, mask, other=0).to(tl.float32)
    for peer in tl.static_range(PEERS):
        shared += tl.load(Partial + peer * SIZE + index, mask, other=0).to(tl.float32)
    shared = shared.to(tl.bfloat16).to(tl.float32)
    value = tl.load(Up + index, mask, other=0) + shared
    tl.store(Out + index, value, mask)


def _arguments(projected, local_partial, peer_partial, out):
    if (
        not isinstance(projected, torch.Tensor)
        or not projected.is_cuda
        or projected.ndim != 2
        or min(projected.shape) <= 0
        or projected.dtype != torch.float32
    ):
        raise ValueError("Shared Add requires a nonempty CUDA FP32 projection")
    rows, columns = projected.shape
    if (
        not isinstance(peer_partial, torch.Tensor)
        or peer_partial.ndim != 2
        or peer_partial.shape not in ((rows, columns), (3 * rows, columns))
    ):
        raise ValueError("Shared Add requires one or three matching peer planes")
    for tensor, dtype in (
        (projected, torch.float32),
        (local_partial, torch.bfloat16),
        (peer_partial, torch.bfloat16),
        (out, torch.bfloat16),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != projected.device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError("Shared Add requires matching contiguous tensors")
    if local_partial.shape != projected.shape or out.shape != projected.shape:
        raise ValueError(
            "Shared Add local and output matrices must match the projection"
        )
    first, last = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
    for tensor in (projected, local_partial, peer_partial):
        begin, end = (
            tensor.data_ptr(),
            tensor.data_ptr() + tensor.numel() * tensor.element_size(),
        )
        if begin < last and first < end:
            raise ValueError("Shared Add output must not alias readonly inputs")
    return (
        projected,
        local_partial,
        peer_partial,
        out,
        projected.numel(),
        peer_partial.shape[0] // rows,
        1024,
    )


def compiled_kernel(projected, local_partial, peer_partial, out):
    args = _arguments(projected, local_partial, peer_partial, out)
    with torch.cuda.device(projected.device):
        return shared_add_kernel.warmup(
            *args,
            grid=(triton.cdiv(args[4], args[-1]),),
            num_warps=4,
            enable_fp_fusion=False,
        )


def shared_add_triton(projected, local_partial, peer_partial, out):
    args = _arguments(projected, local_partial, peer_partial, out)
    with torch.cuda.device(projected.device):
        shared_add_kernel[(triton.cdiv(args[4], args[-1]),)](
            *args, num_warps=4, enable_fp_fusion=False
        )
    return out
