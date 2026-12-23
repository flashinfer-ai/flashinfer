# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Validate the full bitmap/indexed QSA contract before loading kernels."""

import math

import torch


def validate(q, k, v, scale, indexed):
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise NotImplementedError("This QSA backend requires BF16 inputs")
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("Requires rank-three Q/K/V and matching K/V")
    rows, heads, dim = q.shape
    if not 1 <= rows <= 513 or dim != 256 or k.shape != (rows, heads // 12, 256):
        raise ValueError(
            "Qualified for T=1..513, dimension 256, and 12Q/1KV or 24Q/2KV"
        )
    if heads not in ((12,) if indexed else (12, 24)):
        raise ValueError("Unsupported QSA head geometry")
    for tensor in (q, k, v):
        if (
            not tensor.is_cuda
            or tensor.device != q.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError("Requires contiguous aligned tensors on one CUDA device")
        if tensor.requires_grad:
            raise ValueError("This QSA backend is forward-only")
    props = torch.cuda.get_device_properties(q.device)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        raise ValueError("Qualified only on B300 SM103 with 148 SMs")


def metadata(tensor, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
        or tensor.data_ptr() % 16 != 0
    ):
        raise ValueError(
            "Unsupported QSA metadata shape, dtype, device, stride or alignment"
        )


def bitmap(
    q,
    k,
    v,
    sel_blocks,
    lo,
    hi,
    blk_base,
    tok_base,
    block_first,
    block_last,
    scale,
    block_size,
):
    if block_size != 4:
        raise ValueError("block_size must be 4")
    validate(q, k, v, scale, False)
    if sel_blocks.ndim != 2 or sel_blocks.shape[1] < 1:
        raise ValueError("sel_blocks must be a nonempty block bitmap")
    rows, blocks = q.shape[0], sel_blocks.shape[1]
    metadata(sel_blocks, (rows, blocks), torch.uint8, q.device)
    for tensor in (lo, hi, blk_base, tok_base):
        metadata(tensor, (rows,), torch.int32, q.device)
    for tensor in (block_first, block_last):
        metadata(tensor, (blocks,), torch.int32, q.device)
    from .qsa_kernel import run

    with torch.cuda.device(q.device):
        out, _, lse = run(q, k, v, sel_blocks, lo, hi, blk_base, tok_base, scale, False)
    return out, lse


def indexed(q, k, v, indices, scale):
    validate(q, k, v, scale, True)
    if indices.ndim != 2 or not 1 <= indices.shape[1] <= 2052 or indices.shape[1] % 4:
        raise ValueError(
            "indices width must be a positive multiple of four, at most 2052"
        )
    metadata(indices, (q.shape[0], indices.shape[1]), torch.int32, q.device)
    dummy = indices.view(-1)[: q.shape[0]]
    from .qsa_kernel import run

    with torch.cuda.device(q.device):
        out, _, lse = run(q, k, v, indices, dummy, dummy, dummy, dummy, scale, True)
    return out, lse


def paged_decode(
    q, k, v, block_table, request_ids, query_positions, selected_positions
):
    if q.ndim != 3 or q.shape[1:] != (12, 256) or not 1 <= q.shape[0] <= 64:
        raise ValueError(
            "Expected one query per request, [B, 12, 256] with 1 <= B <= 64"
        )
    rows = q.shape[0]
    if (
        k.ndim != 4
        or k.shape[1:] != (16, 1, 256)
        or k.shape != v.shape
        or k.stride() != v.stride()
        or k.stride()[1:] != (256, 256, 1)
        or k.stride(0) not in (4096, 8192)
        or not 0 < k.shape[0] * (k.stride(0) // 256) < 2**31
    ):
        raise ValueError(
            "Expected matching separate or interleaved KV pages of 16 tokens"
        )
    if (
        not q.is_cuda
        or not q.is_contiguous()
        or any(
            t.device != q.device
            or t.dtype != torch.bfloat16
            or t.data_ptr() % 16
            or t.requires_grad
            for t in (q, k, v)
        )
    ):
        raise ValueError(
            "Expected aligned BF16 Q/K/V on one CUDA device without gradients"
        )
    if block_table.ndim != 2 or not 1 <= block_table.shape[1] <= 16384:
        raise ValueError("Expected a block table with 1 to 16384 pages per request")
    metadata(block_table, (rows, block_table.shape[1]), torch.int32, q.device)
    metadata(request_ids, (rows,), torch.int32, q.device)
    metadata(query_positions, (rows,), torch.int64, q.device)
    metadata(selected_positions, (rows, 2051), torch.int32, q.device)
    props = torch.cuda.get_device_properties(q.device)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        raise ValueError("Qualified only on B300 SM103 with 148 SMs")
    from .decode import run

    with torch.cuda.device(q.device):
        return run(
            q, k, v, selected_positions, block_table, request_ids, query_positions
        )
