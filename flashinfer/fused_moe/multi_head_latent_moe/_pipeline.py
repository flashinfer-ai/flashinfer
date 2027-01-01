# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Sequence-to-head exchange for equal-length shards of a single request."""

import math

import torch
import torch.distributed as dist

from .api import _check_weights, _valid_bias, multi_head_latent_moe


def check_pipeline(x, weights, bias, group, *, chunk_rows, top_k, route_scale, overlap):
    """Check a new layout collectively before warmup, outside graph capture.

    All ranks must call this once when the layout or scheduling policy changes.
    Compare a fixed length header before issuing variable sized transfers.
    """
    if dist.get_backend(group) != "nccl":
        raise ValueError("expected an NCCL group")
    world = dist.get_world_size(group)
    device = torch.device("cuda", torch.cuda.current_device())
    # Keep the collective reachable even if only one rank has invalid arguments.
    # Use exactly representable integers for the float64 configuration header.
    formats = ("bf16", "fp8", "mxfp8", "nvfp4")
    try:
        heads, experts, dim = weights.router3.shape[1:]
        _check_weights(weights, heads, dim, device)
        precision = formats.index(weights.quantization)
        valid = (
            x.device == device
            and _valid_bias(bias, heads, experts, device)
            and x.ndim == 3
            and x.dtype == torch.bfloat16
            and x.shape[1:] == (world * heads, dim)
            and len(x) > 0
            and type(chunk_rows) is int
            and 0 < chunk_rows <= 2**53
            and type(top_k) is int
            and 1 <= top_k <= min(experts, 32)
            and isinstance(route_scale, (float, int))
            and math.isfinite(route_scale)
            and isinstance(overlap, bool)
            and (weights.quantization == "bf16" or (top_k == 8 and route_scale > 0))
        )
    except (AttributeError, TypeError, ValueError, OverflowError):
        valid = False
    header = torch.tensor(
        [
            precision,
            x.size(0),
            heads,
            experts,
            dim,
            weights.inter,
            chunk_rows,
            top_k,
            route_scale,
            int(overlap),
        ]
        if valid
        else [-1] * 10,
        dtype=torch.float64,
        device=device,
    )
    gathered = header.new_empty((world, header.numel()))
    dist.all_gather_into_tensor(gathered.view(-1), header, group=group)
    if not torch.equal(gathered, header.expand_as(gathered)) or not valid:
        raise ValueError(
            "invalid or inconsistent multi-head MoE pipeline configuration"
        )


def run_pipeline(
    x,
    weights,
    bias,
    group,
    *,
    chunk_rows,
    top_k,
    route_scale,
    overlap=True,
    during_dispatch=None,
    during_return=None,
):
    """Exchange [local rows, all heads, D] for [all rows, local heads, D].

    Call check_pipeline once before use. Each NCCL rank supplies the same number of rows and chunk size. Rank i
    owns the i-th contiguous range of heads. Keep one dispatch in flight
    while processing the previous chunk. The reverse exchange is enqueued
    after its producer and joined only after launching the next projection.
    Work.wait() inserts a stream dependency on CUDA. All ranks must issue
    identical collective sequences. NVFP4 input gain is per chunk.

    Optional zero-argument callbacks enqueue independent local work on the
    caller stream once per invocation, after the first dispatch and last
    return respectively, before waiting on NCCL. They must not issue
    collectives or depend on exchanged data. Chunk overlap is independent.
    """
    world = dist.get_world_size(group)
    heads = weights.router3.shape[1]
    dim = weights.router3.shape[-1]
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.shape[1:] != (world * heads, dim)
    ):
        raise ValueError("expected BF16 CUDA [local tokens, world * local heads, D]")
    if chunk_rows <= 0 or not len(x):
        raise ValueError("chunk_rows and local tokens must be positive")
    if dist.get_backend(group) != "nccl":
        raise ValueError("the CUDA pipeline requires an NCCL process group")

    def exchange(source):
        target = torch.empty_like(source)
        work = dist.all_to_all_single(target, source, group=group, async_op=True)
        return work, target

    def dispatch(rows):
        send = rows.reshape(len(rows), world, heads, dim).transpose(0, 1).contiguous()
        return exchange(send)

    out = torch.empty_like(x, memory_format=torch.contiguous_format)

    def finish(pending):
        start, work, received = pending
        work.wait()
        count = received.shape[1]
        out[start : start + count].view(count, world, heads, dim).copy_(
            received.transpose(0, 1)
        )

    chunks = x.split(chunk_rows)
    pending = None
    incoming = dispatch(chunks[0])
    if during_dispatch is not None:
        during_dispatch()
    for i, rows in enumerate(chunks):
        work, received = incoming
        if overlap and i + 1 < len(chunks):
            incoming = dispatch(chunks[i + 1])
        work.wait()
        local = received.view(-1, heads, dim)
        result = multi_head_latent_moe(
            local, weights, bias, top_k=top_k, route_scale=route_scale
        )
        returned = exchange(result.view(world, len(rows), heads, dim))
        if i == len(chunks) - 1 and during_return is not None:
            during_return()
        if pending is not None:
            finish(pending)
        pending = (i * chunk_rows, *returned)
        if not overlap:
            finish(pending)
            pending = None
            if i + 1 < len(chunks):
                incoming = dispatch(chunks[i + 1])
    if pending is not None:
        finish(pending)
    return out
