# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Validation of native Hopper expert pools and fused rank-partial returns."""

import torch
import torch.distributed as dist


def exchange(rows, send, recv):
    result = rows.new_empty((sum(recv), *rows.shape[1:]))
    dist.all_to_all_single(result, rows.contiguous(), recv, send)
    return result


def _valid_pool_rows(model):
    """Gather only live pool row indices and route keys."""
    kernel = model._kernel

    def region(name, dtype):
        offset, size, _, shape = kernel.region_view(name)
        return model.local_workspace.narrow(0, offset, size).view(dtype).reshape(shape)

    counts = region("expert_token_sizes_snapshot", torch.int32).flatten()
    offsets = torch.arange(counts.numel(), device=counts.device)
    block = kernel.token_padding_block
    padded = ((counts + block - 1) // block) * block
    start = padded.cumsum(0) - padded
    base = counts.cumsum(0) - counts
    indices = (start - base)[offsets.repeat_interleave(counts.long())]
    indices += torch.arange(indices.numel(), device=counts.device)
    keys = (
        region("token_src_metadata", torch.uint8).view(torch.int64).flatten()[indices]
    )
    return region, indices, keys


def _valid_hidden(model):
    region, indices, keys = _valid_pool_rows(model)
    h = region("fc1_output", torch.uint8)[indices]
    if model.fp8_scale_mode == "blockwise":
        sf = region("fc1_output_sf", torch.int32)[indices, : model.problem.intermediate // 256]
    else:
        # The per-tensor FC2 input uses one FP32 operand scale for every row.
        sf = model.fc2_activation_dequant_scale.view(torch.int32).reshape(1, 1).expand(len(indices), 1)
    return keys, h, sf


def collect_local_expert_outputs(model):
    """Reconstruct routed BF16 cells outside timing to check a rank-partial return."""
    region, indices, keys = _valid_pool_rows(model)
    rows = region("fc2_output_workspace", torch.bfloat16)[indices, 0]
    source = keys >> 48
    order = source.argsort(stable=True)
    counts = torch.bincount(source, minlength=model.world_size)
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts)
    send, recv = counts.tolist(), received.tolist()
    keys = exchange(keys[order], send, recv)
    rows = exchange(rows[order], send, recv)
    slots = (keys & 0xFFFFFFFF) * model.problem.num_topk + ((keys >> 32) & 0xFFFF)
    terms = rows.new_zeros((model.problem.num_tokens_per_rank, model.problem.num_topk, rows.shape[-1]))
    terms.flatten(0, 1)[slots] = rows
    return terms


def validate_rank_partials(model, reference, actual, atol, rtol):
    """Validate local FC2 products and the final fold on their source ranks."""
    terms = collect_local_expert_outputs(model).float()
    # Small groups bypass the rank partial and write their BF16 rows directly.
    kernel = model._kernel
    offset, size, _, shape = kernel.region_view("unreduced_expert_output", shared=True)
    singles = (
        model.shared_workspace.narrow(0, offset, size)
        .view(torch.bfloat16)
        .reshape(shape)
    )
    dest = model.my_topk_idx // model.problem.num_experts_per_rank
    for r in range(model.world_size):
        on_rank = dest == r
        direct = on_rank & (on_rank.sum(1, keepdim=True) < kernel.token_comm.combine_min_copies)
        terms[direct] = singles[direct].float()
    torch.testing.assert_close(terms, reference.float(), atol=atol, rtol=rtol)
    if model.misc.ref_compute_graph == "transformers":
        terms *= model.my_topk_weights[..., None]
    torch.testing.assert_close(
        actual, terms.sum(1).bfloat16().float(), atol=atol, rtol=rtol
    )
