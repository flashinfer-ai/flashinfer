# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Post-launch RLC transport audit. Never call inside a captured/timed region."""

import torch

from .combine_reference import check_staging_delivery, reconstruct_owner_from_staging
from .config import RANK_COMBINE_MAX_GROUPS


def rank_local_staging_report(tester) -> dict:
    """Actual staging oracle, not an independent FC1/FC2 arithmetic reference.

    Current route must have been gathered after the last replay. Return data
    mismatches without raising: the caller agrees across ranks before failing.
    """
    t = tester
    kernel = t._kernel
    if kernel is None or t.local_workspace is None:
        raise RuntimeError("staging validation requires a completed launch")
    if t._tp_reduce_enabled():
        return {"status": "NOT_CHECKED", "reason": "post-TP output is not a local K3 output"}

    def local(name, dtype, *, reshape=True):
        spec = kernel._local_region_by_name[name]
        offset = kernel._local_offsets[name]
        value = t.local_workspace[offset:offset + spec.nbytes].view(dtype)
        return value.reshape(spec.shape) if reshape else value

    mapping = local("rank_combine_route_map", torch.int32).long()
    staged_hi = local("rank_combine_route_output", torch.bfloat16)[:, 0]
    alias_h = int(getattr(kernel, "rlc_alias_hidden_elems", 0))
    if alias_h > 0:
        staged_lo = local("l1_token_buffer", torch.bfloat16, reshape=False).reshape(
            staged_hi.shape[0], alias_h
        )
        staged = torch.cat([staged_lo, staged_hi], dim=-1)
    else:
        staged = staged_hi
    # Metadata is declared as [capacity, 8] UInt8, not capacity Int64.
    metadata = local("token_src_metadata", torch.int64, reshape=False).flatten()
    tokens = t.problem.num_tokens_per_rank
    total = t.world_size * tokens
    routes = t._global_topk_idx.reshape(total, t.problem.num_topk)
    partial, errors = reconstruct_owner_from_staging(
        staged, mapping, metadata, routes, owner=t.rank,
        tokens_per_rank=tokens, experts_per_rank=t.problem.num_experts_per_rank,
    )
    expected_count = (routes // t.problem.num_experts_per_rank == t.rank).sum(1).int()
    max_groups = RANK_COMBINE_MAX_GROUPS
    m, n, _ = t.k2_mma_tiler_mnk
    groups = max_groups if (
        t.problem.hidden >= 2048
        and t.problem.hidden % (max_groups * max(128, m)) == 0
        and n >= max_groups
    ) else 1
    done = local("rank_combine_tile_done", torch.int32).flatten()
    capacity = kernel.pool_token_capacity
    errors["group_counters"] = 0
    for group in range(max_groups):
        expected = expected_count if group < groups else torch.zeros_like(expected_count)
        actual = done[capacity + group * total:capacity + (group + 1) * total]
        errors["group_counters"] += int((actual != expected).sum())
    joined = done[capacity + max_groups * total:capacity + (max_groups + 1) * total]
    # With a single group the kernel skips the cross-group join entirely.
    expected_join = (expected_count > 0).int() * (groups if groups > 1 else 0)
    errors["owner_join"] = int((joined != expected_join).sum())

    spec = kernel._shared_region_by_name["rank_combine_route_count"]
    offset = kernel._shared_offsets["rank_combine_route_count"]
    sideband = t.shared_workspace[offset:offset + spec.nbytes].view(torch.int32)
    xnuma_pre = getattr(t, "_xnuma", None)
    expected_sideband = expected_count
    if xnuma_pre is not None and xnuma_pre.fused_k3_enabled:
        # Fused scatter+K3 (and STREAM_RET) reclaims cross-NUMA route counts at
        # the end of K3 so the next replay does not have to clear them in bump.
        expected_sideband = expected_count.clone()
        for peer in xnuma_pre.cross:
            expected_sideband[peer * tokens:(peer + 1) * tokens] = 0
    errors["route_counts"] = int((sideband[:total] != expected_sideband).sum())
    if sideband.numel() > total + t.world_size:
        plan = torch.zeros(total, dtype=torch.int32, device=routes.device)
        count = torch.zeros_like(plan)
        for slot in range(t.problem.num_topk):
            belongs = routes[:, slot] // t.problem.num_experts_per_rank == t.rank
            plan.bitwise_or_(torch.where(belongs, slot << (count * 3), 0))
            count.add_(belongs.int())
        plan.bitwise_or_(count << 24)
        errors["contributor_plan"] = int(
            (sideband[total + t.world_size:2 * total + t.world_size] != plan).sum()
        )

    partials = [torch.empty_like(partial) for _ in range(t.world_size)]
    if t.world_size == 1:
        partials[0].copy_(partial)
    else:
        t._ep_all_gather(partials, partial)
    start = t.rank * tokens
    expected = torch.stack([p[start:start + tokens] for p in partials], dim=1)
    owners = t.my_topk_idx // t.problem.num_experts_per_rank
    active = torch.stack([(owners == owner).any(1) for owner in range(t.world_size)], dim=1)
    # Owner o's partial lives at the token's first top-k slot routed to o.
    first = torch.zeros((tokens, t.world_size), dtype=torch.int64, device=owners.device)
    for slot in reversed(range(t.problem.num_topk)):
        hit = owners[:, slot][:, None] == torch.arange(t.world_size, device=owners.device)[None, :]
        first = torch.where(hit, slot, first)
    xnuma_g = getattr(t, "_xnuma", None)
    if t.combine_output.shape[1] < t.problem.num_topk and xnuma_g is not None:
        cross_set_g = set(int(c) for c in xnuma_g.cross)
        same_slot_list = []
        s_idx = 0
        for p_rk in range(t.world_size):
            if p_rk in cross_set_g:
                same_slot_list.append(0)
            else:
                same_slot_list.append(s_idx)
                s_idx += 1
        gather_idx = torch.tensor(
            same_slot_list, dtype=torch.int64, device=first.device
        )[None, :].expand(tokens, -1)
    else:
        gather_idx = first
    actual = torch.gather(
        t.combine_output, 1, gather_idx[:, :, None].expand(-1, -1, t.combine_output.shape[2]))
    epoch = int(t.rank_combine_ready[-1, 0])
    ready = t.rank_combine_ready[:-1]
    xnuma = getattr(t, "_xnuma", None)
    if xnuma is not None:
        # p2p_split: cross-NUMA owners' partials arrive through the xnuma
        # scatter (stream-ordered before K3), not with a ready flag.
        ready = ready.clone()
        for peer in xnuma.cross:
            ready[:, peer] = torch.where(active[:, peer], epoch, 0)
        if xnuma.fused_k3_enabled and getattr(xnuma, "ret_ptrs", None) is not None:
            # Zero-copy fused scatter+K3 (including STREAM_RET) reads cross-NUMA
            # partials directly from xnuma's return buffer via ret_ptrs[tok*TOPK+slot]
            # instead of copying them into combine_output.
            actual = actual.clone()
            H = t.problem.hidden
            row_bytes = H * 2
            res_base = int(xnuma.reserved)
            res_bf16 = xnuma.session.reserved_view(0, xnuma.layout.reserved_bytes).view(torch.bfloat16)
            ret_ptrs_2d = xnuma.ret_ptrs.view(tokens, t.problem.num_topk)
            for peer in xnuma.cross:
                mask = active[:, peer]
                if not bool(mask.any()):
                    continue
                tok_idx = torch.nonzero(mask, as_tuple=False).flatten()
                slots = first[tok_idx, peer]
                addrs = ret_ptrs_2d[tok_idx, slots]
                elem_off = (addrs - res_base) // 2
                rows = res_bf16[elem_off[:, None] + torch.arange(H, device=res_bf16.device)[None, :]]
                actual[tok_idx, peer] = rows
    errors.update(check_staging_delivery(
        expected, actual, t.output_tensor, ready, active=active, epoch=epoch,
    ))
    return {
        "status": "PASS" if not any(errors.values()) else "FAIL",
        "source": "actual_FC2_BF16_staging", "certifies_FC1_FC2_arithmetic": False,
        "epoch": epoch, "groups": groups, "errors": errors,
    }
