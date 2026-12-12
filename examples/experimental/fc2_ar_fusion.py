# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Run explicit TP2/TP4 SM120 FC2 AR fusion with caller-owned routed metadata."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from flashinfer import fp4_quantize
from flashinfer.experimental.sm12x_fc2_ar_fusion import (
    create_fc2_ar_fusion_workspace,
    fc2_ar_fusion,
    prepare_fc2_ar_fusion,
)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    if dist.get_world_size() not in (2, 4) or torch.cuda.get_device_capability(
        rank
    ) != (12, 0):
        raise RuntimeError("requires torchrun with two or four SM120 GPUs")
    tokens, hidden, intermediate = 8, 512, 128
    torch.manual_seed(17 + rank)
    scale = torch.ones(1, dtype=torch.float32, device=rank)
    q1 = torch.randn(tokens, intermediate, dtype=torch.bfloat16, device=rank)
    weight = torch.randn(hidden, intermediate, dtype=torch.bfloat16, device=rank)
    quant_kwargs = dict(
        sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True, backend="cuda"
    )
    a_q, a_sf = fp4_quantize(q1, scale, **quant_kwargs)
    b_q, b_sf = fp4_quantize(weight, scale, **quant_kwargs)
    a_sf = a_sf.view(torch.uint8).reshape(128, intermediate // 16)
    b_q = b_q.unsqueeze(0)
    b_sf = b_sf.view(torch.float8_e4m3fn).reshape(
        1, hidden // 128, intermediate // 64, 32, 16
    )
    offsets = torch.tensor([0, tokens], dtype=torch.int32, device=rank)
    src_token = torch.arange(tokens, dtype=torch.int32, device=rank)
    pair_scales = torch.ones(tokens, dtype=torch.float32, device=rank)
    shared = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=rank)
    workspace = create_fc2_ar_fusion_workspace(
        dist.group.WORLD, tokens, hidden, device=rank
    )
    try:
        worklist, workcount = prepare_fc2_ar_fusion(offsets, tokens, tokens, workspace)
        args = (
            a_q,
            a_sf,
            b_q,
            b_sf,
            offsets,
            src_token,
            pair_scales,
            scale,
            scale,
            tokens,
            shared,
            workspace,
        )
        output = fc2_ar_fusion(
            *args, worklist=worklist, workcount=workcount, tactic=(8, 1024)
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare_fc2_ar_fusion(
                offsets,
                tokens,
                tokens,
                workspace,
                worklist=worklist,
                workcount=workcount,
            )
            fc2_ar_fusion(
                *args, worklist=worklist, workcount=workcount, tactic=(8, 1024)
            )
        graph.replay()
        torch.cuda.synchronize(rank)
        if not torch.isfinite(output).all():
            raise RuntimeError("non-finite output")
        if rank == 0:
            print(f"complete TP output: {tuple(output.shape)} {output.dtype}")
    finally:
        workspace.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
