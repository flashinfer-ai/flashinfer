# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Run replicated and sharded SM120 TP MoE with caller-owned post-MoE AG."""

import os

import torch
import torch.distributed as dist

from flashinfer.comm import PcieIpcAllGatherWorkspace
from flashinfer.experimental.sm12x_moe_tp import Sm12xMoETpConfig, Sm12xMoETpLayer
from flashinfer.fused_moe import ReLU2


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(42)
    tokens, hidden, inter, experts = 8, 512, 256, 4
    weights = dict(
        w1=torch.randint(
            0, 256, (experts, inter, hidden // 2), dtype=torch.uint8, device=device
        ),
        w2=torch.randint(
            0, 256, (experts, hidden, inter // 2), dtype=torch.uint8, device=device
        ),
        w1_scale=torch.full(
            (experts, inter, hidden // 16), 0x38, dtype=torch.uint8, device=device
        ),
        w2_scale=torch.full(
            (experts, hidden, inter // 16), 0x38, dtype=torch.uint8, device=device
        ),
        w1_global_scale=torch.full((experts,), 0.01, device=device),
        w2_global_scale=torch.full((experts,), 0.01, device=device),
    )
    x = torch.randn((tokens, hidden), device=device, dtype=torch.bfloat16)
    ids = (
        torch.arange(2, device=device, dtype=torch.int32)
        .expand(tokens, -1)
        .contiguous()
    )
    routing = torch.full((tokens, 2), 0.5, device=device)
    try:
        for layout in ("replicated", "sharded"):
            cfg = Sm12xMoETpConfig(
                experts,
                hidden,
                inter,
                2,
                tokens,
                activation=ReLU2(),
                output_layout=layout,
            )
            with Sm12xMoETpLayer(dist.group.WORLD, cfg, weights) as layer:
                layer.warmup(tokens, with_shared=False)
                out = layer.forward(x, ids, routing)
                if layout == "sharded":
                    ag = PcieIpcAllGatherWorkspace(dist.group.WORLD, out.numel())
                    try:
                        out = ag.all_gather(out)
                        torch.cuda.synchronize()
                    finally:
                        ag.destroy()
                print(
                    f"rank={dist.get_rank()} layout={layout} output={tuple(out.shape)}"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
