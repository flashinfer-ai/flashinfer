# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Run K3.1 sparse MLA with native NVFP4 QK and PV on SM100/SM103."""

import torch

from flashinfer import nvfp4_kv_quantize
from flashinfer.mla import (
    nvfp4_sparse_mla_decode_native_qk,
    nvfp4_sparse_mla_native_qk_workspace_size,
)


def main():
    torch.manual_seed(31)
    tokens, heads, topk, slots = 4, 12, 2048, 8192
    q = torch.randn(tokens, heads, 576, device="cuda").to(torch.float8_e4m3fn)

    # An engine with nvfp4_ds_mla pages can reuse them directly.
    latent = torch.randn(slots, 576, dtype=torch.bfloat16, device="cuda")
    packed, scales = nvfp4_kv_quantize(
        latent[:, :512].contiguous(), torch.ones(1, device="cuda")
    )
    tail = latent[:, 512:].to(torch.float8_e4m3fn).view(torch.uint8)
    scales = scales.unflatten(-1, (8, 4)).transpose(-1, -2).flatten(-2)
    pages = torch.cat((packed, tail, scales), dim=-1).view(-1, 64, 352)

    # Four independent physical index lists, including a hole and an empty row.
    indices = torch.randperm(slots, device="cuda", dtype=torch.int32).view(tokens, topk)
    indices[0, 16] = -1
    lengths = indices.new_tensor([2048, 129, 1, 0])
    size = nvfp4_sparse_mla_native_qk_workspace_size(tokens, heads)
    workspace = torch.empty(size, dtype=torch.uint8, device="cuda")
    out = torch.empty(tokens, heads, 512, dtype=torch.bfloat16, device="cuda")
    lse = torch.empty(tokens, heads, dtype=torch.float32, device="cuda")

    def run():
        nvfp4_sparse_mla_decode_native_qk(
            q,
            pages,
            indices,
            lengths,
            pv_dtype="nvfp4",
            workspace=workspace,
            out=out,
            lse=lse,
            return_lse=True,
        )

    run()  # JIT compilation and warmup outside capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    lengths.copy_(lengths.roll(1))
    graph.replay()
    assert torch.count_nonzero(out[0]) == 0 and torch.isneginf(lse[0]).all()
    assert torch.isfinite(out).all() and torch.isfinite(lse[1:]).all()
    print(f"NVFP4 QK + PV, O {tuple(out.shape)}, LSE {tuple(lse.shape)}")


if __name__ == "__main__":
    main()
