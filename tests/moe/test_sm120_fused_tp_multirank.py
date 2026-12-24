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

"""Multi-rank SM120 GPU reference parity and changing-input CUDA Graph tests for SM120 Fused-TP MoE."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist

from flashinfer.megamoe.sm120_fused_tp import (
    ReturnCodec,
    Sm120FusedTpMoELayer,
    reslice_ep_to_tp,
)


pytestmark = [
    pytest.mark.arch_sm120,
    pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4),
]


def _ensure_sm120_dist() -> tuple[int, int, torch.device]:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 Fused-TP requires compute capability 12.0")
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    if not dist.is_initialized():
        if world_env not in (4, 8):
            pytest.skip("Run under torchrun with 4 or 8 SM120 GPUs")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl", device_id=torch.device("cuda", local_rank)
        )
    rank = dist.get_rank()
    world = dist.get_world_size()
    if world not in (4, 8):
        pytest.skip(f"Expected 4 or 8 ranks, got {world}")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    torch.cuda.set_device(device)
    return rank, world, device


def _dequant_mxfp4(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    exp = torch.exp2((scale_u8.to(torch.int32) - 127).float())
    return (vals.reshape(*scale_u8.shape, 32) * exp.unsqueeze(-1)).reshape_as(vals)


def _assert_parity(
    out: torch.Tensor, ref: torch.Tensor, act_dtype: str, label: str
) -> None:
    out_f = out.float()
    cos = float(
        torch.nn.functional.cosine_similarity(
            out_f.reshape(-1), ref.reshape(-1), dim=0
        ).item()
    )
    ref_norm = ref.norm().clamp_min(1e-6)
    norm_ratio = float((out_f.norm() / ref_norm).item())
    rel_l2 = float(((out_f - ref).norm() / ref_norm).item())
    if act_dtype == "mxfp8":
        assert cos >= 0.99, f"{label} cos={cos}"
        assert 0.85 <= norm_ratio <= 1.15, f"{label} norm_ratio={norm_ratio}"
        assert rel_l2 < 0.16, f"{label} rel_l2={rel_l2}"
    else:
        assert cos >= 0.94, f"{label} cos={cos}"
        assert 0.75 <= norm_ratio <= 1.25, f"{label} norm_ratio={norm_ratio}"
        assert rel_l2 < 0.38, f"{label} rel_l2={rel_l2}"


@pytest.mark.parametrize("act_dtype", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("num_tokens", [1, 8, 16])
def test_sm120_fused_tp_reference_parity_and_cudagraph(
    act_dtype: str, num_tokens: int
) -> None:
    rank, world, device = _ensure_sm120_dist()
    num_experts, hidden, inter, top_k, capacity = 32, 1024, 512, 4, 64
    swiglu_limit = 10.0

    gen_w = torch.Generator(device=device).manual_seed(42)
    w1_full = torch.randint(
        0,
        256,
        (num_experts, 2 * inter, hidden // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    w2_full = torch.randint(
        0,
        256,
        (num_experts, hidden, inter // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    s1_full = torch.randint(
        121,
        125,
        (num_experts, 2 * inter, hidden // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    s2_full = torch.randint(
        121,
        125,
        (num_experts, hidden, inter // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    w1_f = _dequant_mxfp4(w1_full, s1_full)
    w2_f = _dequant_mxfp4(w2_full, s2_full)

    tp_weights = reslice_ep_to_tp(
        [(w1_full, s1_full, w2_full, s2_full)],
        rank=rank,
        world=world,
        intermediate=inter,
    )
    layer = Sm120FusedTpMoELayer(
        dist.group.WORLD,
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        intermediate=inter,
        capacity=capacity,
        weights=tp_weights,
        device=device,
        return_codec=ReturnCodec.kLosslessBf16,
        swiglu_limit=swiglu_limit,
    )
    try:
        gen_x = torch.Generator(device=device).manual_seed(300 + rank)
        x_a = (
            torch.randn(
                (num_tokens, hidden),
                dtype=torch.bfloat16,
                device=device,
                generator=gen_x,
            )
            * 0.05
        )
        ids_a = (
            torch.randn((num_tokens, num_experts), device=device, generator=gen_x)
            .topk(top_k, dim=-1)
            .indices
        )
        w_a = torch.softmax(
            torch.randn(
                (num_tokens, top_k), dtype=torch.float32, device=device, generator=gen_x
            ),
            dim=-1,
        )

        out_a = layer.forward_bf16(x_a, ids_a, w_a, act_dtype=act_dtype).clone()
        ref_a = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=device)
        for t_idx in range(num_tokens):
            for k_idx in range(top_k):
                e_id = int(ids_a[t_idx, k_idx].item())
                g_up = x_a[t_idx].float() @ w1_f[e_id].T
                mid = torch.nn.functional.silu(
                    g_up[:inter].clamp(max=swiglu_limit)
                ) * g_up[inter:].clamp(-swiglu_limit, swiglu_limit)
                ref_a[t_idx] += float(w_a[t_idx, k_idx].item()) * (mid @ w2_f[e_id].T)
        _assert_parity(out_a, ref_a, act_dtype, "tp_a")
        _, ec, ecnt = layer.status()
        assert ec == 0 and ecnt == 0

        # Capture CUDA Graph, then mutate static input buffers with fresh values B and replay
        x_buf, ids_buf, w_buf, out_buf = (
            x_a.clone(),
            ids_a.clone(),
            w_a.clone(),
            torch.empty_like(out_a),
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.forward_bf16(
                x_buf,
                ids_buf,
                w_buf,
                out=out_buf,
                act_dtype=act_dtype,
                tokens_bound=num_tokens,
            )

        x_b = (
            torch.randn(
                (num_tokens, hidden),
                dtype=torch.bfloat16,
                device=device,
                generator=gen_x,
            )
            * 0.05
        )
        ids_b = (
            torch.randn((num_tokens, num_experts), device=device, generator=gen_x)
            .topk(top_k, dim=-1)
            .indices
        )
        w_b = torch.softmax(
            torch.randn(
                (num_tokens, top_k), dtype=torch.float32, device=device, generator=gen_x
            ),
            dim=-1,
        )
        x_buf.copy_(x_b)
        ids_buf.copy_(ids_b)
        w_buf.copy_(w_b)
        graph.replay()
        torch.cuda.synchronize(device)
        out_b_eager = layer.forward_bf16(x_b, ids_b, w_b, act_dtype=act_dtype)
        assert torch.allclose(out_buf, out_b_eager, rtol=1e-2, atol=1e-2)
        del graph
    finally:
        layer.destroy()
