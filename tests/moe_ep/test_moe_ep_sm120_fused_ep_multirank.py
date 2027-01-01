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

"""Multi-rank SM120 GPU reference parity, unequal-rank, and CUDA Graph replay tests for ``sm120_mxfp4_fused_ep``."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist

from flashinfer.moe_ep import (
    BootstrapConfig,
    FleetParams,
    MegaConfig,
    MoEEpLayer,
    MoEEpTensors,
    MoEWeightPack,
    Sm120_Mxfp4_FusedEp_MegaMoeConfig,
)


pytestmark = [
    pytest.mark.arch_sm120,
    pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4),
]


def _ensure_sm120_dist() -> tuple[int, int, torch.device]:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("sm120_mxfp4_fused_ep requires SM120 (compute capability 12.0)")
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


def _reference_moe_fp32(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    w13_f: torch.Tensor,
    w2_f: torch.Tensor,
    *,
    swiglu_limit: float,
) -> torch.Tensor:
    rows, hidden = x.shape
    inter = w13_f.shape[1] // 2
    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    x_f = x.float()
    for t_idx in range(rows):
        for k_idx in range(topk_ids.shape[1]):
            e_id = int(topk_ids[t_idx, k_idx].item())
            if e_id < 0:
                continue
            w_val = float(topk_w[t_idx, k_idx].item())
            g_up = x_f[t_idx] @ w13_f[e_id].T
            gate = (
                g_up[:inter].clamp(max=swiglu_limit)
                if swiglu_limit > 0
                else g_up[:inter]
            )
            up = (
                g_up[inter:].clamp(min=-swiglu_limit, max=swiglu_limit)
                if swiglu_limit > 0
                else g_up[inter:]
            )
            mid = torch.nn.functional.silu(gate) * up
            out[t_idx] += w_val * (mid @ w2_f[e_id].T)
    return out


def _assert_parity(
    out: torch.Tensor, ref: torch.Tensor, activation: str, label: str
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
    if activation == "mxfp8":
        assert cos >= 0.99, f"{label} cos={cos}"
        assert 0.85 <= norm_ratio <= 1.15, f"{label} norm_ratio={norm_ratio}"
        assert rel_l2 < 0.16, f"{label} rel_l2={rel_l2}"
    else:
        assert cos >= 0.94, f"{label} cos={cos}"
        assert 0.75 <= norm_ratio <= 1.25, f"{label} norm_ratio={norm_ratio}"
        assert rel_l2 < 0.38, f"{label} rel_l2={rel_l2}"


@pytest.mark.parametrize("activation", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("scale_layout", [1, 0])
def test_sm120_fused_ep_reference_parity_and_changing_input_cudagraph(
    activation: str, scale_layout: int
) -> None:
    rank, world, device = _ensure_sm120_dist()
    num_experts, hidden, inter, top_k, capacity = 32, 1024, 512, 4, 128
    el = num_experts // world
    swiglu_limit = 10.0

    # Shared deterministic weights across all ranks so every rank can compute exact FP32 reference
    gen_w = torch.Generator(device=device).manual_seed(2026)
    w13_all = torch.randint(
        0,
        256,
        (num_experts, 2 * inter, hidden // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    w2_all = torch.randint(
        0,
        256,
        (num_experts, hidden, inter // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    s13_all = torch.randint(
        121,
        125,
        (num_experts, 2 * inter, hidden // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    s2_all = torch.randint(
        121,
        125,
        (num_experts, hidden, inter // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen_w,
    )
    w13_f = _dequant_mxfp4(w13_all, s13_all)
    w2_f = _dequant_mxfp4(w2_all, s2_all)

    pack = MoEWeightPack(
        w13_all[rank * el : (rank + 1) * el].contiguous(),
        w2_all[rank * el : (rank + 1) * el].contiguous(),
        s13_all[rank * el : (rank + 1) * el].contiguous(),
        s2_all[rank * el : (rank + 1) * el].contiguous(),
    )
    layer = MoEEpLayer(
        BootstrapConfig(
            rank=rank,
            world_size=world,
            device=device.index,
            process_group=dist.group.WORLD,
        ),
        FleetParams(
            num_experts=num_experts,
            token_hidden_size=hidden,
            max_tokens_per_rank=capacity,
        ),
        pack,
        backend=MegaConfig(
            megakernel=Sm120_Mxfp4_FusedEp_MegaMoeConfig(
                intermediate_size=inter,
                top_k=top_k,
                activation=activation,
                scale_layout=scale_layout,
                swiglu_limit=swiglu_limit,
            )
        ),
    )
    try:
        gen_x = torch.Generator(device=device).manual_seed(100 + rank)
        num_tokens = 16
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

        out_a = layer.forward(
            MoEEpTensors(hidden_states=x_a, topk_ids=ids_a, topk_weights=w_a)
        ).clone()
        ref_a = _reference_moe_fp32(
            x_a, ids_a, w_a, w13_f, w2_f, swiglu_limit=swiglu_limit
        )
        _assert_parity(out_a, ref_a, activation, "ep_a")
        assert layer._kernel.protocol_error(layer._workspace) == 0

        # Capture CUDA Graph on input A, then stage DIFFERENT input B (fresh tensor address!) and replay (P0-3)
        out_g = torch.empty_like(out_a)
        layer.stage_inputs(
            MoEEpTensors(hidden_states=x_a, topk_ids=ids_a, topk_weights=w_a),
            compile_tokens_per_rank=num_tokens,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.compute_staged(output=out_g)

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
        layer.stage_inputs(
            MoEEpTensors(hidden_states=x_b, topk_ids=ids_b, topk_weights=w_b),
            compile_tokens_per_rank=num_tokens,
        )
        graph.replay()
        torch.cuda.synchronize(device)
        ref_b = _reference_moe_fp32(
            x_b, ids_b, w_b, w13_f, w2_f, swiglu_limit=swiglu_limit
        )
        _assert_parity(out_g, ref_b, activation, "changing-input replay ep_b")
        assert not torch.allclose(out_g, out_a, rtol=1e-2, atol=1e-2)
        del graph

        # Unequal rank token counts including a zero-token rank (P0-4)
        local_rows = 0 if rank == 0 else (4 * rank)
        x_u = (
            torch.randn(
                (local_rows, hidden),
                dtype=torch.bfloat16,
                device=device,
                generator=gen_x,
            )
            * 0.05
        )
        ids_u = (
            torch.randn((local_rows, num_experts), device=device, generator=gen_x)
            .topk(top_k, dim=-1)
            .indices
            if local_rows > 0
            else torch.empty((0, top_k), dtype=torch.int64, device=device)
        )
        w_u = (
            torch.softmax(
                torch.randn(
                    (local_rows, top_k),
                    dtype=torch.float32,
                    device=device,
                    generator=gen_x,
                ),
                dim=-1,
            )
            if local_rows > 0
            else torch.empty((0, top_k), dtype=torch.float32, device=device)
        )
        out_u = layer.forward(
            MoEEpTensors(hidden_states=x_u, topk_ids=ids_u, topk_weights=w_u)
        )
        assert out_u.shape == (local_rows, hidden)
        if local_rows > 0:
            ref_u = _reference_moe_fp32(
                x_u, ids_u, w_u, w13_f, w2_f, swiglu_limit=swiglu_limit
            )
            _assert_parity(out_u, ref_u, activation, "unequal-rank ep_u")
    finally:
        layer.destroy()
