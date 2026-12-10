# Copyright (c) 2025 by FlashInfer team.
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

"""TraceTemplates for Mixture-of-Experts operations."""

import math
import inspect
from typing import Any, cast

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var
from ._init_helpers import fp8_block_quant_1d, fp8_block_quant_2d
from .gemm import _unswizzle_batched_sf_128x4
from .quantize import _fp4_quantize_reference

# ---------------------------------------------------------------------------
# SM90 mixed-input weight preparation
# ---------------------------------------------------------------------------

_SM90_MIXED_WEIGHT_PREP_AXES: dict[str, Var | Const] = {
    "num_experts": Var(description="Number of local experts."),
    "rows": Var(description="Logical weight rows per expert."),
    "packed_k": Var(description="Packed 4-bit K bytes per row."),
    "scale_groups": Var(description="Weight-scale groups per row."),
}

_SM90_MIXED_WEIGHT_PREP_INPUTS: dict[str, Tensor | Scalar] = {
    "weight": Tensor(
        ["num_experts", "rows", "packed_k"],
        description="Packed 4-bit expert weights.",
    ),
    "raw_scale": Tensor(
        ["num_experts", "rows", "scale_groups"],
        description="Logical E8M0 weight scales.",
    ),
    "max_range": Scalar("int32", description="Maximum fused E8M0 exponent range."),
    "interleave": Scalar(
        "bool", description="Whether to emit the SM90 physical layout."
    ),
}

sm90_mixed_gemm_humming_weight_preprocess_trace = TraceTemplate(
    op_type="moe_preprocess",
    name_prefix="sm90_mixed_gemm_humming_weight_preprocess",
    description="Prepare Humming-style MXFP4 weights and scales for SM90 mixed-input MoE.",
    axes={
        **_SM90_MIXED_WEIGHT_PREP_AXES,
        "m64_blocks": Var(description="Folded 64-row scale blocks."),
        "k128_blocks": Var(description="Folded K128 scale blocks."),
        "folded_m": Var(description="Physical folded-M scale extent."),
        "physical_cols": Var(description="Physical scale columns per folded block."),
    },
    inputs=_SM90_MIXED_WEIGHT_PREP_INPUTS,
    outputs={
        "processed_weight": Tensor(
            ["num_experts", "rows", "packed_k"], dtype_from="weight"
        ),
        "processed_scale": Tensor(
            ["num_experts", "m64_blocks", "k128_blocks", "folded_m", "physical_cols"],
            dtype_from="raw_scale",
        ),
        "residual": Tensor(["num_experts"], dtype="float32"),
    },
    constraints=["packed_k == scale_groups * 16"],
    tags=["moe:sm90", "quantization:mxfp4"],
)

sm90_mixed_gemm_humming_weight_preprocess_logical_trace = TraceTemplate(
    op_type="moe_preprocess",
    name_prefix="sm90_mixed_gemm_humming_weight_preprocess_logical",
    description="Prepare logical Humming-style MXFP4 payloads and exponent offsets.",
    axes=_SM90_MIXED_WEIGHT_PREP_AXES,
    inputs=_SM90_MIXED_WEIGHT_PREP_INPUTS,
    outputs={
        "processed_weight": Tensor(
            ["num_experts", "rows", "packed_k"], dtype_from="weight"
        ),
        "processed_scale": Tensor(
            ["num_experts", "rows", "scale_groups"], dtype_from="raw_scale"
        ),
        "residual": Tensor(["num_experts"], dtype="float32"),
    },
    constraints=["packed_k == scale_groups * 16"],
    tags=["moe:sm90", "quantization:mxfp4"],
)


def sm90_mixed_gemm_humming_weight_preprocess_trace_dispatch(**kwargs):
    return (
        sm90_mixed_gemm_humming_weight_preprocess_trace
        if kwargs.get("interleave", True)
        else sm90_mixed_gemm_humming_weight_preprocess_logical_trace
    )


sm90_mixed_gemm_humming_weight_preprocess_trace_dispatch.templates = [  # type: ignore[attr-defined]
    sm90_mixed_gemm_humming_weight_preprocess_trace,
    sm90_mixed_gemm_humming_weight_preprocess_logical_trace,
]

sm90_mixed_gemm_scale_interleave_trace = TraceTemplate(
    op_type="moe_preprocess",
    name_prefix="sm90_mixed_gemm_scale_interleave",
    description="Fold logical weight scales into the SM90 mixed-input layout.",
    axes={
        "num_experts": Var(description="Number of local experts."),
        "rows": Var(description="Logical scale rows per expert."),
        "scale_groups": Var(description="Logical scale groups per row."),
        "m64_blocks": Var(description="Folded 64-row scale blocks."),
        "k128_blocks": Var(description="Folded K128 scale blocks."),
        "folded_m": Var(description="Physical folded-M scale extent."),
        "physical_cols": Var(description="Physical scale columns per folded block."),
    },
    inputs={
        "scales": Tensor(["num_experts", "rows", "scale_groups"]),
        "group_size": Scalar("int32", description="Weight quantization group size."),
    },
    outputs={
        "interleaved_scales": Tensor(
            ["num_experts", "m64_blocks", "k128_blocks", "folded_m", "physical_cols"],
            dtype_from="scales",
        )
    },
    tags=["moe:sm90", "layout:folded_scale"],
)

sm90_mixed_gemm_weight_interleave_trace = TraceTemplate(
    op_type="moe_preprocess",
    name_prefix="sm90_mixed_gemm_weight_interleave",
    description="Interleave packed 4-bit weights for the SM90 mixed-input MoE GEMM.",
    axes={
        "num_experts": Var(description="Number of local experts."),
        "rows": Var(description="Logical weight rows per expert."),
        "packed_k": Var(description="Packed 4-bit K bytes per row."),
    },
    inputs={
        "weight": Tensor(["num_experts", "rows", "packed_k"]),
        "quant_type": Scalar("str", description="4-bit payload/interleave variant."),
    },
    outputs={
        "interleaved_weight": Tensor(
            ["num_experts", "rows", "packed_k"], dtype_from="weight"
        )
    },
    tags=["moe:sm90", "layout:mixed_input"],
)

# ---------------------------------------------------------------------------
# Shared GEMM computation helper
# ---------------------------------------------------------------------------


def _trtllm_unshuffle_weight(weight, gated):
    """Restore MajorK rows shuffled for the TRTLLM 128-row epilogue."""
    rows = torch.arange(weight.shape[1], device=weight.device)
    shuffled_rows = rows // 32 * 32 + rows % 4 * 8 + rows % 32 // 4
    weight = weight.float().index_select(1, shuffled_rows)
    if gated:
        experts, num_rows, hidden = weight.shape
        weight = (
            weight.reshape(experts, num_rows // 2, 2, hidden)
            .transpose(1, 2)
            .reshape(experts, num_rows, hidden)
        )
    return weight


@torch.no_grad()
def _fp8_moe_run_experts(
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    weights,
    topk_idx,
    local_expert_offset,
    E_global,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    use_shuffled_weight=False,
):
    """FP8 block-scale dequantization + SwiGLU + GEMM for all routing types.

    ``weights``   : [T, TOP_K] float32 — per-token expert weights (already normalised)
    ``topk_idx``  : [T, TOP_K] int64   — selected global expert indices
    """
    T, H = hidden_states.shape
    E_local, gemm1_out_size, _ = gemm1_weights.shape
    I = gemm1_out_size // 2
    BLOCK = 128
    if gemm1_out_size != 2 * I:
        raise ValueError(
            f"gemm1_weights.shape[1]={gemm1_out_size} is not 2*intermediate_size; "
            "SwiGLU requires gemm1_out_size == 2 * intermediate_size."
        )
    device = hidden_states.device

    is_step = int(activation_type) == 7
    if is_step:
        if int(fp8_quantization_type) != 2:
            raise ValueError("SwiGLUStep requires fused MXFP8 block scaling")
        if gemm1_alpha is not None or gemm1_beta is not None:
            raise ValueError("SwiGLUStep accepts gemm1_clamp_limit only")
        # MXFP8 uses one UE8M0 scale per row and 32 values along K.
        a_exp = hidden_states_scale.view(torch.uint8).reshape(T, H // 32)
        a_scale = torch.exp2(a_exp.to(torch.float32) - 127.0)
        A = hidden_states.float() * a_scale.repeat_interleave(32, dim=-1)
        s1 = gemm1_weights_scale.view(torch.uint8)
        s2 = gemm2_weights_scale.view(torch.uint8)
        if use_shuffled_weight:
            s1 = _unswizzle_batched_sf_128x4(s1, E_local, 2 * I, H // 32)
            s2 = _unswizzle_batched_sf_128x4(s2, E_local, H, I // 32)
        s1 = torch.exp2(s1.float() - 127.0)
        s2 = torch.exp2(s2.float() - 127.0)
        W13 = gemm1_weights.float() * s1.repeat_interleave(32, dim=-1)
        W2 = gemm2_weights.float() * s2.repeat_interleave(32, dim=-1)
        if use_shuffled_weight:
            W13 = _trtllm_unshuffle_weight(W13, gated=True)
            W2 = _trtllm_unshuffle_weight(W2, gated=False)
    else:
        A_fp32 = hidden_states.to(torch.float32)
        A_scale = hidden_states_scale.to(torch.float32)  # [H/128, T]
        A_scale_TH = A_scale.permute(1, 0).contiguous()  # [T, H/128]
        A_scale_expanded = (
            A_scale_TH.unsqueeze(-1).repeat(1, 1, BLOCK).reshape(T, H).contiguous()
        )
        A = A_fp32 * A_scale_expanded

        W13_fp32 = gemm1_weights.to(torch.float32)
        S13 = gemm1_weights_scale.to(torch.float32)
        S13_expanded = torch.repeat_interleave(S13, BLOCK, dim=1)
        S13_expanded = torch.repeat_interleave(S13_expanded, BLOCK, dim=2)
        W13 = W13_fp32 * S13_expanded

        W2_fp32 = gemm2_weights.to(torch.float32)
        S2 = gemm2_weights_scale.to(torch.float32)
        S2_expanded = torch.repeat_interleave(S2, BLOCK, dim=1)
        S2_expanded = torch.repeat_interleave(S2_expanded, BLOCK, dim=2)
        W2 = W2_fp32 * S2_expanded

    output = torch.zeros((T, H), dtype=torch.float32, device=device)
    local_start = int(local_expert_offset)

    for le in range(E_local):
        ge = local_start + le
        if ge < 0 or ge >= E_global:
            continue
        # tokens that selected this expert
        sel_mask = (topk_idx == ge).any(dim=1)
        if not sel_mask.any():
            continue
        token_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
        A_e = A.index_select(0, token_idx)
        G1 = A_e.matmul(W13[le].t())
        X1, X2 = G1[:, :I], G1[:, I:]
        if is_step:
            limit = 7.0 if gemm1_clamp_limit is None else gemm1_clamp_limit[le]
            activated = torch.clamp(X1, min=-limit, max=limit) * torch.clamp(
                torch.nn.functional.silu(X2), max=limit
            )
        elif gemm1_clamp_limit is not None:
            limit = gemm1_clamp_limit[le].to(device=X1.device, dtype=torch.float32)
            X1 = torch.clamp(X1, min=-limit, max=limit)
            X2 = torch.clamp(X2, max=limit)
        alpha = (
            1.0
            if gemm1_alpha is None
            else gemm1_alpha[le].to(device=X2.device, dtype=torch.float32)
        )
        beta = (
            0.0
            if gemm1_beta is None
            else gemm1_beta[le].to(device=X1.device, dtype=torch.float32)
        )
        silu_X2 = X2 * torch.sigmoid(alpha * X2)
        if not is_step:
            activated = silu_X2 * (X1 + beta)
        O = activated.matmul(W2[le].t())
        # per-expert contribution weight for each token
        w_tok = weights.index_select(0, token_idx)
        # find which slot in topk_idx[token_idx] corresponds to ge
        match = (topk_idx.index_select(0, token_idx) == ge).float()
        w_e = (w_tok * match).sum(dim=1)
        output.index_add_(0, token_idx, O * w_e.unsqueeze(1))

    return output.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Per-routing-type reference implementations
# ---------------------------------------------------------------------------


@torch.no_grad()
def _trtllm_fp8_block_scale_moe_ds_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    n_group,
    topk_group,
    local_expert_offset,
    routed_scaling_factor,
    *,
    num_fused_shared_experts=0,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    **_unused,
):
    """
    FP8 block-scale MoE with DeepSeek-V3 routing:
        s = sigmoid(logits)
        s_with_bias = s + bias
        group by n_group; per group take top-2 sum → pick topk_group groups
        on the kept groups, take global top_k experts
        combine with weights derived from s (without bias), normalised and
        scaled by routed_scaling_factor

    With ``S > 0``, append ids ``[E, E + S)`` at weight ``1.0``. Weight
    tensors contain ``E + S`` rows.
    """
    routed_scaling_factor = (
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    )
    E_global = routing_logits.shape[1]
    T = routing_logits.shape[0]
    TOP_K = int(top_k)
    N_GROUP = int(n_group)
    TOPK_GROUP = int(topk_group)

    logits = routing_logits.to(torch.float32)
    bias = routing_bias.to(torch.float32).reshape(-1)

    s = 1.0 / (1.0 + torch.exp(-logits))
    s_with_bias = s + bias

    group_size = E_global // N_GROUP
    s_wb_grouped = s_with_bias.view(T, N_GROUP, group_size)
    top2_vals, _ = torch.topk(s_wb_grouped, k=2, dim=2, largest=True, sorted=False)
    group_scores = top2_vals.sum(dim=2)

    _, group_idx = torch.topk(
        group_scores, k=TOPK_GROUP, dim=1, largest=True, sorted=False
    )
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1.0)
    score_mask = (
        group_mask.unsqueeze(2).expand(T, N_GROUP, group_size).reshape(T, E_global)
    )

    neg_inf = torch.finfo(torch.float32).min
    scores_pruned = s_with_bias.masked_fill(score_mask == 0, neg_inf)
    _, topk_idx = torch.topk(scores_pruned, k=TOP_K, dim=1, largest=True, sorted=False)

    M = torch.zeros_like(s)
    M.scatter_(1, topk_idx, 1.0)
    raw_w = s * M
    weights_sum = raw_w.sum(dim=1, keepdim=True) + 1e-20
    weights = (raw_w / weights_sum) * routed_scaling_factor

    # Gather per-row weights into [T, TOP_K] for the shared GEMM helper
    w_topk = weights.gather(1, topk_idx)

    # Append shared ids [E, E + S) at weight 1.0.
    S = int(num_fused_shared_experts or 0)
    if S > 0:
        shared_ids = torch.arange(
            E_global, E_global + S, device=topk_idx.device, dtype=topk_idx.dtype
        ).expand(T, S)
        topk_idx = torch.cat((topk_idx, shared_ids), dim=1)
        # Allocate explicitly: a w_topk[:, :S] slice silently yields
        # min(TOP_K, S) columns, which is wrong whenever S exceeds TOP_K.
        shared_w = torch.ones((T, S), device=w_topk.device, dtype=w_topk.dtype)
        w_topk = torch.cat((w_topk, shared_w), dim=1)

    return _fp8_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        w_topk,
        topk_idx,
        local_expert_offset,
        E_global + S,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        fp8_quantization_type=fp8_quantization_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", False),
    )


@torch.no_grad()
def _trtllm_fp8_block_scale_moe_default_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    *,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    **_unused,
):
    """
    FP8 block-scale MoE with Default routing: Softmax → TopK.
    routing_bias is added to logits before softmax when provided.
    """
    routed_scaling_factor = (
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    )
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    s = torch.softmax(logits, dim=-1)
    _, topk_idx = torch.topk(s, k=TOP_K, dim=1, largest=True, sorted=False)
    weights = s.gather(1, topk_idx) * routed_scaling_factor
    return _fp8_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        weights,
        topk_idx,
        local_expert_offset,
        E_global,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        fp8_quantization_type=fp8_quantization_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", False),
    )


@torch.no_grad()
def _trtllm_fp8_block_scale_moe_renormalize_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    *,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    **_unused,
):
    """
    FP8 block-scale MoE with Renormalize routing: TopK → Softmax.
    TopK is applied on raw logits; weights are then derived by softmax
    over the selected logits.
    """
    routed_scaling_factor = (
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    )
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    _, topk_idx = torch.topk(logits, k=TOP_K, dim=1, largest=True, sorted=False)
    gathered = logits.gather(1, topk_idx)
    weights = torch.softmax(gathered, dim=-1) * routed_scaling_factor
    return _fp8_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        weights,
        topk_idx,
        local_expert_offset,
        E_global,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        fp8_quantization_type=fp8_quantization_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", False),
    )


@torch.no_grad()
def _trtllm_fp8_block_scale_moe_llama4_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    *,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    **_unused,
):
    """
    FP8 block-scale MoE with Llama4 routing: Top1 → Sigmoid.
    Single expert selected per token; weight derived from sigmoid of its logit.
    By definition Llama4 routing uses top_k=1; the parameter is accepted for
    schema consistency with the other routing methods.
    """
    routed_scaling_factor = (
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    )
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    topk_idx = logits.argmax(dim=-1, keepdim=True)  # [T, 1]
    top1_logit = logits.gather(1, topk_idx)
    weights = (1.0 / (1.0 + torch.exp(-top1_logit))) * routed_scaling_factor
    return _fp8_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        weights,
        topk_idx,
        local_expert_offset,
        E_global,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        fp8_quantization_type=fp8_quantization_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", False),
    )


@torch.no_grad()
def _trtllm_fp8_block_scale_moe_renormalize_naive_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    *,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    **_unused,
):
    """
    FP8 block-scale MoE with RenormalizeNaive routing: Softmax → TopK → Renormalize.
    Same as Default but the selected weights are re-normalised to sum to 1.
    """
    routed_scaling_factor = (
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    )
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    s = torch.softmax(logits, dim=-1)
    _, topk_idx = torch.topk(s, k=TOP_K, dim=1, largest=True, sorted=False)
    gathered = s.gather(1, topk_idx)
    weights = gathered / (gathered.sum(dim=1, keepdim=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return _fp8_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        weights,
        topk_idx,
        local_expert_offset,
        E_global,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        fp8_quantization_type=fp8_quantization_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", False),
    )


@torch.no_grad()
def _trtllm_fp8_block_scale_moe_topk_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    *,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    **_unused,
):
    """
    FP8 block-scale MoE with TopK-only routing: TopK, uniform weights.
    No softmax or sigmoid; all selected experts receive equal weight.
    """
    routed_scaling_factor = (
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    )
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    _, topk_idx = torch.topk(logits, k=TOP_K, dim=1, largest=True, sorted=False)
    T = logits.shape[0]
    weights = torch.full(
        (T, TOP_K),
        routed_scaling_factor / TOP_K,
        dtype=torch.float32,
        device=logits.device,
    )
    return _fp8_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        weights,
        topk_idx,
        local_expert_offset,
        E_global,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        fp8_quantization_type=fp8_quantization_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", False),
    )


# ---------------------------------------------------------------------------
# Template factory: shared axes/inputs/outputs for all routing types
# ---------------------------------------------------------------------------

_STANDARD_AXES = {
    "seq_len": Var(description="Sequence length (number of tokens)"),
    "num_experts": Const(description="Total number of experts.", abbrev=""),
    "top_k": Const(
        description="Number of experts to route to per token.", abbrev="topk"
    ),
    "num_local_experts": Const(description="Number of local experts.", abbrev="e"),
    "hidden_size": Const(description="Hidden dimension size.", abbrev="h"),
    "intermediate_size": Const(description="MoE intermediate layer size.", abbrev="i"),
    "gemm1_out_size": Const(
        description="Output size of the first GEMM (W13). Should be 2 * intermediate_size.",
        abbrev="",
    ),
    "num_hidden_blocks": Const(
        description="Number of quantized blocks along the hidden_size dimension (block_size=128).",
        abbrev="",
    ),
    "num_intermediate_blocks": Const(
        description="Number of quantized blocks along the intermediate_size dimension (block_size=128).",
        abbrev="",
    ),
    "num_gemm1_out_blocks": Const(
        description="Number of quantized blocks along the gemm1_out_size dimension (block_size=128).",
        abbrev="",
    ),
}

_STANDARD_INPUTS = {
    "routing_logits": Tensor(
        ["seq_len", "num_experts"],
        description="Routing logits for expert selection.",
    ),
    "routing_bias": Tensor(
        ["num_experts"],
        description="Bias added to logits before routing. Pass None for no bias.",
        optional=True,
    ),
    "hidden_states": Tensor(
        ["seq_len", "hidden_size"],
        description="Input hidden states tensor (FP8 quantized).",
    ),
    "hidden_states_scale": Tensor(
        ["num_hidden_blocks", "seq_len"],
        description="Block-wise scaling factors for hidden states.",
    ),
    "gemm1_weights": Tensor(
        ["num_local_experts", "gemm1_out_size", "hidden_size"],
        description="First GEMM weights for all local experts (gate and up projections).",
    ),
    "gemm1_weights_scale": Tensor(
        ["num_local_experts", "num_gemm1_out_blocks", "num_hidden_blocks"],
        description="Block-wise scaling factors for first GEMM weights.",
    ),
    "gemm1_alpha": Tensor(
        ["num_local_experts"],
        dtype="float32",
        description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA alpha.",
        optional=True,
    ),
    "gemm1_beta": Tensor(
        ["num_local_experts"],
        dtype="float32",
        description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA beta.",
        optional=True,
    ),
    "gemm1_clamp_limit": Tensor(
        ["num_local_experts"],
        dtype="float32",
        description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA clamp limit.",
        optional=True,
    ),
    "gemm2_weights": Tensor(
        ["num_local_experts", "hidden_size", "intermediate_size"],
        description="Second GEMM weights for all local experts (down projection).",
    ),
    "gemm2_weights_scale": Tensor(
        ["num_local_experts", "num_hidden_blocks", "num_intermediate_blocks"],
        description="Block-wise scaling factors for second GEMM weights.",
    ),
    "top_k": Scalar(
        "int32",
        description="Number of experts to route to per token.",
    ),
    "local_expert_offset": Scalar(
        "int32",
        description="Offset of local experts in global expert space.",
    ),
    "routed_scaling_factor": Scalar(
        "float32",
        description="Scaling factor applied to routing weights.",
    ),
}

_STANDARD_OUTPUTS = {
    "output": Tensor(
        ["seq_len", "hidden_size"],
        dtype="bfloat16",
        description="Final MoE output tensor.",
    ),
}

_STANDARD_TAGS = ["status:verified", "quantization:float8_e4m3fn"]


def _moe_fp8_block_scale_standard_init(
    *,
    seq_len: int,
    routing_method_type: int = 0,
    num_experts: int = 256,
    top_k: int = 8,
    num_local_experts: int = 32,
    hidden_size: int = 7168,
    intermediate_size: int = 2048,
    gemm1_out_size: int = 0,
    num_hidden_blocks: int = 0,
    num_intermediate_blocks: int = 0,
    num_gemm1_out_blocks: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``trtllm_fp8_block_scale_moe`` (non-DS routing).

    Sourced from ``tests/moe/test_dpsk_fused_moe_fp8.py`` (the
    ``_make_inputs_*`` fixture): activations and weights are sampled
    from ``randn`` (with a ``2.0×`` scale on activations matching the
    test) and quantized via the ``_fp8_block_quant_*`` helpers
    (block=128). ``hidden_states_scale`` is transposed to ``[H/128, T]``
    to match the kernel's expected layout.
    """
    del gemm1_out_size, num_hidden_blocks, num_intermediate_blocks
    del num_gemm1_out_blocks
    torch.manual_seed(seed)
    BS = 128
    routing_logits = torch.randn(
        seq_len, num_experts, dtype=torch.float32, device=device
    )
    routing_bias = torch.zeros(num_experts, dtype=torch.bfloat16, device=device)

    a_bf16 = 2.0 * torch.randn(
        seq_len, hidden_size, dtype=torch.bfloat16, device=device
    )
    hs, hs_scale_TxNb = fp8_block_quant_1d(a_bf16, block=BS)
    hs_scale = hs_scale_TxNb.transpose(0, 1).contiguous()  # [H/128, T]

    w13_bf16 = torch.randn(
        num_local_experts,
        2 * intermediate_size,
        hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w2_bf16 = torch.randn(
        num_local_experts,
        hidden_size,
        intermediate_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w1, w1s = fp8_block_quant_2d(w13_bf16, block=BS)
    w2, w2s = fp8_block_quant_2d(w2_bf16, block=BS)

    return {
        "routing_logits": routing_logits,
        "routing_bias": routing_bias,
        "hidden_states": hs,
        "hidden_states_scale": hs_scale,
        "gemm1_weights": w1,
        "gemm1_weights_scale": w1s,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": w2,
        "gemm2_weights_scale": w2s,
        "top_k": int(top_k),
        "num_experts": int(num_experts),
        "intermediate_size": int(intermediate_size),
        "local_expert_offset": 0,
        "local_num_experts": int(num_local_experts),
        "routed_scaling_factor": 2.5,
        "routing_method_type": int(routing_method_type),
    }


def _bind_init_dependency(wrapper, dependency):
    wrapper._trace_init_dependencies = (dependency,)
    wrapper.__signature__ = inspect.signature(dependency)
    return wrapper


def _moe_fp8_block_scale_renormalize_init(**kwargs):
    kwargs["routing_method_type"] = 1
    return _moe_fp8_block_scale_standard_init(**kwargs)


def _moe_fp8_block_scale_llama4_init(**kwargs):
    kwargs["routing_method_type"] = 3
    kwargs["top_k"] = 1
    return _moe_fp8_block_scale_standard_init(**kwargs)


def _moe_fp8_block_scale_renormalize_naive_init(**kwargs):
    kwargs["routing_method_type"] = 4
    return _moe_fp8_block_scale_standard_init(**kwargs)


def _moe_fp8_block_scale_topk_init(**kwargs):
    kwargs["routing_method_type"] = 5
    return _moe_fp8_block_scale_standard_init(**kwargs)


_moe_fp8_block_scale_renormalize_init = _bind_init_dependency(
    _moe_fp8_block_scale_renormalize_init, _moe_fp8_block_scale_standard_init
)
_moe_fp8_block_scale_llama4_init = _bind_init_dependency(
    _moe_fp8_block_scale_llama4_init, _moe_fp8_block_scale_standard_init
)
_moe_fp8_block_scale_renormalize_naive_init = _bind_init_dependency(
    _moe_fp8_block_scale_renormalize_naive_init, _moe_fp8_block_scale_standard_init
)
_moe_fp8_block_scale_topk_init = _bind_init_dependency(
    _moe_fp8_block_scale_topk_init, _moe_fp8_block_scale_standard_init
)


def _make_standard_moe_trace(name_prefix, description, reference, init):
    """Factory for standard (non-DS) routing templates (same inputs/axes)."""
    return TraceTemplate(
        op_type="moe",
        name_prefix=name_prefix,
        description=description,
        axes=dict(_STANDARD_AXES),
        inputs=dict(_STANDARD_INPUTS),
        outputs=dict(_STANDARD_OUTPUTS),
        tags=_STANDARD_TAGS,
        reference=reference,
        init=init,
    )


# ---------------------------------------------------------------------------
# Template instances — one per RoutingMethodType value
# ---------------------------------------------------------------------------


# RoutingMethodType.DeepSeekV3 = 2
# Uses additional n_group / topk_group axes and requires routing_bias.
def _moe_fp8_block_scale_ds_init(
    *,
    seq_len: int,
    num_experts: int = 256,
    top_k: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    num_local_experts: int = 32,
    hidden_size: int = 7168,
    intermediate_size: int = 2048,
    gemm1_out_size: int = 0,  # derived: 2 * intermediate_size
    num_hidden_blocks: int = 0,  # derived: hidden_size / 128
    num_intermediate_blocks: int = 0,  # derived
    num_gemm1_out_blocks: int = 0,  # derived
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``trtllm_fp8_block_scale_moe`` (DeepSeek-V3 routing).

    Sourced from ``tests/moe/test_dpsk_fused_moe_fp8.py``: same fp8
    block-quantization pipeline as the standard variant
    (``_fp8_block_quant_*``, block=128, ``2.0×`` activation scale)
    plus DS routing kwargs (``n_group``, ``topk_group``).
    """
    del gemm1_out_size, num_hidden_blocks, num_intermediate_blocks
    del num_gemm1_out_blocks
    torch.manual_seed(seed)
    BS = 128
    routing_logits = torch.randn(
        seq_len, num_experts, dtype=torch.float32, device=device
    )
    routing_bias = torch.zeros(num_experts, dtype=torch.bfloat16, device=device)

    a_bf16 = 2.0 * torch.randn(
        seq_len, hidden_size, dtype=torch.bfloat16, device=device
    )
    hs, hs_scale_TxNb = fp8_block_quant_1d(a_bf16, block=BS)
    hs_scale = hs_scale_TxNb.transpose(0, 1).contiguous()  # [H/128, T]

    w13_bf16 = torch.randn(
        num_local_experts,
        2 * intermediate_size,
        hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w2_bf16 = torch.randn(
        num_local_experts,
        hidden_size,
        intermediate_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w1, w1s = fp8_block_quant_2d(w13_bf16, block=BS)
    w2, w2s = fp8_block_quant_2d(w2_bf16, block=BS)

    return {
        "routing_logits": routing_logits,
        "routing_bias": routing_bias,
        "hidden_states": hs,
        "hidden_states_scale": hs_scale,
        "gemm1_weights": w1,
        "gemm1_weights_scale": w1s,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": w2,
        "gemm2_weights_scale": w2s,
        "top_k": int(top_k),
        "n_group": int(n_group),
        "topk_group": int(topk_group),
        "num_experts": int(num_experts),
        "intermediate_size": int(intermediate_size),
        "local_expert_offset": 0,
        "local_num_experts": int(num_local_experts),
        "routed_scaling_factor": 2.5,
        "routing_method_type": 2,
    }


def _moe_fp8_block_scale_ds_shared_experts_init(
    *,
    seq_len: int,
    num_fused_shared_experts: int = 1,
    num_experts: int = 256,
    num_weight_rows: int = 0,
    num_local_experts: int = 0,
    **kwargs,
):
    """Build shared-expert inputs with ``routed + S`` weight rows.

    The routed count is resolved from ``num_weight_rows``, then
    ``num_local_experts``, then ``num_experts``. ``seq_len`` remains explicit
    because trace axis discovery inspects this signature.
    """
    S = int(num_fused_shared_experts)
    if num_weight_rows:
        routed = int(num_weight_rows) - S
    elif num_local_experts:
        routed = int(num_local_experts)
    else:
        routed = int(num_experts)
    if routed <= 0:
        raise ValueError(
            f"derived routed expert count must be > 0, got {routed} "
            f"(num_weight_rows={num_weight_rows}, num_fused_shared_experts={S})."
        )
    # A definition carries both the physical row count and the routed count, and
    # replay derives one from the other. If they disagree the rebuilt inputs are
    # not the workload the definition describes, so fail rather than silently
    # rebuild a different geometry.
    if num_weight_rows and routed != int(num_experts):
        raise ValueError(
            "inconsistent shared-expert definition: num_weight_rows - "
            f"num_fused_shared_experts = {num_weight_rows} - {S} = {routed}, "
            f"which does not match num_experts={num_experts}."
        )
    out = _moe_fp8_block_scale_ds_init(
        seq_len=seq_len,
        num_experts=num_experts,
        # Materialize shared rows, then restore the routed count below.
        num_local_experts=routed + S,
        **kwargs,
    )
    out["local_num_experts"] = routed
    out["num_fused_shared_experts"] = S
    return out


# Render the delegated builder for standalone execution. Assign directly so
# _bind_init_dependency does not replace the signature and hide num_weight_rows.
cast(Any, _moe_fp8_block_scale_ds_shared_experts_init)._trace_init_dependencies = (
    _moe_fp8_block_scale_ds_init,
)


def _make_fp8_block_ds_trace(*, shared_experts: bool) -> TraceTemplate:
    """Build routed and shared-expert DeepSeek-V3 block-FP8 traces.

    Shared experts need a separate template: using physical ``E + S`` rows as
    ``local_num_experts`` loses the routed count and can collide with an S=0
    definition. Both variants share this factory to keep their specs aligned.
    """
    # Expert-major tensors use physical rows; local_num_experts is routed-only.
    rows = "num_weight_rows" if shared_experts else "num_local_experts"
    extra_axes = {}
    extra_inputs = {}
    if shared_experts:
        extra_axes["num_fused_shared_experts"] = Const(
            description="Number of fused shared experts (S), applied to every token.",
            abbrev="s",
        )
        # No tensor carries routed-only E, so key expert-major tensors on E + S.
        # Keep the "e" abbreviation and use s<N> to distinguish the template.
        extra_axes["num_weight_rows"] = Const(
            description=(
                "Physical expert-major rows: local_num_experts + "
                "num_fused_shared_experts."
            ),
            abbrev="e",
        )
        extra_inputs["num_fused_shared_experts"] = Scalar(
            "int32",
            description=(
                "Number of shared experts fused into the launch. Their weight "
                "rows are appended after the routed experts and the routing "
                "kernel emits ids [E, E + S) at weight 1.0."
            ),
        )
    return TraceTemplate(
        op_type="moe",
        name_prefix=(
            "moe_fp8_block_scale_ds_shared_experts"
            if shared_experts
            else "moe_fp8_block_scale_ds_routing"
        ),
        description=(
            "FP8 block scale MoE with DeepSeek-V3 routing. Includes grouped "
            "sigmoid routing and two grouped-GEMM."
            + (" Fused shared experts run for every token." if shared_experts else "")
        ),
        axes={
            **extra_axes,
            "seq_len": Var(description="Sequence length (number of tokens)"),
            "num_experts": Const(description="Total number of experts.", abbrev=""),
            "top_k": Const(
                description="Number of experts to route to per token.", abbrev="topk"
            ),
            "n_group": Const(
                description="Number of expert groups for group routing.", abbrev="ng"
            ),
            "topk_group": Const(
                description="Number of groups to select for top-k routing.", abbrev="kg"
            ),
            **(
                {}
                if shared_experts
                else {
                    "num_local_experts": Const(
                        description="Number of local experts.", abbrev="e"
                    )
                }
            ),
            "hidden_size": Const(description="Hidden dimension size.", abbrev="h"),
            "intermediate_size": Const(
                description="MoE intermediate layer size.", abbrev="i"
            ),
            "gemm1_out_size": Const(
                description="Output size of the first GEMM (W13). Should be 2 * intermediate_size.",
                abbrev="",
            ),
            "num_hidden_blocks": Const(
                description="Number of quantized blocks along the hidden_size dimension (block_size=128).",
                abbrev="",
            ),
            "num_intermediate_blocks": Const(
                description="Number of quantized blocks along the intermediate_size dimension (block_size=128).",
                abbrev="",
            ),
            "num_gemm1_out_blocks": Const(
                description="Number of quantized blocks along the gemm1_out_size dimension (block_size=128).",
                abbrev="",
            ),
        },
        inputs={
            **extra_inputs,
            "routing_logits": Tensor(
                ["seq_len", "num_experts"],
                description="Routing logits for expert selection.",
            ),
            "routing_bias": Tensor(
                ["num_experts"],
                description="Bias tensor for routing. Pass all zeros for no bias.",
            ),
            "hidden_states": Tensor(
                ["seq_len", "hidden_size"],
                description="Input hidden states tensor (FP8 quantized).",
            ),
            "hidden_states_scale": Tensor(
                ["num_hidden_blocks", "seq_len"],
                description="Block-wise scaling factors for hidden states.",
            ),
            "gemm1_weights": Tensor(
                [rows, "gemm1_out_size", "hidden_size"],
                description="First GEMM weights for all local experts (gate and up projections).",
            ),
            "gemm1_weights_scale": Tensor(
                [rows, "num_gemm1_out_blocks", "num_hidden_blocks"],
                description="Block-wise scaling factors for first GEMM weights.",
            ),
            "gemm1_alpha": Tensor(
                [rows],
                dtype="float32",
                description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA alpha.",
                optional=True,
            ),
            "gemm1_beta": Tensor(
                [rows],
                dtype="float32",
                description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA beta.",
                optional=True,
            ),
            "gemm1_clamp_limit": Tensor(
                [rows],
                dtype="float32",
                description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA clamp limit.",
                optional=True,
            ),
            "gemm2_weights": Tensor(
                [rows, "hidden_size", "intermediate_size"],
                description="Second GEMM weights for all local experts (down projection).",
            ),
            "gemm2_weights_scale": Tensor(
                [rows, "num_hidden_blocks", "num_intermediate_blocks"],
                description="Block-wise scaling factors for second GEMM weights.",
            ),
            "top_k": Scalar(
                "int32",
                description="Number of experts to route to per token (DeepSeek-V3 uses 8).",
            ),
            "n_group": Scalar(
                "int32",
                description="Number of expert groups (DeepSeek-V3 uses 8).",
            ),
            "topk_group": Scalar(
                "int32",
                description="Number of groups to keep after group-level top-k (DeepSeek-V3 uses 4).",
            ),
            "local_expert_offset": Scalar(
                "int32",
                description="Offset of local experts in global expert space.",
            ),
            "routed_scaling_factor": Scalar(
                "float32",
                description="Scaling factor for routing weights.",
            ),
        },
        outputs={
            "output": Tensor(
                ["seq_len", "hidden_size"],
                dtype="bfloat16",
                description="Final MoE output tensor.",
            ),
        },
        tags=["status:verified", "quantization:float8_e4m3fn"],
        reference=_trtllm_fp8_block_scale_moe_ds_routing_reference,
        init=(
            _moe_fp8_block_scale_ds_shared_experts_init
            if shared_experts
            else _moe_fp8_block_scale_ds_init
        ),
    )


trtllm_fp8_block_scale_moe_ds_routing_trace = _make_fp8_block_ds_trace(
    shared_experts=False
)
trtllm_fp8_block_scale_moe_ds_shared_experts_trace = _make_fp8_block_ds_trace(
    shared_experts=True
)

# Backward-compatible alias (the original name used in fused_moe/core.py import).
trtllm_fp8_block_scale_moe_trace = trtllm_fp8_block_scale_moe_ds_routing_trace

# RoutingMethodType.Default = 0 — Softmax → TopK
trtllm_fp8_block_scale_moe_default_routing_trace = _make_standard_moe_trace(
    name_prefix="moe_fp8_block_scale_default_routing",
    description="FP8 block scale MoE with Default routing (Softmax → TopK).",
    reference=_trtllm_fp8_block_scale_moe_default_routing_reference,
    init=_moe_fp8_block_scale_standard_init,
)

# RoutingMethodType.Renormalize = 1 — TopK → Softmax
trtllm_fp8_block_scale_moe_renormalize_routing_trace = _make_standard_moe_trace(
    name_prefix="moe_fp8_block_scale_renormalize_routing",
    description="FP8 block scale MoE with Renormalize routing (TopK → Softmax).",
    reference=_trtllm_fp8_block_scale_moe_renormalize_routing_reference,
    init=_moe_fp8_block_scale_renormalize_init,
)

# RoutingMethodType.Llama4 = 3 — Top1 → Sigmoid
trtllm_fp8_block_scale_moe_llama4_routing_trace = _make_standard_moe_trace(
    name_prefix="moe_fp8_block_scale_llama4_routing",
    description="FP8 block scale MoE with Llama4 routing (Top1 → Sigmoid).",
    reference=_trtllm_fp8_block_scale_moe_llama4_routing_reference,
    init=_moe_fp8_block_scale_llama4_init,
)

# RoutingMethodType.RenormalizeNaive = 4 — Softmax → TopK → Renormalize
trtllm_fp8_block_scale_moe_renormalize_naive_routing_trace = _make_standard_moe_trace(
    name_prefix="moe_fp8_block_scale_renormalize_naive_routing",
    description="FP8 block scale MoE with RenormalizeNaive routing (Softmax → TopK → Renormalize).",
    reference=_trtllm_fp8_block_scale_moe_renormalize_naive_routing_reference,
    init=_moe_fp8_block_scale_renormalize_naive_init,
)

# RoutingMethodType.TopK = 5 — TopK only (no softmax), uniform weights
trtllm_fp8_block_scale_moe_topk_routing_trace = _make_standard_moe_trace(
    name_prefix="moe_fp8_block_scale_topk_routing",
    description="FP8 block scale MoE with TopK-only routing (no softmax, uniform weights).",
    reference=_trtllm_fp8_block_scale_moe_topk_routing_reference,
    init=_moe_fp8_block_scale_topk_init,
)

# ---------------------------------------------------------------------------
# Dispatch function — maps routing_method_type → TraceTemplate
# ---------------------------------------------------------------------------

_MOE_TRACE_BY_ROUTING_TYPE = {
    0: trtllm_fp8_block_scale_moe_default_routing_trace,  # Default
    1: trtllm_fp8_block_scale_moe_renormalize_routing_trace,  # Renormalize
    2: trtllm_fp8_block_scale_moe_ds_routing_trace,  # DeepSeekV3
    3: trtllm_fp8_block_scale_moe_llama4_routing_trace,  # Llama4
    4: trtllm_fp8_block_scale_moe_renormalize_naive_routing_trace,  # RenormalizeNaive
    5: trtllm_fp8_block_scale_moe_topk_routing_trace,  # TopK
    # 6 = Unspecified: no trace
}


def trtllm_fp8_block_scale_moe_trace_dispatch(**kwargs):
    """Return the appropriate TraceTemplate for the given ``routing_method_type``.

    Pass this as ``trace=trtllm_fp8_block_scale_moe_trace_dispatch`` to
    ``@flashinfer_api`` so the correct template is selected at call time::

        @flashinfer_api(trace=trtllm_fp8_block_scale_moe_trace_dispatch)
        def trtllm_fp8_block_scale_moe(..., routing_method_type: int = 0, ...):
            ...

    Returns ``None`` for ``RoutingMethodType.Unspecified`` (6), which
    suppresses trace generation.

    DeepSeekV3 calls with shared experts use a separate template.
    """
    routing_method_type = int(kwargs.get("routing_method_type", 0))
    if int(kwargs.get("activation_type", 3)) == 7:
        if int(kwargs.get("fp8_quantization_type", 1)) != 2:
            raise ValueError("SwiGLUStep requires fused MXFP8 block scaling")
        if (
            routing_method_type == 2
            and int(kwargs.get("num_fused_shared_experts") or 0) > 0
        ):
            return trtllm_mxfp8_step_shared_experts_trace
        return _STEP_MXFP8_TRACE_BY_ROUTING_TYPE.get(routing_method_type)
    if (
        routing_method_type == 2
        and int(kwargs.get("num_fused_shared_experts") or 0) > 0
    ):
        return trtllm_fp8_block_scale_moe_ds_shared_experts_trace
    return _MOE_TRACE_BY_ROUTING_TYPE.get(routing_method_type)


# Include the S-specific template, which is selected outside the routing map.
trtllm_fp8_block_scale_moe_trace_dispatch.templates = [  # type: ignore[attr-defined]
    *_MOE_TRACE_BY_ROUTING_TYPE.values(),
    trtllm_fp8_block_scale_moe_ds_shared_experts_trace,
]


# ---------------------------------------------------------------------------
# FP4 block-scale MoE (trtllm_fp4_block_scale_moe)
# ---------------------------------------------------------------------------
# NvFP4: block_size=16, weights packed as uint8 (2 fp4 per byte).
#   hidden_states       : [seq_len, hidden_size // 2]   uint8
#   hidden_states_scale : [seq_len, hidden_size // 16]  float8  (optional for bf16 input)
#   gemm1_weights       : [E_loc, 2*I, hidden_size // 2]         uint8
#   gemm1_weights_scale : [E_loc, 2*I, hidden_size // 16]        float8
#   gemm2_weights       : [E_loc, hidden_size, I // 2]            uint8
#   gemm2_weights_scale : [E_loc, hidden_size, I // 16]           float8
# ---------------------------------------------------------------------------


@torch.no_grad()
def _unpack_fp4_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Unpack a uint8 tensor of packed e2m1fn FP4 values into float32.

    Each byte stores two 4-bit values (low nibble = first element along the
    last axis). The returned tensor has twice the last-dim size of *packed*.
    """
    # Keep the LUT local so serialized trace references remain standalone.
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
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=packed.device,
    )
    p = packed.view(torch.uint8).to(torch.int64)
    lo = lut[p & 0x0F]
    hi = lut[(p >> 4) & 0x0F]
    stacked = torch.stack([lo, hi], dim=-1)  # pairs along a new last axis
    return stacked.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


@torch.no_grad()
def _ue8m0_to_float32(scales: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 (uint8, unsigned exponent-only) scales to float32."""
    e = scales.view(torch.uint8).to(torch.int64)
    return torch.pow(torch.tensor(2.0, device=scales.device), (e - 127).float())


@torch.no_grad()
def _decode_block_scales(scales: torch.Tensor, is_ue8m0: bool) -> torch.Tensor:
    """Decode block scales: UE8M0 for MX formats, float8_e4m3fn otherwise."""
    if is_ue8m0:
        return _ue8m0_to_float32(scales)
    # fp8_e4m3fn (or already float): plain cast.
    return scales.to(torch.float32)


@torch.no_grad()
def _dequantize_fp4_tensor(
    packed: torch.Tensor,
    scales: torch.Tensor,
    is_ue8m0_scales: bool,
) -> torch.Tensor:
    """Unpack an FP4 tensor and apply its per-block scales along the last dim.

    The packed tensor has half the logical last-dim size of the output; the
    scale tensor has last-dim size = (output last dim) / block_size.
    block_size is inferred from the shape ratio.
    """
    unpacked = _unpack_fp4_e2m1(packed)  # float32, last dim = packed.last * 2
    block_size = unpacked.shape[-1] // scales.shape[-1]
    decoded_scales = _decode_block_scales(scales, is_ue8m0_scales)
    expanded = decoded_scales.repeat_interleave(block_size, dim=-1)
    return unpacked * expanded


@torch.no_grad()
def _dequantize_fp4_hidden_states(
    hidden_states: torch.Tensor,
    hidden_states_scale,
    is_weights_mxfp4: bool,
) -> torch.Tensor:
    """Dequantize hidden_states to float32.

    Three cases by dtype:
      * bfloat16 — pass-through (no scale).
      * float8_e4m3fn — MXFP8 activation with UE8M0 per-32 scales.
      * uint8 — NvFP4/MXFP4 packed activation with per-block scales (fp8_e4m3fn
        for NvFP4, UE8M0 for MXFP4; here both are treated as fp8_e4m3fn since
        the runtime FP4 path uses fp8_e4m3fn scales for activations).
    """
    if hidden_states.dtype == torch.bfloat16:
        return hidden_states.to(torch.float32)
    if hidden_states.dtype == torch.float8_e4m3fn:
        # MXFP8 hidden states: UE8M0 scales, block size 32.
        scales = _ue8m0_to_float32(hidden_states_scale)
        block_size = hidden_states.shape[-1] // scales.shape[-1]
        expanded = scales.repeat_interleave(block_size, dim=-1)
        return hidden_states.to(torch.float32) * expanded
    # uint8-packed FP4. For NvFP4 activation + NvFP4 weights the scales are
    # fp8_e4m3fn; for MXFP4 weights (and bf16-packed-as-fp4 corner cases) they
    # are UE8M0. Use the weight mode as the tiebreaker since activation scale
    # format tracks weight format in the trtllm-gen kernel.
    return _dequantize_fp4_tensor(
        hidden_states, hidden_states_scale, is_ue8m0_scales=is_weights_mxfp4
    )


@torch.no_grad()
def _fp4_moe_run_experts(
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    gemm1_bias,
    gemm2_bias,
    weights,
    topk_idx,
    local_expert_offset,
    E_global,
    activation_type=3,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    output1_scale_scalar=None,
    output1_scale_gate_scalar=None,
    output2_scale_scalar=None,
    per_token_scale=None,
    **_unused,
):
    """FP4 dequantize + gated activation + GEMM for all routing types.

    ``weights``   : [T, TOP_K] float32 — per-token expert weights (normalised)
    ``topk_idx``  : [T, TOP_K] int64   — selected global expert indices

    Detects MXFP4 vs NvFP4 weight format from whether gemm1_weights_scale is
    fp8_e4m3fn (NvFP4) or uint8 (UE8M0, MXFP4). Block size is inferred from
    the ratio of unpacked K to scale K.
    """
    is_mxfp4 = gemm1_weights_scale.dtype == torch.uint8
    device = gemm1_weights.device

    if int(activation_type) == 7:
        experts, rows, packed_hidden = gemm1_weights.shape
        gemm1_weights_scale = _unswizzle_batched_sf_128x4(
            gemm1_weights_scale, experts, rows, packed_hidden * 2 // 16
        )
        experts, rows, packed_intermediate = gemm2_weights.shape
        gemm2_weights_scale = _unswizzle_batched_sf_128x4(
            gemm2_weights_scale, experts, rows, packed_intermediate * 2 // 16
        )

    # Dequantize both expert-weight tensors in one shot.
    W1 = _dequantize_fp4_tensor(
        gemm1_weights, gemm1_weights_scale, is_ue8m0_scales=is_mxfp4
    )  # [E_local, 2*I, H]
    W2 = _dequantize_fp4_tensor(
        gemm2_weights, gemm2_weights_scale, is_ue8m0_scales=is_mxfp4
    )  # [E_local, H, I]

    if int(activation_type) == 7:
        W1 = _trtllm_unshuffle_weight(W1, gated=True)
        W2 = _trtllm_unshuffle_weight(W2, gated=False)
        if gemm1_bias is not None:
            gemm1_bias = _trtllm_unshuffle_weight(
                gemm1_bias.unsqueeze(-1), True
            ).squeeze(-1)
        if gemm2_bias is not None:
            gemm2_bias = _trtllm_unshuffle_weight(
                gemm2_bias.unsqueeze(-1), False
            ).squeeze(-1)

    E_local, gemm1_out_size, H = W1.shape
    I = gemm1_out_size // 2
    if gemm1_out_size != 2 * I:
        raise ValueError(
            f"gemm1 output size {gemm1_out_size} is not 2*intermediate_size; "
            "FP4 MoE requires SwiGLU (gate + up)."
        )

    A = _dequantize_fp4_hidden_states(hidden_states, hidden_states_scale, is_mxfp4)
    T = A.shape[0]
    output = torch.zeros((T, H), dtype=torch.float32, device=device)
    local_start = int(local_expert_offset)
    activation_type = int(activation_type)
    swiglu, step, situ = 3, 7, 10
    if activation_type not in (swiglu, step, situ):
        raise ValueError(
            "FP4 MoE trace reference supports activation_type 3 (SwiGLU), "
            f"7 (SwiGLUStep), and 10 (SiTU), got {activation_type}"
        )
    if activation_type == step and (is_mxfp4 or hidden_states.dtype != torch.uint8):
        raise ValueError("FP4 SwiGLUStep requires NVFP4 activations and weights")
    if activation_type == step and (gemm1_alpha is not None or gemm1_beta is not None):
        raise ValueError("SwiGLUStep accepts gemm1_clamp_limit only")
    if activation_type == situ:
        for name, param in (
            ("gemm1_alpha", gemm1_alpha),
            ("gemm1_beta", gemm1_beta),
            ("gemm1_clamp_limit", gemm1_clamp_limit),
        ):
            if param is None:
                continue
            if param.shape != (E_local,):
                raise ValueError(
                    f"{name} must have shape [{E_local}], got {tuple(param.shape)}"
                )
            if param.dtype != torch.float32:
                raise ValueError(f"{name} must have dtype float32, got {param.dtype}")
            if param.device != device:
                raise ValueError(f"{name} must be on {device}, got {param.device}")
            if not torch.isfinite(param).all() or not (param > 0).all():
                raise ValueError(f"{name} must contain only finite positive values")

    for le in range(E_local):
        ge = local_start + le
        if ge < 0 or ge >= E_global:
            continue
        sel_mask = (topk_idx == ge).any(dim=1)
        if not sel_mask.any():
            continue
        token_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
        A_e = A.index_select(0, token_idx)  # [N, H]
        G1 = A_e.matmul(W1[le].t())  # [N, 2*I]
        if activation_type == step and per_token_scale is not None:
            G1 = G1 * per_token_scale.index_select(0, token_idx).reshape(-1, 1).float()
        if gemm1_bias is not None:
            G1 = G1 + gemm1_bias[le].to(torch.float32)
        # TRTLLM-Gen convention: x0 is linear/first; x1 is gate/second.
        x0, x1 = G1[:, :I], G1[:, I:]
        if activation_type == step:
            gate_scale = (
                1.0
                if output1_scale_gate_scalar is None
                else output1_scale_gate_scalar[le]
            )
            up_scale = 1.0 if output1_scale_scalar is None else output1_scale_scalar[le]
            raw_limit = (
                7.0 / gate_scale if gemm1_clamp_limit is None else gemm1_clamp_limit[le]
            )
            up = torch.clamp(x0, min=-raw_limit, max=raw_limit) * up_scale
            gate = torch.clamp(
                torch.nn.functional.silu(x1 * gate_scale), max=raw_limit * gate_scale
            )
            activated = up * gate
        elif activation_type == situ:
            alpha = (
                torch.tensor(1.0, dtype=torch.float32, device=device)
                if gemm1_alpha is None
                else gemm1_alpha[le]
            )
            beta = (
                torch.tensor(1.0, dtype=torch.float32, device=device)
                if gemm1_beta is None
                else gemm1_beta[le]
            )
            if gemm1_clamp_limit is not None:
                limit = gemm1_clamp_limit[le]
                x0 = torch.clamp(x0, min=-limit, max=limit)
                x1 = torch.clamp(x1, max=limit)
            activated = (
                beta
                * torch.tanh(x0 / beta)
                * alpha
                * torch.tanh(x1 / alpha)
                * torch.sigmoid(x1)
            )
        else:
            activated = x1 * torch.sigmoid(x1) * x0
        O = activated.matmul(W2[le].t())  # [N, H]
        if gemm2_bias is not None:
            O = O + gemm2_bias[le].to(torch.float32)
        if activation_type == step and output2_scale_scalar is not None:
            O = O * output2_scale_scalar[le]
        # Fold per-token expert weight.
        w_tok = weights.index_select(0, token_idx)
        match = (topk_idx.index_select(0, token_idx) == ge).float()
        w_e = (w_tok * match).sum(dim=1)
        output.index_add_(0, token_idx, O * w_e.unsqueeze(1))

    return output.to(torch.bfloat16)


@torch.no_grad()
def _trtllm_fp4_block_scale_moe_default_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm1_bias,
    gemm2_weights,
    gemm2_weights_scale,
    gemm2_bias,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    **activation_kwargs,
):
    """FP4 MoE with Default routing (Softmax → TopK)."""
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    s = torch.softmax(logits, dim=-1)
    _, topk_idx = torch.topk(s, k=TOP_K, dim=1, largest=True, sorted=False)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    w_topk = s.gather(1, topk_idx) * scale
    return _fp4_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        gemm1_bias,
        gemm2_bias,
        w_topk,
        topk_idx,
        local_expert_offset,
        E_global,
        **activation_kwargs,
    )


@torch.no_grad()
def _trtllm_fp4_block_scale_moe_renormalize_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm1_bias,
    gemm2_weights,
    gemm2_weights_scale,
    gemm2_bias,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    **activation_kwargs,
):
    """FP4 MoE with Renormalize routing (TopK on logits → Softmax)."""
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    _, topk_idx = torch.topk(logits, k=TOP_K, dim=1, largest=True, sorted=False)
    gathered = logits.gather(1, topk_idx)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    w_topk = torch.softmax(gathered, dim=-1) * scale
    return _fp4_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        gemm1_bias,
        gemm2_bias,
        w_topk,
        topk_idx,
        local_expert_offset,
        E_global,
        **activation_kwargs,
    )


@torch.no_grad()
def _trtllm_fp4_block_scale_moe_ds_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm1_bias,
    gemm2_weights,
    gemm2_weights_scale,
    gemm2_bias,
    top_k,
    n_group,
    topk_group,
    local_expert_offset,
    routed_scaling_factor,
    num_fused_shared_experts=0,
    **activation_kwargs,
):
    """FP4 MoE with DeepSeek-V3 routing: sigmoid + groups + top_k."""
    TOP_K = int(top_k)
    N_GROUP = int(n_group)
    TOPK_GROUP = int(topk_group)
    E_global = routing_logits.shape[1]
    T = routing_logits.shape[0]

    logits = routing_logits.to(torch.float32)
    bias = routing_bias.to(torch.float32).reshape(-1)
    s = 1.0 / (1.0 + torch.exp(-logits))
    s_with_bias = s + bias

    group_size = E_global // N_GROUP
    s_wb_grouped = s_with_bias.view(T, N_GROUP, group_size)
    top2_vals, _ = torch.topk(s_wb_grouped, k=2, dim=2, largest=True, sorted=False)
    group_scores = top2_vals.sum(dim=2)

    _, group_idx = torch.topk(
        group_scores, k=TOPK_GROUP, dim=1, largest=True, sorted=False
    )
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1.0)
    score_mask = (
        group_mask.unsqueeze(2).expand(T, N_GROUP, group_size).reshape(T, E_global)
    )

    neg_inf = torch.finfo(torch.float32).min
    scores_pruned = s_with_bias.masked_fill(score_mask == 0, neg_inf)
    _, topk_idx = torch.topk(scores_pruned, k=TOP_K, dim=1, largest=True, sorted=False)

    M = torch.zeros_like(s)
    M.scatter_(1, topk_idx, 1.0)
    raw_w = s * M
    weights_sum = raw_w.sum(dim=1, keepdim=True) + 1e-20
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    full_weights = (raw_w / weights_sum) * scale
    w_topk = full_weights.gather(1, topk_idx)

    nsfe = int(num_fused_shared_experts or 0)
    if nsfe > 0:
        # Fused shared experts: ids num_experts + k with constant weight 1.0,
        # appended after the routed top-k slots.
        shared_idx = (
            torch.arange(
                E_global, E_global + nsfe, device=topk_idx.device, dtype=topk_idx.dtype
            )
            .unsqueeze(0)
            .expand(T, nsfe)
        )
        topk_idx = torch.cat([topk_idx, shared_idx], dim=1)
        w_topk = torch.cat(
            [w_topk, torch.ones(T, nsfe, dtype=w_topk.dtype, device=w_topk.device)],
            dim=1,
        )

    return _fp4_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        gemm1_bias,
        gemm2_bias,
        w_topk,
        topk_idx,
        local_expert_offset,
        E_global + nsfe,
        **activation_kwargs,
    )


@torch.no_grad()
def _trtllm_fp4_block_scale_moe_llama4_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm1_bias,
    gemm2_weights,
    gemm2_weights_scale,
    gemm2_bias,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    **activation_kwargs,
):
    """FP4 MoE with Llama4 routing (Top1 → Sigmoid). top_k is fixed at 1."""
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    topk_idx = logits.argmax(dim=-1, keepdim=True)
    top1_logit = logits.gather(1, topk_idx)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    w_topk = (1.0 / (1.0 + torch.exp(-top1_logit))) * scale
    return _fp4_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        gemm1_bias,
        gemm2_bias,
        w_topk,
        topk_idx,
        local_expert_offset,
        E_global,
        **activation_kwargs,
    )


@torch.no_grad()
def _trtllm_fp4_block_scale_moe_renormalize_naive_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm1_bias,
    gemm2_weights,
    gemm2_weights_scale,
    gemm2_bias,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    **activation_kwargs,
):
    """FP4 MoE with RenormalizeNaive routing (Softmax → TopK → sum-to-1)."""
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    s = torch.softmax(logits, dim=-1)
    _, topk_idx = torch.topk(s, k=TOP_K, dim=1, largest=True, sorted=False)
    gathered = s.gather(1, topk_idx)
    w_topk = gathered / (gathered.sum(dim=1, keepdim=True) + 1e-20)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    w_topk = w_topk * scale
    return _fp4_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        gemm1_bias,
        gemm2_bias,
        w_topk,
        topk_idx,
        local_expert_offset,
        E_global,
        **activation_kwargs,
    )


@torch.no_grad()
def _trtllm_fp4_block_scale_moe_topk_routing_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm1_bias,
    gemm2_weights,
    gemm2_weights_scale,
    gemm2_bias,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
    **activation_kwargs,
):
    """FP4 MoE with TopK-only routing (uniform weights)."""
    TOP_K = int(top_k)
    E_global = routing_logits.shape[1]
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    _, topk_idx = torch.topk(logits, k=TOP_K, dim=1, largest=True, sorted=False)
    T = logits.shape[0]
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    w_topk = torch.full(
        (T, TOP_K), scale / TOP_K, dtype=torch.float32, device=logits.device
    )
    return _fp4_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        gemm1_bias,
        gemm2_bias,
        w_topk,
        topk_idx,
        local_expert_offset,
        E_global,
        **activation_kwargs,
    )


def _nvfp4_4over6_axis_value(kwargs: dict) -> int | None:
    """Wire code of an explicit ``nvfp4_4over6=``; ``None`` when unset.

    Unset is not resolved here: that would read the environment and make the
    definition name depend on the process rather than on the call.
    """
    from flashinfer.quantization.nvfp4_quantization_utils import (  # noqa: PLC0415
        _UNSET,
        nvfp4_4over6_code,
        resolve_nvfp4_4over6,
    )

    setting = kwargs.get("nvfp4_4over6", _UNSET)
    if setting is _UNSET:
        return None
    return nvfp4_4over6_code(resolve_nvfp4_4over6(setting))


def _nvfp4_4over6_axis() -> Const:
    return Const(
        description=(
            "NVFP4 4over6 recipe as the nvfp4_4over6_code() wire code (0 = off); "
            "absent when the call left nvfp4_4over6 unset."
        ),
        abbrev="r4o6",
        extract=_nvfp4_4over6_axis_value,
    )


_FP4_STANDARD_AXES: dict[str, Var | Const] = {
    "seq_len": Var(description="Number of tokens."),
    "num_experts": Const(description="Total number of experts.", abbrev=""),
    "top_k": Const(description="Number of experts selected per token.", abbrev="topk"),
    "num_local_experts": Const(description="Number of local experts.", abbrev="e"),
    "hidden_size": Const(description="Hidden dimension size.", abbrev="h"),
    "intermediate_size": Const(description="MoE intermediate layer size.", abbrev="i"),
    # Derived / block-count axes (abbrev="" → omitted from filename)
    "gemm1_out_size": Const(
        description="Output size of FC1 (2 × intermediate_size for SwiGLU).",
        abbrev="",
    ),
    "num_packed_hidden": Const(
        description="Packed hidden dimension (hidden_size // 2 for NvFP4).",
        abbrev="",
    ),
    "num_fp4_hidden_blocks": Const(
        description="Number of FP4 scale blocks along hidden_size (hidden_size // 16 for NvFP4).",
        abbrev="",
    ),
    "num_packed_intermediate": Const(
        description="Packed intermediate dimension (intermediate_size // 2 for NvFP4).",
        abbrev="",
    ),
    "num_fp4_intermediate_blocks": Const(
        description="Number of FP4 scale blocks along intermediate_size (intermediate_size // 16 for NvFP4).",
        abbrev="",
    ),
    "activation_type": Const(
        description="Fused activation type; 10 selects SiTU.", abbrev="act"
    ),
    "nvfp4_4over6": _nvfp4_4over6_axis(),
}

_FP4_STANDARD_INPUTS: dict[str, Tensor | Scalar] = {
    "per_token_scale": Tensor(
        ["seq_len"],
        dtype="float32",
        optional=True,
        description="FC1 token dequantization scales applied before StepFun clipping.",
    ),
    "routing_logits": Tensor(
        ["seq_len", "num_experts"],
        description="Routing logits for expert selection.",
    ),
    "routing_bias": Tensor(
        ["num_experts"],
        description="Bias added to routing logits. Pass None when not used.",
        optional=True,
    ),
    # Packed NvFP4 hidden states (2 values per uint8 byte).
    "hidden_states": Tensor(
        ["seq_len", "num_packed_hidden"],
        description="Input hidden states, NvFP4-packed (uint8, 2 fp4 per byte).",
    ),
    "hidden_states_scale": Tensor(
        ["seq_len", "num_fp4_hidden_blocks"],
        description="Block-wise scale factors for hidden_states (float8). None for bf16 input.",
        optional=True,
    ),
    "gemm1_weights": Tensor(
        ["num_local_experts", "gemm1_out_size", "num_packed_hidden"],
        description="FC1 weights, NvFP4-packed (uint8). Shape includes gate+up for SwiGLU.",
    ),
    "gemm1_weights_scale": Tensor(
        ["num_local_experts", "gemm1_out_size", "num_fp4_hidden_blocks"],
        description="Block-wise scale factors for gemm1_weights (float8).",
    ),
    "gemm1_bias": Tensor(
        ["num_local_experts", "gemm1_out_size"],
        description="FC1 bias (float32). Optional.",
        optional=True,
    ),
    "gemm1_alpha": Tensor(
        ["num_local_experts"],
        description="Per-expert SiTU alpha or SwiGLU alpha (float32). Optional.",
        optional=True,
    ),
    "gemm1_beta": Tensor(
        ["num_local_experts"],
        description="Per-expert SiTU beta or SwiGLU beta (float32). Optional.",
        optional=True,
    ),
    "gemm1_clamp_limit": Tensor(
        ["num_local_experts"],
        description="Per-expert gated-activation clamp limit (float32). Optional.",
        optional=True,
    ),
    "gemm2_weights": Tensor(
        ["num_local_experts", "hidden_size", "num_packed_intermediate"],
        description="FC2 weights, NvFP4-packed (uint8).",
    ),
    "gemm2_weights_scale": Tensor(
        ["num_local_experts", "hidden_size", "num_fp4_intermediate_blocks"],
        description="Block-wise scale factors for gemm2_weights (float8).",
    ),
    "gemm2_bias": Tensor(
        ["num_local_experts", "hidden_size"],
        description="FC2 bias (float32). Optional.",
        optional=True,
    ),
    "output1_scale_scalar": Tensor(
        ["num_local_experts"],
        description="Per-expert output scale for FC1 activation (float32). Optional.",
        optional=True,
    ),
    "output1_scale_gate_scalar": Tensor(
        ["num_local_experts"],
        description="Per-expert output scale for FC1 gate (float32). Optional.",
        optional=True,
    ),
    "output2_scale_scalar": Tensor(
        ["num_local_experts"],
        description="Per-expert output scale for FC2 (float32). Optional.",
        optional=True,
    ),
    "local_expert_offset": Scalar(
        "int32",
        description="Offset of local experts in the global expert array.",
    ),
    "routed_scaling_factor": Scalar(
        "float32",
        optional=True,
        description="Scaling factor applied to routing weights. None for some routing methods.",
    ),
    "activation_type": Scalar(
        "int32", description="Fused activation type; 10 selects SiTU."
    ),
}

_FP4_STANDARD_OUTPUTS = {
    "output": Tensor(
        ["seq_len", "hidden_size"],
        dtype="bfloat16",
        description="Final MoE output tensor.",
    ),
}

_FP4_STANDARD_TAGS = ["status:experimental", "quantization:nvfp4"]


def _moe_fp4_block_scale_init(
    *,
    seq_len: int,
    routing_method_type: int = 0,
    num_experts: int = 256,
    top_k: int = 8,
    n_group: int = 0,  # used only by DS routing
    topk_group: int = 0,  # used only by DS routing
    num_local_experts: int = 32,
    hidden_size: int = 7168,
    intermediate_size: int = 2048,
    gemm1_out_size: int = 0,  # derived
    num_packed_hidden: int = 0,  # derived: hidden_size // 2
    num_fp4_hidden_blocks: int = 0,  # derived: hidden_size // 16
    num_packed_intermediate: int = 0,  # derived
    num_fp4_intermediate_blocks: int = 0,  # derived
    device: str = "cuda",
    seed: int = 0,
    activation_type: int = 3,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
):
    """Build inputs for ``trtllm_fp4_block_scale_moe`` (any routing variant).

    Sourced from ``tests/moe/test_trtllm_gen_fused_moe.py``:
      hidden_states     = 2 * randn(...)                    (main fixture)
      hidden_states_sf  = 448*6 / amax(hs)                  (single global)
      weights[e]        = randn(...)
      weight_sf[e]      = 448*6 / amax(weight[e])           (**per-expert**,
        per ``quant_fp4_batches`` / ``calculate_fp4_global_scale_factor``)
      hidden_states_scale layout = swizzled (test default)
      routing_bias      = randn(...) (test parametrizes on/off; we use
        on by default for parity with the test).
    Requires SM100+ at runtime; CPU smoke tests skip.
    """
    activation_type = int(activation_type)
    situ_alpha = gemm1_alpha
    situ_beta = gemm1_beta
    situ_clamp = gemm1_clamp_limit
    if activation_type == 10:
        materialized: dict[str, torch.Tensor | None] = {}
        for name, value, default in (
            ("gemm1_alpha", gemm1_alpha, 1.0),
            ("gemm1_beta", gemm1_beta, 1.0),
            ("gemm1_clamp_limit", gemm1_clamp_limit, None),
        ):
            if value is None and default is None:
                materialized[name] = None
                continue
            scalar = float(default if value is None else value)
            if not math.isfinite(scalar) or scalar <= 0:
                raise ValueError(f"{name} must be finite and positive for SiTU")
            materialized[name] = torch.full(
                (num_local_experts,), scalar, dtype=torch.float32, device=device
            )
        situ_alpha = materialized["gemm1_alpha"]
        situ_beta = materialized["gemm1_beta"]
        situ_clamp = materialized["gemm1_clamp_limit"]

    del gemm1_out_size, num_packed_hidden, num_fp4_hidden_blocks
    del num_packed_intermediate, num_fp4_intermediate_blocks
    from flashinfer import fp4_quantize  # noqa: PLC0415

    SF_VEC = 16
    H = hidden_size
    I = intermediate_size  # noqa: E741
    torch.manual_seed(seed)
    routing_logits = torch.randn(
        seq_len, num_experts, dtype=torch.bfloat16, device=device
    )
    routing_bias = torch.randn(num_experts, dtype=torch.bfloat16, device=device)

    hs_bf16 = 2.0 * torch.randn(seq_len, H, dtype=torch.bfloat16, device=device)
    hs_amax = hs_bf16.float().abs().nan_to_num().max().clamp(min=1e-12)
    hs_global_sf = ((448.0 * 6.0) / hs_amax).reshape(1).contiguous()
    # Test default is swizzled hidden_states_scale layout.
    hidden_states, hidden_states_scale = fp4_quantize(
        hs_bf16,
        hs_global_sf,
        sf_vec_size=SF_VEC,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
    )
    hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn).reshape(
        seq_len, -1
    )

    # Per-expert weight scales, matching ``quant_fp4_batches``.
    w13_bf16 = torch.randn(
        num_local_experts, 2 * I, H, dtype=torch.bfloat16, device=device
    )
    w13_amax_per_expert = (
        w13_bf16.reshape(num_local_experts, -1)
        .float()
        .abs()
        .nan_to_num()
        .amax(dim=1)
        .clamp(min=1e-12)
    )
    w13_global_sf_per_expert = (448.0 * 6.0) / w13_amax_per_expert  # [E]
    gemm1_weights_chunks, gemm1_scale_chunks = [], []
    for e in range(num_local_experts):
        wq, ws = fp4_quantize(
            w13_bf16[e],
            w13_global_sf_per_expert[e].reshape(1).contiguous(),
            sf_vec_size=SF_VEC,
            sf_use_ue8m0=False,
        )
        gemm1_weights_chunks.append(wq)
        gemm1_scale_chunks.append(ws.view(torch.float8_e4m3fn).reshape(2 * I, -1))
    gemm1_weights = torch.stack(gemm1_weights_chunks, dim=0)
    gemm1_weights_scale = torch.stack(gemm1_scale_chunks, dim=0)

    w2_bf16 = torch.randn(num_local_experts, H, I, dtype=torch.bfloat16, device=device)
    w2_amax_per_expert = (
        w2_bf16.reshape(num_local_experts, -1)
        .float()
        .abs()
        .nan_to_num()
        .amax(dim=1)
        .clamp(min=1e-12)
    )
    w2_global_sf_per_expert = (448.0 * 6.0) / w2_amax_per_expert  # [E]
    gemm2_weights_chunks, gemm2_scale_chunks = [], []
    for e in range(num_local_experts):
        wq, ws = fp4_quantize(
            w2_bf16[e],
            w2_global_sf_per_expert[e].reshape(1).contiguous(),
            sf_vec_size=SF_VEC,
            sf_use_ue8m0=False,
        )
        gemm2_weights_chunks.append(wq)
        gemm2_scale_chunks.append(ws.view(torch.float8_e4m3fn).reshape(H, -1))
    gemm2_weights = torch.stack(gemm2_weights_chunks, dim=0)
    gemm2_weights_scale = torch.stack(gemm2_scale_chunks, dim=0)

    # Per-expert FC1/FC2 output rescale = 1 / (hs_sf * w_sf[e]).
    hs_sf_v = float(hs_global_sf.item())
    out1_scale = (1.0 / (hs_sf_v * w13_global_sf_per_expert)).to(device)
    out1_gate_scale = out1_scale.clone()
    out2_scale = (1.0 / (hs_sf_v * w2_global_sf_per_expert)).to(device)
    result = {
        "routing_logits": routing_logits,
        "routing_bias": routing_bias,
        "hidden_states": hidden_states,
        "hidden_states_scale": hidden_states_scale,
        "gemm1_weights": gemm1_weights,
        "gemm1_weights_scale": gemm1_weights_scale,
        "gemm1_bias": None,
        "gemm1_alpha": situ_alpha,
        "gemm1_beta": situ_beta,
        "gemm1_clamp_limit": situ_clamp,
        "gemm2_weights": gemm2_weights,
        "gemm2_weights_scale": gemm2_weights_scale,
        "gemm2_bias": None,
        "output1_scale_scalar": out1_scale,
        "output1_scale_gate_scalar": out1_gate_scale,
        "output2_scale_scalar": out2_scale,
        "top_k": int(top_k),
        "num_experts": int(num_experts),
        "intermediate_size": int(intermediate_size),
        "local_expert_offset": 0,
        "local_num_experts": int(num_local_experts),
        "routed_scaling_factor": None,
        "routing_method_type": int(routing_method_type),
        "activation_type": int(activation_type),
    }
    if routing_method_type == 2:
        result["n_group"] = int(n_group) if n_group else 8
        result["topk_group"] = int(topk_group) if topk_group else 4
    return result


def _moe_fp4_block_scale_renormalize_init(**kwargs):
    kwargs["routing_method_type"] = 1
    return _moe_fp4_block_scale_init(**kwargs)


def _moe_fp4_block_scale_ds_init(**kwargs):
    # The generated benchmark covers the routed path
    # (num_fused_shared_experts == 0); the fused shared-expert slots only
    # append extra constant-weight columns and weight rows.
    kwargs["routing_method_type"] = 2
    out = _moe_fp4_block_scale_init(**kwargs)
    out["num_fused_shared_experts"] = 0
    return out


def _moe_fp4_block_scale_ds_shared_experts_init(
    *,
    seq_len: int,
    num_fused_shared_experts: int = 1,
    num_experts: int = 256,
    num_weight_rows: int = 0,
    num_local_experts: int = 0,
    **kwargs,
):
    """Build FP4 shared-expert inputs with routed ``E`` and physical ``E + S``."""
    S = int(num_fused_shared_experts)
    if num_weight_rows:
        routed = int(num_weight_rows) - S
    elif num_local_experts:
        routed = int(num_local_experts)
    else:
        routed = int(num_experts)
    if routed <= 0:
        raise ValueError(
            f"derived routed expert count must be > 0, got {routed} "
            f"(num_weight_rows={num_weight_rows}, num_fused_shared_experts={S})."
        )
    if num_weight_rows and routed != int(num_experts):
        raise ValueError(
            "inconsistent shared-expert definition: num_weight_rows - "
            f"num_fused_shared_experts = {num_weight_rows} - {S} = {routed}, "
            f"which does not match num_experts={num_experts}."
        )
    out = _moe_fp4_block_scale_ds_init(
        seq_len=seq_len,
        num_experts=num_experts,
        num_local_experts=routed + S,
        **kwargs,
    )
    out["local_num_experts"] = routed
    out["num_fused_shared_experts"] = S
    return out


cast(Any, _moe_fp4_block_scale_ds_shared_experts_init)._trace_init_dependencies = (
    _moe_fp4_block_scale_init,
    _moe_fp4_block_scale_ds_init,
)


def _moe_fp4_block_scale_llama4_init(**kwargs):
    kwargs["routing_method_type"] = 3
    kwargs["top_k"] = 1
    return _moe_fp4_block_scale_init(**kwargs)


def _moe_fp4_block_scale_renormalize_naive_init(**kwargs):
    kwargs["routing_method_type"] = 4
    return _moe_fp4_block_scale_init(**kwargs)


def _moe_fp4_block_scale_topk_init(**kwargs):
    kwargs["routing_method_type"] = 5
    return _moe_fp4_block_scale_init(**kwargs)


_moe_fp4_block_scale_renormalize_init = _bind_init_dependency(
    _moe_fp4_block_scale_renormalize_init, _moe_fp4_block_scale_init
)
_moe_fp4_block_scale_ds_init = _bind_init_dependency(
    _moe_fp4_block_scale_ds_init, _moe_fp4_block_scale_init
)
_moe_fp4_block_scale_llama4_init = _bind_init_dependency(
    _moe_fp4_block_scale_llama4_init, _moe_fp4_block_scale_init
)
_moe_fp4_block_scale_renormalize_naive_init = _bind_init_dependency(
    _moe_fp4_block_scale_renormalize_naive_init, _moe_fp4_block_scale_init
)
_moe_fp4_block_scale_topk_init = _bind_init_dependency(
    _moe_fp4_block_scale_topk_init, _moe_fp4_block_scale_init
)


def _make_standard_fp4_moe_trace(name_prefix, description, reference=None, init=None):
    """Factory for FP4 MoE templates that share the standard (non-DS) axis set."""
    return TraceTemplate(
        op_type="moe",
        name_prefix=name_prefix,
        description=description,
        axes=dict(_FP4_STANDARD_AXES),
        inputs=dict(_FP4_STANDARD_INPUTS),
        outputs=dict(_FP4_STANDARD_OUTPUTS),
        tags=_FP4_STANDARD_TAGS,
        reference=reference,
        init=init or _moe_fp4_block_scale_init,
    )


# RoutingMethodType.Default = 0 — Softmax → TopK
trtllm_fp4_block_scale_moe_default_routing_trace = _make_standard_fp4_moe_trace(
    name_prefix="moe_fp4_block_scale_default_routing",
    description="NvFP4 block-scale MoE with Default routing (Softmax → TopK).",
    reference=_trtllm_fp4_block_scale_moe_default_routing_reference,
)

# RoutingMethodType.Renormalize = 1 — TopK → Softmax
trtllm_fp4_block_scale_moe_renormalize_routing_trace = _make_standard_fp4_moe_trace(
    name_prefix="moe_fp4_block_scale_renormalize_routing",
    description="NvFP4 block-scale MoE with Renormalize routing (TopK → Softmax).",
    reference=_trtllm_fp4_block_scale_moe_renormalize_routing_reference,
    init=_moe_fp4_block_scale_renormalize_init,
)

# RoutingMethodType.DeepSeekV3 = 2 — Sigmoid → group selection → TopK
trtllm_fp4_block_scale_moe_ds_routing_trace = TraceTemplate(
    op_type="moe",
    name_prefix="moe_fp4_block_scale_ds_routing",
    description="NvFP4 block-scale MoE with DeepSeekV3 routing (Sigmoid → group selection → top_k).",
    axes={
        **_FP4_STANDARD_AXES,
        "n_group": Const(
            description="Number of expert groups for group routing.", abbrev="ng"
        ),
        "topk_group": Const(
            description="Number of groups selected in top-k routing.", abbrev="kg"
        ),
    },
    inputs={
        **_FP4_STANDARD_INPUTS,
    },
    outputs=dict(_FP4_STANDARD_OUTPUTS),
    tags=_FP4_STANDARD_TAGS,
    reference=_trtllm_fp4_block_scale_moe_ds_routing_reference,
    init=_moe_fp4_block_scale_ds_init,
)


def _fp4_shared_expert_inputs() -> dict[str, Tensor | Scalar]:
    """Key FP4 expert-major tensors on physical ``E + S`` rows."""
    inputs: dict[str, Tensor | Scalar] = {}
    for name, spec in _FP4_STANDARD_INPUTS.items():
        if isinstance(spec, Tensor):
            inputs[name] = Tensor(
                [
                    "num_weight_rows" if dim == "num_local_experts" else dim
                    for dim in spec.dim_names
                ],
                param=spec.param,
                tuple_idx=spec.tuple_idx,
                dtype=spec.dtype,
                dtype_from=spec.dtype_from,
                optional=spec.optional,
                description=spec.description,
            )
        else:
            inputs[name] = spec
    inputs["num_fused_shared_experts"] = Scalar(
        "int32",
        description=(
            "Number of shared experts fused into the launch. Their rows follow "
            "the routed experts and every token routes to them at weight 1.0."
        ),
    )
    return inputs


trtllm_fp4_block_scale_moe_ds_shared_experts_trace = TraceTemplate(
    op_type="moe",
    name_prefix="moe_fp4_block_scale_ds_shared_experts",
    description=(
        "NvFP4 block-scale MoE with DeepSeekV3 routing and fused shared experts."
    ),
    axes={
        "num_fused_shared_experts": Const(
            description="Number of fused shared experts (S), applied to every token.",
            abbrev="s",
        ),
        "num_weight_rows": Const(
            description="Physical expert-major rows: routed E + shared S.",
            abbrev="e",
        ),
        **{
            name: axis
            for name, axis in _FP4_STANDARD_AXES.items()
            if name != "num_local_experts"
        },
        "n_group": Const(
            description="Number of expert groups for group routing.", abbrev="ng"
        ),
        "topk_group": Const(
            description="Number of groups selected in top-k routing.", abbrev="kg"
        ),
    },
    inputs=_fp4_shared_expert_inputs(),
    outputs=dict(_FP4_STANDARD_OUTPUTS),
    tags=_FP4_STANDARD_TAGS,
    reference=_trtllm_fp4_block_scale_moe_ds_routing_reference,
    init=_moe_fp4_block_scale_ds_shared_experts_init,
)

# RoutingMethodType.Llama4 = 3 — Top1 → Sigmoid
trtllm_fp4_block_scale_moe_llama4_routing_trace = _make_standard_fp4_moe_trace(
    name_prefix="moe_fp4_block_scale_llama4_routing",
    description="NvFP4 block-scale MoE with Llama4 routing (Top1 → Sigmoid).",
    reference=_trtllm_fp4_block_scale_moe_llama4_routing_reference,
    init=_moe_fp4_block_scale_llama4_init,
)

# RoutingMethodType.RenormalizeNaive = 4 — Softmax → TopK → Renormalize
trtllm_fp4_block_scale_moe_renormalize_naive_routing_trace = _make_standard_fp4_moe_trace(
    name_prefix="moe_fp4_block_scale_renormalize_naive_routing",
    description="NvFP4 block-scale MoE with RenormalizeNaive routing (Softmax → TopK → Renormalize).",
    reference=_trtllm_fp4_block_scale_moe_renormalize_naive_routing_reference,
    init=_moe_fp4_block_scale_renormalize_naive_init,
)

# RoutingMethodType.TopK = 5 — plain TopK, uniform weights
trtllm_fp4_block_scale_moe_topk_routing_trace = _make_standard_fp4_moe_trace(
    name_prefix="moe_fp4_block_scale_topk_routing",
    description="NvFP4 block-scale MoE with TopK-only routing (no softmax, uniform weights).",
    reference=_trtllm_fp4_block_scale_moe_topk_routing_reference,
    init=_moe_fp4_block_scale_topk_init,
)

_FP4_MOE_TRACE_BY_ROUTING_TYPE = {
    0: trtllm_fp4_block_scale_moe_default_routing_trace,
    1: trtllm_fp4_block_scale_moe_renormalize_routing_trace,
    2: trtllm_fp4_block_scale_moe_ds_routing_trace,
    3: trtllm_fp4_block_scale_moe_llama4_routing_trace,
    4: trtllm_fp4_block_scale_moe_renormalize_naive_routing_trace,
    5: trtllm_fp4_block_scale_moe_topk_routing_trace,
    # 6 = Unspecified: no trace
}


def trtllm_fp4_block_scale_moe_trace_dispatch(**kwargs):
    """Return the FP4 TraceTemplate for the given ``routing_method_type``.

    Pass this as ``trace=trtllm_fp4_block_scale_moe_trace_dispatch`` to
    ``@flashinfer_api`` so the correct template is selected at call time::

        @flashinfer_api(trace=trtllm_fp4_block_scale_moe_trace_dispatch)
        def trtllm_fp4_block_scale_moe(..., routing_method_type: int = 0, ...):
            ...

    Returns ``None`` for ``RoutingMethodType.Unspecified`` (6).
    """
    routing_method_type = int(kwargs.get("routing_method_type", 0))
    if (
        routing_method_type == 2
        and int(kwargs.get("num_fused_shared_experts") or 0) > 0
    ):
        return trtllm_fp4_block_scale_moe_ds_shared_experts_trace
    return _FP4_MOE_TRACE_BY_ROUTING_TYPE.get(routing_method_type)


trtllm_fp4_block_scale_moe_trace_dispatch.templates = list(  # type: ignore[attr-defined]
    _FP4_MOE_TRACE_BY_ROUTING_TYPE.values()
) + [trtllm_fp4_block_scale_moe_ds_shared_experts_trace]


# ---------------------------------------------------------------------------
# Additional MoE variants (CUTLASS fused MoE, bf16, routed, per-tensor, mxint4)
# ---------------------------------------------------------------------------

_MOE_COMMON_AXES: dict[str, Var | Const] = {
    "seq_len": Var(description="Number of input tokens."),
    "num_experts": Const(abbrev="", description="Total number of experts."),
    "top_k": Const(abbrev="topk"),
    "num_local_experts": Const(abbrev="e", description="Number of local experts."),
    "hidden_size": Const(abbrev="h"),
    "intermediate_size": Const(abbrev="i"),
}

# ---------------------------------------------------------------------------
# References for the additional MoE variants (bf16 / per-tensor FP8 / routed /
# mxint4). Each reference assumes inputs are already in their declared dtypes.
# ---------------------------------------------------------------------------


def _moe_expert_param(value, expert_idx, default, device):
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        value = value.reshape(-1)
        if value.numel() == 1:
            return value[0].to(device=device, dtype=torch.float32)
        return value[expert_idx].to(device=device, dtype=torch.float32)
    return float(value)


def _step_decode_precomputed_routing(topk_ids):
    if isinstance(topk_ids, (tuple, list)):
        ids, weights = topk_ids
        return ids.to(torch.int64), weights.to(torch.float32)
    packed = topk_ids.to(torch.int32)
    ids = torch.bitwise_right_shift(packed, 16).to(torch.int64)
    weights = packed.to(torch.int16).view(torch.bfloat16).to(torch.float32)
    return ids, weights


@torch.no_grad()
def _moe_bf16_run_experts(
    hidden_states,
    gemm1_weights,
    gemm2_weights,
    weights,
    topk_idx,
    local_expert_offset,
    E_global,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    situ_beta=None,
    situ_linear_beta=None,
    clamped_relu2_limit=None,
    use_shuffled_weight=True,
):
    """Un-quantized (bf16) MoE expert computation."""
    # Keep enum values local so the serialized reference needs only PyTorch.
    swiglu, swiglu_step, geglu_tanh, relu2, clamped_relu2 = 3, 7, 8, 6, 12
    activation_type = int(activation_type)
    if situ_beta is None:
        if situ_linear_beta is not None:
            raise ValueError("situ_linear_beta requires situ_beta")
    else:
        if activation_type != swiglu:
            raise ValueError("SiTU parameters require ActivationType.Swiglu")

        # Scalar checks must also reject values that overflow or underflow in FP32.
        def positive_finite_fp32(value):
            """Match the runtime validator after FP32 conversion."""
            if not math.isfinite(value) or value <= 0:
                return False
            rounded = torch.tensor(value, dtype=torch.float32, device="cpu")
            return bool(torch.isfinite(rounded) & (rounded > 0))

        if not positive_finite_fp32(situ_beta):
            raise ValueError("situ_beta must be positive and finite in fp32")
        if situ_linear_beta is not None and not positive_finite_fp32(situ_linear_beta):
            raise ValueError(
                "situ_linear_beta must be positive and finite in fp32 when set"
            )
    if activation_type not in (swiglu, swiglu_step, geglu_tanh, relu2, clamped_relu2):
        raise ValueError(
            f"Unsupported activation_type {activation_type!r}; "
            "expected 3 (SwiGLU), 7 (SwiGLUStep), 8 (GeGLUTanh), "
            "6 (ReLU2), or 12 (ClampedRelu2)"
        )
    if activation_type == swiglu_step:
        gemm1_weights = gemm1_weights.transpose(1, 2).flatten(2)
        gemm2_weights = gemm2_weights.transpose(1, 2).flatten(2)
        if use_shuffled_weight:
            gemm1_weights = _trtllm_unshuffle_weight(gemm1_weights, gated=True)
            gemm2_weights = _trtllm_unshuffle_weight(gemm2_weights, gated=False)
    T, H = hidden_states.shape
    E_local, gemm1_out, _ = gemm1_weights.shape
    I = gemm1_out // 2
    device = hidden_states.device
    A = hidden_states.to(torch.float32)
    W1 = gemm1_weights.to(torch.float32)
    W2 = gemm2_weights.to(torch.float32)
    output = torch.zeros((T, H), dtype=torch.float32, device=device)
    local_start = int(local_expert_offset)
    for le in range(E_local):
        ge = local_start + le
        if ge < 0 or ge >= E_global:
            continue
        sel_mask = (topk_idx == ge).any(dim=1)
        if not sel_mask.any():
            continue
        token_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
        A_e = A.index_select(0, token_idx)
        G1 = A_e.matmul(W1[le].t())
        if activation_type == clamped_relu2:
            if clamped_relu2_limit is None:
                raise ValueError("ClampedRelu2 requires clamped_relu2_limit")
            limit = clamped_relu2_limit.to(device=device, dtype=torch.float32)
            act = torch.relu(limit * torch.tanh(G1 / limit)) ** 2
        elif activation_type == relu2:
            act = torch.relu(G1) ** 2
        else:
            X1, X2 = G1[:, :I], G1[:, I:]
            if situ_beta is not None:
                gate = situ_beta * torch.tanh(X2 / situ_beta) * torch.sigmoid(X2)
                up = X1
                if situ_linear_beta is not None:
                    up = situ_linear_beta * torch.tanh(up / situ_linear_beta)
                act = gate * up
            elif activation_type == geglu_tanh:
                act = torch.nn.functional.gelu(X2, approximate="tanh") * X1
            elif activation_type == swiglu_step:
                if gemm1_alpha is not None or gemm1_beta is not None:
                    raise ValueError("SwiGLUStep accepts gemm1_clamp_limit only")
                limit = _moe_expert_param(gemm1_clamp_limit, le, 7.0, X1.device)
                up = torch.clamp(X1, min=-limit, max=limit)
                gate = torch.clamp(torch.nn.functional.silu(X2), max=limit)
                act = gate * up
            else:
                limit = _moe_expert_param(
                    gemm1_clamp_limit, le, torch.finfo(torch.float32).max, X1.device
                )
                alpha = _moe_expert_param(gemm1_alpha, le, 1.0, X2.device)
                beta = _moe_expert_param(gemm1_beta, le, 0.0, X1.device)
                up = torch.clamp(X1, min=-limit, max=limit)
                gate = torch.clamp(X2, max=limit)
                act = gate * torch.sigmoid(alpha * gate) * (up + beta)
        expert_out = act.matmul(W2[le].t())
        w_tok = weights.index_select(0, token_idx)
        match = (topk_idx.index_select(0, token_idx) == ge).float()
        w_e = (w_tok * match).sum(dim=1)
        output.index_add_(0, token_idx, expert_out * w_e.unsqueeze(1))
    return output.to(torch.bfloat16)


@torch.no_grad()
def _default_routing_weights(routing_logits, routing_bias, top_k, scale):
    logits = routing_logits.to(torch.float32)
    if routing_bias is not None:
        logits = logits + routing_bias.to(torch.float32).reshape(-1)
    s = torch.softmax(logits, dim=-1)
    _, topk_idx = torch.topk(s, k=int(top_k), dim=1, largest=True, sorted=False)
    return s.gather(1, topk_idx) * float(scale or 1.0), topk_idx


@torch.no_grad()
def _cutlass_fused_moe_reference(
    input,
    token_selected_experts,
    token_final_scales,
    fc1_expert_weights,
    fc2_expert_weights,
    **_unused,
):
    """Reference for CUTLASS fused MoE with precomputed routing."""
    E_global = fc1_expert_weights.shape[0]
    return _moe_bf16_run_experts(
        input,
        fc1_expert_weights,
        fc2_expert_weights,
        token_final_scales,
        token_selected_experts.to(torch.int64),
        local_expert_offset=0,
        E_global=E_global,
    )


@torch.no_grad()
def _trtllm_bf16_moe_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    gemm1_weights,
    gemm2_weights,
    num_experts,
    top_k,
    local_expert_offset,
    routed_scaling_factor=None,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    **_unused,
):
    """Reference for TRT-LLM BF16 MoE (Default routing)."""
    w_topk, topk_idx = _default_routing_weights(
        routing_logits, routing_bias, top_k, routed_scaling_factor
    )
    return _moe_bf16_run_experts(
        hidden_states,
        gemm1_weights,
        gemm2_weights,
        w_topk,
        topk_idx,
        local_expert_offset,
        int(num_experts),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", True),
    )


@torch.no_grad()
def _trtllm_bf16_routed_moe_reference(
    topk_ids,
    hidden_states,
    gemm1_weights,
    gemm2_weights,
    num_experts,
    top_k,
    local_expert_offset,
    routed_scaling_factor=None,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    **_unused,
):
    """Reference for TRT-LLM BF16 MoE with precomputed topk_ids."""
    if int(activation_type) == 7:
        topk_idx, w_topk = _step_decode_precomputed_routing(topk_ids)
        return _moe_bf16_run_experts(
            hidden_states,
            gemm1_weights,
            gemm2_weights,
            w_topk,
            topk_idx,
            local_expert_offset,
            int(num_experts),
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
            activation_type=activation_type,
            use_shuffled_weight=_unused.get("use_shuffled_weight", True),
        )
    T = topk_ids.shape[0]
    scale = float(routed_scaling_factor or 1.0)
    # Uniform weight per selected expert (real routing scales not available).
    w_topk = torch.full(
        (T, int(top_k)),
        scale / float(top_k),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    return _moe_bf16_run_experts(
        hidden_states,
        gemm1_weights,
        gemm2_weights,
        w_topk,
        topk_ids.to(torch.int64),
        local_expert_offset,
        int(num_experts),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", True),
    )


@torch.no_grad()
def _trtllm_fp8_per_tensor_step_run_experts(
    hidden_states,
    gemm1_weights,
    output1_scales_scalar,
    output1_scales_gate_scalar,
    gemm2_weights,
    output2_scales_scalar,
    weights,
    topk_idx,
    local_expert_offset,
    num_experts,
    gemm1_clamp_limit=None,
):
    """StepFun epilogue with raw accumulator limits and calibrated FP8 scales."""

    activations = hidden_states.to(torch.float32)
    w1 = _trtllm_unshuffle_weight(gemm1_weights, gated=True)
    w2 = _trtllm_unshuffle_weight(gemm2_weights, gated=False)
    intermediate = w1.shape[1] // 2
    output = torch.zeros_like(activations)
    for local_idx in range(w1.shape[0]):
        global_idx = int(local_expert_offset) + local_idx
        if global_idx < 0 or global_idx >= int(num_experts):
            continue
        matches = topk_idx == global_idx
        token_idx = torch.nonzero(matches.any(dim=1), as_tuple=False).squeeze(1)
        if token_idx.numel() == 0:
            continue
        gemm1_out = activations.index_select(0, token_idx).matmul(w1[local_idx].t())
        raw_up, raw_gate = gemm1_out[:, :intermediate], gemm1_out[:, intermediate:]
        gate_scale = output1_scales_gate_scalar[local_idx].to(torch.float32)
        raw_limit = (
            7.0 / gate_scale
            if gemm1_clamp_limit is None
            else gemm1_clamp_limit[local_idx].to(torch.float32)
        )
        up = torch.clamp(raw_up, min=-raw_limit, max=raw_limit)
        gate = torch.clamp(
            torch.nn.functional.silu(raw_gate * gate_scale),
            max=raw_limit * gate_scale,
        )
        activated = up * output1_scales_scalar[local_idx].to(torch.float32) * gate
        expert_out = activated.matmul(w2[local_idx].t())
        expert_out = expert_out * output2_scales_scalar[local_idx].to(torch.float32)
        selected_weights = (weights * matches).sum(dim=1).index_select(0, token_idx)
        output.index_add_(0, token_idx, expert_out * selected_weights.unsqueeze(1))
    return output.to(torch.bfloat16)


@torch.no_grad()
def _trtllm_fp8_per_tensor_scale_moe_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    gemm1_weights,
    output1_scales_scalar,
    output1_scales_gate_scalar,
    gemm2_weights,
    output2_scales_scalar,
    num_experts,
    top_k,
    local_expert_offset,
    routed_scaling_factor=None,
    activation_type=3,
    gemm1_clamp_limit=None,
    **_unused,
):
    """Reference for TRT-LLM FP8 per-tensor scale MoE. Dequantizes per-expert."""
    E_local = gemm1_weights.shape[0]
    w_topk, topk_idx = _default_routing_weights(
        routing_logits, routing_bias, top_k, routed_scaling_factor
    )
    if int(activation_type) == 7:
        return _trtllm_fp8_per_tensor_step_run_experts(
            hidden_states,
            gemm1_weights,
            output1_scales_scalar,
            output1_scales_gate_scalar,
            gemm2_weights,
            output2_scales_scalar,
            w_topk,
            topk_idx,
            local_expert_offset,
            num_experts,
            gemm1_clamp_limit,
        )
    # Per-expert dequant: each expert has its own scalar scale for FC1 gate,
    # FC1 up, and FC2. Scale broadcasts over the non-expert dims.
    W1 = gemm1_weights.to(torch.float32)
    W2 = gemm2_weights.to(torch.float32)
    s1 = output1_scales_scalar.to(torch.float32).view(E_local, 1, 1)
    s1g = output1_scales_gate_scalar.to(torch.float32).view(E_local, 1, 1)
    s2 = output2_scales_scalar.to(torch.float32).view(E_local, 1, 1)
    I = W1.shape[1] // 2
    # W1 is [E, 2I, H]: first half is gate, second half is up — apply scales.
    W1 = torch.cat([W1[:, :I] * s1g, W1[:, I:] * s1], dim=1)
    W2 = W2 * s2
    return _moe_bf16_run_experts(
        hidden_states.to(torch.float32),
        W1,
        W2,
        w_topk,
        topk_idx,
        local_expert_offset,
        int(num_experts),
    )


@torch.no_grad()
def _trtllm_fp8_per_tensor_scale_routed_moe_reference(
    topk_ids,
    hidden_states,
    gemm1_weights,
    output1_scales_scalar,
    output1_scales_gate_scalar,
    gemm2_weights,
    output2_scales_scalar,
    num_experts,
    local_expert_offset,
    activation_type=3,
    gemm1_clamp_limit=None,
    **_unused,
):
    """Reference for routed TRT-LLM FP8 per-tensor scale MoE."""
    packed_topk = topk_ids.to(torch.int32)
    topk_idx = torch.bitwise_right_shift(packed_topk, 16).to(torch.int64)
    topk_weights = packed_topk.to(torch.int16).view(torch.bfloat16).to(torch.float32)
    if int(activation_type) == 7:
        return _trtllm_fp8_per_tensor_step_run_experts(
            hidden_states,
            gemm1_weights,
            output1_scales_scalar,
            output1_scales_gate_scalar,
            gemm2_weights,
            output2_scales_scalar,
            topk_weights,
            topk_idx,
            local_expert_offset,
            num_experts,
            gemm1_clamp_limit,
        )

    T, H = hidden_states.shape
    E_local = gemm1_weights.shape[0]
    W1 = gemm1_weights.to(torch.float32)
    W2 = gemm2_weights.to(torch.float32)
    s1 = output1_scales_scalar.to(torch.float32).view(E_local, 1, 1)
    s1g = output1_scales_gate_scalar.to(torch.float32).view(E_local, 1, 1)
    s2 = output2_scales_scalar.to(torch.float32).view(E_local, 1, 1)
    I = W1.shape[1] // 2
    W1 = torch.cat([W1[:, :I] * s1g, W1[:, I:] * s1], dim=1)
    W2 = W2 * s2

    activations = hidden_states.to(torch.float32)
    output = torch.zeros((T, H), dtype=torch.float32, device=hidden_states.device)
    local_start = int(local_expert_offset)
    for local_idx in range(E_local):
        global_idx = local_start + local_idx
        if global_idx < 0 or global_idx >= int(num_experts):
            continue
        token_mask = (topk_idx == global_idx).any(dim=1)
        if not token_mask.any():
            continue
        token_idx = torch.nonzero(token_mask, as_tuple=False).squeeze(1)
        gemm1_out = activations.index_select(0, token_idx).matmul(W1[local_idx].t())
        gate, up = gemm1_out[:, :I], gemm1_out[:, I:]
        expert_out = (gate * torch.sigmoid(gate) * up).matmul(W2[local_idx].t())
        matches = (topk_idx.index_select(0, token_idx) == global_idx).to(torch.float32)
        weights = (topk_weights.index_select(0, token_idx) * matches).sum(dim=1)
        output.index_add_(0, token_idx, expert_out * weights.unsqueeze(1))
    return output.to(torch.bfloat16)


cast(Any, _trtllm_bf16_moe_reference)._trace_reference_dependencies = (
    _trtllm_unshuffle_weight,
    _moe_expert_param,
    _moe_bf16_run_experts,
    _default_routing_weights,
)
cast(Any, _trtllm_bf16_routed_moe_reference)._trace_reference_dependencies = (
    _trtllm_unshuffle_weight,
    _moe_expert_param,
    _moe_bf16_run_experts,
    _step_decode_precomputed_routing,
)
cast(Any, _trtllm_fp8_per_tensor_scale_moe_reference)._trace_reference_dependencies = (
    _trtllm_unshuffle_weight,
    _moe_expert_param,
    _moe_bf16_run_experts,
    _default_routing_weights,
    _trtllm_fp8_per_tensor_step_run_experts,
)
cast(
    Any, _trtllm_fp8_per_tensor_scale_routed_moe_reference
)._trace_reference_dependencies = (
    _trtllm_unshuffle_weight,
    _trtllm_fp8_per_tensor_step_run_experts,
)


@torch.no_grad()
def _trtllm_fp8_block_scale_routed_moe_reference(
    topk_ids,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    num_experts,
    top_k,
    local_expert_offset,
    routed_scaling_factor=None,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    activation_type=3,
    fp8_quantization_type=1,
    **_unused,
):
    """Reference for TRT-LLM FP8 block-scale routed MoE (precomputed topk_ids).

    Reuses ``_fp8_moe_run_experts`` for the dequant + SwiGLU path, and builds
    a uniform per-token weight tensor (real routing scales are not available
    from topk_ids alone).
    """
    topk_idx = topk_ids
    if int(activation_type) == 7:
        topk_idx, w_topk = _step_decode_precomputed_routing(topk_ids)
    T = topk_idx.shape[0]
    TOP_K = int(top_k)
    scale = float(routed_scaling_factor or 1.0)
    if int(activation_type) != 7:
        w_topk = torch.full(
            (T, TOP_K),
            scale / TOP_K,
            dtype=torch.float32,
            device=hidden_states.device,
        )
    return _fp8_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        w_topk,
        topk_idx.to(torch.int64),
        local_expert_offset,
        int(num_experts),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation_type=activation_type,
        fp8_quantization_type=fp8_quantization_type,
        use_shuffled_weight=_unused.get("use_shuffled_weight", False),
    )


@torch.no_grad()
def _trtllm_fp4_block_scale_routed_moe_reference(
    topk_ids,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm1_bias,
    gemm2_weights,
    gemm2_weights_scale,
    gemm2_bias,
    num_experts,
    top_k,
    local_expert_offset,
    routed_scaling_factor=None,
    activation_type=3,
    gemm1_alpha=None,
    gemm1_beta=None,
    gemm1_clamp_limit=None,
    **activation_kwargs,
):
    """Reference for TRT-LLM FP4 block-scale routed MoE (precomputed topk_ids)."""
    topk_idx = topk_ids
    if int(activation_type) == 7:
        topk_idx, w_topk = _step_decode_precomputed_routing(topk_ids)
    T = topk_idx.shape[0]
    TOP_K = int(top_k)
    scale = float(routed_scaling_factor or 1.0)
    if int(activation_type) != 7:
        w_topk = torch.full(
            (T, TOP_K),
            scale / TOP_K,
            dtype=torch.float32,
            device=hidden_states.device,
        )
    return _fp4_moe_run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        gemm1_bias,
        gemm2_bias,
        w_topk,
        topk_idx.to(torch.int64),
        local_expert_offset,
        int(num_experts),
        activation_type=activation_type,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        **activation_kwargs,
    )


@torch.no_grad()
def _trtllm_mxint4_block_scale_moe_reference(
    routing_logits,
    routing_bias,
    hidden_states,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    num_experts,
    top_k,
    local_expert_offset,
    routed_scaling_factor=None,
    **_unused,
):
    """Reference for TRT-LLM MxInt4 block-scale MoE.

    Weights are int4 packed as uint8 with bf16 per-32 block scales. Hidden
    states are bf16 (no activation quantization).
    """

    # Unpack int4: low nibble is first element, values are 4-bit signed (-8..7).
    def _unpack_int4(packed):
        lo = (packed & 0x0F).to(torch.int64)
        hi = ((packed >> 4) & 0x0F).to(torch.int64)
        # Sign-extend from 4-bit.
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = torch.where(hi >= 8, hi - 16, hi)
        stacked = torch.stack([lo, hi], dim=-1)
        return stacked.reshape(*packed.shape[:-1], packed.shape[-1] * 2).to(
            torch.float32
        )

    W1 = _unpack_int4(gemm1_weights)  # [E, 2I, H]
    W2 = _unpack_int4(gemm2_weights)  # [E, H, I]
    # Scales are bf16, broadcast per-32 along last axis.
    s1 = gemm1_weights_scale.to(torch.float32)
    s2 = gemm2_weights_scale.to(torch.float32)
    block1 = W1.shape[-1] // s1.shape[-1]
    block2 = W2.shape[-1] // s2.shape[-1]
    W1 = W1 * s1.repeat_interleave(block1, dim=-1)
    W2 = W2 * s2.repeat_interleave(block2, dim=-1)

    w_topk, topk_idx = _default_routing_weights(
        routing_logits, routing_bias, top_k, routed_scaling_factor
    )
    return _moe_bf16_run_experts(
        hidden_states,
        W1,
        W2,
        w_topk,
        topk_idx,
        local_expert_offset,
        int(num_experts),
    )


# CUTLASS fused MoE: precomputed token_selected_experts + token_final_scales
cutlass_fused_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="cutlass_fused_moe",
    description="CUTLASS fused MoE. Accepts precomputed per-token expert selections.",
    axes={
        "seq_len": Var(description="Number of input tokens."),
        "num_local_experts": Const(abbrev="e"),
        "hidden_size": Const(abbrev="h"),
        "intermediate_size": Const(abbrev="i"),
        "top_k": Const(abbrev="topk"),
        "nvfp4_4over6": _nvfp4_4over6_axis(),
    },
    inputs={
        "input": Tensor(
            ["seq_len", "hidden_size"],
            description="Input hidden states (bf16/fp8/fp4 depending on quant config).",
        ),
        "token_selected_experts": Tensor(
            ["seq_len", "top_k"],
            dtype="int32",
            description="Precomputed top-k expert ids per token.",
        ),
        "token_final_scales": Tensor(
            ["seq_len", "top_k"],
            dtype="float32",
            description="Precomputed per-token expert scales.",
        ),
        "fc1_expert_weights": Tensor(
            ["num_local_experts", "gemm1_out_size", "hidden_size"],
            description="FC1 weights per expert.",
        ),
        "fc2_expert_weights": Tensor(
            ["num_local_experts", "hidden_size", "intermediate_size"],
            description="FC2 weights per expert.",
        ),
    },
    outputs={
        "output": Tensor(["seq_len", "hidden_size"], dtype="bfloat16"),
    },
    tags=["status:verified", "backend:cutlass"],
    reference=_cutlass_fused_moe_reference,
)
cutlass_fused_moe_trace.axes["gemm1_out_size"] = Const(
    abbrev="", description="FC1 output size (typically 2 * intermediate_size)."
)


# ---------------------------------------------------------------------------
# mono_moe (monomoe) — single-kernel block-FP8 top-K MoE, Qwen3.5-35B shape
# ---------------------------------------------------------------------------
# Fixed-shape Hopper (SM90a) MonoMoe kernel: routing is FUSED in-kernel from
# router_logits, so unlike cutlass_fused_moe this template takes the logits
# (not precomputed selections).  Weights are block-FP8 (128x128):
#   activations_in     : [seq_len, hidden_size]                 bf16
#   router_logits      : [seq_len, num_experts]                 bf16
#   expert_weights_up  : [num_experts, gemm1_out_size, hidden_size]   fp8 (gate||up)
#   expert_scales_up   : [num_experts, num_gemm1_out_blocks, num_hidden_blocks] fp32
#   expert_weights_down: [num_experts, hidden_size, intermediate_size]    fp8
#   expert_scales_down : [num_experts, num_hidden_blocks, num_intermediate_blocks] fp32


@torch.no_grad()
def _mono_moe_reference(
    activations_in,
    router_logits,
    expert_weights_up,
    expert_scales_up,
    expert_weights_down,
    expert_scales_down,
    top_k,
    scoring_func="softmax",
    renormalize=True,
    **_unused,
):
    """Reference for mono_moe: in-kernel softmax/sigmoid routing + block-FP8 SwiGLU.

    Mirrors the monomoe math: score router_logits (softmax or sigmoid),
    take top-k, optionally renormalize the selected weights to sum to 1,
    then run the shared block-FP8 dequant + SwiGLU + GEMM helper.  The
    up-projection weights use the [gate || up] half ordering (monomoe's
    convention), which `_fp8_moe_run_experts` already assumes (X1=gate,
    X2=up with silu on X2).
    """
    E_global = router_logits.shape[1]
    TOP_K = int(top_k)
    logits = router_logits.to(torch.float32)
    if scoring_func == "sigmoid":
        scores = torch.sigmoid(logits)
    else:
        scores = torch.softmax(logits, dim=-1)
    topk_vals, topk_idx = torch.topk(scores, k=TOP_K, dim=1, largest=True, sorted=False)
    if renormalize:
        weights = topk_vals / (topk_vals.sum(dim=1, keepdim=True) + 1e-20)
    else:
        weights = topk_vals
    # hidden_states_scale: the helper expects [H/128, T] (block-wise act
    # scale).  monomoe quantizes activations internally, so for the
    # reference we treat the bf16 input as already-dequantized by passing a
    # unit scale of the right shape and an fp8 round-trip of the input.
    T, H = activations_in.shape
    BLOCK = 128
    hs_fp8, hs_scale_TxNb = fp8_block_quant_1d(
        activations_in.to(torch.bfloat16), block=BLOCK
    )
    hs_scale = hs_scale_TxNb.transpose(0, 1).contiguous()  # [H/128, T]
    return _fp8_moe_run_experts(
        hs_fp8,
        hs_scale,
        expert_weights_up,
        expert_scales_up,
        expert_weights_down,
        expert_scales_down,
        weights,
        topk_idx,
        local_expert_offset=0,
        E_global=E_global,
    )


def _mono_moe_init(
    *,
    seq_len: int,
    num_experts: int = 256,
    top_k: int = 8,
    hidden_size: int = 2048,
    intermediate_size: int = 512,
    gemm1_out_size: int = 0,  # derived: 2 * intermediate_size
    num_hidden_blocks: int = 0,  # derived: hidden_size / 128
    num_intermediate_blocks: int = 0,  # derived: intermediate_size / 128
    num_gemm1_out_blocks: int = 0,  # derived: gemm1_out_size / 128
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``mono_moe`` (fixed Qwen3.5-35B block-FP8 shape).

    The monomoe kernel is hard-specialized to E=256, N=512, K=2048, BS<=8,
    so the defaults match that shape (``seq_len`` is the only Var, capped at
    8 by the kernel).  Weights are block-FP8 (128×128) quantized via the
    shared ``fp8_block_quant_2d`` helper; activations / router_logits are
    bf16 (the kernel quantizes activations internally).
    """
    del gemm1_out_size, num_hidden_blocks, num_intermediate_blocks
    del num_gemm1_out_blocks
    torch.manual_seed(seed)
    BLOCK = 128
    activations_in = torch.randn(
        seq_len, hidden_size, dtype=torch.bfloat16, device=device
    )
    router_logits = torch.randn(
        seq_len, num_experts, dtype=torch.bfloat16, device=device
    )
    w13_bf16 = 0.1 * torch.randn(
        num_experts,
        2 * intermediate_size,
        hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w2_bf16 = 0.1 * torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w13, w13s = fp8_block_quant_2d(w13_bf16, block=BLOCK)
    w2, w2s = fp8_block_quant_2d(w2_bf16, block=BLOCK)
    return {
        "activations_in": activations_in,
        "router_logits": router_logits,
        "expert_weights_up": w13,
        "expert_scales_up": w13s,
        "expert_weights_down": w2,
        "expert_scales_down": w2s,
        "top_k": int(top_k),
        "scoring_func": "softmax",
        "renormalize": True,
    }


mono_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="mono_moe",
    description=(
        "Single-kernel (monomoe) block-FP8 top-K MoE for the Qwen3.5-35B shape "
        "on Hopper (SM90a). Routing (softmax/sigmoid top-K + renormalize) is "
        "fused in-kernel from router_logits; weights are block-FP8 (128x128)."
    ),
    axes={
        "seq_len": Var(description="Sequence length (number of tokens, <= 8)."),
        "num_experts": Const(description="Total number of experts.", abbrev=""),
        "top_k": Const(
            description="Number of experts to route to per token.", abbrev="topk"
        ),
        "hidden_size": Const(description="Hidden dimension size (K).", abbrev="h"),
        "intermediate_size": Const(
            description="MoE intermediate layer size (N).", abbrev="i"
        ),
        "gemm1_out_size": Const(
            description="Up-projection output rows (2 * intermediate_size, gate||up).",
            abbrev="",
        ),
        "num_hidden_blocks": Const(
            description="Quantized blocks along hidden_size (block_size=128).",
            abbrev="",
        ),
        "num_intermediate_blocks": Const(
            description="Quantized blocks along intermediate_size (block_size=128).",
            abbrev="",
        ),
        "num_gemm1_out_blocks": Const(
            description="Quantized blocks along gemm1_out_size (block_size=128).",
            abbrev="",
        ),
    },
    inputs={
        "activations_in": Tensor(
            ["seq_len", "hidden_size"],
            dtype="bfloat16",
            description="Input activations (bf16; quantized to FP8 in-kernel).",
        ),
        "router_logits": Tensor(
            ["seq_len", "num_experts"],
            dtype="bfloat16",
            description="Router logits for in-kernel expert selection.",
        ),
        "expert_weights_up": Tensor(
            ["num_experts", "gemm1_out_size", "hidden_size"],
            description="Up/gate projection weights (FP8, [gate || up] rows).",
        ),
        "expert_scales_up": Tensor(
            ["num_experts", "num_gemm1_out_blocks", "num_hidden_blocks"],
            dtype="float32",
            description="Block-wise (128x128) FP8 scales for up/gate weights.",
        ),
        "expert_weights_down": Tensor(
            ["num_experts", "hidden_size", "intermediate_size"],
            description="Down projection weights (FP8, raw row-major).",
        ),
        "expert_scales_down": Tensor(
            ["num_experts", "num_hidden_blocks", "num_intermediate_blocks"],
            dtype="float32",
            description="Block-wise (128x128) FP8 scales for down weights.",
        ),
        "top_k": Scalar(
            "int32",
            description="Number of experts to route to per token (1..8).",
        ),
    },
    outputs={
        "output": Tensor(
            ["seq_len", "hidden_size"],
            dtype="bfloat16",
            description="Final MoE output tensor (also the return value).",
        ),
    },
    tags=["status:verified", "quantization:float8_e4m3fn", "arch:sm90a"],
    reference=_mono_moe_reference,
    init=_mono_moe_init,
)


# Shared factory for the remaining trtllm_* variants
_TRTLLM_MOE_COMMON_INPUTS: dict[str, Tensor | Scalar] = {
    "routing_logits": Tensor(
        ["seq_len", "num_experts"], description="Routing logits for expert selection."
    ),
    "routing_bias": Tensor(
        ["num_experts"], optional=True, description="Optional routing bias."
    ),
    "hidden_states": Tensor(
        ["seq_len", "hidden_size"],
        description="Input hidden states (dtype depends on variant).",
    ),
    "gemm1_weights": Tensor(
        ["num_local_experts", "gemm1_out_size", "hidden_size"],
        description="FC1 weights (gate+up).",
    ),
    "gemm2_weights": Tensor(
        ["num_local_experts", "hidden_size", "intermediate_size"],
        description="FC2 weights (down).",
    ),
    "top_k": Scalar("int32", description="Number of experts to route per token."),
    "n_group": Scalar(
        "int32", optional=True, description="Expert groups (DeepSeek-V3)."
    ),
    "topk_group": Scalar(
        "int32", optional=True, description="Groups to keep (DeepSeek-V3)."
    ),
    "local_expert_offset": Scalar(
        "int32", description="Offset of local experts in global expert space."
    ),
    "routed_scaling_factor": Scalar(
        "float32", optional=True, description="Scaling factor for routing weights."
    ),
    "routing_method_type": Scalar(
        "int32",
        optional=True,
        description="0=Default, 1=Renormalize, 2=DeepSeekV3, 3=Llama4, 4=RenormalizeNaive, 5=TopK.",
    ),
}

_TRTLLM_MOE_COMMON_AXES: dict[str, Var | Const] = {
    **_MOE_COMMON_AXES,
    "gemm1_out_size": Const(abbrev="", description="2 * intermediate_size."),
}

_TRTLLM_MOE_COMMON_OUTPUTS: dict[str, Tensor | Scalar] = {
    "output": Tensor(
        ["seq_len", "hidden_size"], dtype="bfloat16", description="MoE output."
    ),
}

_TRTLLM_BF16_SWIGLU_OA_INPUTS: dict[str, Tensor | Scalar] = {
    "activation_type": Scalar(
        "int32", optional=True, description="3=SwiGLU, 7=SwiGLUStep, 6=ReLU2."
    ),
    "gemm1_alpha": Tensor(
        ["num_local_experts"],
        dtype="float32",
        optional=True,
        description="Optional per-expert SwiGLU OA alpha.",
    ),
    "gemm1_beta": Tensor(
        ["num_local_experts"],
        dtype="float32",
        optional=True,
        description="Optional per-expert SwiGLU OA beta.",
    ),
    "gemm1_clamp_limit": Tensor(
        ["num_local_experts"],
        dtype="float32",
        optional=True,
        description="Optional per-expert SwiGLU OA or SwiGLUStep clamp limit.",
    ),
}

# BF16 MoE (no quantization)
trtllm_bf16_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="trtllm_bf16_moe",
    description="TRT-LLM BF16 MoE (no quantization).",
    axes=dict(_TRTLLM_MOE_COMMON_AXES),
    inputs={**_TRTLLM_MOE_COMMON_INPUTS, **_TRTLLM_BF16_SWIGLU_OA_INPUTS},
    outputs=dict(_TRTLLM_MOE_COMMON_OUTPUTS),
    tags=["status:verified", "backend:trtllm"],
    reference=_trtllm_bf16_moe_reference,
)

# BF16 routed MoE (accepts precomputed topk_ids instead of routing_logits)
# num_experts / intermediate_size become Var in routed variants because they
# are passed as scalar kwargs (no routing_logits tensor to resolve from).
_TRTLLM_MOE_ROUTED_AXES: dict[str, Var | Const] = {
    **_TRTLLM_MOE_COMMON_AXES,
    "num_experts": Var(description="Total number of experts (passed as kwarg)."),
    "intermediate_size": Var(
        description="MoE intermediate layer size (passed as kwarg)."
    ),
}
trtllm_bf16_routed_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="trtllm_bf16_routed_moe",
    description="TRT-LLM BF16 MoE with precomputed topk_ids.",
    axes=dict(_TRTLLM_MOE_ROUTED_AXES),
    inputs={
        "topk_ids": Tensor(
            ["seq_len", "top_k"],
            dtype="int32",
            description="Precomputed top-k expert ids per token.",
        ),
        "hidden_states": _TRTLLM_MOE_COMMON_INPUTS["hidden_states"],
        "gemm1_weights": _TRTLLM_MOE_COMMON_INPUTS["gemm1_weights"],
        "gemm2_weights": _TRTLLM_MOE_COMMON_INPUTS["gemm2_weights"],
        "num_experts": Scalar("int32", description="Total number of experts."),
        "top_k": _TRTLLM_MOE_COMMON_INPUTS["top_k"],
        "local_expert_offset": _TRTLLM_MOE_COMMON_INPUTS["local_expert_offset"],
        "routed_scaling_factor": _TRTLLM_MOE_COMMON_INPUTS["routed_scaling_factor"],
        **_TRTLLM_BF16_SWIGLU_OA_INPUTS,
    },
    outputs=dict(_TRTLLM_MOE_COMMON_OUTPUTS),
    tags=["status:verified", "backend:trtllm"],
    reference=_trtllm_bf16_routed_moe_reference,
)

# FP8 per-tensor scale MoE
trtllm_fp8_per_tensor_scale_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="trtllm_fp8_per_tensor_scale_moe",
    description="TRT-LLM FP8 MoE with per-tensor activation/weight scales.",
    axes=dict(_TRTLLM_MOE_COMMON_AXES),
    inputs={
        **_TRTLLM_MOE_COMMON_INPUTS,
        "gemm1_clamp_limit": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Per-expert raw FC1 accumulator limits for SwiGLUStep.",
        ),
        "activation_type": Scalar(
            "int32", optional=True, description="3=SwiGLU, 7=SwiGLUStep, 6=ReLU2."
        ),
        "output1_scales_scalar": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC1 output scale.",
        ),
        "output1_scales_gate_scalar": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC1 gate scale.",
        ),
        "output2_scales_scalar": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC2 output scale.",
        ),
    },
    outputs=dict(_TRTLLM_MOE_COMMON_OUTPUTS),
    tags=["status:verified", "backend:trtllm", "quantization:float8_e4m3fn"],
    reference=_trtllm_fp8_per_tensor_scale_moe_reference,
)


# FP8 per-tensor scale routed (packed precomputed topk_ids and weights)
trtllm_fp8_per_tensor_scale_routed_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="trtllm_fp8_per_tensor_scale_routed_moe",
    description="TRT-LLM FP8 per-tensor scale MoE with packed precomputed routing.",
    axes=dict(_TRTLLM_MOE_ROUTED_AXES),
    inputs={
        "gemm1_clamp_limit": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Per-expert raw FC1 accumulator limits for SwiGLUStep.",
        ),
        "activation_type": Scalar(
            "int32", optional=True, description="3=SwiGLU, 7=SwiGLUStep, 6=ReLU2."
        ),
        "topk_ids": Tensor(
            ["seq_len", "top_k"],
            dtype="int32",
            description="Packed BF16 routing weight and global expert id.",
        ),
        "routing_bias": Tensor(
            ["num_experts"], optional=True, description="Optional routing bias."
        ),
        "hidden_states": Tensor(
            ["seq_len", "hidden_size"], description="FP8-quantized hidden states."
        ),
        "gemm1_weights": Tensor(
            ["num_local_experts", "gemm1_out_size", "hidden_size"],
            description="FC1 FP8 weights.",
        ),
        "output1_scales_scalar": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC1 output scale.",
        ),
        "output1_scales_gate_scalar": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC1 gate scale.",
        ),
        "gemm2_weights": Tensor(
            ["num_local_experts", "hidden_size", "intermediate_size"],
            description="FC2 FP8 weights.",
        ),
        "output2_scales_scalar": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC2 output scale.",
        ),
        "num_experts": Scalar("int32", description="Total number of experts."),
        "top_k": Scalar("int32", description="Number of experts routed per token."),
        "local_expert_offset": Scalar(
            "int32", description="Offset of local experts in global expert space."
        ),
        "routed_scaling_factor": Scalar(
            "float32", optional=True, description="Scaling factor for routing weights."
        ),
    },
    outputs=dict(_TRTLLM_MOE_COMMON_OUTPUTS),
    tags=["status:verified", "backend:trtllm", "quantization:float8_e4m3fn"],
    reference=_trtllm_fp8_per_tensor_scale_routed_moe_reference,
)


# FP8 block-scale routed (precomputed topk_ids)
trtllm_fp8_block_scale_routed_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="trtllm_fp8_block_scale_routed_moe",
    description="TRT-LLM FP8 block-scale MoE with precomputed topk_ids.",
    axes={
        **_TRTLLM_MOE_ROUTED_AXES,
        "num_hidden_blocks": Const(abbrev=""),
        "num_intermediate_blocks": Const(abbrev=""),
        "num_gemm1_out_blocks": Const(abbrev=""),
    },
    inputs={
        "topk_ids": Tensor(
            ["seq_len", "top_k"], dtype="int32", description="Precomputed top-k."
        ),
        "routing_bias": Tensor(
            ["num_experts"], optional=True, description="Optional routing bias."
        ),
        "hidden_states": Tensor(
            ["seq_len", "hidden_size"],
            description="FP8-quantized hidden states.",
        ),
        "hidden_states_scale": Tensor(
            ["num_hidden_blocks", "seq_len"],
            description="Block-wise hidden_states scale.",
        ),
        "gemm1_weights": Tensor(
            ["num_local_experts", "gemm1_out_size", "hidden_size"],
            description="FC1 FP8 weights.",
        ),
        "gemm1_weights_scale": Tensor(
            ["num_local_experts", "num_gemm1_out_blocks", "num_hidden_blocks"],
            description="FC1 block-wise scale.",
        ),
        "gemm1_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA alpha.",
        ),
        "gemm1_beta": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA beta.",
        ),
        "gemm1_clamp_limit": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Optional MxFp8/DeepSeekFp8-only per-expert SwiGLU OA clamp limit.",
        ),
        "gemm2_weights": Tensor(
            ["num_local_experts", "hidden_size", "intermediate_size"],
            description="FC2 FP8 weights.",
        ),
        "gemm2_weights_scale": Tensor(
            ["num_local_experts", "num_hidden_blocks", "num_intermediate_blocks"],
            description="FC2 block-wise scale.",
        ),
        "num_experts": Scalar("int32", description="Total number of experts."),
        "top_k": Scalar("int32"),
        "local_expert_offset": Scalar("int32"),
        "routed_scaling_factor": Scalar("float32", optional=True),
    },
    outputs=dict(_TRTLLM_MOE_COMMON_OUTPUTS),
    tags=["status:verified", "backend:trtllm", "quantization:float8_e4m3fn"],
    reference=_trtllm_fp8_block_scale_routed_moe_reference,
)

# FP4 block-scale routed (precomputed topk_ids)
trtllm_fp4_block_scale_routed_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="trtllm_fp4_block_scale_routed_moe",
    description="TRT-LLM NvFP4 block-scale MoE with precomputed topk_ids.",
    axes={
        **_TRTLLM_MOE_ROUTED_AXES,
        "num_packed_hidden": Const(abbrev=""),
        # Var rather than Const because hidden_states_scale is optional and the
        # other tensors using this axis may have different shapes in routed mode.
        "num_fp4_hidden_blocks": Var(
            description="NvFP4 block count along hidden_size."
        ),
        "num_packed_intermediate": Const(abbrev=""),
        "num_fp4_intermediate_blocks": Const(abbrev=""),
        "activation_type": Const(
            description="Fused activation type; 10 selects SiTU.", abbrev="act"
        ),
        "nvfp4_4over6": _nvfp4_4over6_axis(),
    },
    inputs={
        "gemm1_bias": _FP4_STANDARD_INPUTS["gemm1_bias"],
        "gemm2_bias": _FP4_STANDARD_INPUTS["gemm2_bias"],
        "output1_scale_scalar": _FP4_STANDARD_INPUTS["output1_scale_scalar"],
        "output1_scale_gate_scalar": _FP4_STANDARD_INPUTS["output1_scale_gate_scalar"],
        "output2_scale_scalar": _FP4_STANDARD_INPUTS["output2_scale_scalar"],
        "per_token_scale": _FP4_STANDARD_INPUTS["per_token_scale"],
        "topk_ids": Tensor(
            ["seq_len", "top_k"], dtype="int32", description="Precomputed top-k."
        ),
        "routing_bias": Tensor(
            ["num_experts"], optional=True, description="Optional routing bias."
        ),
        "hidden_states": Tensor(
            ["seq_len", "num_packed_hidden"],
            description="NvFP4-packed hidden states.",
        ),
        "hidden_states_scale": Tensor(
            ["seq_len", "num_fp4_hidden_blocks"],
            optional=True,
            description="NvFP4 hidden_states scale.",
        ),
        "gemm1_weights": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_packed_hidden"],
            description="FC1 NvFP4 weights.",
        ),
        "gemm1_weights_scale": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_fp4_hidden_blocks"],
            description="FC1 NvFP4 scale.",
        ),
        "gemm1_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Per-expert SiTU alpha or SwiGLU alpha.",
        ),
        "gemm1_beta": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Per-expert SiTU beta or SwiGLU beta.",
        ),
        "gemm1_clamp_limit": Tensor(
            ["num_local_experts"],
            dtype="float32",
            optional=True,
            description="Per-expert gated-activation clamp limit.",
        ),
        "gemm2_weights": Tensor(
            ["num_local_experts", "hidden_size", "num_packed_intermediate"],
            description="FC2 NvFP4 weights.",
        ),
        "gemm2_weights_scale": Tensor(
            ["num_local_experts", "hidden_size", "num_fp4_intermediate_blocks"],
            description="FC2 NvFP4 scale.",
        ),
        "num_experts": Scalar("int32", description="Total number of experts."),
        "top_k": Scalar("int32"),
        "local_expert_offset": Scalar("int32"),
        "routed_scaling_factor": Scalar("float32", optional=True),
        "activation_type": Scalar(
            "int32", description="Fused activation type; 10 selects SiTU."
        ),
    },
    outputs=dict(_TRTLLM_MOE_COMMON_OUTPUTS),
    tags=["status:experimental", "backend:trtllm", "quantization:nvfp4"],
    reference=_trtllm_fp4_block_scale_routed_moe_reference,
)


# StepFun siblings preserve the existing activation's definition filenames.
def _make_step_moe_trace(
    base: TraceTemplate, *, mxfp8: bool = False, bf16: bool = False
) -> TraceTemplate:
    axes = dict(base.axes)
    axes["activation_type"] = Const(abbrev="act", value=7)
    inputs = dict(base.inputs)
    inputs["activation_type"] = Scalar("int32", description="7=SwiGLUStep.")
    if bf16:
        axes["num_hidden_blocks"] = Const(
            abbrev="", description="hidden_size / block_k."
        )
        axes["num_intermediate_blocks"] = Const(
            abbrev="", description="intermediate_size / block_k."
        )
        axes["block_k"] = Const(
            abbrev="", description="BF16 values per BlockMajorK block."
        )
        inputs["intermediate_size"] = Scalar("int32")
        inputs["gemm1_weights"] = Tensor(
            ["num_local_experts", "num_hidden_blocks", "gemm1_out_size", "block_k"],
            description="FC1 shuffled BlockMajorK weights.",
        )
        inputs["gemm2_weights"] = Tensor(
            ["num_local_experts", "num_intermediate_blocks", "hidden_size", "block_k"],
            description="FC2 shuffled BlockMajorK weights.",
        )
    if bf16 or mxfp8:
        inputs["use_shuffled_weight"] = Scalar("bool", optional=True)
    if mxfp8:
        rows = "num_weight_rows" if "num_weight_rows" in axes else "num_local_experts"
        axes.pop("num_gemm1_out_blocks", None)
        axes["num_hidden_blocks"] = Const(abbrev="", description="hidden_size / 32.")
        axes["num_intermediate_blocks"] = Const(
            abbrev="", description="intermediate_size / 32."
        )
        inputs["fp8_quantization_type"] = Scalar("int32", description="2=MxFp8.")
        inputs["hidden_states_scale"] = Tensor(
            ["seq_len", "num_hidden_blocks"],
            description="Linear UE8M0 activation scales over 32 values along K.",
        )
        inputs["gemm1_weights_scale"] = Tensor(
            [rows, "gemm1_out_size", "num_hidden_blocks"],
            description="UE8M0 FC1 weight scales over 32 values along K.",
        )
        inputs["gemm2_weights_scale"] = Tensor(
            [rows, "hidden_size", "num_intermediate_blocks"],
            description="UE8M0 FC2 weight scales over 32 values along K.",
        )
        inputs["gemm1_clamp_limit"] = Tensor(
            [rows],
            dtype="float32",
            optional=True,
            description="Per-expert physical StepFun limit; None uses 7.",
        )
    return TraceTemplate(
        op_type=base.op_type,
        axes=axes,
        inputs=inputs,
        outputs=dict(base.outputs),
        name_prefix=f"{base.name_prefix}_swiglu_step",
        reference=base.reference,
        check=base.check,
        constraints=list(base.constraints),
        tags=list(base.tags),
        description=f"{base.description} StepFun caps the gate after SiLU.",
    )


def _make_step_moe_trace_dispatch(base: TraceTemplate, step: TraceTemplate):
    def dispatch(**kwargs):
        return step if int(kwargs.get("activation_type", 3)) == 7 else base

    dispatch.templates = [base, step]  # type: ignore[attr-defined]
    return dispatch


trtllm_bf16_moe_step_trace = _make_step_moe_trace(trtllm_bf16_moe_trace, bf16=True)
trtllm_bf16_routed_moe_step_trace = _make_step_moe_trace(
    trtllm_bf16_routed_moe_trace, bf16=True
)
trtllm_fp8_per_tensor_scale_moe_step_trace = _make_step_moe_trace(
    trtllm_fp8_per_tensor_scale_moe_trace
)
trtllm_fp8_per_tensor_scale_routed_moe_step_trace = _make_step_moe_trace(
    trtllm_fp8_per_tensor_scale_routed_moe_trace
)

trtllm_bf16_moe_trace_dispatch = _make_step_moe_trace_dispatch(
    trtllm_bf16_moe_trace, trtllm_bf16_moe_step_trace
)
trtllm_bf16_routed_moe_trace_dispatch = _make_step_moe_trace_dispatch(
    trtllm_bf16_routed_moe_trace, trtllm_bf16_routed_moe_step_trace
)
trtllm_fp8_per_tensor_scale_moe_trace_dispatch = _make_step_moe_trace_dispatch(
    trtllm_fp8_per_tensor_scale_moe_trace, trtllm_fp8_per_tensor_scale_moe_step_trace
)
trtllm_fp8_per_tensor_scale_routed_moe_trace_dispatch = _make_step_moe_trace_dispatch(
    trtllm_fp8_per_tensor_scale_routed_moe_trace,
    trtllm_fp8_per_tensor_scale_routed_moe_step_trace,
)
trtllm_fp8_block_scale_routed_moe_step_trace = _make_step_moe_trace(
    trtllm_fp8_block_scale_routed_moe_trace, mxfp8=True
)
trtllm_fp8_block_scale_routed_moe_trace_dispatch = _make_step_moe_trace_dispatch(
    trtllm_fp8_block_scale_routed_moe_trace,
    trtllm_fp8_block_scale_routed_moe_step_trace,
)
_STEP_MXFP8_TRACE_BY_ROUTING_TYPE = {
    routing: _make_step_moe_trace(base, mxfp8=True)
    for routing, base in _MOE_TRACE_BY_ROUTING_TYPE.items()
}
trtllm_mxfp8_step_shared_experts_trace = _make_step_moe_trace(
    trtllm_fp8_block_scale_moe_ds_shared_experts_trace, mxfp8=True
)
trtllm_fp8_block_scale_moe_trace_dispatch.templates += [  # type: ignore[attr-defined]
    *_STEP_MXFP8_TRACE_BY_ROUTING_TYPE.values(),
    trtllm_mxfp8_step_shared_experts_trace,
]

for _fp8_reference in (
    _trtllm_fp8_block_scale_moe_ds_routing_reference,
    _trtllm_fp8_block_scale_moe_default_routing_reference,
    _trtllm_fp8_block_scale_moe_renormalize_routing_reference,
    _trtllm_fp8_block_scale_moe_llama4_routing_reference,
    _trtllm_fp8_block_scale_moe_renormalize_naive_routing_reference,
    _trtllm_fp8_block_scale_moe_topk_routing_reference,
):
    cast(Any, _fp8_reference)._trace_reference_dependencies = (
        _unswizzle_batched_sf_128x4,
        _trtllm_unshuffle_weight,
        _fp8_moe_run_experts,
    )
cast(
    Any, _trtllm_fp8_block_scale_routed_moe_reference
)._trace_reference_dependencies = (
    _step_decode_precomputed_routing,
    _unswizzle_batched_sf_128x4,
    _trtllm_unshuffle_weight,
    _fp8_moe_run_experts,
)
_FP4_REFERENCE_DEPENDENCIES = (
    _unswizzle_batched_sf_128x4,
    _trtllm_unshuffle_weight,
    _unpack_fp4_e2m1,
    _ue8m0_to_float32,
    _decode_block_scales,
    _dequantize_fp4_tensor,
    _dequantize_fp4_hidden_states,
    _fp4_moe_run_experts,
)
for _fp4_reference in (
    _trtllm_fp4_block_scale_moe_default_routing_reference,
    _trtllm_fp4_block_scale_moe_renormalize_routing_reference,
    _trtllm_fp4_block_scale_moe_ds_routing_reference,
    _trtllm_fp4_block_scale_moe_llama4_routing_reference,
    _trtllm_fp4_block_scale_moe_renormalize_naive_routing_reference,
    _trtllm_fp4_block_scale_moe_topk_routing_reference,
):
    cast(
        Any, _fp4_reference
    )._trace_reference_dependencies = _FP4_REFERENCE_DEPENDENCIES
cast(
    Any, _trtllm_fp4_block_scale_routed_moe_reference
)._trace_reference_dependencies = (
    *_FP4_REFERENCE_DEPENDENCIES,
    _step_decode_precomputed_routing,
)


# MxInt4 block-scale MoE
trtllm_mxint4_block_scale_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="trtllm_mxint4_block_scale_moe",
    description="TRT-LLM MxInt4 block-scale MoE.",
    axes={
        **_TRTLLM_MOE_COMMON_AXES,
        "intermediate_size": Var(description="MoE intermediate size (kwarg)."),
        "num_packed_hidden": Const(abbrev=""),
        "num_mxint4_hidden_blocks": Const(abbrev=""),
        "num_packed_intermediate": Const(abbrev=""),
        "num_mxint4_intermediate_blocks": Const(abbrev=""),
    },
    inputs={
        "routing_logits": Tensor(
            ["seq_len", "num_experts"], description="Routing logits."
        ),
        "routing_bias": Tensor(
            ["num_experts"], optional=True, description="Optional routing bias."
        ),
        "hidden_states": Tensor(
            ["seq_len", "hidden_size"],
            description="BF16/FP16 hidden states (quantized internally).",
        ),
        "gemm1_weights": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_packed_hidden"],
            description="FC1 MxInt4-packed weights.",
        ),
        "gemm1_weights_scale": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_mxint4_hidden_blocks"],
            description="FC1 MxInt4 scales.",
        ),
        "gemm2_weights": Tensor(
            ["num_local_experts", "hidden_size", "num_packed_intermediate"],
            description="FC2 MxInt4-packed weights.",
        ),
        "gemm2_weights_scale": Tensor(
            ["num_local_experts", "hidden_size", "num_mxint4_intermediate_blocks"],
            description="FC2 MxInt4 scales.",
        ),
        "top_k": Scalar("int32"),
        "n_group": Scalar("int32", optional=True),
        "topk_group": Scalar("int32", optional=True),
        "local_expert_offset": Scalar("int32"),
        "routed_scaling_factor": Scalar("float32", optional=True),
        "routing_method_type": Scalar("int32", optional=True),
    },
    outputs=dict(_TRTLLM_MOE_COMMON_OUTPUTS),
    tags=["status:experimental", "backend:trtllm", "quantization:mxint4"],
    reference=_trtllm_mxint4_block_scale_moe_reference,
)


# ---------------------------------------------------------------------------
# CuteDSL MoE variants (precomputed routing, block-scaled weights on SM100+)
# ---------------------------------------------------------------------------

cute_dsl_fused_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="cute_dsl_fused_moe",
    description=(
        "CuteDSL fused MoE on SM100, SM103, or SM107 (MX formats exclude SM107). "
        "Runs W4A4, W4A8, W4A16, or MXFP8 with precomputed top-k routing."
    ),
    axes={
        "num_tokens": Var(description="Total tokens across the batch."),
        "num_fc2_input_scales": Var(
            description="One shared FC2 input scale or one per local expert."
        ),
        "num_experts": Const(abbrev="", description="Total number of experts."),
        "top_k": Const(abbrev="topk"),
        "num_local_experts": Const(abbrev="e"),
        "hidden_size": Const(abbrev="h"),
        "intermediate_size": Var(description="MoE intermediate size (kwarg)."),
        "input_width": Var(
            description="hidden_size // 2 for W4A4; hidden_size for W4A8/W4A16/MXFP8."
        ),
        "num_packed_hidden": Var(
            description="hidden_size // 2 for FP4 weights; hidden_size for MXFP8."
        ),
        "num_packed_intermediate": Var(
            description="intermediate_size // 2 for FP4 weights; intermediate_size for MXFP8."
        ),
        "num_fp4_hidden_blocks": Var(
            description="Scale-factor count along hidden_size (x_sf)."
        ),
        "sf_atom_m": Const(abbrev="", value=32, description="MMA SF atom rows."),
        "sf_atom_m_inner": Const(
            abbrev="", value=4, description="MMA SF atom inner-row count."
        ),
        "sf_atom_k": Const(
            abbrev="", value=4, description="MMA SF atom inner-K count."
        ),
        "w1_sf_m_tiles": Var(description="ceil(gemm1_out_size / 128)."),
        "w1_sf_k_tiles": Var(
            description="ceil(hidden_size / 64) for NVFP4, / 128 for MX formats."
        ),
        "w2_sf_m_tiles": Var(description="ceil(hidden_size / 128)."),
        "w2_sf_k_tiles": Var(
            description="ceil(intermediate_size / 64) for NVFP4, / 128 for MX formats."
        ),
        "gemm1_out_size": Const(
            abbrev="",
            description=(
                "FC1 output rows: 2 * intermediate_size for gated SwiGLU, "
                "intermediate_size for non-gated ReLU^2."
            ),
        ),
        "nvfp4_4over6": _nvfp4_4over6_axis(),
    },
    inputs={
        "x": Tensor(
            ["num_tokens", "input_width"],
            description="Packed W4A4, E4M3 W4A8/MXFP8, or BF16 W4A16 input.",
        ),
        "x_sf": Tensor(
            ["num_tokens", "num_fp4_hidden_blocks"],
            optional=True,
            description=(
                "Linear activation scales for W4A4/W4A8/MXFP8; omitted for W4A16. "
                "W4A4 also accepts a trailing singleton dimension."
            ),
        ),
        "token_selected_experts": Tensor(
            ["num_tokens", "top_k"],
            dtype="int32",
            description="Precomputed top-k expert ids per token.",
        ),
        "token_final_scales": Tensor(
            ["num_tokens", "top_k"],
            dtype="float32",
            description="Precomputed per-token routing scales.",
        ),
        "w1_weight": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_packed_hidden"],
            description="Packed FP4 or homogeneous MXFP8 FC1 weights.",
        ),
        "w1_weight_sf": Tensor(
            [
                "sf_atom_m",
                "sf_atom_m_inner",
                "w1_sf_m_tiles",
                "sf_atom_k",
                "w1_sf_k_tiles",
                "num_local_experts",
            ],
            description=(
                "FC1 weight scales in the 6D MMA layout emitted by "
                "convert_sf_to_mma_layout."
            ),
        ),
        "w1_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC1 global scale.",
        ),
        "fc2_input_scale": Tensor(
            ["num_fc2_input_scales"],
            dtype="float32",
            optional=True,
            description=(
                "Global scale for W4A4 FC2 input quantization; omitted for "
                "W4A8/W4A16/MXFP8."
            ),
        ),
        "w2_weight": Tensor(
            ["num_local_experts", "hidden_size", "num_packed_intermediate"],
            description="Packed FP4 or homogeneous MXFP8 FC2 weights.",
        ),
        "w2_weight_sf": Tensor(
            [
                "sf_atom_m",
                "sf_atom_m_inner",
                "w2_sf_m_tiles",
                "sf_atom_k",
                "w2_sf_k_tiles",
                "num_local_experts",
            ],
            description=(
                "FC2 weight scales in the 6D MMA layout emitted by "
                "convert_sf_to_mma_layout."
            ),
        ),
        "w2_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC2 global scale.",
        ),
        "per_token_scale": Tensor(
            ["num_tokens"],
            dtype="float32",
            optional=True,
            description="Optional W4A4 per-token input row scale.",
        ),
        "swap_ab": Scalar(
            "bool",
            optional=True,
            description="Use the Blackwell activations-on-B kernel and weight layout.",
        ),
        "quant_mode": Scalar(
            "string",
            optional=True,
            description="Compute mode: 'w4a4', 'w4a8', 'w4a16', or 'mxfp8'.",
        ),
        "num_experts": Scalar("int32", description="Total number of experts."),
        "top_k": Scalar("int32", description="Number of experts per token."),
        "local_expert_offset": Scalar(
            "int32", optional=True, description="Offset of local experts."
        ),
        "activation_type": Scalar(
            "int32",
            optional=True,
            description=(
                "GEMM1 activation type: ActivationType.Swiglu for gated "
                "SwiGLU/OAI/SiTU, ActivationType.GegluTanh for "
                "tanh-approximate GeGLU, ActivationType.Relu2 for "
                "non-gated ReLU^2, or ActivationType.ClampedRelu2 for "
                "non-gated clamped ReLU^2. "
                "Determines gemm1_out_size."
            ),
        ),
        "swiglu_alpha": Scalar(
            "float32",
            optional=True,
            description="SwiGLU sigmoid multiplier.",
        ),
        "swiglu_beta": Scalar(
            "float32",
            optional=True,
            description="SwiGLU up-projection bias.",
        ),
        "swiglu_limit": Scalar(
            "float32",
            optional=True,
            description="SwiGLU clamp limit.",
        ),
        "situ_beta": Scalar(
            "float32",
            optional=True,
            description="SiTU gate tanh-clamp beta; enables SiTU when set.",
        ),
        "situ_linear_beta": Scalar(
            "float32",
            optional=True,
            description="Optional SiTU up-branch tanh-clamp beta.",
        ),
        "use_fused_finalize": Scalar(
            "bool",
            optional=True,
            description="Use BF16 atomic reduction; otherwise reduce expanded rows in FP32.",
        ),
        "routing_weights_before_fc2": Scalar(
            "bool",
            optional=True,
            description="Apply routing weights before GEMM2-input NVFP4 quantization.",
        ),
        "clamped_relu2_limit": Tensor(
            ["one"],
            dtype="float32",
            optional=True,
            description=(
                "ClampedRelu2 limit L, read at runtime; required with "
                "ActivationType.ClampedRelu2 only."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_size"],
            dtype="bfloat16",
            description="MoE output.",
        ),
    },
    tags=["status:experimental", "backend:cute-dsl", "quantization:block-scaled"],
)
cute_dsl_fused_moe_trace.axes["one"] = Var(
    description="Placeholder for shape [1] scalars."
)

_cute_dsl_wrapper_inputs = dict(cute_dsl_fused_moe_trace.inputs)
# num_experts / top_k live on the wrapper instance (set in __init__), not on run().
_cute_dsl_wrapper_inputs["num_experts"] = Scalar(
    "int32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["top_k"] = Scalar(
    "int32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["activation_type"] = Scalar(
    "int32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["swiglu_alpha"] = Scalar(
    "float32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["swiglu_beta"] = Scalar(
    "float32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["swiglu_limit"] = Scalar(
    "float32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["swap_ab"] = Scalar(
    "bool",
    optional=True,
    description="Kernel and weight layout set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["quant_mode"] = Scalar(
    "string",
    optional=True,
    description="Compute mode set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["situ_beta"] = Scalar(
    "float32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["situ_linear_beta"] = Scalar(
    "float32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["use_fused_finalize"] = Scalar(
    "bool",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["routing_weights_before_fc2"] = Scalar(
    "bool",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_cute_dsl_wrapper_inputs["clamped_relu2_limit"] = Tensor(
    ["one"],
    dtype="float32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)

_cute_dsl_wrapper_axes = dict(cute_dsl_fused_moe_trace.axes)
# num_experts / top_k are set at __init__ time — no tensor on run() has a
# num_experts dim, so the axis must be a Var here.
_cute_dsl_wrapper_axes["num_experts"] = Var(description="Total number of experts.")
_cute_dsl_wrapper_axes["top_k"] = Var(description="Experts per token.")

cute_dsl_moe_wrapper_run_trace = TraceTemplate(
    op_type="moe",
    name_prefix="cute_dsl_moe_wrapper",
    description=(
        "CuteDslMoEWrapper.run(): stateful version of cute_dsl_fused_moe "
        "(same schema; wrapper persists autotuning state across calls)."
    ),
    axes=_cute_dsl_wrapper_axes,
    inputs=_cute_dsl_wrapper_inputs,
    outputs=dict(cute_dsl_fused_moe_trace.outputs),
    tags=cute_dsl_fused_moe_trace.tags,
)


# ---------------------------------------------------------------------------
# Deprecated dtype-specific CuteDSL MoE (MXFP8 x MXFP4 / W4A8).
# Kept so the deprecated cute_dsl_fused_moe_mxfp8_mxfp4 entry points keep
# their own fi_trace() schema until they are removed at release.
# ---------------------------------------------------------------------------

cute_dsl_fused_moe_mxfp8_mxfp4_trace = TraceTemplate(
    op_type="moe",
    name_prefix="cute_dsl_fused_moe_mxfp8_mxfp4",
    description=(
        "CuteDSL MXFP8 activation x MXFP4 weight fused MoE (SM100/SM103). "
        "Takes precomputed top-k routing, E4M3 activations with linear block-32 "
        "E8M0 scales, and packed E2M1 weights with MMA-layout E8M0 scales."
    ),
    axes={
        "num_tokens": Var(description="Total tokens across the batch."),
        "num_experts": Const(abbrev="", description="Total number of experts."),
        "top_k": Const(abbrev="topk"),
        "num_local_experts": Const(abbrev="e"),
        "hidden_size": Const(abbrev="h"),
        "intermediate_size": Var(description="MoE intermediate size."),
        "num_packed_hidden": Var(description="hidden_size // 2 (MXFP4 packed)."),
        "num_packed_intermediate": Var(
            description="intermediate_size // 2 (MXFP4 packed)."
        ),
        "num_mx_hidden_blocks": Var(description="hidden_size // 32 activation scales."),
        "gemm1_out_size": Const(
            abbrev="",
            description=(
                "FC1 output rows: 2 * intermediate_size for gated SwiGLU, "
                "intermediate_size for non-gated ReLU^2."
            ),
        ),
        "w1_sf_dim0": Var(description="MMA scale-factor layout mode 0 (always 32)."),
        "w1_sf_dim1": Var(description="MMA scale-factor layout mode 1 (always 4)."),
        "w1_sf_dim2": Var(description="ceil(gemm1_out_size / 128)."),
        "w1_sf_dim3": Var(description="MMA scale-factor layout mode 3 (always 4)."),
        "w1_sf_dim4": Var(description="ceil(hidden_size / 128)."),
        "w2_sf_dim2": Var(description="ceil(hidden_size / 128)."),
        "w2_sf_dim4": Var(description="ceil(intermediate_size / 128)."),
    },
    inputs={
        "x": Tensor(
            ["num_tokens", "hidden_size"],
            dtype="float8_e4m3fn",
            description="MXFP8 activations.",
        ),
        "x_sf": Tensor(
            ["num_tokens", "num_mx_hidden_blocks"],
            dtype="uint8",
            description="Linear block-32 E8M0 activation scale bytes.",
        ),
        "token_selected_experts": Tensor(
            ["num_tokens", "top_k"],
            dtype="int32",
            description="Precomputed top-k expert ids per token.",
        ),
        "token_final_scales": Tensor(
            ["num_tokens", "top_k"],
            dtype="float32",
            description="Precomputed per-token routing scales.",
        ),
        "w1_weight": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_packed_hidden"],
            dtype="uint8",
            description="FC1 weights, two packed E2M1 values per byte.",
        ),
        "w1_weight_sf": Tensor(
            [
                "w1_sf_dim0",
                "w1_sf_dim1",
                "w1_sf_dim2",
                "w1_sf_dim3",
                "w1_sf_dim4",
                "num_local_experts",
            ],
            dtype="uint8",
            description="FC1 E8M0 scales in the block-32 MMA layout.",
        ),
        "w1_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC1 global scale.",
        ),
        "w2_weight": Tensor(
            ["num_local_experts", "hidden_size", "num_packed_intermediate"],
            dtype="uint8",
            description="FC2 weights, two packed E2M1 values per byte.",
        ),
        "w2_weight_sf": Tensor(
            [
                "w1_sf_dim0",
                "w1_sf_dim1",
                "w2_sf_dim2",
                "w1_sf_dim3",
                "w2_sf_dim4",
                "num_local_experts",
            ],
            dtype="uint8",
            description="FC2 E8M0 scales in the block-32 MMA layout.",
        ),
        "w2_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC2 global scale.",
        ),
        "num_experts": Scalar("int32", description="Total number of experts."),
        "top_k": Scalar("int32", description="Number of experts per token."),
        "num_local_experts": Scalar(
            "int32", optional=True, description="Experts owned by this rank."
        ),
        "local_expert_offset": Scalar(
            "int32", optional=True, description="Offset of local experts."
        ),
        "activation_type": Scalar(
            "int32",
            optional=True,
            description=(
                "GEMM1 activation type: ActivationType.Swiglu for gated "
                "SwiGLU/OAI or ActivationType.Relu2 for non-gated ReLU^2. "
                "Determines gemm1_out_size."
            ),
        ),
        "swiglu_alpha": Scalar(
            "float32", optional=True, description="SwiGLU sigmoid multiplier."
        ),
        "swiglu_beta": Scalar(
            "float32", optional=True, description="SwiGLU up-projection bias."
        ),
        "swiglu_limit": Scalar(
            "float32", optional=True, description="SwiGLU clamp limit."
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_size"],
            dtype="bfloat16",
            description="MoE output.",
        ),
    },
    tags=["status:experimental", "backend:cute-dsl", "quantization:mxfp4"],
)

_cute_dsl_mxfp8_mxfp4_wrapper_inputs = dict(cute_dsl_fused_moe_mxfp8_mxfp4_trace.inputs)
# These are configured on the wrapper instance in __init__, not on run().
for _wrapper_only_scalar, _wrapper_only_dtype in (
    ("num_experts", "int32"),
    ("top_k", "int32"),
    ("num_local_experts", "int32"),
    ("local_expert_offset", "int32"),
    ("activation_type", "int32"),
    ("swiglu_alpha", "float32"),
    ("swiglu_beta", "float32"),
    ("swiglu_limit", "float32"),
):
    _cute_dsl_mxfp8_mxfp4_wrapper_inputs[_wrapper_only_scalar] = Scalar(
        _wrapper_only_dtype,
        optional=True,
        description="Set at wrapper __init__, not passed to run().",
    )

_cute_dsl_mxfp8_mxfp4_wrapper_axes = dict(cute_dsl_fused_moe_mxfp8_mxfp4_trace.axes)
# No tensor on run() carries a num_experts or top_k dim once the scalars move
# to __init__, so both axes have to be free variables here.
_cute_dsl_mxfp8_mxfp4_wrapper_axes["num_experts"] = Var(
    description="Total number of experts."
)
_cute_dsl_mxfp8_mxfp4_wrapper_axes["top_k"] = Var(description="Experts per token.")

cute_dsl_mxfp8_mxfp4_moe_wrapper_run_trace = TraceTemplate(
    op_type="moe",
    name_prefix="cute_dsl_mxfp8_mxfp4_moe_wrapper",
    description=(
        "CuteDslMxfp8Mxfp4MoEWrapper.run(): stateful version of "
        "cute_dsl_fused_moe_mxfp8_mxfp4 (same schema; the wrapper persists "
        "workspace and autotuning state across calls)."
    ),
    axes=_cute_dsl_mxfp8_mxfp4_wrapper_axes,
    inputs=_cute_dsl_mxfp8_mxfp4_wrapper_inputs,
    outputs=dict(cute_dsl_fused_moe_mxfp8_mxfp4_trace.outputs),
    tags=cute_dsl_fused_moe_mxfp8_mxfp4_trace.tags,
)


# ---------------------------------------------------------------------------
# AlphaMoE NVFP4 (SM100/SM103 aligned and routed compute)
# ---------------------------------------------------------------------------

alphamoe_nvfp4_aligned_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="alphamoe_nvfp4_aligned_moe",
    description=(
        "AlphaMoE NVFP4 up projection, SwiGLU requantization, and down "
        "projection over a caller-provided aligned routing plan. Mutates the "
        "preallocated BF16 out accumulator in place."
    ),
    axes={
        "num_tokens": Var(description="Number of input tokens."),
        "top_k": Const(abbrev="topk", description="Routes per token."),
        "num_experts": Const(abbrev="e", description="Number of experts."),
        "hidden_size": Const(abbrev="h", description="Logical hidden size K."),
        "gemm1_out_size": Const(
            abbrev="n", description="Combined gate/up row count N."
        ),
        "block_m": Const(abbrev="bm", description="Aligned-plan block size."),
        "num_packed_hidden": Const(abbrev=""),
        "num_hidden_scale_blocks": Const(abbrev=""),
        "num_packed_intermediate": Const(abbrev=""),
        "num_intermediate_scale_blocks": Const(abbrev=""),
        "sorted_token_capacity": Var(description="Aligned-plan entry capacity."),
        "route_block_capacity": Var(description="Aligned-plan block capacity."),
        "one": Const(abbrev="", description="One-element device extent."),
        "w1_prepared_panels": Var(
            description="Physical panels of the optional W1 scale panels."
        ),
        "w1_prepared_rows": Var(
            description="Physical rows of the optional W1 scale panels."
        ),
        "w1_prepared_columns": Var(
            description="Physical columns of the optional W1 scale panels."
        ),
        "w2_prepared_panels": Var(
            description="Physical panels of the optional W2 scale panels."
        ),
        "w2_prepared_rows": Var(
            description="Physical rows of the optional W2 scale panels."
        ),
        "w2_prepared_columns": Var(
            description="Physical columns of the optional W2 scale panels."
        ),
    },
    inputs={
        "hidden_states": Tensor(
            ["num_tokens", "num_packed_hidden"],
            dtype="uint8",
            description="Packed E2M1 activations (even logical value in low nibble).",
        ),
        "hidden_states_scale": Tensor(
            ["num_tokens", "num_hidden_scale_blocks"],
            dtype="float8_e4m3fn",
            description="Linear E4M3 scales, one per 16 logical values.",
        ),
        "gemm1_weights": Tensor(
            ["num_experts", "gemm1_out_size", "num_packed_hidden"],
            dtype="uint8",
            description="Packed E2M1 gate/up weights in conventional row order.",
        ),
        "gemm1_weights_scale": Tensor(
            ["num_experts", "gemm1_out_size", "num_hidden_scale_blocks"],
            dtype="float8_e4m3fn",
            description="Linear per-16 E4M3 gate/up weight scales.",
        ),
        "gemm2_weights": Tensor(
            ["num_experts", "hidden_size", "num_packed_intermediate"],
            dtype="uint8",
            description="Packed E2M1 down-projection weights.",
        ),
        "gemm2_weights_scale": Tensor(
            ["num_experts", "hidden_size", "num_intermediate_scale_blocks"],
            dtype="float8_e4m3fn",
            description="Linear per-16 E4M3 down-projection weight scales.",
        ),
        "w1_scale_prepared": Tensor(
            ["w1_prepared_panels", "w1_prepared_rows", "w1_prepared_columns"],
            dtype="uint8",
            optional=True,
            description="Immutable W1 scale panels prepared before requests; native rows/columns are 16/128.",
        ),
        "w2_scale_prepared": Tensor(
            ["w2_prepared_panels", "w2_prepared_rows", "w2_prepared_columns"],
            dtype="uint8",
            optional=True,
            description="Immutable W2 scale panels prepared before requests; native rows/columns are 8/128.",
        ),
        "output1_scale_gate_scalar": Tensor(
            ["num_experts"],
            dtype="float32",
            description="Per-expert gate scale applied before SiLU.",
        ),
        "output1_scale_scalar": Tensor(
            ["num_experts"],
            dtype="float32",
            description=(
                "Per-expert up-projection scale; static ModelOpt uses the "
                "up global scale divided by the second-activation scale."
            ),
        ),
        "output2_scale_scalar": Tensor(
            ["num_experts"],
            dtype="float32",
            description=(
                "Per-expert down-projection scale applied before route weighting."
            ),
        ),
        "sorted_token_ids": Tensor(
            ["sorted_token_capacity"],
            dtype="int32",
            description="Capacity-sized aligned-plan token/route positions.",
        ),
        "expert_ids": Tensor(
            ["route_block_capacity"],
            dtype="int32",
            description="Expert id for each capacity-sized routing block.",
        ),
        "num_tokens_post_padded": Tensor(
            ["one"],
            dtype="int32",
            description="Device-side valid aligned-plan extent.",
        ),
        "topk_weights": Tensor(
            ["num_tokens", "top_k"],
            dtype="float32",
            description="Routing weight for each token/route pair.",
        ),
        "out": Tensor(
            ["num_tokens", "hidden_size"],
            dtype="bfloat16",
            description="Caller-owned BF16 accumulator mutated in place.",
        ),
        "top_k": Scalar("int32", description="Routes per token."),
        "block_m": Scalar("int32", description="Aligned-plan block size."),
        "routed_scaling_factor": Scalar(
            "float32", description="Additional routed contribution scale."
        ),
    },
    outputs={
        "out": Tensor(
            ["num_tokens", "hidden_size"],
            param="out",
            dtype="bfloat16",
            description="Updated caller-owned BF16 accumulator.",
        )
    },
    constraints=[
        "hidden_size == 2 * num_packed_hidden",
        "hidden_size == 16 * num_hidden_scale_blocks",
        "gemm1_out_size == 4 * num_packed_intermediate",
        "gemm1_out_size == 32 * num_intermediate_scale_blocks",
        "hidden_size >= 256 and hidden_size % 256 == 0",
        "gemm1_out_size >= 256 and gemm1_out_size % 256 == 0",
        "top_k <= num_experts",
        "block_m >= 8 and block_m % 8 == 0",
        "sorted_token_capacity >= route_block_capacity * block_m",
        "one == 1",
    ],
    tags=[
        "status:experimental",
        "backend:alphamoe",
        "quantization:nvfp4",
        "routing:prealigned",
    ],
)


alphamoe_nvfp4_routed_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="alphamoe_nvfp4_routed_moe",
    description=(
        "AlphaMoE NVFP4 route alignment, FP32 accumulator seeding, gate/up, "
        "SwiGLU requantization, down projection and weighted accumulation. "
        "Updates the caller's routing workspace and BF16 output in place."
    ),
    axes=dict(
        alphamoe_nvfp4_aligned_moe_trace.axes,
        cumsum_capacity=Var(description="Caller-provided route prefix-sum capacity."),
        w1_data_panels=Var(description="Physical panels of prepared W1 data."),
        w1_data_rows=Var(description="Physical rows of prepared W1 data."),
        w1_data_columns=Var(description="Physical columns of prepared W1 data."),
        w1_gate_up_records=Var(
            description="Adjacent gate/up records of W1 data and scales."
        ),
        w1_gate_up_data_rows=Var(description="Rows per adjacent data record, 256."),
        w1_gate_up_scale_rows=Var(description="Rows per adjacent scale record, 32."),
        w1_gate_up_columns=Var(description="Bytes per adjacent record row, 128."),
    ),
    inputs=dict(
        alphamoe_nvfp4_aligned_moe_trace.inputs,
        w1_data_prepared=Tensor(
            ["w1_data_panels", "w1_data_rows", "w1_data_columns"],
            dtype="uint8",
            optional=True,
            description="Immutable packed W1 panels prepared before requests; rows/columns are 128/128.",
        ),
        w1_gate_up_data_prepared=Tensor(
            ["w1_gate_up_records", "w1_gate_up_data_rows", "w1_gate_up_columns"],
            dtype="uint8",
            optional=True,
            description="Immutable adjacent gate/up data prepared before requests.",
        ),
        w1_gate_up_scale_prepared=Tensor(
            ["w1_gate_up_records", "w1_gate_up_scale_rows", "w1_gate_up_columns"],
            dtype="uint8",
            optional=True,
            description="Immutable adjacent gate/up scale panels prepared before requests.",
        ),
        topk_ids=Tensor(
            ["num_tokens", "top_k"],
            dtype="int32",
            description="Expert IDs for each input token and route.",
        ),
        cumsum_buffer=Tensor(
            ["cumsum_capacity"],
            dtype="int32",
            description="Caller-owned prefix-sum workspace updated during alignment.",
        ),
    ),
    outputs=dict(
        alphamoe_nvfp4_aligned_moe_trace.outputs,
        sorted_token_ids=Tensor(
            ["sorted_token_capacity"], param="sorted_token_ids", dtype="int32"
        ),
        expert_ids=Tensor(["route_block_capacity"], param="expert_ids", dtype="int32"),
        num_tokens_post_padded=Tensor(
            ["one"], param="num_tokens_post_padded", dtype="int32"
        ),
        cumsum_buffer=Tensor(["cumsum_capacity"], param="cumsum_buffer", dtype="int32"),
    ),
    constraints=list(alphamoe_nvfp4_aligned_moe_trace.constraints),
    tags=[
        "status:experimental",
        "backend:alphamoe",
        "quantization:nvfp4",
        "routing:topk_ids",
    ],
)


# ---------------------------------------------------------------------------
# B12x MoE (SM120/SM121 CuTe-DSL, bf16 input + FP4 packed weights)
# ---------------------------------------------------------------------------

b12x_fused_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="b12x_fused_moe",
    description=(
        "B12x CuTe-DSL fused MoE (SM120/SM121). BF16 input, FP4-packed "
        "weights, precomputed top-k routing; fuses quant + FC1 + activation + "
        "FC2 + scatter."
    ),
    axes={
        "num_tokens": Var(),
        "num_experts": Const(abbrev="", description="Total number of experts."),
        "top_k": Const(abbrev="topk"),
        "num_local_experts": Const(abbrev="e"),
        "hidden_size": Const(abbrev="h"),
        "intermediate_size": Var(description="MoE intermediate size (kwarg)."),
        "num_packed_hidden": Var(description="hidden_size // 2."),
        "num_packed_intermediate": Var(description="intermediate_size // 2."),
        "num_fp4_hidden_blocks": Var(),
        "num_fp4_intermediate_blocks": Var(),
        "gemm1_out_size": Const(
            abbrev="",
            description="2*I (SwiGLU) or I (ReLU2).",
        ),
        "input_global_scale_size": Var(
            description="1 (shared scale) or num_local_experts."
        ),
        # Var because a Const axis sourced from this optional tensor would
        # get no value when the map is absent.
        "num_global_experts": Var(description="Equals num_experts."),
    },
    inputs={
        "x": Tensor(
            ["num_tokens", "hidden_size"], description="BF16 input activations."
        ),
        "w1_weight": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_packed_hidden"],
            description="FC1 weights, FP4-packed.",
        ),
        "w1_weight_sf": Tensor(
            ["num_local_experts", "gemm1_out_size", "num_fp4_hidden_blocks"],
            description="FC1 FP4 scales.",
        ),
        "w2_weight": Tensor(
            ["num_local_experts", "hidden_size", "num_packed_intermediate"],
            description="FC2 weights, FP4-packed.",
        ),
        "w2_weight_sf": Tensor(
            ["num_local_experts", "hidden_size", "num_fp4_intermediate_blocks"],
            description="FC2 FP4 scales.",
        ),
        "token_selected_experts": Tensor(
            ["num_tokens", "top_k"],
            dtype="int32",
            description="Precomputed top-k expert ids per token.",
        ),
        "token_final_scales": Tensor(
            ["num_tokens", "top_k"],
            dtype="float32",
            description="Precomputed per-token routing scales.",
        ),
        "num_experts": Scalar("int32", description="Total experts."),
        "top_k": Scalar("int32"),
        "expert_map": Tensor(
            ["num_global_experts"],
            dtype="int32",
            optional=True,
            description=(
                "Global-to-local expert map for expert parallelism (-1 for "
                "non-local experts). Only with quant_mode='w4a16'."
            ),
        ),
        "w1_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC1 global scale.",
        ),
        "w2_alpha": Tensor(
            ["num_local_experts"],
            dtype="float32",
            description="Per-expert FC2 global scale.",
        ),
        "fc2_input_scale": Tensor(
            ["one"],
            dtype="float32",
            optional=True,
            description=(
                "Global scale for FC2 input quantization. Required for "
                "activation_precision='fp4'; accepted but ignored for "
                "activation_precision='bf16'."
            ),
        ),
        "input_global_scale": Tensor(
            ["input_global_scale_size"],
            dtype="float32",
            optional=True,
            description=(
                "Global scale for FC1 input quantization (scalar or "
                "per-expert). Defaults to w1_alpha; ignored for "
                "activation_precision='bf16'."
            ),
        ),
        "activation_precision": Scalar(
            "string",
            optional=True,
            description=(
                "Backward-compatible alias: 'fp4' selects quant_mode='nvfp4'; "
                "'bf16' selects quant_mode='w4a16'."
            ),
        ),
        "quant_mode": Scalar(
            "string",
            optional=True,
            description="Quantization mode: 'nvfp4'/'w4a4' or 'w4a16'.",
        ),
        "source_format": Scalar(
            "string",
            optional=True,
            description=(
                "Source weight format for quant_mode='w4a16': 'modelopt' or "
                "'compressed_tensors'."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_size"],
            dtype="bfloat16",
            description="MoE output.",
        ),
    },
    tags=["status:experimental", "backend:cute-dsl", "quantization:fp4"],
)
b12x_fused_moe_trace.axes["one"] = Var(description="Placeholder for shape [1].")

_b12x_wrapper_inputs = dict(b12x_fused_moe_trace.inputs)
_b12x_wrapper_inputs.pop("activation_precision", None)
_b12x_wrapper_inputs["quant_mode"] = Scalar(
    "string",
    optional=True,
    description=(
        "Quantization mode set at wrapper __init__: 'nvfp4'/'w4a4' or 'w4a16'."
    ),
)
_b12x_wrapper_inputs["source_format"] = Scalar(
    "string",
    optional=True,
    description=(
        "Source weight format set at wrapper __init__ for quant_mode='w4a16'."
    ),
)
_b12x_wrapper_inputs["num_experts"] = Scalar(
    "int32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_b12x_wrapper_inputs["expert_map"] = Tensor(
    ["num_global_experts"],
    dtype="int32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)
_b12x_wrapper_inputs["top_k"] = Scalar(
    "int32",
    optional=True,
    description="Set at wrapper __init__, not passed to run().",
)

_b12x_wrapper_axes = dict(b12x_fused_moe_trace.axes)
_b12x_wrapper_axes["num_experts"] = Var(description="Total number of experts.")
_b12x_wrapper_axes["top_k"] = Var(description="Experts per token.")


@torch.no_grad()
def _pre_fc2_nvfp4_qdq(hidden, global_scale):
    """Apply standard block-16 NVFP4 QDQ with saturating round-to-nearest-even."""
    nvfp4_block_size = 16
    fp4_max = 6.0
    fp8_scale_max = torch.finfo(torch.float8_e4m3fn).max
    fp4_code_count = 8
    blocks = hidden.float().reshape(hidden.shape[0], -1, nvfp4_block_size)
    raw_scale = blocks.abs().amax(dim=-1) * (global_scale.reshape(()) / fp4_max)
    scale = raw_scale.clamp(max=fp8_scale_max).to(torch.float8_e4m3fn).float()
    normalized = blocks * torch.where(
        scale > 0, global_scale.reshape(()) / scale, 0
    ).unsqueeze(-1)
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=hidden.device
    )
    differences = (normalized.abs().clamp(max=fp4_max).unsqueeze(-1) - levels).abs()
    nearest = differences.argmin(dim=-1)
    # cvt.rn.satfinite.e2m1x2 resolves exact halfway cases to the even code.
    codes = torch.arange(fp4_code_count, device=hidden.device)
    even_ties = (differences == differences.amin(dim=-1, keepdim=True)) & (
        codes % 2 == 0
    )
    even_code = torch.where(even_ties, codes, fp4_code_count).amin(dim=-1)
    nearest = torch.where(even_code < fp4_code_count, even_code, nearest)
    values = levels[nearest] * torch.where(normalized < 0, -1, 1)
    return (values * scale.unsqueeze(-1)).reshape(hidden.shape)


# Literal defaults mirror ActivationType.Swiglu and DEFAULT_SWIGLU_ALPHA/BETA
# so exported source needs no FlashInfer globals; None leaves clamping disabled.
@torch.no_grad()
@torch.no_grad()
def _prq_dequantize_weights(seeds, scales, prq_format, codebook="dual32"):
    """Float32 weights [E, N, K] of PRQ seed bytes and signed E4M3 scales [E, N, K/G].

    PRQ2: 16-bit seed s per 8 weights, word (1664525 s + 1013904223) mod 2^32.
    PRQ1: 16-bit seed per 16 weights, words "dual32" (1664525 s + 1013904223,
    1103515245 s + 12345) or "lcg64" (s * 16645251664525 + 10139042231013904223
    mod 2^64, low word first). PRQ3: 24-bit containers of two 12-bit seeds
    (even | odd << 12); each seed gives the low 16 bits of the PRQ2 word.
    Words hold eight E2M1 values, low nibble first; a negative scale negates its group.
    """
    mask = 0xFFFFFFFF
    b = seeds.contiguous().view(torch.uint8).to(torch.int64)
    if prq_format == "prq3":
        b = b.reshape(*b.shape[:-1], -1, 3)
        c = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        lo = ((c & 4095) * 1664525 + 1013904223) & 0xFFFF
        words = lo | ((((c >> 12) * 1664525 + 1013904223) & 0xFFFF) << 16)
    else:
        s = b[..., 0::2] | (b[..., 1::2] << 8)
        if prq_format == "prq2":
            words = (s * 1664525 + 1013904223) & mask
        else:
            if codebook == "lcg64":
                mul, add = 16645251664525, 10139042231013904223
                low = (mul & mask) * s + (add & mask)  # < 2**49, exact in int64
                lo = low & mask
                hi = ((mul >> 32) * s + (add >> 32) + (low >> 32)) & mask
            else:
                lo = (1664525 * s + 1013904223) & mask
                hi = (1103515245 * s + 12345) & mask
            words = torch.stack((lo, hi), dim=-1).flatten(-2)
    nibbles = (words[..., None] >> (4 * torch.arange(8, device=words.device))) & 15
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=words.device
    ).repeat(2) * torch.tensor([1.0] * 8 + [-1.0] * 8, device=words.device)
    values = lut[nibbles].flatten(-2)
    group = values.shape[-1] // scales.shape[-1]
    decoded = scales.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    return values * decoded.repeat_interleave(group, dim=-1)


def _cute_dsl_fused_moe_reference(
    x,
    x_sf,
    token_selected_experts,
    token_final_scales,
    w1_weight,
    w1_weight_sf,
    w1_alpha,
    fc2_input_scale,
    w2_weight,
    w2_weight_sf,
    w2_alpha,
    num_experts,
    top_k,
    activation_type=3,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
    swiglu_limit=None,
    quant_mode="w4a4",
    situ_beta=None,
    situ_linear_beta=None,
    clamped_relu2_limit=None,
    routing_weights_before_fc2=False,
    use_fused_finalize=True,
    per_token_scale=None,
    local_expert_offset=0,
    swap_ab=False,
    **_unused,
):
    """Reference for block-scaled MoE, including pre-FC2 weighted quantization."""
    # Keep enum values local so the serialized reference has no enum dependency.
    swiglu, swiglu_step, geglu_tanh, clamped_relu2 = 3, 7, 8, 12
    fp4_values_per_byte = 2
    nvfp4_block_size = 16
    if routing_weights_before_fc2:
        clamp = clamped_relu2_limit
        if (
            quant_mode.lower() not in ("w4a4", "nvfp4")
            or int(activation_type) != clamped_relu2
            or clamp is None
            or per_token_scale is not None
            or swap_ab
        ):
            raise ValueError("Pre-FC2 weighting reference requires soft-clamped W4A4")
        if x.shape[0] == 0:
            return torch.empty(
                (0, w2_weight.shape[1]), dtype=torch.bfloat16, device=x.device
            )

        def logical_scales(sf, weight):
            """Recover expert-major block scales from the grouped GEMM's MMA view."""
            if sf.ndim == 6:
                return (
                    sf.permute(5, 2, 1, 0, 4, 3)
                    .contiguous()
                    .reshape(weight.shape[0], -1, sf.shape[4] * 4)[
                        :,
                        : weight.shape[1],
                        : weight.shape[2] * fp4_values_per_byte // nvfp4_block_size,
                    ]
                )
            return sf

        activations = _dequantize_fp4_tensor(
            x, x_sf.reshape(x.shape[0], -1).view(torch.float8_e4m3fn), False
        )
        W1 = _dequantize_fp4_tensor(
            w1_weight,
            logical_scales(w1_weight_sf, w1_weight).view(torch.float8_e4m3fn),
            False,
        )
        W2 = _dequantize_fp4_tensor(
            w2_weight,
            logical_scales(w2_weight_sf, w2_weight).view(torch.float8_e4m3fn),
            False,
        )
        output = torch.zeros_like(
            activations, dtype=torch.float64 if use_fused_finalize else torch.float32
        )
        absolute_sum = torch.zeros_like(output) if use_fused_finalize else None
        local_routes = (
            torch.zeros((x.shape[0], 1), dtype=torch.float32, device=x.device)
            if use_fused_finalize
            else None
        )
        expanded = (
            None
            if use_fused_finalize
            else torch.zeros(
                (x.shape[0], top_k, w2_weight.shape[1]),
                dtype=torch.bfloat16,
                device=x.device,
            )
        )
        offset = int(local_expert_offset)
        for expert in range(w1_weight.shape[0]):
            token, slot = (token_selected_experts == expert + offset).nonzero(
                as_tuple=True
            )
            if token.numel() == 0:
                continue
            raw = (activations[token] @ W1[expert].T * w1_alpha[expert]).bfloat16()
            intermediate = (clamp * torch.tanh(raw.float() / clamp)).bfloat16()
            intermediate = intermediate.float().relu().square().bfloat16()
            intermediate = (
                intermediate.float() * token_final_scales[token, slot, None]
            ).bfloat16()
            scale = fc2_input_scale.reshape(-1)
            scale = scale[expert : expert + 1] if scale.numel() > 1 else scale
            quantized = _pre_fc2_nvfp4_qdq(intermediate, scale)
            contribution = (quantized @ W2[expert].T * w2_alpha[expert]).bfloat16()
            if use_fused_finalize:
                output.index_add_(0, token, contribution.double())
                absolute_sum.index_add_(0, token, contribution.double().abs())
                local_routes.index_add_(
                    0, token, torch.ones_like(token[:, None], dtype=torch.float32)
                )
            else:
                expanded[token, slot] = contribution
        if not use_fused_finalize:
            # moe_unpermute accumulates in FP32 in top-k slot order, not expert order.
            for slot in range(top_k):
                output.add_(expanded[:, slot].float())
        result = output.bfloat16()
        if use_fused_finalize:
            # BF16 atomic additions may arrive in any expert order. Carry a
            # pointwise forward-error budget to the check without changing the
            # reference's tensor shape or the serving API.
            unit_roundoff = torch.finfo(torch.bfloat16).eps / 2
            steps = (local_routes.double() - 1).clamp_min(0)
            relative_bound = torch.pow(1 + unit_roundoff, steps) - 1
            bound = relative_bound * absolute_sum.double()
            bound += (result.double() - output).abs()
            result._cute_dsl_bf16_reduction_bound = bound
        return result
    E_local = w1_weight.shape[0]
    # Dequantize input and weights with alpha factors.
    quant_mode = quant_mode.lower()
    if quant_mode[:3] in ("prq", "nrv"):
        # PRQ seeds: A4 modes take NVFP4 x, A16 modes BF16 x.
        prq_format = "prq" + quant_mode[3]
        if quant_mode.endswith("a4"):
            x_sf = x_sf.view(torch.float8_e4m3fn).reshape(x.shape[0], x.shape[1] // 8)
            hs_deq = _dequantize_fp4_tensor(x, x_sf, is_ue8m0_scales=False)
        else:
            hs_deq = x.to(torch.float32)
        codebook = _unused.get("prq1_codebook") or "dual32"
        W1 = _prq_dequantize_weights(w1_weight, w1_weight_sf, prq_format, codebook)
        W2 = _prq_dequantize_weights(w2_weight, w2_weight_sf, prq_format, codebook)
        quant_mode = "prq"
    elif quant_mode in ("nvfp4", "w4a4"):
        if x_sf is None:
            raise ValueError("x_sf is required when quant_mode='w4a4'")
        x_sf = x_sf.view(torch.float8_e4m3fn).reshape(x.shape[0], x.shape[1] // 8)
        hs_deq = _dequantize_fp4_tensor(x, x_sf, is_ue8m0_scales=False)
    elif quant_mode in ("w4a8", "mxfp8"):
        if x_sf is None:
            raise ValueError(f"x_sf is required when quant_mode={quant_mode!r}")
        hs_deq = _dequantize_fp4_hidden_states(x, x_sf, is_weights_mxfp4=True)
    elif quant_mode == "w4a16":
        if x_sf is not None:
            raise ValueError("x_sf must be None when quant_mode='w4a16'")
        hs_deq = x.to(torch.float32)
    else:
        raise ValueError(f"Unsupported quant_mode {quant_mode!r}")
    if quant_mode != "prq":
        is_mxfp = quant_mode in ("w4a8", "mxfp8")
        sf_vec_size = 32 if is_mxfp else 16
        # FP4 weights pack two values per byte; FP8 weights are unpacked.
        weight_packing = 1 if quant_mode == "mxfp8" else 2

        def mma_scales_to_logical(scales, weight):
            # All CuTe DSL weight formats use the same 6D MMA scale layout.
            scales = (
                scales.permute(5, 2, 1, 0, 4, 3)
                .contiguous()
                .reshape(E_local, -1, scales.shape[4] * 4)
            )
            scales = scales[
                :, : weight.shape[1], : weight.shape[2] * weight_packing // sf_vec_size
            ]
            return scales if is_mxfp else scales.view(torch.float8_e4m3fn)

        w1_weight_sf = mma_scales_to_logical(w1_weight_sf, w1_weight)
        w2_weight_sf = mma_scales_to_logical(w2_weight_sf, w2_weight)
        if quant_mode == "mxfp8":
            W1 = _dequantize_fp4_hidden_states(
                w1_weight, w1_weight_sf, is_weights_mxfp4=True
            )
            W2 = _dequantize_fp4_hidden_states(
                w2_weight, w2_weight_sf, is_weights_mxfp4=True
            )
        else:
            W1 = _dequantize_fp4_tensor(
                w1_weight, w1_weight_sf, is_ue8m0_scales=is_mxfp
            )
            W2 = _dequantize_fp4_tensor(
                w2_weight, w2_weight_sf, is_ue8m0_scales=is_mxfp
            )
    # Literal enum values and layout sizes keep the exported reference standalone.
    if int(activation_type) in (swiglu, swiglu_step, geglu_tanh):
        swap_ab_gated_row_group_size = 16
        gated_row_group_size = 64
        group_size = swap_ab_gated_row_group_size if swap_ab else gated_row_group_size
        W1 = (
            W1.reshape(E_local, -1, 2, group_size, W1.shape[-1])
            .transpose(1, 2)
            .reshape(E_local, -1, W1.shape[-1])
        )
    if per_token_scale is not None:
        hs_deq = hs_deq * per_token_scale.to(torch.float32).view(-1, 1)
    W1 = W1 * w1_alpha.to(torch.float32).view(E_local, 1, 1)
    W2 = W2 * w2_alpha.to(torch.float32).view(E_local, 1, 1)
    return _moe_bf16_run_experts(
        hs_deq,
        W1,
        W2,
        token_final_scales,
        token_selected_experts.to(torch.int64),
        local_expert_offset=local_expert_offset,
        E_global=int(num_experts),
        activation_type=activation_type,
        gemm1_alpha=swiglu_alpha,
        gemm1_beta=swiglu_beta,
        gemm1_clamp_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        clamped_relu2_limit=clamped_relu2_limit,
    )


cast(Any, _cute_dsl_fused_moe_reference)._trace_reference_dependencies = (
    _prq_dequantize_weights,
    _unpack_fp4_e2m1,
    _ue8m0_to_float32,
    _decode_block_scales,
    _dequantize_fp4_tensor,
    _dequantize_fp4_hidden_states,
    _moe_expert_param,
    _moe_bf16_run_experts,
    _pre_fc2_nvfp4_qdq,
)


def _cute_dsl_moe_check(reference_outputs, actual_outputs, **thresholds):
    """Allow the pointwise BF16 reduction budget only on the weighted fused path."""
    import torch
    from flashinfer.trace import default_check
    from flashinfer.trace.template import default_tolerances

    def single_output(outputs):
        """Unwrap one output while retaining its reference-only reduction metadata."""
        if isinstance(outputs, dict):
            return next(iter(outputs.values())) if len(outputs) == 1 else None
        if isinstance(outputs, (list, tuple)):
            return outputs[0] if len(outputs) == 1 else None
        return outputs

    if isinstance(reference_outputs, dict) or isinstance(actual_outputs, dict):
        if not isinstance(reference_outputs, dict) or not isinstance(
            actual_outputs, dict
        ):
            return False
        if reference_outputs.keys() != actual_outputs.keys():
            return False
    ref, actual = single_output(reference_outputs), single_output(actual_outputs)
    bound = getattr(ref, "_cute_dsl_bf16_reduction_bound", None)
    if bound is None:
        return default_check(reference_outputs, actual_outputs, **thresholds)
    if not isinstance(actual, torch.Tensor) or ref.shape != actual.shape:
        return False
    if not (torch.isfinite(ref).all() and torch.isfinite(actual).all()):
        return default_check(reference_outputs, actual_outputs, **thresholds)
    if ref.numel() == 0:
        return True
    default_rtol, default_atol = default_tolerances(actual.dtype)
    rtol = thresholds.get("rtol")
    atol = thresholds.get("atol")
    rtol = default_rtol if rtol is None else rtol
    atol = default_atol if atol is None else atol
    # A relative tolerance alone cannot handle cancellation of large routes.
    close = (actual.double() - ref.double()).abs() <= (
        bound + atol + rtol * ref.double().abs()
    )
    mismatch_pct = 100 * (1 - close.double().mean().item())
    if mismatch_pct > thresholds.get("max_mismatch_pct", 0.0):
        return False
    # No default cosine threshold here: cancellation can make the ideal sum
    # zero while a valid BF16 reduction is nonzero. Honor explicit requests.
    min_cos_sim = thresholds.get("min_cos_sim")
    if min_cos_sim is not None:
        a, b = actual.double().flatten(), ref.double().flatten()
        denominator = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
        cosine = (
            (a @ b / denominator).item() if denominator else float(torch.equal(a, b))
        )
        if cosine < min_cos_sim:
            return False
    return True


@torch.no_grad()
def _b12x_activation_precision(activation_precision):
    normalized = str(activation_precision).lower()
    aliases = {
        "fp4": "fp4",
        "nvfp4": "fp4",
        "w4a4": "fp4",
        "bf16": "bf16",
        "w4a16": "bf16",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(
            "activation_precision must be 'fp4' or 'bf16' "
            f"(got {activation_precision!r})."
        ) from exc


@torch.no_grad()
def _b12x_quant_mode(quant_mode=None, activation_precision="fp4"):
    if quant_mode is None:
        return (
            "w4a16"
            if _b12x_activation_precision(activation_precision) == "bf16"
            else "nvfp4"
        )
    normalized = str(quant_mode).lower()
    aliases = {
        "fp4": "nvfp4",
        "nvfp4": "nvfp4",
        "w4a4": "nvfp4",
        "bf16": "w4a16",
        "w4a16": "w4a16",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(
            f"quant_mode must be 'nvfp4'/'w4a4' or 'w4a16' (got {quant_mode!r})."
        ) from exc


@torch.no_grad()
def _b12x_source_format(source_format="modelopt", quant_mode="nvfp4"):
    normalized = str(source_format).lower()
    aliases = {
        "modelopt": "modelopt",
        "compressed_tensors": "compressed_tensors",
        "compressed-tensors": "compressed_tensors",
        "ct": "compressed_tensors",
    }
    try:
        normalized = aliases[normalized]
    except KeyError as exc:
        raise ValueError(
            "source_format must be one of 'modelopt' or 'compressed_tensors', "
            f"got {source_format!r}"
        ) from exc
    if quant_mode == "nvfp4" and normalized == "compressed_tensors":
        raise ValueError(
            "source_format='compressed_tensors' requires quant_mode='w4a16'."
        )
    return normalized


@torch.no_grad()
def _b12x_moe_run_experts(
    hidden_states,
    gemm1_weights,
    gemm2_weights,
    weights,
    topk_idx,
    local_expert_offset,
    E_global,
    activation_precision,
    fc2_input_scale,
    quant_mode=None,
    source_format="modelopt",
    expert_map=None,
):
    """B12x MoE expert computation with optional FP4 activation quantization."""
    quant_mode = _b12x_quant_mode(quant_mode, activation_precision)
    _b12x_source_format(source_format, quant_mode)
    activation_precision = "bf16" if quant_mode == "w4a16" else "fp4"
    if quant_mode == "nvfp4" and fc2_input_scale is None:
        raise ValueError("fc2_input_scale is required when quant_mode='nvfp4'.")

    T, H = hidden_states.shape
    E_local, gemm1_out, _ = gemm1_weights.shape
    I = gemm1_out // 2
    device = hidden_states.device
    A = hidden_states.to(torch.float32)
    W1 = gemm1_weights.to(torch.float32)
    W2 = gemm2_weights.to(torch.float32)
    output = torch.zeros((T, H), dtype=torch.float32, device=device)
    if expert_map is not None:
        expert_pairs = [
            (le, ge) for ge, le in enumerate(expert_map.tolist()) if le >= 0
        ]
        if any(le >= E_local for le, _ in expert_pairs):
            raise ValueError("expert_map local ids exceed the local expert count")
    else:
        local_start = int(local_expert_offset)
        expert_pairs = [(le, local_start + le) for le in range(E_local)]
    for le, ge in expert_pairs:
        if ge < 0 or ge >= E_global:
            continue
        sel_mask = (topk_idx == ge).any(dim=1)
        if not sel_mask.any():
            continue
        token_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
        A_e = A.index_select(0, token_idx)
        G1 = A_e.matmul(W1[le].t())
        X1, X2 = G1[:, :I], G1[:, I:]
        silu_X2 = X2 / (1.0 + torch.exp(-X2))
        activated = silu_X2 * X1
        if activation_precision == "fp4":
            packed, scales = _fp4_quantize_reference(
                activated,
                global_scale=fc2_input_scale,
                sf_vec_size=16,
                is_sf_swizzled_layout=False,
            )
            activated = _dequantize_fp4_tensor(
                packed,
                scales,
                is_ue8m0_scales=False,
            )
        O = activated.matmul(W2[le].t())
        w_tok = weights.index_select(0, token_idx)
        match = (topk_idx.index_select(0, token_idx) == ge).float()
        w_e = (w_tok * match).sum(dim=1)
        output.index_add_(0, token_idx, O * w_e.unsqueeze(1))
    return output.to(torch.bfloat16)


@torch.no_grad()
def _b12x_fused_moe_reference(
    x,
    w1_weight,
    w1_weight_sf,
    w2_weight,
    w2_weight_sf,
    token_selected_experts,
    token_final_scales,
    num_experts,
    top_k,
    w1_alpha=None,
    w2_alpha=None,
    fc2_input_scale=None,
    activation_precision="fp4",
    quant_mode=None,
    source_format="modelopt",
    expert_map=None,
    **_unused,
):
    """Reference for B12x CuTe-DSL fused MoE (bf16 input, FP4 weights)."""
    E_local = w1_weight.shape[0]
    W1 = _dequantize_fp4_tensor(w1_weight, w1_weight_sf, is_ue8m0_scales=False)
    W2 = _dequantize_fp4_tensor(w2_weight, w2_weight_sf, is_ue8m0_scales=False)
    if w1_alpha is not None:
        W1 = W1 * w1_alpha.to(torch.float32).view(E_local, 1, 1)
    if w2_alpha is not None:
        W2 = W2 * w2_alpha.to(torch.float32).view(E_local, 1, 1)
    return _b12x_moe_run_experts(
        x,
        W1,
        W2,
        token_final_scales,
        token_selected_experts.to(torch.int64),
        local_expert_offset=0,
        E_global=int(num_experts),
        activation_precision=activation_precision,
        fc2_input_scale=fc2_input_scale,
        quant_mode=quant_mode,
        source_format=source_format,
        expert_map=expert_map,
    )


cute_dsl_fused_moe_trace.reference = _cute_dsl_fused_moe_reference
cute_dsl_moe_wrapper_run_trace.reference = _cute_dsl_fused_moe_reference
cute_dsl_fused_moe_trace.check = _cute_dsl_moe_check
cute_dsl_moe_wrapper_run_trace.check = _cute_dsl_moe_check


# PRQ modes take uint8 seed bytes [E, N, bytes] and signed E4M3 scales
# [E, N, K/G] instead of packed FP4 weights and 6D MMA scales.
_CUTE_DSL_PRQ_SEED_BYTES = "K/8 (PRQ1), K/4 (PRQ2) or 3K/8 (PRQ3)"


def _cute_dsl_prq_trace(quant_mode):
    a16 = quant_mode.endswith("a16")
    dropped = (
        "num_packed_hidden",
        "num_packed_intermediate",
        "sf_atom_m",
        "sf_atom_m_inner",
        "sf_atom_k",
        "w1_sf_m_tiles",
        "w1_sf_k_tiles",
        "w2_sf_m_tiles",
        "w2_sf_k_tiles",
    )
    axes = {n: a for n, a in cute_dsl_fused_moe_trace.axes.items() if n not in dropped}
    axes.update(
        w1_seed_bytes=Var(
            description=f"FC1 seed bytes per row: {_CUTE_DSL_PRQ_SEED_BYTES}, K = hidden_size."
        ),
        w2_seed_bytes=Var(
            description=(
                f"FC2 seed bytes per row: {_CUTE_DSL_PRQ_SEED_BYTES}, "
                "K = intermediate_size."
            )
        ),
        w1_scale_groups=Var(description="hidden_size / G, G in {128, 32, 16}."),
        w2_scale_groups=Var(description="intermediate_size / G, G in {128, 32, 16}."),
    )
    inputs = dict(cute_dsl_fused_moe_trace.inputs)
    inputs["x"] = Tensor(
        ["num_tokens", "input_width"],
        description="BF16 input." if a16 else "Packed NVFP4 input.",
    )
    inputs["x_sf"] = Tensor(
        ["num_tokens", "num_fp4_hidden_blocks"],
        optional=a16,
        description="Omitted." if a16 else "Linear NVFP4 activation scales.",
    )
    for name, rows, seeds, groups in (
        ("w1", "gemm1_out_size", "w1_seed_bytes", "w1_scale_groups"),
        ("w2", "hidden_size", "w2_seed_bytes", "w2_scale_groups"),
    ):
        inputs[f"{name}_weight"] = Tensor(
            ["num_local_experts", rows, seeds],
            dtype="uint8",
            description="PRQ seed bytes, one bitstream per row, low bits first.",
        )
        inputs[f"{name}_weight_sf"] = Tensor(
            ["num_local_experts", rows, groups],
            description="Signed E4M3 group scales (uint8 or float8_e4m3fn).",
        )
    inputs["prq1_codebook"] = Scalar(
        "string",
        optional=True,
        description="PRQ1 seed expansion: 'dual32' (default) or 'lcg64'.",
    )
    return TraceTemplate(
        op_type="moe",
        name_prefix=f"cute_dsl_fused_moe_{quant_mode}",
        description=(
            f"CuteDSL fused MoE on SM100 or SM103, quant_mode={quant_mode!r}: "
            "PRQ seed weights decoded in the kernel, swap_ab=True, "
            "precomputed top-k routing."
        ),
        axes=axes,
        inputs=inputs,
        outputs=dict(cute_dsl_fused_moe_trace.outputs),
        tags=["status:experimental", "backend:cute-dsl", "quantization:prq"],
        reference=_cute_dsl_fused_moe_reference,
        check=_cute_dsl_moe_check,
    )


cute_dsl_fused_moe_prq_traces = {
    mode: _cute_dsl_prq_trace(mode)
    for mode in (
        "prq1_w1a4",
        "prq2_w2a4",
        "prq3_w3a4",
        "prq1_w1a16",
        "prq2_w2a16",
        "prq3_w3a16",
    )
}


def cute_dsl_fused_moe_trace_dispatch(**kwargs):
    """PRQ template for PRQ quant modes (and their NRV aliases), else the base one."""
    mode = str(kwargs.get("quant_mode") or "w4a4").lower()
    if mode.startswith("nrv"):
        mode = "prq" + mode[3:]
    return cute_dsl_fused_moe_prq_traces.get(mode, cute_dsl_fused_moe_trace)


cute_dsl_fused_moe_trace_dispatch.templates = (  # type: ignore[attr-defined]
    cute_dsl_fused_moe_trace,
    *cute_dsl_fused_moe_prq_traces.values(),
)
b12x_fused_moe_trace.reference = _b12x_fused_moe_reference


b12x_moe_wrapper_run_trace = TraceTemplate(
    op_type="moe",
    name_prefix="b12x_moe_wrapper",
    description="B12xMoEWrapper.run(): wrapper form of b12x_fused_moe.",
    axes=_b12x_wrapper_axes,
    inputs=_b12x_wrapper_inputs,
    outputs=dict(b12x_fused_moe_trace.outputs),
    tags=b12x_fused_moe_trace.tags,
    reference=_b12x_fused_moe_reference,
)


# ---------------------------------------------------------------------------
# DSv4 hash-based MoE routing (MOE-01-HASH)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _hash_topk_reference(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: float = 1.0,
    **_unused,
):
    """Reference for DSv4 hash-based MoE routing.

    1. Look up routed experts from the table: ``tid2eid[input_ids]``.
    2. Score the selected logits with ``sqrt(softplus(.))``.
    3. Normalize routed weights by their sum.
    4. Append a shared-expert slot (id ``num_routed_experts``, weight
       ``1 / routed_scaling_factor``) when ``num_fused_shared_experts == 1``.

    Returns ``(topk_weights, topk_ids)``.
    """
    num_tokens, num_routed_experts = router_logits.shape
    topk = tid2eid.shape[1]
    topk_fused = topk + int(num_fused_shared_experts)

    scores = torch.sqrt(torch.nn.functional.softplus(router_logits.to(torch.float32)))
    expert_ids = tid2eid[input_ids].to(torch.int64)
    gathered = torch.gather(scores, 1, expert_ids)
    routed_sum = gathered.sum(dim=-1, keepdim=True)

    weights = torch.empty(
        num_tokens, topk_fused, dtype=torch.float32, device=router_logits.device
    )
    ids = torch.empty(
        num_tokens, topk_fused, dtype=torch.int32, device=router_logits.device
    )
    weights[:, :topk] = gathered / routed_sum
    ids[:, :topk] = expert_ids.to(torch.int32)
    for s in range(int(num_fused_shared_experts)):
        ids[:, topk + s] = num_routed_experts + s
        weights[:, topk + s] = 1.0 / float(routed_scaling_factor)
    return weights, ids


def _hash_topk_init(
    *,
    num_tokens: int,
    num_routed_experts: int = 256,
    topk: int = 8,
    vocab: int = 1024,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for DSv4 hash-based MoE routing.

    The trace covers the routed path (``num_fused_shared_experts == 0``); the
    optional shared-expert slot only appends one constant column and does not
    change the kernel's per-token work.
    """
    torch.manual_seed(seed)
    router_logits = torch.randn(
        num_tokens, num_routed_experts, dtype=torch.float32, device=device
    )
    input_ids = torch.randint(0, vocab, (num_tokens,), dtype=torch.int64, device=device)
    tid2eid = torch.empty((vocab, topk), dtype=torch.int32, device=device)
    for v in range(vocab):
        tid2eid[v] = torch.randperm(num_routed_experts, device=device)[:topk].to(
            torch.int32
        )
    return {
        "router_logits": router_logits,
        "input_ids": input_ids,
        "tid2eid": tid2eid,
        "num_fused_shared_experts": 0,
        "routed_scaling_factor": 1.0,
    }


hash_topk_trace = TraceTemplate(
    op_type="moe_routing",
    name_prefix="hash_topk",
    description=(
        "DSv4 hash-based MoE routing: tid2eid[input_ids] table lookup -> "
        "sqrt(softplus) score -> normalize -> optional fused shared expert. "
        "Returns (topk_weights, topk_ids)."
    ),
    axes={
        "num_tokens": Var(),
        "num_routed_experts": Const(abbrev="e"),
        "topk": Const(abbrev="k"),
        "vocab": Const(abbrev="v"),
    },
    inputs={
        "router_logits": Tensor(["num_tokens", "num_routed_experts"]),
        "input_ids": Tensor(["num_tokens"], dtype="int64"),
        "tid2eid": Tensor(["vocab", "topk"], dtype="int32"),
        "num_fused_shared_experts": Scalar("int32"),
        "routed_scaling_factor": Scalar("float32"),
    },
    outputs={
        "topk_weights": Tensor(["num_tokens", "topk"], dtype="float32"),
        "topk_ids": Tensor(["num_tokens", "topk"], dtype="int32"),
    },
    tags=["status:verified", "moe"],
    reference=_hash_topk_reference,
    init=_hash_topk_init,
)


# ---------------------------------------------------------------------------
# Standalone trtllm-gen routing stage
# ---------------------------------------------------------------------------


def _trtllm_gen_routing_init(
    *,
    num_tokens: int,
    num_experts: int = 256,
    top_k: int = 8,
    tile_tokens_dim: int = 8,
    # Derived from the axes above by Routing::getMaxNumCtasInBatchDim /
    # getMaxPermutedPaddedCount; accepted only so the signature carries every
    # Var axis, and recomputed rather than used.
    max_num_ctas: int = 0,
    max_num_padded_tokens: int = 0,
    one: int = 1,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for the standalone trtllm-gen routing stage.

    Uses Renormalize (TopK -> Softmax), the method with no bias/group
    parameters, so the bundle is valid for any ``num_experts``/``top_k``.
    """
    torch.manual_seed(seed)
    top_k = min(int(top_k), int(num_experts))
    routing_logits = torch.randn(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )
    return {
        "routing_logits": routing_logits,
        "routing_bias": None,
        # Plain int rather than RoutingMethodType.Renormalize: this source is
        # rendered into the dumped JSON and must exec standalone, without
        # flashinfer imports (see tests/trace/test_rendered_source_standalone.py).
        "routing_method": 1,  # RoutingMethodType.Renormalize
        "top_k": top_k,
        "num_fused_shared_experts": 0,
        "n_group": 0,
        "topk_group": 0,
        "local_expert_offset": 0,
        "local_num_experts": int(num_experts),
        "routed_scaling_factor": 1.0,
        "tile_tokens_dim": int(tile_tokens_dim),
        "norm_topk_prob": True,
    }


trtllm_gen_routing_trace = TraceTemplate(
    op_type="moe_routing",
    name_prefix="trtllm_gen_routing",
    description=(
        "Standalone trtllm-gen MoE routing stage: expert selection plus the "
        "permutation/padding bookkeeping the fused MoE kernels consume. "
        "topk_ids is reconstructed from the permutation (the kernels emit no "
        "direct id output in from-logits mode) and is -1 for slots whose "
        "expert falls outside the local expert-parallel shard. The "
        "permutation outputs are sized by upper bounds; entries beyond "
        "total_num_padded_tokens are undefined. No reference is attached: "
        "the kernel's ordering within an expert's padded segment is not part "
        "of the contract, so the outputs are only defined up to a "
        "per-expert permutation (tests/moe/test_trtllm_gen_routing.py checks "
        "them by invariant instead)."
    ),
    axes={
        "num_tokens": Var(),
        "num_experts": Const(abbrev="e"),
        "top_k": Const(abbrev="k"),
        "tile_tokens_dim": Const(abbrev="t"),
        "max_num_ctas": Var(description="Routing::getMaxNumCtasInBatchDim bound."),
        "max_num_padded_tokens": Var(
            description="Routing::getMaxPermutedPaddedCount bound."
        ),
        "one": Var(description="Placeholder for shape [1] output tensors."),
    },
    inputs={
        "routing_logits": Tensor(
            ["num_tokens", "num_experts"], description="Router logits."
        ),
        "routing_bias": Tensor(
            ["num_experts"],
            optional=True,
            description="Per-expert bias (DeepSeekV3/MiniMax2-style methods).",
        ),
        "routing_method": Scalar("int32", description="RoutingMethodType value."),
        "top_k": Scalar("int32"),
        "num_fused_shared_experts": Scalar("int32"),
        "n_group": Scalar("int32", description="Expert groups; 0 disables grouping."),
        "topk_group": Scalar("int32"),
        "local_expert_offset": Scalar("int32", description="Expert-parallel shard."),
        "local_num_experts": Scalar(
            "int32", optional=True, description="Defaults to num_experts."
        ),
        "routed_scaling_factor": Scalar("float32"),
        "tile_tokens_dim": Scalar("int32"),
        "norm_topk_prob": Scalar("bool"),
    },
    outputs={
        "topk_ids": Tensor(["num_tokens", "top_k"], dtype="int32"),
        "topk_weights": Tensor(["num_tokens", "top_k"], dtype="bfloat16"),
        "total_num_padded_tokens": Tensor(["one"], dtype="int32"),
        "expanded_idx_to_permuted_idx": Tensor(["num_tokens", "top_k"], dtype="int32"),
        "permuted_idx_to_token_idx": Tensor(["max_num_padded_tokens"], dtype="int32"),
        "cta_idx_xy_to_batch_idx": Tensor(["max_num_ctas"], dtype="int32"),
        "cta_idx_xy_to_mn_limit": Tensor(["max_num_ctas"], dtype="int32"),
        "num_non_exiting_ctas": Tensor(["one"], dtype="int32"),
    },
    # The declared output shapes assume no fused shared experts; with
    # num_fused_shared_experts > 0 the per-token extent becomes
    # top_k + num_fused_shared_experts.
    constraints=["num_fused_shared_experts == 0"],
    tags=["status:verified", "moe", "moe:routing"],
    init=_trtllm_gen_routing_init,
)


# ---------------------------------------------------------------------------
# SM90 (Hopper) CuTe-DSL unquantized fused MoE
# ---------------------------------------------------------------------------

cute_dsl_fused_moe_bf16_trace = TraceTemplate(
    op_type="moe",
    name_prefix="cute_dsl_fused_moe_bf16",
    description=(
        "SM90 (Hopper) CuTe-DSL unquantized (bf16/fp16) fused MoE: moe_sort "
        "routing maps + gather-fused grouped GEMM1 with the activation in its "
        "epilogue (SwiGLU/OAI/SiTU, GeGLU-tanh, or non-gated ReLU^2) "
        "+ grouped GEMM2 with fused finalize. Pre-routed "
        "(token_selected_experts + token_final_scales)."
    ),
    axes={
        "num_tokens": Var(description="Total tokens across the batch."),
        "hidden_size": Const(abbrev="h"),
        "gemm1_out_size": Var(
            description=(
                "FC1 output rows: 2 * intermediate_size for gated activations, "
                "intermediate_size for Relu2."
            )
        ),
        "intermediate_size": Var(description="MoE intermediate size per rank."),
        "num_local_experts": Const(abbrev="e"),
        "top_k": Const(abbrev="topk"),
    },
    inputs={
        "x": Tensor(
            ["num_tokens", "hidden_size"],
            description="Input activations (bfloat16 or float16).",
        ),
        "token_selected_experts": Tensor(
            ["num_tokens", "top_k"],
            dtype="int32",
            description="Precomputed top-k GLOBAL expert ids per token.",
        ),
        "token_final_scales": Tensor(
            ["num_tokens", "top_k"],
            dtype="float32",
            description="Precomputed per-token routing scales.",
        ),
        "w1_weight": Tensor(
            ["num_local_experts", "gemm1_out_size", "hidden_size"],
            description=(
                "FC1 weights. Gated activations: up/gate interleaved at 32 "
                "columns (reference repack: interleave_up_gate_sm90; frameworks "
                "keep their own copy, the SM100 convention). Relu2: a plain "
                "[E, I, hidden] projection."
            ),
        ),
        "w2_weight": Tensor(
            ["num_local_experts", "hidden_size", "intermediate_size"],
            description="FC2 (down-projection) weights.",
        ),
        "num_experts": Scalar("int32", description="Total (global) expert count."),
        "top_k": Scalar("int32", description="Experts per token."),
        "num_local_experts": Scalar(
            "int32", optional=True, description="Experts held by this rank (EP)."
        ),
        "local_expert_offset": Scalar(
            "int32", optional=True, description="Global id of the first local expert."
        ),
        "activation_type": Scalar(
            "int32",
            optional=True,
            description=(
                "GEMM1 activation type: ActivationType.Swiglu for gated "
                "SwiGLU/OAI/SiTU, ActivationType.GegluTanh for "
                "tanh-approximate GeGLU, or ActivationType.Relu2 for "
                "non-gated ReLU^2. Determines gemm1_out_size."
            ),
        ),
        "swiglu_alpha": Scalar(
            "float32", optional=True, description="SwiGLU sigmoid multiplier."
        ),
        "swiglu_beta": Scalar(
            "float32", optional=True, description="SwiGLU up-projection bias."
        ),
        "swiglu_limit": Scalar(
            "float32", optional=True, description="SwiGLU clamp limit."
        ),
        "situ_beta": Scalar(
            "float32",
            optional=True,
            description="SiTU gate tanh-clamp beta; enables SiTU when set.",
        ),
        "situ_linear_beta": Scalar(
            "float32",
            optional=True,
            description="Optional SiTU up-branch tanh-clamp beta.",
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_size"],
            dtype_from="x",
            description="MoE output.",
        ),
    },
    tags=["status:experimental", "backend:cute-dsl", "moe:sm90"],
)


# ---------------------------------------------------------------------------
# Two-way partitioned Prims-TS MoE
# ---------------------------------------------------------------------------
# Partitioned APIs consume two caller-owned prepared-weight shards rather than
# one logical weight tensor.  Template dispatch keeps the physical MajorK and
# BlockMajorK ranks, FP4 activation format, and partition strategy explicit so
# distinct executable variants cannot overwrite one another's trace files.
# The resources handle is deliberately omitted: streams and synchronization
# events are execution context rather than benchmark inputs.

_PRIMS_TS_PARTITION_STRATEGIES = ("tp_n_tp_n", "tp_n_tp_k")
_PRIMS_TS_WEIGHT_LAYOUTS = {0: "major_k", 2: "block_major_k"}


class _Nvfp4PartitionTraceTemplate(TraceTemplate):
    """TraceTemplate whose logical H is twice packed NVFP4 activation storage."""

    derived_axes = frozenset({"hidden_size"})

    def _build_axis_extractors(self):
        extractors = super()._build_axis_extractors()

        def logical_hidden_size(kwargs):
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None or hidden_states.ndim < 2:
                return None
            return int(hidden_states.shape[1]) * 2

        extractors["hidden_size"] = logical_hidden_size
        return extractors


def _partitioned_weight_axes(layout: str) -> dict[str, Const]:
    common = {
        "fc1_shard_rows": Const(
            abbrev="", description="Physical prepared FC1 rows per partition."
        ),
        "fc2_shard_rows": Const(
            abbrev="", description="Physical prepared FC2 rows per partition."
        ),
    }
    if layout == "major_k":
        return {
            **common,
            "fc1_storage_k": Const(
                abbrev="", description="Physical prepared FC1 K storage."
            ),
            "fc2_storage_k": Const(
                abbrev="", description="Physical prepared FC2 K storage."
            ),
        }
    return {
        **common,
        "fc1_k_blocks": Const(abbrev="", description="Prepared FC1 K-block count."),
        "fc1_block_elements": Const(
            abbrev="", description="Prepared FC1 elements per K block."
        ),
        "fc2_k_blocks": Const(abbrev="", description="Prepared FC2 K-block count."),
        "fc2_block_elements": Const(
            abbrev="", description="Prepared FC2 elements per K block."
        ),
    }


def _partitioned_weight_inputs(layout: str) -> dict[str, Tensor]:
    if layout == "major_k":
        fc1_shape = ["num_local_experts", "fc1_shard_rows", "fc1_storage_k"]
        fc2_shape = ["num_local_experts", "fc2_shard_rows", "fc2_storage_k"]
    else:
        fc1_shape = [
            "num_local_experts",
            "fc1_k_blocks",
            "fc1_shard_rows",
            "fc1_block_elements",
        ]
        fc2_shape = [
            "num_local_experts",
            "fc2_k_blocks",
            "fc2_shard_rows",
            "fc2_block_elements",
        ]
    return {
        f"gemm{fc}_weights_{partition}": Tensor(
            fc1_shape if fc == 1 else fc2_shape,
            param=f"gemm{fc}_weights",
            tuple_idx=partition,
            description=f"Prepared FC{fc} payload owned by partition {partition}.",
        )
        for fc in (1, 2)
        for partition in (0, 1)
    }


def _partitioned_scale_shard_inputs(dtype: str) -> dict[str, Tensor]:
    return {
        f"gemm{fc}_weights_scale_{partition}": Tensor(
            [f"fc{fc}_scale_storage"],
            dtype=dtype,
            param=f"gemm{fc}_weights_scale",
            tuple_idx=partition,
            description=(
                f"Flattened prepared FC{fc} scale payload for partition {partition}."
            ),
        )
        for fc in (1, 2)
        for partition in (0, 1)
    }


def _partitioned_prefix(
    base: str, strategy: str, layout: str, *, variant: str = ""
) -> str:
    # Preserve the concise names used by the checked-in MajorK TP-N/TP-K
    # examples. Every other dispatch target receives an explicit suffix.
    if strategy == "tp_n_tp_k" and layout == "major_k" and not variant:
        return base
    suffix = "_".join(part for part in (variant, strategy, layout) if part)
    return f"{base}_{suffix}"


def _make_partitioned_trace(
    *,
    kind: str,
    strategy: str,
    layout: str,
    fp4_mode: str | None = None,
) -> TraceTemplate:
    base = f"prims_ts_{kind}_moe_partitioned"
    variant = "" if fp4_mode in (None, "nvfp4") else fp4_mode
    hidden_dims = (
        ["seq_len", "hidden_storage_k"]
        if fp4_mode == "nvfp4"
        else ["seq_len", "hidden_size"]
    )
    axes: dict[str, Var | Const] = {
        "seq_len": Var(description="Number of input tokens."),
        "num_experts": Const(abbrev="", description="Total number of experts."),
        "top_k": Const(abbrev="topk", description="Experts selected per token."),
        "num_local_experts": Const(
            abbrev="e", description="Experts resident on this rank."
        ),
        "hidden_size": Const(abbrev="h", description="Logical activation width."),
        "intermediate_size": Const(abbrev="i", description="Logical FFN width."),
        "partition_count": Const(
            value=2,
            abbrev="p",
            description="Number of concurrent weight partitions.",
        ),
        **_partitioned_weight_axes(layout),
    }
    constraints = ["do_finalize == True"]
    if fp4_mode == "nvfp4":
        axes["hidden_storage_k"] = Const(
            abbrev="", description="Packed NVFP4 activation bytes per token."
        )
        constraints.append("hidden_size == 2 * hidden_storage_k")
    inputs: dict[str, Tensor | Scalar] = {
        "routing_logits": Tensor(
            ["seq_len", "num_experts"],
            optional=True,
            description="Optional routing logits; omitted for precomputed routing.",
        ),
        "routing_bias": Tensor(
            ["num_experts"], optional=True, description="Optional routing bias."
        ),
        "topk_ids": Tensor(
            ["seq_len", "top_k"],
            dtype="int32",
            optional=True,
            description="Optional precomputed expert ids.",
        ),
        "hidden_states": Tensor(hidden_dims, description="Input hidden states."),
        "num_experts": Scalar("int32", description="Total number of experts."),
        "top_k": Scalar("int32", description="Experts selected per token."),
        "n_group": Scalar("int32", optional=True, description="Expert routing groups."),
        "topk_group": Scalar(
            "int32", optional=True, description="Expert groups retained by routing."
        ),
        "intermediate_size": Scalar("int32", description="Logical FFN width."),
        "local_expert_offset": Scalar(
            "int32", description="First local expert in global expert space."
        ),
        "local_num_experts": Scalar(
            "int32", description="Experts resident on this rank."
        ),
        "routed_scaling_factor": Scalar(
            "float32", optional=True, description="Optional routing-weight scale."
        ),
        "routing_method_type": Scalar(
            "int32", optional=True, description="RoutingMethodType value."
        ),
        "partition_strategy": Scalar(
            "string", description="Two-way FC partition strategy."
        ),
        "weight_layout": Scalar("int32", optional=True),
        "do_finalize": Scalar("bool", optional=True),
        "enable_pdl": Scalar(
            "bool",
            optional=True,
            description="Enable Programmatic Dependent Launch.",
        ),
        **_partitioned_weight_inputs(layout),
    }
    if kind in ("bf16", "fp8_block_scale", "fp4_block_scale"):
        inputs.update(
            {
                "gemm1_alpha": Tensor(
                    ["num_local_experts"],
                    dtype="float32",
                    optional=True,
                    description="Optional per-expert SiTU or SwiGLU alpha.",
                ),
                "gemm1_beta": Tensor(
                    ["num_local_experts"],
                    dtype="float32",
                    optional=True,
                    description="Optional per-expert SiTU or SwiGLU beta.",
                ),
                "gemm1_clamp_limit": Tensor(
                    ["num_local_experts"],
                    dtype="float32",
                    optional=True,
                    description="Optional per-expert gated-activation clamp limit.",
                ),
            }
        )
    tags = [
        "status:experimental",
        "backend:prims-ts",
        "partitioning:two-way",
        f"partition-strategy:{strategy}",
        f"weight-layout:{layout}",
    ]
    if kind == "bf16":
        inputs["expert_weights"] = Tensor(
            ["seq_len", "top_k"],
            optional=True,
            description="Optional precomputed routing weights.",
        )
        description = "Two-way partitioned Prims-TS BF16 MoE."
    elif kind == "fp8_per_tensor_scale":
        inputs["expert_weights"] = Tensor(
            ["seq_len", "top_k"],
            optional=True,
            description="Optional precomputed routing weights.",
        )
        for name in (
            "output1_scales_scalar",
            "output1_scales_gate_scalar",
            "output2_scales_scalar",
        ):
            inputs[name] = Tensor(
                ["num_local_experts"], description="Per-expert output scale."
            )
        tags.append("quantization:float8_e4m3fn")
        description = "Two-way partitioned Prims-TS FP8 per-tensor-scale MoE."
    elif kind == "fp8_block_scale":
        axes.update(
            {
                "hidden_scale_storage": Const(abbrev=""),
                "fc1_scale_storage": Const(abbrev=""),
                "fc2_scale_storage": Const(abbrev=""),
            }
        )
        inputs["expert_weights"] = Tensor(
            ["seq_len", "top_k"],
            optional=True,
            description="Optional precomputed routing weights.",
        )
        inputs["hidden_states_scale"] = Tensor(
            ["hidden_scale_storage"],
            dtype="uint8",
            description="Prepared MXFP8 activation-scale payload.",
        )
        inputs.update(_partitioned_scale_shard_inputs("uint8"))
        tags.append("quantization:mxfp8")
        description = "Two-way partitioned Prims-TS MXFP8 block-scale MoE."
    else:
        assert kind == "fp4_block_scale" and fp4_mode is not None
        # The prepared FP4 weight-scale ABI uses byte-backed E4M3 tensors for
        # both NVFP4 (K/16) and MXFP4 (K/32) scale factors.
        scale_dtype = "float8_e4m3fn"
        axes.update(
            {
                "hidden_scale_storage": Var(
                    description="Optional activation-scale storage extent."
                ),
                "fc1_scale_storage": Const(abbrev=""),
                "fc2_scale_storage": Const(abbrev=""),
            }
        )
        inputs["topk_weights"] = Tensor(
            ["seq_len", "top_k"],
            optional=True,
            description="Optional precomputed routing weights.",
        )
        inputs["hidden_states_scale"] = Tensor(
            ["hidden_scale_storage"],
            dtype=scale_dtype,
            optional=fp4_mode == "mxfp4_bf16",
            description="Prepared activation-scale payload.",
        )
        inputs.update(_partitioned_scale_shard_inputs(scale_dtype))
        for name in (
            "output1_scale_scalar",
            "output1_scale_gate_scalar",
            "output2_scale_scalar",
        ):
            inputs[name] = Tensor(
                ["num_local_experts"], description="Per-expert output scale."
            )
        tags.extend(["quantization:fp4-block-scale", f"activation-format:{fp4_mode}"])
        description = f"Two-way partitioned Prims-TS {fp4_mode} FP4 MoE."

    template_type = (
        _Nvfp4PartitionTraceTemplate if fp4_mode == "nvfp4" else TraceTemplate
    )
    return template_type(
        op_type="moe",
        name_prefix=_partitioned_prefix(base, strategy, layout, variant=variant),
        description=description,
        axes=axes,
        inputs=inputs,
        outputs={
            "output": Tensor(
                ["seq_len", "hidden_size"],
                dtype="bfloat16",
                description="Finalized MoE output.",
            )
        },
        constraints=constraints,
        tags=tags,
    )


def _make_partitioned_trace_table(
    kind: str, *, fp4_modes: tuple[str, ...] = ()
) -> dict[tuple[str, str, str | None], TraceTemplate]:
    modes: tuple[str | None, ...] = fp4_modes or (None,)
    return {
        (strategy, layout, mode): _make_partitioned_trace(
            kind=kind,
            strategy=strategy,
            layout=layout,
            fp4_mode=mode,
        )
        for strategy in _PRIMS_TS_PARTITION_STRATEGIES
        for layout in _PRIMS_TS_WEIGHT_LAYOUTS.values()
        for mode in modes
    }


_PRIMS_TS_BF16_PARTITION_TRACES = _make_partitioned_trace_table("bf16")
_PRIMS_TS_FP4_PARTITION_TRACES = _make_partitioned_trace_table(
    "fp4_block_scale",
    fp4_modes=("nvfp4", "mxfp4_mxfp8", "mxfp4_bf16"),
)
_PRIMS_TS_FP8_PER_TENSOR_PARTITION_TRACES = _make_partitioned_trace_table(
    "fp8_per_tensor_scale"
)
_PRIMS_TS_FP8_BLOCK_PARTITION_TRACES = _make_partitioned_trace_table("fp8_block_scale")

# Stable names retained for direct imports and the checked-in representative
# MajorK TP-N/TP-K examples.
prims_ts_bf16_moe_partitioned_trace = _PRIMS_TS_BF16_PARTITION_TRACES[
    ("tp_n_tp_k", "major_k", None)
]
prims_ts_fp4_block_scale_moe_partitioned_trace = _PRIMS_TS_FP4_PARTITION_TRACES[
    ("tp_n_tp_k", "major_k", "nvfp4")
]
prims_ts_fp8_per_tensor_scale_moe_partitioned_trace = (
    _PRIMS_TS_FP8_PER_TENSOR_PARTITION_TRACES[("tp_n_tp_k", "major_k", None)]
)
prims_ts_fp8_block_scale_moe_partitioned_trace = _PRIMS_TS_FP8_BLOCK_PARTITION_TRACES[
    ("tp_n_tp_k", "major_k", None)
]


def _partition_trace_layout_and_strategy(kwargs):
    if not kwargs.get("do_finalize", True):
        return None
    strategy = kwargs.get("partition_strategy")
    layout = _PRIMS_TS_WEIGHT_LAYOUTS.get(int(kwargs.get("weight_layout", 0)))
    if strategy not in _PRIMS_TS_PARTITION_STRATEGIES or layout is None:
        return None
    return strategy, layout


def prims_ts_bf16_moe_partitioned_trace_dispatch(**kwargs):
    resolved = _partition_trace_layout_and_strategy(kwargs)
    return (
        None if resolved is None else _PRIMS_TS_BF16_PARTITION_TRACES[(*resolved, None)]
    )


def prims_ts_fp4_block_scale_moe_partitioned_trace_dispatch(**kwargs):
    resolved = _partition_trace_layout_and_strategy(kwargs)
    hidden_states = kwargs.get("hidden_states")
    if resolved is None or hidden_states is None:
        return None
    if hidden_states.dtype == torch.uint8:
        mode = "nvfp4"
    elif hidden_states.dtype == torch.float8_e4m3fn:
        mode = "mxfp4_mxfp8"
    elif hidden_states.dtype == torch.bfloat16:
        mode = "mxfp4_bf16"
    else:
        return None
    return _PRIMS_TS_FP4_PARTITION_TRACES[(*resolved, mode)]


def prims_ts_fp8_per_tensor_scale_moe_partitioned_trace_dispatch(**kwargs):
    resolved = _partition_trace_layout_and_strategy(kwargs)
    return (
        None
        if resolved is None
        else _PRIMS_TS_FP8_PER_TENSOR_PARTITION_TRACES[(*resolved, None)]
    )


def prims_ts_fp8_block_scale_moe_partitioned_trace_dispatch(**kwargs):
    resolved = _partition_trace_layout_and_strategy(kwargs)
    return (
        None
        if resolved is None
        else _PRIMS_TS_FP8_BLOCK_PARTITION_TRACES[(*resolved, None)]
    )


prims_ts_bf16_moe_partitioned_trace_dispatch.templates = list(  # type: ignore[attr-defined]
    _PRIMS_TS_BF16_PARTITION_TRACES.values()
)
prims_ts_fp4_block_scale_moe_partitioned_trace_dispatch.templates = list(  # type: ignore[attr-defined]
    _PRIMS_TS_FP4_PARTITION_TRACES.values()
)
prims_ts_fp8_per_tensor_scale_moe_partitioned_trace_dispatch.templates = list(  # type: ignore[attr-defined]
    _PRIMS_TS_FP8_PER_TENSOR_PARTITION_TRACES.values()
)
prims_ts_fp8_block_scale_moe_partitioned_trace_dispatch.templates = list(  # type: ignore[attr-defined]
    _PRIMS_TS_FP8_BLOCK_PARTITION_TRACES.values()
)


def _alphamoe_fused_router_init(
    *,
    num_tokens: int,
    max_route_blocks: int,
    max_padded_pairs: int,
    num_experts_plus_one: int,
    one: int,
    num_experts: int = 512,
    top_k: int = 8,
    block_m: int = 16,
    has_shared_expert: bool = False,
    device: str = "cuda",
    seed: int = 0,
):
    """Build finite FP32 logits for the standalone AlphaMoE router API."""

    del max_route_blocks, max_padded_pairs, num_experts_plus_one, one
    torch.manual_seed(seed)
    return {
        "logits": torch.randn(
            num_tokens, num_experts, dtype=torch.float32, device=device
        ),
        "top_k": int(top_k),
        "block_m": int(block_m),
        "has_shared_expert": bool(has_shared_expert),
    }


alphamoe_fused_router_trace = TraceTemplate(
    op_type="moe_routing",
    name_prefix="alphamoe_fused_router",
    description=(
        "AlphaMoE logits-to-plan frontend: top-k (exact-tie order unspecified), "
        "selected-logit softmax, per-expert block padding, and expert-grouped "
        "route scatter in one cooperative SM100/SM103 kernel."
    ),
    axes={
        "num_tokens": Var(description="Number of routed tokens."),
        "num_experts": Const(abbrev="e", description="Number of experts."),
        "top_k": Const(abbrev="k", description="Routes per token."),
        "block_m": Const(abbrev="bm", description="Per-expert plan alignment."),
        "has_shared_expert": Const(
            abbrev="shared", description="Whether the last expert is forced."
        ),
        "max_route_blocks": Var(description="Allocated route-block capacity."),
        "max_padded_pairs": Var(description="Allocated padded-pair capacity."),
        "num_experts_plus_one": Var(description="num_experts + 1."),
        "one": Var(description="Singleton device-scalar extent."),
    },
    inputs={
        "logits": Tensor(
            ["num_tokens", "num_experts"],
            dtype="float32",
            description="Finite contiguous FP32 router logits.",
        ),
        "top_k": Scalar("int32"),
        "block_m": Scalar("int32"),
        "has_shared_expert": Scalar("bool"),
    },
    outputs={
        "topk_weights": Tensor(["num_tokens", "top_k"], dtype="float32"),
        "topk_ids": Tensor(["num_tokens", "top_k"], dtype="int32"),
        "sorted_token_ids": Tensor(["max_padded_pairs"], dtype="int32"),
        "expert_ids": Tensor(["max_route_blocks"], dtype="int32"),
        "num_tokens_post_padded": Tensor(["one"], dtype="int32"),
        "expert_counts": Tensor(["num_experts"], dtype="int32"),
        "expert_offsets": Tensor(["num_experts_plus_one"], dtype="int32"),
        "expert_scatter_offsets": Tensor(["num_experts"], dtype="int32"),
    },
    constraints=[
        "num_tokens > 0",
        "1 <= num_experts <= 512",
        "1 <= top_k <= min(num_experts, 16)",
        "1 <= block_m <= 16",
        "not has_shared_expert or top_k >= 2",
        "max_route_blocks == min(num_experts, num_tokens * top_k) + "
        "(num_tokens * top_k - min(num_experts, num_tokens * top_k)) // block_m",
        "max_padded_pairs == max_route_blocks * block_m",
        "num_experts_plus_one == num_experts + 1",
        "one == 1",
    ],
    tags=["status:experimental", "moe", "sm100", "sm103"],
    init=_alphamoe_fused_router_init,
)


# ---------------------------------------------------------------------------
# SM90 W4A16 latent-MoE routed-expert block (mxfp4 group-32 weights)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _w4a16_mxfp4_latent_routed_moe_reference(
    x,
    w13_packed,
    w13_scale,
    w2_packed,
    w2_scale,
    topk_ids,
    topk_weights,
    **_unused,
):
    """Reference for the W4A16 mxfp4-g32 latent routed-expert block.

    Exact mxfp4 dequant, gate/up GEMMs, the gated "situ" activation
    (``4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25)``) with one bf16 rounding of
    the activated intermediate, and the weighted combine, all with fp32
    accumulation.  Only slots with ``topk_ids < E_local`` contribute
    (rank-partial output).
    """
    num_local_experts, gated_rows, _ = w13_packed.shape
    inter = gated_rows // 2
    xf = x.to(torch.float32)
    ids = topk_ids.to(torch.int64)
    tw = topk_weights.to(torch.float32)
    acc = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for e in range(num_local_experts):
        rows, slots = torch.where(ids == e)
        if rows.numel() == 0:
            continue
        w13 = _unpack_fp4_e2m1(w13_packed[e]) * _ue8m0_to_float32(
            w13_scale[e]
        ).repeat_interleave(32, dim=-1)
        w2 = _unpack_fp4_e2m1(w2_packed[e]) * _ue8m0_to_float32(
            w2_scale[e]
        ).repeat_interleave(32, dim=-1)
        xe = xf[rows]
        g = xe @ w13[:inter].t()
        u = xe @ w13[inter:].t()
        h = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (
            25.0 * torch.tanh(u / 25.0)
        )
        h = h.to(torch.bfloat16).to(torch.float32)
        acc.index_add_(0, rows, (h @ w2.t()) * tw[rows, slots, None])
    return acc.to(torch.bfloat16)


cast(Any, _w4a16_mxfp4_latent_routed_moe_reference)._trace_reference_dependencies = (
    _unpack_fp4_e2m1,
    _ue8m0_to_float32,
)


w4a16_mxfp4_latent_routed_moe_trace = TraceTemplate(
    op_type="moe",
    name_prefix="w4a16_mxfp4_latent_routed_moe",
    description=(
        "One EP rank's W4A16 latent-MoE routed-expert block under given "
        "routing: grouped GEMMs over the local experts with mxfp4 group-32 "
        "weights, the gated situ activation, and the weighted combine "
        "(rank-partial output)."
    ),
    axes={
        "num_tokens": Var(description="Number of latent token rows."),
        "num_local_experts": Const(
            abbrev="e", description="Local (rank-resident) expert count."
        ),
        "latent_size": Const(abbrev="l", description="Latent hidden width."),
        "latent_packed": Const(
            abbrev="", description="latent_size / 2 packed uint8 columns."
        ),
        "latent_groups": Const(abbrev="", description="latent_size / 32 scale groups."),
        "gated_size": Const(
            abbrev="n",
            description="Stacked gate|up fc1 rows (2 * expert intermediate).",
        ),
        "inter_packed": Const(
            abbrev="", description="intermediate / 2 packed uint8 columns."
        ),
        "inter_groups": Const(abbrev="", description="intermediate / 32 scale groups."),
        "top_k": Const(abbrev="k", description="Routed slots per token."),
    },
    inputs={
        "x": Tensor(
            ["num_tokens", "latent_size"],
            dtype="bfloat16",
            description="Latent activations.",
        ),
        "w13_packed": Tensor(
            ["num_local_experts", "gated_size", "latent_packed"],
            dtype="uint8",
            description="fc1 mxfp4 codes, gate rows then up rows.",
        ),
        "w13_scale": Tensor(
            ["num_local_experts", "gated_size", "latent_groups"],
            dtype="uint8",
            description="fc1 ue8m0 group-32 scales.",
        ),
        "w2_packed": Tensor(
            ["num_local_experts", "latent_size", "inter_packed"],
            dtype="uint8",
            description="fc2 (down) mxfp4 codes.",
        ),
        "w2_scale": Tensor(
            ["num_local_experts", "latent_size", "inter_groups"],
            dtype="uint8",
            description="fc2 ue8m0 group-32 scales.",
        ),
        "topk_ids": Tensor(
            ["num_tokens", "top_k"],
            dtype="int32",
            description="GLOBAL expert ids; only ids < num_local_experts hit.",
        ),
        "topk_weights": Tensor(
            ["num_tokens", "top_k"],
            dtype="float32",
            description="Combine weights, consumed as-is.",
        ),
    },
    outputs={
        "out": Tensor(
            ["num_tokens", "latent_size"],
            dtype="bfloat16",
            description="Rank-partial weighted combine back to latent space.",
        ),
    },
    constraints=[
        "latent_size == latent_packed * 2",
        "latent_size == latent_groups * 32",
        "gated_size == inter_packed * 4",
        "gated_size == inter_groups * 64",
    ],
    reference=_w4a16_mxfp4_latent_routed_moe_reference,
    tags=["quantization:mxfp4_g32", "weights:w4a16", "routing:given"],
)
