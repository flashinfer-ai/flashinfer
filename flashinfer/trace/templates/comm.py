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

"""TraceTemplates for distributed communication ops."""

from typing import Any, cast

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


@torch.no_grad()
def _tp_moe_finalize_rmsnorm_reference(
    gemm2_permuted,
    expert_weights,
    expanded_idx_to_permuted_idx,
    norm_weight,
    eps,
    gain_center,
    weight_before_norm,
    topk_ids=None,
    **_unused,
):
    """Single-rank reference treating gathered GEMM2 rows as already reduced."""
    num_tokens, num_experts = expanded_idx_to_permuted_idx.shape
    hidden_size = norm_weight.shape[-1]
    indices = expanded_idx_to_permuted_idx.reshape(-1).to(torch.int64)
    valid = (indices >= 0) & (indices < gemm2_permuted.shape[0])
    if gemm2_permuted.shape[0] == 0:
        rows = gemm2_permuted.new_zeros((num_tokens, num_experts, hidden_size))
    else:
        rows = gemm2_permuted.index_select(
            0, indices.clamp(0, gemm2_permuted.shape[0] - 1)
        )[:, :hidden_size]
        rows = rows.reshape(num_tokens, num_experts, hidden_size)
        rows = rows.masked_fill(~valid.reshape(num_tokens, num_experts, 1), 0)
    rows = rows.to(torch.float32)
    valid_expert = None
    if norm_weight.ndim == 2:
        if topk_ids is None:
            raise ValueError("2-D norm_weight requires topk_ids")
        num_local_experts = norm_weight.shape[0]
        valid_expert = (topk_ids >= 0) & (topk_ids < num_local_experts)
        if num_local_experts == 0:
            scale = torch.zeros(
                (num_tokens, num_experts, hidden_size),
                dtype=torch.float32,
                device=norm_weight.device,
            )
        else:
            safe_ids = topk_ids.clamp(0, num_local_experts - 1).to(torch.int64)
            scale = norm_weight[safe_ids].to(torch.float32) + float(gain_center)
            scale = scale.masked_fill(~valid_expert.unsqueeze(-1), 0.0)
    else:
        scale = norm_weight.to(torch.float32) + float(gain_center)
    if weight_before_norm:
        rows = rows * scale
    inv_rms = torch.rsqrt(rows.square().mean(dim=-1, keepdim=True) + float(eps))
    normalized = rows * inv_rms
    if not weight_before_norm:
        normalized = normalized * scale
    weighted = normalized.mul(expert_weights.to(torch.float32).unsqueeze(-1))
    if valid_expert is not None:
        weighted = weighted.masked_fill(~valid_expert.unsqueeze(-1), 0.0)
    return weighted.sum(dim=1).to(torch.bfloat16)


tp_moe_finalize_rmsnorm_trace = TraceTemplate(
    op_type="tp_moe_finalize_rmsnorm",
    name_prefix="tp_moe_finalize_rmsnorm",
    description=(
        "Gather raw permuted GEMM2 rows, reduce them across TP ranks, apply "
        "per-expert RMSNorm, and perform the BF16- or FP32-routing-weighted "
        "finalize. The trace reference treats the gathered rows as already "
        "TP-reduced."
    ),
    axes={
        "num_tokens": Var(),
        "num_permuted_rows": Var(),
        "num_experts": Const(abbrev="e"),
        "hidden_size": Const(abbrev="h"),
        "hidden_size_padded": Const(abbrev="hp"),
    },
    inputs={
        "gemm2_permuted": Tensor(["num_permuted_rows", "hidden_size_padded"]),
        "expert_weights": Tensor(["num_tokens", "num_experts"]),
        "expanded_idx_to_permuted_idx": Tensor(
            ["num_tokens", "num_experts"], dtype="int32"
        ),
        "norm_weight": Tensor(["hidden_size"]),
        "eps": Scalar("float32"),
        "gain_center": Scalar("float32"),
        "weight_before_norm": Scalar("int32"),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_size"],
            dtype_from="gemm2_permuted",
            param="output",
        )
    },
    tags=["status:verified", "stage:comm", "fused", "tp4"],
    reference=_tp_moe_finalize_rmsnorm_reference,
)


tp_moe_finalize_rmsnorm_per_expert_trace = TraceTemplate(
    op_type="tp_moe_finalize_rmsnorm",
    name_prefix="tp_moe_finalize_rmsnorm_per_expert",
    description=(
        "Gather raw permuted GEMM2 rows, reduce them across TP ranks, apply "
        "per-expert RMSNorm with an FP32 per-expert scale table indexed by "
        "topk_ids, and perform the BF16- or FP32-routing-weighted finalize. "
        "The trace reference treats the gathered rows as already TP-reduced."
    ),
    axes={
        "num_tokens": Var(),
        "num_permuted_rows": Var(),
        "num_experts": Const(abbrev="e"),
        "num_local_experts": Const(abbrev="le"),
        "hidden_size": Const(abbrev="h"),
        "hidden_size_padded": Const(abbrev="hp"),
    },
    inputs={
        "gemm2_permuted": Tensor(["num_permuted_rows", "hidden_size_padded"]),
        "expert_weights": Tensor(["num_tokens", "num_experts"]),
        "expanded_idx_to_permuted_idx": Tensor(
            ["num_tokens", "num_experts"], dtype="int32"
        ),
        "norm_weight": Tensor(["num_local_experts", "hidden_size"], dtype="float32"),
        "topk_ids": Tensor(["num_tokens", "num_experts"], dtype="int32"),
        "eps": Scalar("float32"),
        "gain_center": Scalar("float32"),
        "weight_before_norm": Scalar("int32"),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_size"],
            dtype_from="gemm2_permuted",
            param="output",
        )
    },
    tags=["status:verified", "stage:comm", "fused", "tp4"],
    reference=_tp_moe_finalize_rmsnorm_reference,
)


def tp_moe_finalize_rmsnorm_trace_dispatch(**kwargs):
    norm_weight = kwargs.get("norm_weight")
    if norm_weight is not None:
        per_expert = norm_weight.ndim == 2
    else:
        per_expert = kwargs.get("topk_ids") is not None or "num_local_experts" in kwargs
    if per_expert:
        return tp_moe_finalize_rmsnorm_per_expert_trace
    return tp_moe_finalize_rmsnorm_trace


tp_moe_finalize_rmsnorm_trace_dispatch.templates = (  # type: ignore[attr-defined]
    tp_moe_finalize_rmsnorm_trace,
    tp_moe_finalize_rmsnorm_per_expert_trace,
)


@torch.no_grad()
def _allreduce_fusion_reference(
    input: torch.Tensor,
    workspace,
    pattern: int,
    launch_with_pdl: bool = False,
    trigger_completion_at_end: bool = True,
    output=None,
    residual_out=None,
    norm_out=None,
    quant_out=None,
    scale_out=None,
    residual_in=None,
    rms_gamma=None,
    rms_eps: float = 1e-6,
    weight_bias: float = 0.0,
    **_unused,
):
    """Single-rank reference for allreduce_fusion.

    AllReduce is a no-op in a single-process reference (the kernel under
    test normally sums across ranks). This reference therefore treats
    ``input`` as the already-reduced tensor and models the *fusion* side
    of the op:

    - pattern 0 (kAllReduce): passthrough input.
    - pattern 1 (kARResidualRMSNorm): ``residual_out = input + residual_in``;
      ``norm_out = rmsnorm(residual_out, weight_bias + rms_gamma, rms_eps)``.
      ``weight_bias=0`` is standard RMSNorm; ``weight_bias=1`` is Gemma /
      Qwen3.5 style (``(1 + gamma) * x * rsqrt(...)``).

    Quantized / MoE patterns (>= 2) are outside the single-rank scope —
    this reference raises ``NotImplementedError`` for them and callers
    should exercise the real multi-rank kernel for coverage.
    """
    if pattern == 0:
        out = input.clone()
        if output is not None:
            output.copy_(out)
        return out
    if pattern == 1:
        if residual_in is None or rms_gamma is None:
            raise ValueError(
                "pattern=1 (kARResidualRMSNorm) requires residual_in and rms_gamma"
            )
        pre = input.to(torch.float32) + residual_in.to(torch.float32)
        inv_rms = torch.rsqrt(pre.pow(2).mean(dim=-1, keepdim=True) + float(rms_eps))
        normed = (pre * inv_rms) * (float(weight_bias) + rms_gamma.to(torch.float32))
        pre_dtype = pre.to(input.dtype)
        normed_dtype = normed.to(input.dtype)
        if residual_out is not None:
            residual_out.copy_(pre_dtype)
        if norm_out is not None:
            norm_out.copy_(normed_dtype)
        return normed_dtype
    raise NotImplementedError(
        f"allreduce_fusion reference does not model pattern={pattern} "
        "(quantized / MoE patterns are multi-rank-only)"
    )


def _allreduce_fusion_init(
    *,
    num_tokens: int,
    hidden_dim: int = 4096,
    pattern: int = 1,  # AR + Residual + RMSNorm
    device: str = "cuda",
    seed: int = 0,
):
    """Build per-rank inputs for ``allreduce_fusion``.

    Note: ``workspace`` is an opaque multi-rank IPC handle and is **not**
    initialized here — the caller must construct it (see
    ``tests/comm/`` for end-to-end multi-rank examples). This init returns
    everything else needed for the AR+Residual+RMSNorm fusion path
    (pattern=1).
    """
    torch.manual_seed(seed)
    inp = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device=device)
    residual = torch.randn_like(inp)
    rms_gamma = torch.randn(hidden_dim, dtype=torch.bfloat16, device=device)
    return {
        "input": inp,
        "residual_in": residual,
        "rms_gamma": rms_gamma,
        "rms_eps": 1e-6,
        "pattern": int(pattern),
    }


allreduce_fusion_trace = TraceTemplate(
    op_type="comm",
    name_prefix="allreduce_fusion",
    description=(
        "TRT-LLM / MNNVL fused AllReduce + (Residual + RMSNorm + optional "
        "FP8/FP4 Quantize). The reference models the fusion side of the op "
        "under the assumption that the input has already been reduced "
        "(AllReduce is a no-op single-rank); multi-rank correctness is "
        "exercised by tests/comm/."
    ),
    axes={
        "num_tokens": Var(description="Token count along dim 0."),
        "hidden_dim": Const(abbrev="h"),
    },
    inputs={
        "input": Tensor(
            ["num_tokens", "hidden_dim"],
            description="Pre-reduction token activations (this rank's shard).",
        ),
        "workspace": Scalar(
            "int64",
            description=(
                "AllReduceFusionWorkspace handle (opaque to the trace; "
                "its shape/content are backend-specific)."
            ),
        ),
        "pattern": Scalar(
            "int32",
            description=(
                "AllReduceFusionPattern enum: 0=AllReduce, "
                "1=AR+Residual+RMSNorm, 2..5=with FP8/FP4 quant, "
                "6=MoE reduction, 7=MoE finalize."
            ),
        ),
        "residual_in": Tensor(
            ["num_tokens", "hidden_dim"],
            optional=True,
            description="Residual to add (patterns 1..5).",
        ),
        "rms_gamma": Tensor(
            ["hidden_dim"],
            optional=True,
            description="RMSNorm weight (patterns 1..5).",
        ),
        "rms_eps": Scalar("float32", optional=True),
        "weight_bias": Scalar(
            "float32",
            optional=True,
            description=(
                "Bias added to rms_gamma before scaling. 0.0 (default) is "
                "standard RMSNorm; 1.0 selects Gemma / Qwen3.5 RMSNorm "
                "((1 + gamma) * x * rsqrt(...))."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_dim"],
            dtype_from="input",
            description="Main output; semantics depend on pattern.",
        ),
    },
    tags=["status:verified", "stage:comm", "fused"],
    reference=_allreduce_fusion_reference,
    init=_allreduce_fusion_init,
)


# ── DCP all-to-all (context-parallel attention reduction) ────────────────────


@torch.no_grad()
def _decode_cp_a2a_alltoall_reference(
    partial_o: torch.Tensor,
    softmax_stats: torch.Tensor,
    workspace,
    cp_rank: int,
    cp_size: int,
    enable_pdl=None,
    **_unused,
):
    """Single-rank reference for the DCP all-to-all.

    The kernel is a multi-rank exchange: each rank sends its
    ``partial_o[..., peer, :]`` slice to the corresponding peer and
    receives the gathered contributions. In a single-process reference we
    return ``partial_o`` and ``softmax_stats`` unchanged — the trace
    captures the schema; multi-rank correctness is tested under
    ``tests/comm/``.
    """
    return partial_o.clone(), softmax_stats.clone()


def _decode_cp_a2a_alltoall_init(
    *,
    batch_dim: int,
    cp_size: int,
    head_dim: int = 128,
    stats_dim: int = 2,
    ws_elems_per_rank: int = 1,
    cp_rank: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build per-rank inputs for ``decode_cp_a2a_alltoall``.

    Like ``allreduce_fusion``, the ``workspace`` is a multi-rank IPC
    handle and not constructed here. ``cp_rank``/``cp_size`` default to
    a single-rank dummy invocation.
    """
    torch.manual_seed(seed)
    partial_o = torch.randn(
        batch_dim, cp_size, head_dim, dtype=torch.bfloat16, device=device
    )
    softmax_stats = torch.randn(
        batch_dim, cp_size, stats_dim, dtype=torch.float32, device=device
    )
    workspace = torch.zeros(
        cp_size, ws_elems_per_rank, dtype=torch.int64, device=device
    )
    return {
        "partial_o": partial_o,
        "softmax_stats": softmax_stats,
        "workspace": workspace,
        "cp_rank": int(cp_rank),
        "cp_size": int(cp_size),
    }


decode_cp_a2a_alltoall_trace = TraceTemplate(
    op_type="comm",
    name_prefix="decode_cp_a2a_alltoall",
    description=(
        "Context-parallel attention all-to-all reduction. Each rank ships "
        "its ``partial_o[..., peer, :]`` slice to peer ``peer`` and "
        "receives all peers' contributions in return. Used during paged "
        "decode with context-parallelism. Single-rank reference is a "
        "passthrough; multi-rank correctness is exercised by tests/comm."
    ),
    axes={
        "batch_dim": Var(description="Leading batch dimension(s)."),
        "cp_size": Var(description="Context-parallel group size."),
        "head_dim": Const(abbrev="d"),
        "stats_dim": Const(
            description="Softmax stats trailing dim (>=2, even).", abbrev="s"
        ),
        "ws_elems_per_rank": Var(),
    },
    inputs={
        "partial_o": Tensor(
            ["batch_dim", "cp_size", "head_dim"],
            description="Per-rank partial attention outputs [..., cp_size, D].",
        ),
        "softmax_stats": Tensor(
            ["batch_dim", "cp_size", "stats_dim"],
            description="Per-rank softmax stats [..., cp_size, S].",
        ),
        "workspace": Tensor(["cp_size", "ws_elems_per_rank"], dtype="int64"),
        "cp_rank": Scalar("int32"),
        "cp_size": Scalar("int32"),
    },
    outputs={
        "partial_o_out": Tensor(
            ["batch_dim", "cp_size", "head_dim"], dtype_from="partial_o"
        ),
        "softmax_stats_out": Tensor(
            ["batch_dim", "cp_size", "stats_dim"], dtype_from="softmax_stats"
        ),
    },
    tags=["status:verified", "stage:comm"],
    reference=_decode_cp_a2a_alltoall_reference,
    init=_decode_cp_a2a_alltoall_init,
)


# ── PCIe IPC all-reduce (intra-node, no NVLink) ──────────────────────────────


@torch.no_grad()
def _pcie_ipc_all_reduce_reference(
    inp: torch.Tensor,
    *,
    out: torch.Tensor = None,
    config=None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Single-rank reference: an all-reduce over one rank is the identity.

    Same modelling choice as ``allreduce_fusion`` above -- the trace runs in a
    single process, so the cross-rank reduction cannot be exercised here.
    Multi-rank correctness is covered by
    ``tests/comm/test_pcie_ipc_all_reduce.py``, which compares against NCCL at
    zero tolerance.
    """
    return inp.clone() if out is None else out.copy_(inp)


def _pcie_ipc_all_reduce_init(
    *,
    num_tokens: int,
    hidden_dim: int = 6144,
    device: str = "cuda",
    seed: int = 0,
):
    """Build this rank's input for ``PcieIpcAllReduceWorkspace.all_reduce``.

    The workspace itself is an opaque multi-rank IPC handle bound to ``self``
    and is not built here; see ``tests/comm/test_pcie_ipc_all_reduce.py``.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    return {
        "inp": torch.randn(
            num_tokens,
            hidden_dim,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
    }


pcie_ipc_all_reduce_trace = TraceTemplate(
    op_type="comm",
    name_prefix="pcie_ipc_all_reduce",
    description=(
        "Custom all-reduce for intra-node PCIe machines without NVLink. The "
        "launch configuration follows the payload in bytes -- a seed default "
        "until the workspace is tuned on the machine it runs on -- so the "
        "traced axes are the ones that select it."
    ),
    axes={
        "num_tokens": Var(description="Token count along dim 0."),
        "hidden_dim": Const(abbrev="h"),
    },
    inputs={
        "inp": Tensor(
            ["num_tokens", "hidden_dim"],
            description="Pre-reduction token activations (this rank's shard).",
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "hidden_dim"],
            dtype_from="inp",
            description="Reduced activations.",
        ),
    },
    tags=["status:verified", "stage:comm"],
    reference=_pcie_ipc_all_reduce_reference,
    init=_pcie_ipc_all_reduce_init,
)


# ── Low-precision Ulysses A2A (flashinfer.comm._ulysses_lowp) ────────────────
#
# Quantization primitives around the sequence->head all-to-all of Ulysses
# attention: INT8 Q/K on SageAttention2's global 32/64-token grids, FP8 V per
# channel, packed into a destination-major uint8 payload (ABI v3), and the
# receiver-side unpack into the pre-quantized operands SageAttention consumes.
# Shapes below use the MiniMax-H3 deployment as defaults (56 heads, D=128,
# Ulysses P=8, shard L=4736 = 37 x 128).


def _ulysses_lowp_amax_check(
    reference_outputs,
    actual_outputs,
    *,
    rtol=None,
    atol=None,
    max_mismatch_pct=0.0,
    min_cos_sim=None,
):
    from flashinfer.trace import default_check

    # Reductions over bf16/fp16 values converted to fp32: only the fp32
    # summation order differs from torch, so the tolerance is a few ULPs of the
    # channel sums (tests/comm/test_ulysses_lowp.py uses the same oracle).
    rtol = 1e-3 if rtol is None else rtol
    atol = 1e-2 if atol is None else atol
    return default_check(
        reference_outputs,
        actual_outputs,
        rtol=rtol,
        atol=atol,
        max_mismatch_pct=max_mismatch_pct,
        min_cos_sim=min_cos_sim,
    )


@torch.no_grad()
def _ulysses_lowp_k_sum_v_amax_reference(k, v, **_unused):
    """Per-(batch, head, channel) fp32 K sum and V |max| over the local shard."""
    return k.float().sum(dim=1), v.float().abs().amax(dim=1)


def _ulysses_lowp_k_sum_v_amax_init(
    *,
    batch: int = 1,
    local_sequence: int = 4736,
    num_heads: int = 56,
    head_dim: int = 128,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.comm._ulysses_lowp.k_sum_v_amax`` (one
    MiniMax-H3 Ulysses shard at P=8)."""
    torch.manual_seed(seed)
    k = torch.randn(
        batch, local_sequence, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    return {"k": k, "v": torch.randn_like(k)}


cast(Any, _ulysses_lowp_k_sum_v_amax_init)._trace_init_const_axes = (
    "num_heads",
    "head_dim",
)


ulysses_lowp_k_sum_v_amax_trace = TraceTemplate(
    op_type="comm",
    name_prefix="ulysses_lowp_k_sum_v_amax",
    description=(
        "Local statistics for low-precision Ulysses A2A: per-channel K sum and "
        "V absolute maximum over this rank's sequence shard (two-stage, "
        "deterministic fp32 reduction). The caller AllGathers them to form "
        "the global K mean and V scale."
    ),
    axes={
        "batch": Var(),
        "local_sequence": Var(description="Tokens on this rank's shard."),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d", description="Head dimension, 64 or 128."),
    },
    inputs={
        "k": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
        "v": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
    },
    outputs={
        "k_sum": Tensor(["batch", "num_heads", "head_dim"], dtype="float32"),
        "v_amax": Tensor(["batch", "num_heads", "head_dim"], dtype="float32"),
    },
    constraints=["head_dim in [64, 128]"],
    tags=["status:verified", "stage:comm"],
    reference=_ulysses_lowp_k_sum_v_amax_reference,
    check=_ulysses_lowp_amax_check,
    init=_ulysses_lowp_k_sum_v_amax_init,
)


def _ulysses_lowp_grouped_amax_reference(x, group, rank, world_size, mean=None):
    """Global-grid grouped |x| (or |x - mean|) amax of this rank's shard: slot
    s holds global group ``group_first + s``, floored at 1e-7; untouched slots
    of the ``slots(L, group)`` allocation stay zero."""
    batch, local_sequence, num_heads, _ = x.shape
    slots = (local_sequence + 2 * group - 2) // group
    group_first = (rank * local_sequence) // group
    group_last = (rank * local_sequence + local_sequence - 1) // group
    xf = x.float()
    if mean is not None:
        xf = xf - mean.float().unsqueeze(1)
    out = torch.zeros(batch, num_heads, slots, dtype=torch.float32, device=x.device)
    for slot, g in enumerate(range(group_first, group_last + 1)):
        lo = max(g * group, rank * local_sequence) - rank * local_sequence
        hi = min((g + 1) * group, (rank + 1) * local_sequence) - rank * local_sequence
        out[:, :, slot] = xf[:, lo:hi].abs().amax(dim=(1, 3)).clamp_(min=1e-7)
    return out


@torch.no_grad()
def _ulysses_lowp_q_grouped_amax_reference(q, rank, world_size, **_unused):
    return _ulysses_lowp_grouped_amax_reference(q, 32, rank, world_size)


# The rendered reference source must be self-contained (see
# _render_reference_source): declare the shared helper as a dependency.
cast(Any, _ulysses_lowp_q_grouped_amax_reference)._trace_reference_dependencies = (
    _ulysses_lowp_grouped_amax_reference,
)


def _ulysses_lowp_q_grouped_amax_init(
    *,
    batch: int = 1,
    local_sequence: int = 4736,
    q_slots: int = 0,  # derived
    num_heads: int = 56,
    head_dim: int = 128,
    rank: int = 0,
    world_size: int = 8,
    device: str = "cuda",
    seed: int = 0,
):
    del q_slots  # derived from local_sequence: slots(L, 32)
    torch.manual_seed(seed)
    q = torch.randn(
        batch, local_sequence, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    return {"q": q, "rank": int(rank), "world_size": int(world_size)}


cast(Any, _ulysses_lowp_q_grouped_amax_init)._trace_init_const_axes = (
    "num_heads",
    "head_dim",
    "world_size",
)


ulysses_lowp_q_grouped_amax_trace = TraceTemplate(
    op_type="comm",
    name_prefix="ulysses_lowp_q_grouped_amax",
    description=(
        "Per-32-token-group |Q| amax on the GLOBAL sequence grid for this "
        "rank's shard (SageAttention2 per-warp Q scale); slot s is global "
        "group group_first(rank)+s."
    ),
    axes={
        "batch": Var(),
        "local_sequence": Var(),
        "q_slots": Var(description="slots(local_sequence, 32) allocation."),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d", description="Head dimension, 64 or 128."),
        "world_size": Const(abbrev="p", description="Ulysses group size."),
    },
    inputs={
        "q": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
        "rank": Scalar("int32"),
        "world_size": Scalar("int32"),
    },
    outputs={
        "amax": Tensor(["batch", "num_heads", "q_slots"], dtype="float32"),
    },
    constraints=["head_dim in [64, 128]", "q_slots == (local_sequence + 62) // 32"],
    tags=["status:verified", "stage:comm"],
    reference=_ulysses_lowp_q_grouped_amax_reference,
    check=_ulysses_lowp_amax_check,
    init=_ulysses_lowp_q_grouped_amax_init,
)


@torch.no_grad()
def _ulysses_lowp_k_grouped_amax_reference(
    k, k_mean_global, rank, world_size, used_sequence=None, **_unused
):
    """Grouped |K - k_mean| amax with the API's live-prefix repair: when the
    packed sequence carries a zero tail in rows ``[used_sequence, S)``, the ONE
    64-token group mixing live and padded rows is reduced over its live rows
    only (a zero row would contribute |0 - k_mean|); fully padded groups keep
    the plain value and are never consumed."""
    out = _ulysses_lowp_grouped_amax_reference(
        k, 64, rank, world_size, mean=k_mean_global
    )
    local_sequence = k.shape[1]
    global_sequence = local_sequence * world_size
    if (
        used_sequence is None
        or used_sequence >= global_sequence
        or used_sequence % 64 == 0
    ):
        return out
    tail_group = (used_sequence - 1) // 64
    group_first = (rank * local_sequence) // 64
    group_last = (rank * local_sequence + local_sequence - 1) // 64
    if not group_first <= tail_group <= group_last:
        return out
    lo = max(tail_group * 64, rank * local_sequence) - rank * local_sequence
    hi = min(used_sequence, (rank + 1) * local_sequence) - rank * local_sequence
    if hi > lo:
        kc = k[:, lo:hi].float() - k_mean_global.float().unsqueeze(1)
        out[:, :, tail_group - group_first] = kc.abs().amax(dim=(1, 3)).clamp_(min=1e-7)
    else:
        out[:, :, tail_group - group_first] = 1e-7
    return out


cast(Any, _ulysses_lowp_k_grouped_amax_reference)._trace_reference_dependencies = (
    _ulysses_lowp_grouped_amax_reference,
)


def _ulysses_lowp_k_grouped_amax_init(
    *,
    batch: int = 1,
    local_sequence: int = 4736,
    k_slots: int = 0,  # derived
    num_heads: int = 56,
    head_dim: int = 128,
    rank: int = 0,
    world_size: int = 8,
    device: str = "cuda",
    seed: int = 0,
):
    del k_slots  # derived from local_sequence: slots(L, 64)
    torch.manual_seed(seed)
    k = torch.randn(
        batch, local_sequence, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_mean_global = k.float().mean(dim=1).to(k.dtype).contiguous()
    return {
        "k": k,
        "k_mean_global": k_mean_global,
        "rank": int(rank),
        "world_size": int(world_size),
    }


cast(Any, _ulysses_lowp_k_grouped_amax_init)._trace_init_const_axes = (
    "num_heads",
    "head_dim",
    "world_size",
)


ulysses_lowp_k_grouped_amax_trace = TraceTemplate(
    op_type="comm",
    name_prefix="ulysses_lowp_k_grouped_amax",
    description=(
        "Per-64-token-group |K - k_mean| amax on the GLOBAL sequence grid for "
        "this rank's shard (SageAttention2 smooth-K per-block scale). "
        "``used_sequence`` repairs the one group that mixes live and "
        "zero-padded rows."
    ),
    axes={
        "batch": Var(),
        "local_sequence": Var(),
        "k_slots": Var(description="slots(local_sequence, 64) allocation."),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d", description="Head dimension, 64 or 128."),
        "world_size": Const(abbrev="p", description="Ulysses group size."),
    },
    inputs={
        "k": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
        "k_mean_global": Tensor(
            ["batch", "num_heads", "head_dim"],
            description="Global K channel mean in K's dtype.",
        ),
        "rank": Scalar("int32"),
        "world_size": Scalar("int32"),
        "used_sequence": Scalar("int32", optional=True),
    },
    outputs={
        "amax": Tensor(["batch", "num_heads", "k_slots"], dtype="float32"),
    },
    constraints=["head_dim in [64, 128]", "k_slots == (local_sequence + 126) // 64"],
    tags=["status:verified", "stage:comm"],
    reference=_ulysses_lowp_k_grouped_amax_reference,
    check=_ulysses_lowp_amax_check,
    init=_ulysses_lowp_k_grouped_amax_init,
)


ulysses_lowp_quant_qkv_pack_trace = TraceTemplate(
    op_type="comm",
    name_prefix="ulysses_lowp_quant_qkv_pack",
    description=(
        "Split-path quantize+pack of one Ulysses shard with externally "
        "finalized per-group Q/K amax (stats protocol 2: groups may straddle "
        "ranks and were max-merged / derived across the group). Byte contract validated in "
        "tests/comm/test_ulysses_lowp.py."
    ),
    axes={
        "batch": Var(),
        "local_sequence": Var(),
        "q_slots": Var(),
        "k_slots": Var(),
        "chunk_bytes": Var(),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d", description="Head dimension, 64 or 128."),
        "world_size": Const(abbrev="p", description="Ulysses group size."),
    },
    inputs={
        "q": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
        "k": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
        "v": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
        "k_mean_global": Tensor(["batch", "num_heads", "head_dim"]),
        "q_amax_final": Tensor(["batch", "num_heads", "q_slots"]),
        "k_amax_final": Tensor(["batch", "num_heads", "k_slots"]),
        "v_scale_global": Tensor(["batch", "num_heads", "head_dim"]),
        "rank": Scalar("int32"),
        "world_size": Scalar("int32"),
    },
    outputs={
        "payload": Tensor(["world_size", "chunk_bytes"], dtype="uint8"),
    },
    constraints=[
        "head_dim in [64, 128]",
        "q_slots == (local_sequence + 62) // 32",
        "k_slots == (local_sequence + 126) // 64",
        # chunk_bytes = round_up(3*B*L*(H/P)*D + 4*B*(H/P)*(q_slots+k_slots), 128)
    ],
    tags=["stage:comm", "quantization:float8_e4m3fn"],
)


ulysses_lowp_unpack_for_sage_trace = TraceTemplate(
    op_type="comm",
    name_prefix="ulysses_lowp_unpack_for_sage",
    description=(
        "Receiver side of the low-precision Ulysses A2A: rebuild this rank's "
        "heads over the full logical sequence from the received per-source "
        "chunks -- INT8 Q/K [B,S,h,D], FP8 V in SageAttention's 16-token "
        "permuted [B,D,h,padded_S] layout, and the fp32 Q/K group scales at "
        "the consumer's width. Pure byte movement; validated bit-for-bit in "
        "tests/comm/test_ulysses_lowp.py."
    ),
    axes={
        "batch_size": Var(),
        "local_sequence": Var(),
        "logical_sequence": Var(description="local_sequence * world_size."),
        "padded_sequence": Var(description="ceil(logical_sequence / 64) * 64."),
        "q_scale_width": Var(),
        "k_scale_width": Var(),
        "chunk_bytes": Var(),
        "local_heads": Const(abbrev="h", description="Heads this rank attends."),
        "head_dim": Const(abbrev="d", description="Head dimension, 64 or 128."),
        "world_size": Const(abbrev="p", description="Ulysses group size."),
    },
    inputs={
        "recv_u8": Tensor(
            ["world_size", "chunk_bytes"],
            description="Received payload; row s came from source rank s.",
        ),
        "batch_size": Scalar("int32"),
        "local_sequence": Scalar("int32"),
        "local_heads": Scalar("int32"),
        "head_dim": Scalar("int32"),
        "world_size": Scalar("int32"),
        "aligned": Scalar("int32", optional=True),
        "scale_sequence": Scalar("int32", optional=True),
    },
    outputs={
        "q_int8": Tensor(
            ["batch_size", "logical_sequence", "local_heads", "head_dim"],
            dtype="int8",
        ),
        "k_int8": Tensor(
            ["batch_size", "logical_sequence", "local_heads", "head_dim"],
            dtype="int8",
        ),
        "v_fp8_packed": Tensor(
            ["batch_size", "head_dim", "local_heads", "padded_sequence"],
            dtype="float8_e4m3fn",
        ),
        "q_scale": Tensor(
            ["batch_size", "local_heads", "q_scale_width"], dtype="float32"
        ),
        "k_scale": Tensor(
            ["batch_size", "local_heads", "k_scale_width"], dtype="float32"
        ),
    },
    constraints=[
        "head_dim in [64, 128]",
        "logical_sequence == local_sequence * world_size",
        "padded_sequence == (logical_sequence + 63) // 64 * 64",
        "q_scale_width % 4 == 0",
        "0 < q_scale_width <= (logical_sequence + 127) // 128 * 4",
        "0 < k_scale_width <= (logical_sequence + 63) // 64",
        "q_scale_width == (k_scale_width + 1) // 2 * 4",
        # chunk_bytes = round_up(3*B*L*local_heads*D + 4*B*local_heads*(slots(L,32)+slots(L,64)), 128)
    ],
    tags=["stage:comm"],
)


class _UlyssesQKVTraceTemplate(TraceTemplate):
    """Read prepared QKV metadata without preparing or running collectives."""

    def build_fi_trace_fn(self, fi_api):
        build_definition = super().build_fi_trace_fn(fi_api)

        def fi_trace(save_dir=None, name=None, **kwargs):
            kwargs = dict(kwargs)
            workspace = kwargs.get("workspace")
            if workspace is None:
                raise ValueError(
                    "scatter_qkv tracing requires prepared workspace metadata"
                )
            kwargs["world_size"] = workspace.world_size
            kwargs["used_sequence"] = workspace.used_sequence
            return build_definition(save_dir=save_dir, name=name, **kwargs)

        return fi_trace


def _make_ulysses_scatter_qkv_trace(layout):
    sm90 = layout == "sage2_sm90"
    q_tile, k_group, v_alignment = (64, 128, 128) if sm90 else (128, 64, 64)
    return _UlyssesQKVTraceTemplate(
        op_type="comm",
        name_prefix=f"ulysses_scatter_qkv_{layout}",
        description=(
            "Distributed SageAttention2 QKV preparation: local statistics, one "
            "FP32 NCCL AllGather, rank-ordered statistics finalization, quantize/pack, "
            "one uint8 NCCL AllToAll through exchange_chunks, and unpack. "
            "Requires an existing communicator "
            "and prepare_qkv workspace on every rank, in the same collective order. "
            "This schema describes a distributed operation; it has no single-GPU "
            "reference or automatic process-group/workspace initializer. Returned "
            "UlyssesQKV fields are listed in tuple order; when out is supplied, its "
            "six tensors are filled and the same result record is returned. Input "
            "rows outside the global used_sequence prefix must already be zero."
        ),
        axes={
            "batch": Var(),
            "local_sequence": Var(),
            "logical_sequence": Var(),
            "padded_sequence": Var(),
            "local_heads": Var(),
            "q_scale_width": Var(),
            "k_scale_width": Var(),
            "num_heads": Const(abbrev="h"),
            "head_dim": Const(abbrev="d"),
            "world_size": Const(abbrev="p"),
            # Identical tensor shapes can carry different valid prefixes.
            "used_sequence": Const(abbrev="u"),
        },
        inputs={
            "q": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
            "k": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
            "v": Tensor(["batch", "local_sequence", "num_heads", "head_dim"]),
            "world_size": Scalar(
                "int32",
                optional=True,
                description="Prepared workspace metadata, not a scatter_qkv argument.",
            ),
            "used_sequence": Scalar(
                "int32",
                optional=True,
                description="Prepared global live prefix, not a scatter_qkv argument.",
            ),
        },
        outputs={
            "q": Tensor(
                ["batch", "logical_sequence", "local_heads", "head_dim"],
                dtype="int8",
            ),
            "k": Tensor(
                ["batch", "logical_sequence", "local_heads", "head_dim"],
                dtype="int8",
            ),
            "v": Tensor(
                ["batch", "head_dim", "local_heads", "padded_sequence"],
                dtype="float8_e4m3fn",
                description=f"SageAttention2 packed V layout: {layout}.",
            ),
            "q_scale": Tensor(
                ["batch", "local_heads", "q_scale_width"], dtype="float32"
            ),
            "k_scale": Tensor(
                ["batch", "local_heads", "k_scale_width"], dtype="float32"
            ),
            "v_scale": Tensor(["batch", "local_heads", "head_dim"], dtype="float32"),
            "layout": Scalar("string", description=f"Always {layout!r}."),
            "logical_sequence": Scalar(
                "int32", description="world_size * local_sequence."
            ),
            "used_sequence": Scalar(
                "int32", description="Prepared global live prefix."
            ),
            "input_dtype": Scalar("dtype", description="Original Q/K/V dtype."),
        },
        constraints=[
            "batch > 0",
            "local_sequence > 0",
            "num_heads > 0",
            "head_dim in [64, 128]",
            "world_size in [2, 4, 8]",
            "num_heads % world_size == 0",
            "local_heads == num_heads // world_size",
            "logical_sequence == world_size * local_sequence",
            "0 < used_sequence <= logical_sequence",
            f"padded_sequence == (logical_sequence + {v_alignment - 1}) // {v_alignment} * {v_alignment}",
            f"q_scale_width == (used_sequence + {q_tile - 1}) // {q_tile} * 4",
            f"k_scale_width == (used_sequence + {k_group - 1}) // {k_group}",
        ],
        tags=[
            "stage:comm",
            "distributed:multi-rank",
            "transport:nccl",
            "quantization:sage2",
            f"layout:{layout}",
        ],
    )


ulysses_scatter_qkv_sm90_trace = _make_ulysses_scatter_qkv_trace("sage2_sm90")
ulysses_scatter_qkv_sm120_trace = _make_ulysses_scatter_qkv_trace("sage2_sm89_sm120")


def ulysses_scatter_qkv_trace_dispatch(save_dir=None, name=None, **kwargs):
    """Select by prepared layout; never inspect a GPU or create a process group."""
    workspace = kwargs.get("workspace")
    if workspace is None:
        raise ValueError("scatter_qkv tracing requires prepared workspace metadata")
    if workspace.layout == "sage2_sm90":
        return ulysses_scatter_qkv_sm90_trace
    if workspace.layout == "sage2_sm89_sm120":
        return ulysses_scatter_qkv_sm120_trace
    raise ValueError(f"Unsupported Ulysses QKV trace layout: {workspace.layout!r}")


ulysses_scatter_qkv_trace_dispatch.templates = (  # type: ignore[attr-defined]
    ulysses_scatter_qkv_sm90_trace,
    ulysses_scatter_qkv_sm120_trace,
)


def _pcie_ipc_collective_templates(collective, input_rows, output_rows):
    # The group size belongs to the workspace, not the call signature. Finite
    # templates preserve it as a Const and remain discoverable by trace tooling.
    operation = "all-gather" if collective == "all_gather" else "SUM reduce-scatter"
    return {
        world_size: TraceTemplate(
            op_type="comm",
            name_prefix=f"pcie_ipc_{collective}_tp{world_size}",
            description=(
                f"PCIe IPC {operation} with rank-major shards. "
                "This is a per-rank metadata schema; "
                "execution requires a collectively initialized workspace."
            ),
            axes={
                "local_rows": Var(description="Rows in one rank's shard."),
                "total_rows": Var(description="Rows across all rank-major shards."),
                "hidden_dim": Const(abbrev="h"),
                "world_size": Const(value=world_size, abbrev=""),
            },
            inputs={"inp": Tensor([input_rows, "hidden_dim"])},
            outputs={
                "output": Tensor(
                    [output_rows, "hidden_dim"], param="out", dtype_from="inp"
                )
            },
            constraints=["total_rows == world_size * local_rows"],
            tags=["stage:comm"],
            # A local tensor alone cannot define a distributed reference/init.
        )
        for world_size in (2, 4, 8)
    }


_pcie_ipc_all_gather_templates = _pcie_ipc_collective_templates(
    "all_gather", "local_rows", "total_rows"
)
_pcie_ipc_reduce_scatter_templates = _pcie_ipc_collective_templates(
    "reduce_scatter", "total_rows", "local_rows"
)


def _pcie_ipc_collective_trace_dispatch(templates, kwargs):
    world_size = getattr(kwargs.get("self"), "world_size", None)
    if world_size not in templates:
        raise ValueError(
            "PCIe IPC collective tracing requires a bound workspace with "
            "world_size 2, 4, or 8; use fi_trace(workspace.all_gather, inp=...) "
            "or fi_trace(workspace.reduce_scatter, inp=...)."
        )
    return templates[world_size]


def pcie_ipc_all_gather_trace_dispatch(**kwargs):
    return _pcie_ipc_collective_trace_dispatch(_pcie_ipc_all_gather_templates, kwargs)


def pcie_ipc_reduce_scatter_trace_dispatch(**kwargs):
    return _pcie_ipc_collective_trace_dispatch(
        _pcie_ipc_reduce_scatter_templates, kwargs
    )


pcie_ipc_all_gather_trace_dispatch.templates = tuple(  # type: ignore[attr-defined]
    _pcie_ipc_all_gather_templates.values()
)
pcie_ipc_reduce_scatter_trace_dispatch.templates = tuple(  # type: ignore[attr-defined]
    _pcie_ipc_reduce_scatter_templates.values()
)


# ── Fused NCCL-LSA DCP all-to-all + LSE reduce ───────────────────────────────


@torch.no_grad()
def _decode_cp_a2a_lse_reduce_reference(
    partial_o: torch.Tensor,
    partial_lse: torch.Tensor,
    workspace,
    cp_rank: int,
    cp_size: int,
    lse_mode: str = "base2",
    mask=None,
    **_unused,
):
    """Local LSE merge reference; multi-rank exchange is tested under tests/comm."""
    valid = torch.isfinite(partial_lse)
    if mask is not None:
        valid = valid & mask[:, None, None]
    lse = torch.where(
        ~valid,
        torch.full_like(partial_lse, float("-inf")),
        partial_lse,
    )
    lse_max = lse.amax(dim=-2, keepdim=True)
    lse_max = torch.where(torch.isneginf(lse_max), 0, lse_max)
    weights = (
        torch.exp(lse - lse_max) if lse_mode == "basee" else torch.exp2(lse - lse_max)
    )
    denom = weights.sum(dim=-2).unsqueeze(-1)
    safe_o = torch.where(valid.unsqueeze(-1), partial_o.float(), 0)
    output = (safe_o * weights.unsqueeze(-1)).sum(dim=-3)
    output = output / denom.clamp_min(1e-20)
    output = torch.where(denom == 0, torch.zeros_like(output), output)
    return output.to(partial_o.dtype)


def _decode_cp_a2a_lse_reduce_init(
    *,
    heads: int,
    cp_size: int,
    head_dim: int = 128,
    workspace_bytes: int = 16,
    cp_rank: int = 0,
    lse_mode: str = "base2",
    device: str = "cuda",
    seed: int = 0,
):
    """Build schema inputs; the real workspace must be rendezvoused collectively."""
    torch.manual_seed(seed)
    return {
        "partial_o": torch.randn(
            cp_size, heads, head_dim, dtype=torch.bfloat16, device=device
        ),
        "partial_lse": torch.randn(cp_size, heads, dtype=torch.float32, device=device),
        "workspace": torch.zeros(workspace_bytes, dtype=torch.uint8, device=device),
        "cp_rank": int(cp_rank),
        "cp_size": int(cp_size),
        "lse_mode": lse_mode,
    }


decode_cp_a2a_lse_reduce_trace = TraceTemplate(
    op_type="comm",
    name_prefix="decode_cp_a2a_lse_reduce",
    description=(
        "Fused context-parallel NCCL-LSA all-to-all and LSE-weighted "
        "attention-output reduction. The trace reference models the local "
        "LSE merge; multi-rank exchange correctness is exercised by tests/comm."
    ),
    axes={
        "heads": Var(description="Number of heads per destination."),
        "cp_size": Var(description="Context-parallel group size."),
        "head_dim": Const(abbrev="d"),
        "workspace_bytes": Var(),
    },
    inputs={
        "partial_o": Tensor(
            ["cp_size", "heads", "head_dim"],
            description=(
                "Per-rank partial attention outputs [cp_size, heads, head_dim]."
            ),
        ),
        "partial_lse": Tensor(
            ["cp_size", "heads"],
            dtype="float32",
            description="Per-rank log-sum-exp values [cp_size, heads].",
        ),
        "workspace": Tensor(["workspace_bytes"], dtype="uint8"),
        "cp_rank": Scalar("int32"),
        "cp_size": Scalar("int32"),
        "lse_mode": Scalar("str"),
    },
    outputs={
        "output": Tensor(
            ["heads", "head_dim"],
            dtype_from="partial_o",
            description="Reduced output [heads, head_dim].",
        ),
    },
    tags=["status:experimental", "stage:comm"],
    reference=_decode_cp_a2a_lse_reduce_reference,
    init=_decode_cp_a2a_lse_reduce_init,
)


def _decode_cp_a2a_lse_reduce_token_init(
    *,
    batch: int,
    heads: int,
    cp_size: int,
    head_dim: int = 512,
    workspace_bytes: int = 16,
    cp_rank: int = 0,
    lse_mode: str = "base2",
    device: str = "cuda",
    seed: int = 0,
):
    """Build validity schema inputs, without a collective workspace allocation."""
    torch.manual_seed(seed)
    return {
        "partial_o": torch.randn(
            batch, cp_size, heads, head_dim, dtype=torch.bfloat16, device=device
        ),
        "partial_lse": torch.randn(
            batch, cp_size, heads, dtype=torch.float32, device=device
        ),
        "workspace": torch.zeros(workspace_bytes, dtype=torch.uint8, device=device),
        "mask": torch.ones(batch, dtype=torch.bool, device=device),
        "cp_rank": int(cp_rank),
        "cp_size": int(cp_size),
        "lse_mode": lse_mode,
    }


decode_cp_a2a_lse_reduce_token_trace = TraceTemplate(
    op_type="comm",
    name_prefix="decode_cp_a2a_lse_reduce_tokens",
    description="Local LSE merge schema with optional source-token validity; distributed exchange is tested in tests/comm.",
    axes={
        "batch": Var(),
        "heads": Var(),
        "cp_size": Var(),
        "head_dim": Const(abbrev="d"),
        "workspace_bytes": Var(),
    },
    inputs={
        "partial_o": Tensor(["batch", "cp_size", "heads", "head_dim"]),
        "partial_lse": Tensor(["batch", "cp_size", "heads"], dtype="float32"),
        "workspace": Tensor(["workspace_bytes"], dtype="uint8"),
        "mask": Tensor(["batch"], dtype="bool", optional=True),
        "cp_rank": Scalar("int32"),
        "cp_size": Scalar("int32"),
        "lse_mode": Scalar("str"),
    },
    outputs={"output": Tensor(["batch", "heads", "head_dim"], dtype_from="partial_o")},
    tags=["status:experimental", "stage:comm"],
    reference=_decode_cp_a2a_lse_reduce_reference,
    init=_decode_cp_a2a_lse_reduce_token_init,
)


def decode_cp_a2a_lse_reduce_trace_dispatch(**kwargs):
    partial_o = kwargs.get("partial_o")
    if partial_o is not None:
        batched = partial_o.ndim == 4
    else:
        # fi_init passes axis values instead of tensors.
        batched = "batch" in kwargs
    if batched:
        return decode_cp_a2a_lse_reduce_token_trace
    return decode_cp_a2a_lse_reduce_trace


decode_cp_a2a_lse_reduce_trace_dispatch.templates = (  # type: ignore[attr-defined]
    decode_cp_a2a_lse_reduce_trace,
    decode_cp_a2a_lse_reduce_token_trace,
)


all_gather_gated_residual_next_rmsnorm_trace = TraceTemplate(
    op_type="all_gather_gated_residual_next_rmsnorm",
    name_prefix="all_gather_gated_residual_next_rmsnorm",
    description="Gather TP column shards, combine the gated residual, and normalize it.",
    axes={
        "num_tokens": Var(),
        "shard_hidden": Const(abbrev="sh"),
        "hidden": Const(abbrev="h"),
    },
    inputs={
        "branch_shard": Tensor(["num_tokens", "shard_hidden"]),
        "residual": Tensor(["num_tokens", "hidden"], dtype="float32"),
        "alpha": Tensor(["hidden"], dtype="float32"),
        "beta": Tensor(["hidden"], dtype="float32"),
        "next_weight": Tensor(["hidden"]),
        "post_weight": Tensor(["hidden"], optional=True),
        "post_eps": Scalar("float32"),
        "next_eps": Scalar("float32"),
        "next_gain_center": Scalar("float32"),
        "post_gain_center": Scalar("float32"),
        "workspace": Scalar("int64", description="Opaque collective workspace."),
    },
    outputs={
        "residual_out": Tensor(["num_tokens", "hidden"], dtype="float32"),
        "ffn_input": Tensor(["num_tokens", "hidden"], dtype="bfloat16"),
    },
    tags=["stage:comm", "fused"],
)

all_reduce_gated_residual_next_rmsnorm_trace = TraceTemplate(
    op_type="all_reduce_gated_residual_next_rmsnorm",
    name_prefix="all_reduce_gated_residual_next_rmsnorm",
    description="All-reduce TP row-parallel partials, combine the gated residual, and normalize it.",
    axes={
        "num_tokens": Var(),
        "hidden": Const(abbrev="h"),
        "gate_len": Var(),
    },
    inputs={
        # None (consumer only): a producer GEMM already pushed every partial.
        "partial": Tensor(["num_tokens", "hidden"], dtype="bfloat16", optional=True),
        "residual": Tensor(["num_tokens", "hidden"], dtype="float32"),
        "alpha": Tensor(["gate_len"], dtype="float32", optional=True),
        "beta": Tensor(["gate_len"], dtype="float32", optional=True),
        "post_weight": Tensor(["hidden"], optional=True),
        "next_weight": Tensor(["hidden"], optional=True),
        "post_eps": Scalar("float32"),
        "next_eps": Scalar("float32"),
        "workspace": Scalar("int64", description="Opaque collective workspace."),
    },
    outputs={
        "residual_out": Tensor(["num_tokens", "hidden"], dtype="float32"),
        "norm_out": Tensor(["num_tokens", "hidden"], dtype="bfloat16"),
        "router_out": Tensor(["num_tokens", "hidden"], dtype="float32", optional=True),
    },
    tags=["stage:comm", "fused"],
)

all_gather_rmsnorm_fp4_quantize_trace = TraceTemplate(
    op_type="all_gather_rmsnorm_fp4_quantize",
    name_prefix="all_gather_rmsnorm_fp4_quantize",
    description="Gather TP column shards, normalize, and quantize to NVFP4.",
    axes={
        "num_tokens": Var(),
        # shard=None (consumer only): the workspace gives the shard width.
        "shard_hidden": Const(
            abbrev="sh",
            extract=lambda kw: (
                kw["workspace"].hidden_dim // kw["workspace"].tp_size
                if kw.get("shard") is None
                else kw["shard"].shape[1]
            ),
        ),
        "hidden": Const(abbrev="h"),
        "packed_hidden": Var(),
        "scale_hidden": Var(),
        "one": Const(value=1),
    },
    inputs={
        "shard": Tensor(
            ["num_tokens", "shard_hidden"], dtype="bfloat16", optional=True
        ),
        "weight": Tensor(["hidden"]),
        "global_scale": Tensor(["one"], dtype="float32"),
        "eps": Scalar("float32"),
        "gain_center": Scalar("float32"),
        "workspace": Scalar("int64", description="Opaque collective workspace."),
    },
    outputs={
        "packed": Tensor(["num_tokens", "packed_hidden"], dtype="uint8"),
        "scales": Tensor(["num_tokens", "scale_hidden"], dtype="uint8"),
    },
    constraints=["packed_hidden == hidden // 2", "scale_hidden == hidden // 16"],
    tags=["stage:comm", "fused"],
)

moe_finalize_rmsnorm_allreduce_trace = TraceTemplate(
    op_type="moe_finalize_rmsnorm_allreduce",
    name_prefix="moe_finalize_rmsnorm_allreduce",
    description="Normalize and weight local expert rows, then all-reduce their BF16 partial sums.",
    axes={
        "num_tokens": Var(),
        "num_rows": Var(),
        "hidden_padded": Const(abbrev="hp"),
        "hidden": Const(abbrev="h"),
        "top_k": Const(abbrev="k"),
    },
    inputs={
        "routed_rows": Tensor(["num_rows", "hidden_padded"]),
        "route_weights": Tensor(["num_tokens", "top_k"]),
        "permuted_idx": Tensor(["num_tokens", "top_k"], dtype="int32"),
        "norm_weight": Tensor(["hidden"]),
        "eps": Scalar("float32"),
        "gain_center": Scalar("float32"),
        "weight_before_norm": Scalar("int32"),
        "workspace": Scalar("int64", description="Opaque collective workspace."),
    },
    outputs={
        "output": Tensor(["num_tokens", "hidden"], dtype="bfloat16", param="output")
    },
    tags=["stage:comm", "fused"],
)


# ── Ulysses 4-D layout transforms ─────────────────────────────────────────────────


@torch.no_grad()
def _ulysses_single_rank_reference(
    x: torch.Tensor, out: torch.Tensor = None, **_unused
) -> torch.Tensor:
    """Single-rank reference; multi-rank permutation is tested under tests/comm."""
    result = x.clone()
    if out is not None:
        out.copy_(result)
        return out
    return result


class _UlyssesSingleRankTraceTemplate(TraceTemplate):
    """Route trace-apply by the communicator's real process-group size.

    ``world_size`` has no ordinary source: it is neither a tensor dimension nor
    a scalar argument, but a property of the bound communicator that the
    collectives are *methods* on. The standard ``param=`` / ``Scalar`` routes
    cannot reach it, so the axis extractor reads it off the receiver instead.
    """

    def _build_axis_extractors(self):
        extractors = super()._build_axis_extractors()

        def extract_world_size(kwargs):
            communicator = kwargs.get("self")
            world_size = getattr(communicator, "world_size", None)
            return None if world_size is None else int(world_size)

        extractors["world_size"] = extract_world_size
        return extractors


_ulysses_scatter_heads_template = _UlyssesSingleRankTraceTemplate(
    op_type="comm",
    name_prefix="ulysses_scatter_heads",
    description=(
        "Ulysses context-parallel scatter-heads transform from per-rank sequence "
        "shards to per-rank head shards. The reference models world_size=1; "
        "multi-rank correctness is exercised by tests/comm/."
    ),
    axes={
        "batch_size": Var(),
        "local_seq_len": Var(
            description="Sequence tokens owned by this rank before scatter."
        ),
        "global_num_heads": Var(description="Head count before rank sharding."),
        "world_size": Const(
            value=1,
            abbrev="ws",
            description="fi_trace models the single-rank identity case only.",
        ),
        "head_dim": Const(abbrev="d"),
    },
    inputs={
        "x": Tensor(["batch_size", "local_seq_len", "global_num_heads", "head_dim"]),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "local_seq_len", "global_num_heads", "head_dim"],
            dtype_from="x",
            param="out",
        )
    },
    constraints=["world_size == 1"],
    tags=["status:experimental", "stage:comm"],
    reference=_ulysses_single_rank_reference,
)


_ulysses_gather_heads_template = _UlyssesSingleRankTraceTemplate(
    op_type="comm",
    name_prefix="ulysses_gather_heads",
    description=(
        "Inverse Ulysses context-parallel transform from per-rank head shards "
        "to per-rank sequence shards. The reference models world_size=1; "
        "multi-rank correctness is exercised by tests/comm/."
    ),
    axes={
        "batch_size": Var(),
        "global_seq_len": Var(
            description="Full sequence length before the inverse transform."
        ),
        "local_num_heads": Var(description="Head slice owned by this rank."),
        "world_size": Const(
            value=1,
            abbrev="ws",
            description="fi_trace models the single-rank identity case only.",
        ),
        "head_dim": Const(abbrev="d"),
    },
    inputs={
        "x": Tensor(["batch_size", "global_seq_len", "local_num_heads", "head_dim"]),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "global_seq_len", "local_num_heads", "head_dim"],
            dtype_from="x",
            param="out",
        )
    },
    constraints=["world_size == 1"],
    tags=["status:experimental", "stage:comm"],
    reference=_ulysses_single_rank_reference,
)


_ulysses_exchange_chunks_template = _UlyssesSingleRankTraceTemplate(
    op_type="comm",
    name_prefix="ulysses_exchange_chunks",
    description=(
        "Equal-length chunk all-to-all over an already-packed payload: chunk "
        "``r`` goes to peer ``r`` and lands in slot ``rank`` there. Unlike the "
        "two head-axis transforms this one interleaves nothing, so it is the "
        "identity at world_size=1 by shape as well as by value. The reference "
        "models world_size=1; multi-rank correctness is exercised by "
        "tests/comm/."
    ),
    # Every axis the operand carries is read off its shape; only world_size
    # comes off the communicator, so it is the one with a fixed value here.
    axes={
        "batch_size": Const(
            abbrev="",
            description="Pinned to 1: one row per operand is what lets the "
            "transport address each peer's bytes contiguously.",
        ),
        "seq_len": Const(abbrev="", description="Pinned to 1, as above."),
        "chunk_count": Const(
            abbrev="",
            description="Chunks in the operand, one per peer, so equal to "
            "world_size by construction.",
        ),
        "world_size": Const(
            value=1,
            abbrev="ws",
            description="fi_trace models the single-rank identity case only.",
        ),
        "chunk": Const(abbrev="c", description="Elements in one peer's chunk."),
    },
    inputs={
        "x": Tensor(["batch_size", "seq_len", "chunk_count", "chunk"]),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "seq_len", "chunk_count", "chunk"],
            dtype_from="x",
            param="out",
        )
    },
    constraints=["world_size == 1", "chunk_count == world_size"],
    tags=["status:experimental", "stage:comm"],
    reference=_ulysses_single_rank_reference,
)


def _ulysses_single_rank_trace_dispatch(template, **kwargs):
    """Trace only the identity case; multi-rank collectives have no local reference."""
    communicator = kwargs.get("self")
    return template if getattr(communicator, "world_size", None) == 1 else None


def ulysses_scatter_heads_trace(**kwargs):
    return _ulysses_single_rank_trace_dispatch(
        _ulysses_scatter_heads_template, **kwargs
    )


def ulysses_gather_heads_trace(**kwargs):
    return _ulysses_single_rank_trace_dispatch(_ulysses_gather_heads_template, **kwargs)


def ulysses_exchange_chunks_trace(**kwargs):
    return _ulysses_single_rank_trace_dispatch(
        _ulysses_exchange_chunks_template, **kwargs
    )


ulysses_scatter_heads_trace.templates = (  # type: ignore[attr-defined]
    _ulysses_scatter_heads_template,
)
ulysses_gather_heads_trace.templates = (  # type: ignore[attr-defined]
    _ulysses_gather_heads_template,
)
ulysses_exchange_chunks_trace.templates = (  # type: ignore[attr-defined]
    _ulysses_exchange_chunks_template,
)
