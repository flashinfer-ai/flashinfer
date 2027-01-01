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

"""VC-Attention (bf16 or E4M3 Q/K with E4M3 V tile residuals) for the PrimTS context kernel."""

from __future__ import annotations

import contextlib
import inspect
import math
from dataclasses import dataclass, replace

import pytest
import torch

pytest.importorskip(
    "cutlass",
    minversion="4.7.0a0",
    reason="PrimTS attention tests require nvidia-cutlass-dsl>=4.7.0a0",
)

from flashinfer.attention.prims_ts import (
    BatchPrefillTSWrapper,
    SageAttentionConfig,
    VCAttentionConfig,
    batch_prefill,
)
from flashinfer.attention.prims_ts.variants import vc_attention as vca
from flashinfer.attention.prims_ts.variants.vc_attention.quantization import (
    VC_KMEANS_ITERS,
    VCAttentionOperands,
    VCAttentionPreprocessor,
    hadamard_matrix,
    vc_quantize,
    vc_token_permutation,
)

# VC-Attention runs on SM90, SM100, SM103, and SM120.
_REQUIRES_VC_GPU = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in vca.VC_COMPUTE_CAPABILITIES,
    reason="PrimTS VC-Attention requires SM90, SM100, SM103, or SM120",
)

_FP8 = torch.float8_e4m3fn
_INT8 = torch.int8
# INT8 Q/K needs INT8 tensor cores (SM90, SM100, or SM120).
_INT8_QK_GPU = pytest.mark.skipif(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() not in vca.VC_INT8_QK_COMPUTE_CAPABILITIES,
    reason="INT8 Q/K needs INT8 tensor cores (SM90, SM100, or SM120)",
)
# The default QK8 code type on this GPU: INT8 on SM90/SM100/SM120, E4M3 elsewhere.
_QK8 = vca.vc_qk8_dtype("cuda") if torch.cuda.is_available() else _FP8
_HEAD_DIM = 128


@pytest.fixture(autouse=True)
def _exact_fp32_matmul():
    """The torch reference needs true fp32 matmuls; NGC containers export
    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, which would turn them into TF32."""
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.set_float32_matmul_precision(prev_prec)
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# Torch references of the two preparations (the library ships only the CuTe
# DSL kernels); the fused-vs-reference tests compare against these.
# ---------------------------------------------------------------------------
def _block_amax_scale(
    x: torch.Tensor, block: int, qk_dtype: torch.dtype
) -> torch.Tensor:
    """Per-(batch, head, token block) scale of ``[B, S, H, D]``: amax / 448 for
    E4M3 codes, amax / 127 for INT8 codes."""
    b, s, h, d = x.shape
    xp = _pad_tokens(x.float().abs(), block)
    nb = xp.shape[1] // block
    amax = xp.view(b, nb, block, h, d).amax(dim=(2, 4))  # [B, nb, H]
    qmax = vca.INT8_QK_MAX if qk_dtype is torch.int8 else vca.E4M3_MAX
    return (amax / qmax).clamp_min(1e-12).permute(0, 2, 1).contiguous()


def _quantize_blocks(
    x: torch.Tensor, scale: torch.Tensor, block: int, qk_dtype: torch.dtype
) -> torch.Tensor:
    """Divide ``[B, S, H, D]`` by its ``[B, H, nb]`` block scale and round to
    E4M3 or, for INT8 codes, to the nearest integer in ``[-127, 127]``."""
    b, s, h, d = x.shape
    per_token = vca.per_token_scales(scale, s, block)  # [B, S, H]
    scaled = x.float() / per_token.unsqueeze(-1)
    if qk_dtype is torch.int8:
        return torch.round(scaled).clamp_(-127, 127).to(torch.int8)
    return scaled.to(torch.float8_e4m3fn)


def _pad_tokens(x: torch.Tensor, block: int) -> torch.Tensor:
    """Zero-pad the token axis (dim 1) of ``[B, S, H, D]`` up to a block multiple."""
    pad = vca.blocks(x.shape[1], block) * block - x.shape[1]
    if pad == 0:
        return x
    return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad))


@torch.no_grad()
def _reference_quantize(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    perm: torch.Tensor | None = None,
    kmeans_iters: int = VC_KMEANS_ITERS,
    generator: torch.Generator | None = None,
    v_smoothing: bool = True,
) -> VCAttentionOperands:
    """Turn ``[B, S, H, D]`` K/V into VC-Attention-QK16 kernel operands.

    Keys are permuted with the values and kept in their dtype. Values are
    permuted, split into 128-token tile means and residuals (``v_smoothing=False``
    keeps the means at zero), and the residuals are quantized to E4M3 with one
    scale per (batch, head, channel), returned as ``v_scale`` for the run's
    ``vc`` operands.
    """
    if k.dim() != 4 or k.shape != v.shape:
        raise ValueError("k and v must be [B, S, H, D] with matching shapes")
    b, s_k, h, d = k.shape
    if perm is None:
        perm = vc_token_permutation(v, iters=kmeans_iters, generator=generator)[0]
    gather_idx = (
        perm.permute(0, 2, 1).unsqueeze(-1).expand(-1, -1, -1, d)
    )  # [B, S, H, D]
    k_p = torch.gather(k, 1, gather_idx)
    v_p = torch.gather(v.float(), 1, gather_idx)

    num_kv_tiles = vca.blocks(s_k, vca.VC_K_BLOCK_SIZE)
    v_pad = _pad_tokens(v_p, vca.VC_K_BLOCK_SIZE).view(
        b, num_kv_tiles, vca.VC_K_BLOCK_SIZE, h, d
    )
    valid = torch.zeros(
        num_kv_tiles, vca.VC_K_BLOCK_SIZE, device=v.device, dtype=torch.float32
    )
    valid.view(-1)[:s_k] = 1.0
    counts = valid.sum(dim=1).clamp_min(1.0)  # [T]
    mean = (v_pad * valid.view(1, num_kv_tiles, vca.VC_K_BLOCK_SIZE, 1, 1)).sum(
        dim=2
    ) / counts.view(1, num_kv_tiles, 1, 1)  # [B, T, H, D]
    if not v_smoothing:
        mean = torch.zeros_like(mean)
    residual = (v_pad - mean.unsqueeze(2)) * valid.view(
        1, num_kv_tiles, vca.VC_K_BLOCK_SIZE, 1, 1
    )
    residual = residual.view(b, num_kv_tiles * vca.VC_K_BLOCK_SIZE, h, d)[:, :s_k]
    # One E4M3 scale per (batch, head, channel) over all tokens (paper).
    v_scale = (
        (residual.abs().amax(dim=1) / vca.E4M3_MAX).clamp_min(1e-12).float()
    )  # [B, H, D]
    v8 = (residual / v_scale.unsqueeze(1)).to(torch.float8_e4m3fn)
    mean = mean.permute(0, 2, 1, 3).contiguous()  # [B, H, T, D]
    return VCAttentionOperands(
        q=q.contiguous(),
        k=k_p.contiguous(),
        v=v8.contiguous(),
        v_scale=v_scale,
        mean=mean,
        mu=_pack_tile_means(mean, v_scale),
        perm=perm,
        vc_config=VCAttentionConfig(v_smoothing=v_smoothing),
    )


@torch.no_grad()
def _reference_quantize_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qk_dtype: torch.dtype = _FP8,
    perm: torch.Tensor | None = None,
    kmeans_iters: int = VC_KMEANS_ITERS,
    generator: torch.Generator | None = None,
    v_smoothing: bool = True,
) -> VCAttentionOperands:
    """Turn ``[B, S, H, D]`` Q/K/V into VC-Attention-QK8 kernel operands.

    Keys are centred by their per-(batch, head) channel mean over tokens
    (softmax-invariant), permuted with the values, rotated with Q by the
    normalised Hadamard matrix and quantized to E4M3 with one scale per
    128-token tile; queries take one E4M3 scale per 128-token block.
    Values are prepared as in ``_reference_quantize``.
    """
    if q.dim() != 4 or k.shape != v.shape or q.shape[0] != k.shape[0]:
        raise ValueError("q, k, v must be [B, S, H, D] with matching batch and heads")
    b, s_k, h, d = k.shape
    if perm is None:
        perm = vc_token_permutation(v, iters=kmeans_iters, generator=generator)[0]
    gather_idx = perm.permute(0, 2, 1).unsqueeze(-1).expand(-1, -1, -1, d)
    k_smooth = k.float() - k.float().mean(dim=1, keepdim=True)
    k_p = torch.gather(k_smooth, 1, gather_idx)
    v_p = torch.gather(v.float(), 1, gather_idx)
    hm = hadamard_matrix(d, q.device)
    q_f = q.float() @ hm
    k_p = k_p @ hm
    q_scale = _block_amax_scale(q_f, vca.VC_K_BLOCK_SIZE, qk_dtype)
    k_scale = _block_amax_scale(k_p, vca.VC_K_BLOCK_SIZE, qk_dtype)
    q8 = _quantize_blocks(q_f, q_scale, vca.VC_K_BLOCK_SIZE, qk_dtype)
    k8 = _quantize_blocks(k_p, k_scale, vca.VC_K_BLOCK_SIZE, qk_dtype)
    num_kv_tiles = vca.blocks(s_k, vca.VC_K_BLOCK_SIZE)
    v_pad = _pad_tokens(v_p, vca.VC_K_BLOCK_SIZE).view(
        b, num_kv_tiles, vca.VC_K_BLOCK_SIZE, h, d
    )
    valid = torch.zeros(
        num_kv_tiles, vca.VC_K_BLOCK_SIZE, device=v.device, dtype=torch.float32
    )
    valid.view(-1)[:s_k] = 1.0
    counts = valid.sum(dim=1).clamp_min(1.0)
    mean = (v_pad * valid.view(1, num_kv_tiles, vca.VC_K_BLOCK_SIZE, 1, 1)).sum(
        dim=2
    ) / counts.view(1, num_kv_tiles, 1, 1)  # [B, T, H, D]
    if not v_smoothing:
        mean = torch.zeros_like(mean)
    residual = (v_pad - mean.unsqueeze(2)) * valid.view(
        1, num_kv_tiles, vca.VC_K_BLOCK_SIZE, 1, 1
    )
    residual = residual.view(b, num_kv_tiles * vca.VC_K_BLOCK_SIZE, h, d)[:, :s_k]
    v_scale = (residual.abs().amax(dim=1) / vca.E4M3_MAX).clamp_min(1e-12).float()
    v8 = (residual / v_scale.unsqueeze(1)).to(torch.float8_e4m3fn)
    mean = mean.permute(0, 2, 1, 3).contiguous()  # [B, H, T, D]
    return VCAttentionOperands(
        q=q8.contiguous(),
        k=k8.contiguous(),
        v=v8.contiguous(),
        v_scale=v_scale,
        mean=mean,
        mu=_pack_tile_means(mean, v_scale),
        perm=perm,
        vc_config=VCAttentionConfig(v_smoothing=v_smoothing),
        q_scale=q_scale.permute(1, 0, 2).contiguous(),
        k_scale=k_scale.permute(1, 0, 2).contiguous(),
    )


@dataclass(frozen=True)
class _VCCase:
    """One VC problem: geometry and launch path."""

    name: str
    batch_size: int
    seq_len: int
    num_heads: int
    one_shot: bool = False
    # Q tokens per sequence when they differ from the K/V tokens. None means equal.
    seq_len_q: int | None = None
    # bf16 selects VC-Attention-QK16, E4M3 VC-Attention-QK8.
    qk_dtype: torch.dtype = torch.bfloat16
    # V repair budget as a fraction of tokens. 0 means tile means.
    repair_budget: float = 0.0
    # Spread of the K magnitude across the K/V tiles. 0 leaves K as drawn.
    k_tile_gain: float = 0.0


_CASES = (
    _VCCase("single-tile", 1, 512, 1),
    _VCCase("partial-tile", 1, 2000, 2),
    # One token in the last tile. Every other row of that tile is past the sequence.
    _VCCase("one-token-tail", 1, 1025, 2),
    # Odd Q-tile count (cluster padding), partial last K/V tile, two batches.
    _VCCase("two-batches", 2, 2120, 2),
    _VCCase("one-shot", 1, 2000, 2, one_shot=True),
    _VCCase("qk8", 2, 2048, 2, qk_dtype=_FP8),
    _VCCase("qk8-partial-tile", 1, 2000, 2, qk_dtype=_FP8),
    # Exceeds one resident wave on SM90 and SM120 to exercise static_persistent.
    _VCCase("persistent-multi-wave", 2, 4096, 8, qk_dtype=_FP8),
    # V repair. 2000 tokens place one repair tile before the masked partial tail,
    # 4096 two tiles with no tail, 35 a repair tile ahead of a tail whose zero
    # padding outnumbers the tokens.
    _VCCase("repair-partial-tile", 1, 2000, 2, repair_budget=0.02),
    _VCCase("repair-two-batches", 2, 4096, 2, repair_budget=0.05),
    _VCCase("repair-short", 1, 35, 2, repair_budget=0.02),
    _VCCase("qk8-repair-partial-tile", 1, 2000, 2, qk_dtype=_FP8, repair_budget=0.02),
    _VCCase("qk8-repair-two-batches", 2, 4096, 2, qk_dtype=_FP8, repair_budget=0.05),
    _VCCase("qk8-repair-short", 1, 35, 2, qk_dtype=_FP8, repair_budget=0.02),
    # Q and K/V lengths differ, so the Q and K scale tables have different block counts.
    _VCCase("cross-length", 2, 2000, 2, seq_len_q=1000),
    _VCCase("qk8-cross-length", 2, 2000, 2, seq_len_q=1000, qk_dtype=_FP8),
    # More K/V tiles than the K-scale table holds. The loop refills the table at
    # tile 2048. The tile gains make a stale table scale the keys wrongly.
    _VCCase(
        "qk8-long-kv", 1, 393216, 1, seq_len_q=256, qk_dtype=_FP8, k_tile_gain=0.25
    ),
    pytest.param(
        _VCCase(
            "qk8-int8-long-kv",
            1,
            262273,
            1,
            seq_len_q=256,
            qk_dtype=_INT8,
            k_tile_gain=0.25,
        ),
        marks=_INT8_QK_GPU,
    ),
    # INT8 Q/K, the paper's B200 recipe: INT32 scores on the float bias.
    pytest.param(
        _VCCase("qk8-int8-partial-tile", 1, 2000, 2, qk_dtype=_INT8),
        marks=_INT8_QK_GPU,
    ),
    pytest.param(
        _VCCase(
            "qk8-int8-repair-partial-tile",
            1,
            2000,
            2,
            qk_dtype=_INT8,
            repair_budget=0.02,
        ),
        marks=_INT8_QK_GPU,
    ),
)


def _structured_values(shape, device):
    """Values with a strong per-token component so tile means matter."""
    b, s, h, d = shape
    return torch.randn(shape, device=device) * 0.3 + torch.randn(
        b, s, h, 1, device=device
    ) * torch.randn(b, 1, h, d, device=device)


def _random_inputs(batch_size, seq_len, num_heads, *, seed=0, seq_len_q=None):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    q = torch.randn(
        batch_size, seq_len_q or seq_len, num_heads, _HEAD_DIM, device=device
    ).to(torch.bfloat16)
    k = torch.randn(batch_size, seq_len, num_heads, _HEAD_DIM, device=device).to(
        torch.bfloat16
    )
    v = _structured_values(k.shape, device).to(torch.bfloat16)
    return q, k, v


_MEAN_CONFIG = VCAttentionConfig()


def _pack_tile_means(mean: torch.Tensor, v_scale: torch.Tensor | float) -> torch.Tensor:
    """Torch reference of the packed bf16 mean operands the preparation writes.

    Each group of 16 tiles gives two operands in unswizzled tcgen05 K-major
    core-matrix order. K slots 2i and 2i+1 of operand o hold mean / v_scale of
    tile 8o+i and the tiles past the sequence are zero.
    """
    b, h, t, d = mean.shape
    if d % 8 != 0:
        raise ValueError("head_dim must be a multiple of 8")
    vs = (
        v_scale.reshape(b, h, 1, d)
        if isinstance(v_scale, torch.Tensor) and v_scale.dim() == 3
        else v_scale
    )
    m = (mean.float() / vs).to(torch.bfloat16)
    g = -(-t // vca.VC_MEAN_GROUP_TILES)
    tiles_per_operand = vca.VC_MEAN_MMA_K // 2
    rows = torch.zeros(
        (b, h, g * vca.VC_MEAN_GROUP_TILES, d), dtype=torch.bfloat16, device=mean.device
    )
    rows[:, :, :t] = m
    # Operand o of a group holds its tiles 8o..8o+7; K slots 2i and 2i+1 hold tile i.
    rows = rows.view(
        b, h, g, vca.VC_MEAN_OPERANDS, tiles_per_operand, d // 8, 8
    ).permute(0, 1, 2, 3, 5, 6, 4)
    tile = torch.stack((rows, rows), dim=-1).reshape(
        b, h, g, vca.VC_MEAN_OPERANDS, d // 8, 8, vca.VC_MEAN_MMA_K
    )
    # [8-row group, K core matrix, row, k] in core-matrix order.
    tile = tile.view(
        b, h, g, vca.VC_MEAN_OPERANDS, d // 8, 8, 2, vca.VC_MEAN_MMA_K // 2
    ).permute(0, 1, 2, 3, 4, 6, 5, 7)
    return tile.reshape(b, h, g, *vca.vc_mean_group_shape(d)).contiguous()


def _plan(
    wrapper,
    *,
    batch_size,
    seq_len,
    num_heads,
    sm_scale=None,
    qk_dtype=torch.bfloat16,
    vc_config=_MEAN_CONFIG,
    seq_len_q=None,
    **overrides,
):
    arguments = dict(
        device=torch.device("cuda"),
        batch_size=batch_size,
        max_q_len=seq_len_q or seq_len,
        max_kv_len=seq_len,
        num_qo_heads=num_heads,
        num_kv_heads=num_heads,
        head_dim=_HEAD_DIM,
        q_dtype=qk_dtype,
        k_dtype=qk_dtype,
        v_dtype=_FP8,
        out_dtype=torch.bfloat16,
        softmax_scale=sm_scale,
        vc_config=vc_config,
    )
    wrapper.plan(**{**arguments, **overrides})


def _run_case(case: _VCCase):
    q, k, v = _random_inputs(
        case.batch_size, case.seq_len, case.num_heads, seq_len_q=case.seq_len_q
    )
    if case.k_tile_gain:
        tile = torch.arange(case.seq_len, device=k.device) // vca.VC_K_BLOCK_SIZE
        gain = 1 + case.k_tile_gain * (tile % 5 - 2) / 2
        k = (k.float() * gain[None, :, None, None]).to(k.dtype)
    sm_scale = 1.0 / math.sqrt(_HEAD_DIM)
    repair_tokens = (
        vca.vc_repair_tokens(case.seq_len, case.repair_budget)
        if case.repair_budget
        else 0
    )
    vc_cfg = VCAttentionConfig(repair_tokens=repair_tokens)
    if case.one_shot:
        ops = vc_quantize(q, k, v, qk_dtype=case.qk_dtype, vc_config=vc_cfg)
        out = batch_prefill(
            ops.q,
            ops.k,
            ops.v,
            softmax_scale=sm_scale,
            out_dtype=torch.bfloat16,
            vc=ops.params,
            vc_config=ops.vc_config,
        )
    else:
        wrapper = BatchPrefillTSWrapper()
        _plan(
            wrapper,
            batch_size=case.batch_size,
            seq_len=case.seq_len,
            num_heads=case.num_heads,
            sm_scale=sm_scale,
            qk_dtype=case.qk_dtype,
            seq_len_q=case.seq_len_q,
            vc_config=vc_cfg,
        )
        ops = wrapper.prepare_vc(q, k, v)
        out = wrapper.run(ops.q, ops.k, ops.v, vc=ops.params)
    reference = vca.vc_reference(ops, sm_scale=sm_scale)
    if case.repair_budget and case.qk_dtype not in vca.VC_QK8_DTYPES:
        # Under QK8 the repair tiles carry their own K scale, so their key
        # copies are not byte identical and this match does not apply.
        torch.testing.assert_close(
            reference, _dense_repair_reference(q, ops, sm_scale), rtol=1e-4, atol=1e-4
        )
    exact = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
    ).transpose(1, 2)
    return out.float(), reference, exact


def _dense_repair_reference(q, ops, sm_scale):
    """fp32 attention over the original tokens with the repair residuals added
    back to the values of the selected tokens, which the repair rows identify
    by their key copies. Independent of the row layout the kernel sees."""
    s_k, repair = ops.seq_len_kv, ops.repair_tiles * vca.VC_K_BLOCK_SIZE
    whole = s_k // vca.VC_K_BLOCK_SIZE * vca.VC_K_BLOCK_SIZE
    rows = torch.cat(
        [torch.arange(whole), torch.arange(whole + repair, s_k + repair)]
    ).to(q.device)
    k = ops.k[:, rows].float()
    v = ops.v[:, rows].float() * ops.v_scale.unsqueeze(1)
    rep_k = ops.k[:, whole : whole + repair].float()
    rep_v = ops.v[:, whole : whole + repair].float() * ops.v_scale.unsqueeze(1)
    for b in range(k.shape[0]):
        for h in range(k.shape[2]):
            match = (rep_k[b, :, h].unsqueeze(1) == k[b, :, h].unsqueeze(0)).all(-1)
            v[b, :, h] += match.float().T @ rep_v[b, :, h]
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k) * sm_scale
    return torch.einsum("bhqk,bkhd->bqhd", torch.softmax(scores, dim=-1), v)


def _relative_error(out: torch.Tensor, reference: torch.Tensor) -> float:
    return float(
        torch.linalg.vector_norm(out - reference) / torch.linalg.vector_norm(reference)
    )


@_REQUIRES_VC_GPU
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
def test_vc_attention_matches_dequantized_reference(case: _VCCase):
    out, reference, exact = _run_case(case)
    assert torch.isfinite(out).all()
    # ExpCast-FP8 codes P with Mitchell's log2 approximation (<= 7.5% per
    # element, bounded total variation), plus bf16 output rounding.
    assert _relative_error(out, reference) < 6e-2
    torch.testing.assert_close(out, reference, rtol=1e-1, atol=1e-1)
    # The recipe itself stays close to unquantized attention.
    assert _relative_error(out, exact) < 1e-1


@_REQUIRES_VC_GPU
def test_vc_mean_step():
    """A constant tile mean shifts every output by exactly that constant. A plan
    with v_smoothing off equals the means plan fed zero tile means and differs from a
    run whose means are non-zero."""
    q, k, v = _random_inputs(1, 1024, 2)
    wrapper = BatchPrefillTSWrapper()
    _plan(wrapper, batch_size=1, seq_len=1024, num_heads=2)
    ops = wrapper.prepare_vc(q, k, v)
    outs = {}
    for name, value in (("zero", 0.0), ("one", 1.0)):
        mean = torch.full_like(ops.mean, value)
        mu = _pack_tile_means(mean, ops.v_scale)
        outs[name] = wrapper.run(
            ops.q, ops.k, ops.v, vc=replace(ops.params, tile_means=mu)
        )
    torch.testing.assert_close(
        outs["one"].float() - outs["zero"].float(),
        torch.ones_like(outs["zero"], dtype=torch.float32),
        rtol=0,
        atol=1.6e-2,
    )
    wrapper_off = BatchPrefillTSWrapper()
    _plan(
        wrapper_off,
        batch_size=1,
        seq_len=1024,
        num_heads=2,
        vc_config=VCAttentionConfig(v_smoothing=False),
    )
    plain = wrapper_off.prepare_vc(q, k, v, perm=ops.perm)
    assert plain.params.tile_means is None
    out_off = wrapper_off.run(plain.q, plain.k, plain.v, vc=plain.params)
    zero_mu = _pack_tile_means(torch.zeros_like(ops.mean), plain.v_scale)
    out_on = wrapper.run(
        plain.q, plain.k, plain.v, vc=replace(plain.params, tile_means=zero_mu)
    )
    torch.testing.assert_close(out_on, out_off, rtol=0, atol=0)
    assert not torch.equal(
        wrapper.run(ops.q, ops.k, ops.v, vc=ops.params), outs["zero"]
    )


@_REQUIRES_VC_GPU
@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    (
        pytest.param({"v_dtype": torch.bfloat16}, ValueError, "E4M3 V", id="bf16-v"),
        pytest.param(
            {"q_dtype": _FP8, "k_dtype": _FP8, "v_dtype": torch.bfloat16},
            NotImplementedError,
            "same dtype",
            id="qk8-bf16-v",
        ),
        pytest.param(
            {"mask_type": "causal"}, ValueError, "dense contiguous", id="causal"
        ),
        pytest.param(
            {"packed_query": True}, ValueError, "dense contiguous", id="packed"
        ),
        pytest.param(
            {"mask_type": "causal", "window_left": 256, "num_qo_heads": 2},
            ValueError,
            "dense contiguous",
            id="head-paired",
        ),
        pytest.param({"num_qo_heads": 2}, ValueError, "equal Q and K/V head", id="gqa"),
        pytest.param(
            {"vc_config": {"repair_tiles": 0}},
            TypeError,
            "VCAttentionConfig instance",
            id="dict-config",
        ),
        pytest.param(
            {"qk_dtype": _FP8, "v_dtype": _FP8, "sage": SageAttentionConfig},
            ValueError,
            "cannot be combined with sage",
            id="sage-and-vc",
        ),
    ),
)
def test_vc_plan_rejects_unsupported_recipes(overrides, error, match):
    """A VC plan takes the dense contiguous D128 MHA kernel with bf16 or E4M3 Q/K
    and E4M3 V."""
    with pytest.raises(error, match=match):
        _plan(
            BatchPrefillTSWrapper(),
            batch_size=1,
            seq_len=256,
            num_heads=1,
            **{k: v() if callable(v) else v for k, v in overrides.items()},
        )


def test_vc_kernel_config_rejects_invalid_profiles():
    """The kernel config owns the VC recipe rules."""
    from cutlass import BFloat16, Float32, Float8E4M3FN

    from flashinfer.attention.prims_ts.variants.context.kernel.kernel import FmhaTs

    arguments = dict(
        in_qk_dtype=BFloat16,
        in_pv_dtype=Float8E4M3FN,
        qk_acc_dtype=Float32,
        pv_acc_dtype=Float32,
        d=_HEAD_DIM,
        d_v=_HEAD_DIM,
        is_persistent=False,
        is_causal=False,
        is_clc_dynamic=False,
        two_cta_umma=True,
    )
    FmhaTs(**arguments, vc_attention="means")
    FmhaTs(**arguments, vc_attention="outliers")
    FmhaTs(**{**arguments, "in_qk_dtype": Float8E4M3FN}, vc_attention="means")
    with pytest.raises(ValueError, match="unknown vc_attention mode"):
        FmhaTs(**arguments, vc_attention="repair")


@_REQUIRES_VC_GPU
def test_vc_run_rejects_mismatched_operands():
    q, k, v = _random_inputs(1, 1024, 2)
    wrapper = BatchPrefillTSWrapper()
    with pytest.raises(RuntimeError, match="plan\\(\\) must be called"):
        wrapper.prepare_vc(q, k, v)
    _plan(wrapper, batch_size=1, seq_len=1024, num_heads=2)
    ops = wrapper.prepare_vc(q, k, v)
    good = ops.params
    with pytest.raises(ValueError, match="v_scale must have shape"):
        wrapper.run(q, ops.k, ops.v, vc=replace(good, v_scale=good.v_scale[:, :, :-1]))
    with pytest.raises(ValueError, match="v_scale must have dtype"):
        wrapper.run(q, ops.k, ops.v, vc=replace(good, v_scale=good.v_scale.half()))
    with pytest.raises(ValueError, match="tile_means must be contiguous"):
        wrapper.run(
            q,
            ops.k,
            ops.v,
            vc=replace(
                good, tile_means=good.tile_means.repeat(1, 1, 1, 1, 2)[..., ::2]
            ),
        )
    with pytest.raises(TypeError, match="VCAttentionParams instance"):
        wrapper.run(q, ops.k, ops.v, vc={"v_scale": good.v_scale})
    with pytest.raises(ValueError, match="required by a VC plan"):
        wrapper.run(q, ops.k, ops.v)
    plain = BatchPrefillTSWrapper()
    if torch.cuda.get_device_capability() in vca.VC_NON_TCGEN05_COMPUTE_CAPABILITIES:
        with pytest.raises(NotImplementedError, match="VC-Attention recipe"):
            _plan(plain, batch_size=1, seq_len=1024, num_heads=2, vc_config=None)
    else:
        _plan(plain, batch_size=1, seq_len=1024, num_heads=2, vc_config=None)
        with pytest.raises(ValueError, match="requires a plan built with vc_config"):
            plain.prepare_vc(q, k, v)
        with pytest.raises(ValueError, match="rejected by a plan without"):
            plain.run(q, ops.k, ops.v, vc=good)
    qk8 = BatchPrefillTSWrapper()
    _plan(qk8, batch_size=1, seq_len=1024, num_heads=2, qk_dtype=_FP8)
    ops8 = qk8.prepare_vc(q, k, v)
    assert ops8.q.dtype == _FP8 and ops8.k.dtype == _FP8
    with pytest.raises(ValueError, match="belong to VC-Attention-QK8"):
        wrapper.run(q, ops.k, ops.v, vc=replace(good, k_scale=ops8.k_scale))
    good8 = ops8.params
    if _QK8 is _INT8:
        # INT8 Q/K plans default to the E4M3 V and bf16 output VC supplies,
        # and prepare_vc derives INT8 directly from plan() while qk8 above
        # derived E4M3 on the same GPU.
        defaults = BatchPrefillTSWrapper()
        _plan(
            defaults,
            batch_size=1,
            seq_len=1024,
            num_heads=2,
            qk_dtype=_INT8,
            v_dtype=None,
            out_dtype=None,
        )
        geometry = defaults.plan_state.geometry
        assert (geometry.pv_dtype, geometry.out_dtype) == (_FP8, torch.bfloat16)
        ops_i8 = defaults.prepare_vc(q, k, v)
        assert ops_i8.q.dtype == _INT8 and ops_i8.k.dtype == _INT8
    with pytest.raises(ValueError, match="k_scale must have shape"):
        qk8.run(
            ops8.q, ops8.k, ops8.v, vc=replace(good8, k_scale=good8.k_scale[:, :-1])
        )
    with pytest.raises(ValueError, match="q_scale must have dtype"):
        qk8.run(ops8.q, ops8.k, ops8.v, vc=replace(good8, q_scale=good8.q_scale.half()))
    with pytest.raises(ValueError, match="require vc.q_scale"):
        qk8.run(ops8.q, ops8.k, ops8.v, vc=good, validate=False)


@_REQUIRES_VC_GPU
def test_one_shot_vc_config_requires_the_operands():
    """A one-shot recipe without operands has nothing to run."""
    q = torch.empty((1, 256, 1, _HEAD_DIM), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="vc_config requires"):
        batch_prefill(q, q, q.to(_FP8), vc_config=VCAttentionConfig())
    q, k, v = _random_inputs(1, 1024, 2)
    repair = vc_quantize(
        q,
        k,
        v,
        vc_config=VCAttentionConfig(repair_tokens=vca.vc_repair_tokens(1024, 0.02)),
    )
    with pytest.raises(NotImplementedError, match="does not run V repair"):
        batch_prefill(repair.q, repair.k, repair.v, vc=repair.params)
    with pytest.raises(NotImplementedError, match="does not run V repair"):
        batch_prefill(
            repair.q,
            repair.k,
            repair.v,
            vc=repair.params,
            vc_config=repair.vc_config,
        )


@pytest.mark.parametrize("qk_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("enable_pdl", [True, False])
def test_vc_prepare_compiles_enable_pdl_into_every_pass(
    monkeypatch, enable_pdl, qk_dtype
):
    """enable_pdl is in every pass's cache key and compiled kernel object, for
    both Q/K code types."""
    from flashinfer.attention.prims_ts.variants.vc_attention.kernel import prepare

    builds = {}

    def record(name, kind, spec, options, compile_fn):
        builds[kind] = (spec, compile_fn)
        return compile_fn

    monkeypatch.setattr(prepare, "build_and_load_attention_kernel", record)
    monkeypatch.setattr(prepare.cute, "compile", lambda kernel, *a, **kw: kernel)
    # QK8 with repair builds all five passes.
    prepare.compiled.__wrapped__(
        torch.bfloat16,
        qk_dtype,
        VCAttentionConfig(repair_tokens=100),
        1,
        1000,
        2,
        500,
        enable_pdl,
    )
    assert set(builds) == {"p1", "p2", "select", "rows", "qk"}
    for spec, compile_fn in builds.values():
        assert spec[1] == str(qk_dtype)
        assert spec[-1] is enable_pdl
        assert compile_fn().enable_pdl is enable_pdl


def test_vc_quantize_entry_points_take_enable_pdl():
    from flashinfer.attention.prims_ts.variants.vc_attention.kernel import prepare

    for fn in (
        vc_quantize,
        VCAttentionPreprocessor.prepare,
        prepare.vc_prepare,
    ):
        last = list(inspect.signature(fn).parameters.values())[-1]
        assert last.name == "enable_pdl", fn.__qualname__
        assert last.kind is inspect.Parameter.KEYWORD_ONLY
        assert last.default is None


@_REQUIRES_VC_GPU
@pytest.mark.parametrize("batch,seq_len,heads", [(1, 2000, 2), (2, 4096, 4)])
def test_vc_quantize_fused_matches_reference(batch, seq_len, heads):
    q, k, v = _random_inputs(batch, seq_len, heads)
    perm = vc_token_permutation(v)[0]
    ref = _reference_quantize(q, k, v, perm=perm)
    fused = vc_quantize(q, k, v, perm=perm)
    assert fused.q is q
    assert torch.equal(fused.k, ref.k)
    torch.testing.assert_close(fused.v_scale, ref.v_scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(fused.mean, ref.mean, rtol=1e-5, atol=1e-6)
    assert torch.equal(fused.mu, ref.mu)
    # E4M3 rounding ties may differ by one code between the two paths.
    mismatch = (fused.v.float() != ref.v.float()).float().mean().item()
    assert mismatch < 1e-3


@_REQUIRES_VC_GPU
@pytest.mark.parametrize(
    "qk_dtype", [_FP8, pytest.param(_INT8, marks=_INT8_QK_GPU)], ids=["e4m3", "int8"]
)
@pytest.mark.parametrize("batch,seq_len,heads", [(1, 2000, 2), (2, 4096, 4)])
def test_vc_quantize_fp8_fused_matches_reference(batch, seq_len, heads, qk_dtype):
    q, k, v = _random_inputs(batch, seq_len, heads)
    perm = vc_token_permutation(v)[0]
    ref = _reference_quantize_fp8(q, k, v, qk_dtype=qk_dtype, perm=perm)
    fused = vc_quantize(q, k, v, qk_dtype=qk_dtype, perm=perm)
    assert fused.q.dtype == qk_dtype and fused.k.dtype == qk_dtype
    torch.testing.assert_close(fused.q_scale, ref.q_scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(fused.k_scale, ref.k_scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(fused.v_scale, ref.v_scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(fused.mean, ref.mean, rtol=1e-5, atol=1e-6)
    assert torch.equal(fused.mu, ref.mu)
    for name in ("q", "k", "v"):
        # E4M3 rounding ties may differ by one code between the two paths.
        mismatch = (
            (getattr(fused, name).float() != getattr(ref, name).float()).float().mean()
        )
        assert mismatch.item() < 1e-3, name


@_REQUIRES_VC_GPU
@pytest.mark.parametrize("batch,seq_len,heads", [(1, 2000, 2), (2, 4096, 4)])
def test_vc_quantize_repair_matches_torch_selection(batch, seq_len, heads):
    """Whole tiles and the shifted tail hold the input (K) and its per-channel
    E4M3 (V); the repair tiles hold the tokens of largest residual energy
    (copied keys, then E4M3 residuals that complement the stored V codes), then
    zero rows."""
    q, k, v = _random_inputs(batch, seq_len, heads)
    budget = 0.02
    selected = vca.vc_repair_tokens(seq_len, budget)
    repair_cfg = VCAttentionConfig(repair_tokens=selected)
    ops = vc_quantize(q, k, v, vc_config=repair_cfg)
    whole = seq_len // vca.VC_K_BLOCK_SIZE * vca.VC_K_BLOCK_SIZE
    shift = ops.repair_tiles * vca.VC_K_BLOCK_SIZE
    vs = (v.float().abs().amax(dim=1) / vca.E4M3_MAX).clamp_min(1e-12)
    vs_t = vs.unsqueeze(1)
    v8 = (v.float() / vs_t).to(_FP8)
    energy = (
        ((v.float() - v8.float() * vs_t) ** 2).sum(-1).permute(0, 2, 1)
    )  # [B, H, S]
    kth = energy.topk(selected, dim=2).values[:, :, -1]
    torch.testing.assert_close(ops.v_scale, vs, rtol=1e-6, atol=0)
    for rows, src in ((ops.k, k), (ops.v, v8)):
        kept = torch.cat([rows[:, :whole], rows[:, whole + shift : seq_len + shift]], 1)
        # E4M3 rounding ties may differ by one code between the two paths.
        assert (kept.float() != src.float()).float().mean().item() < 2e-3
        assert not rows[:, whole + selected : whole + shift].float().any()
        assert not rows[:, seq_len + shift :].float().any()
    for b in range(batch):
        for h in range(heads):
            # The copied keys identify the selected tokens.
            match = (
                k[b, :, h].unsqueeze(0)
                == ops.k[b, whole : whole + selected, h].unsqueeze(1)
            ).all(-1)
            assert (match.sum(1) == 1).all()
            toks = match.float().argmax(1)
            assert toks.unique().numel() == selected
            # The repair rows follow the token order, the same on every run.
            assert (toks.diff() > 0).all()
            # Up to fp32 summation order, every selected token is at or above the k-th energy.
            assert (energy[b, h, toks] >= kth[b, h] * (1 - 1e-4)).all()
            # Stored code + residual reconstructs the value within the residual's E4M3 half-ulp.
            x = v[b, toks, h].float() / vs[b, h]
            stored = (
                toks + (toks >= whole).int() * shift
            )  # the tail sits after the repair tiles
            back = (
                ops.v[b, stored, h].float()
                + ops.v[b, whole : whole + selected, h].float()
            )
            assert ((back - x).abs() <= 0.5 + 1e-3).all()
    # Every token but the first has the same value row, hence the same nonzero
    # residual energy, with distinct keys. The lowest token indices at the
    # cutoff get the repair rows.
    tied_v = v[:, 1:2].expand_as(v).clone()
    tied_v[:, 0] = v[:, 0] * 8
    tied = vc_quantize(q, k, tied_v, vc_config=repair_cfg)
    tied_vs = (tied_v.float().abs().amax(dim=1) / vca.E4M3_MAX).unsqueeze(1)
    tied_energy = (
        ((tied_v.float() - (tied_v.float() / tied_vs).to(_FP8).float() * tied_vs) ** 2)
        .sum(-1)
        .permute(0, 2, 1)
    )
    assert (tied_energy[:, :, 1:] == tied_energy[:, :, 1:2]).all()
    assert (tied_energy[:, :, 1] > 0).all()
    for b in range(batch):
        for h in range(heads):
            toks = torch.argsort(-tied_energy[b, h], stable=True)[:selected]
            toks = toks.sort().values
            assert torch.equal(tied.k[b, whole : whole + selected, h], k[b, toks, h])


@_REQUIRES_VC_GPU
def test_vc_preprocessor_step_schedule():
    """First 25% of steps: grouping + V-smoothing (refreshed every 4 steps); afterwards V-smoothing
    is off and the permutation the window left behind is kept (paper Section 3.4)."""
    q, k, v = _random_inputs(1, 1024, 2)
    sm_scale = 1.0 / math.sqrt(_HEAD_DIM)
    wrappers = {}
    for v_smoothing in (True, False):
        w = BatchPrefillTSWrapper()
        _plan(
            w,
            batch_size=1,
            seq_len=1024,
            num_heads=2,
            sm_scale=sm_scale,
            vc_config=VCAttentionConfig(v_smoothing=v_smoothing),
        )
        wrappers[v_smoothing] = w
    prep = VCAttentionPreprocessor()
    exact = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
    ).transpose(1, 2)
    rng_state = torch.cuda.get_rng_state()
    v_smoothing0, perm0_ref = prep.step(v, denoise_step=(0, 40))
    step0 = wrappers[v_smoothing0].prepare_vc(q, k, v, perm=perm0_ref)
    assert step0.v_smoothing
    perm0 = step0.perm.clone()
    # The k-means leaves the caller's generator untouched.
    assert torch.equal(torch.cuda.get_rng_state(), rng_state)
    # Step 0 cold-starts every generation from the same seed. The grouping
    # depends neither on the generation before it nor on the other batch
    # elements.
    assert torch.equal(
        VCAttentionPreprocessor().step(v, denoise_step=(0, 40))[1], perm0
    )
    _, batched_perm = VCAttentionPreprocessor().step(
        torch.cat([v, v.flip(1)]), denoise_step=(0, 40)
    )
    assert torch.equal(batched_perm[:1], perm0)
    # A long sequence repeats the grouping too. One cluster label that flips
    # between runs would move every tile behind it.
    long_v = _random_inputs(1, 524288, 1)[2]
    long_perm = vc_token_permutation(long_v)[0]
    assert torch.equal(vc_token_permutation(long_v)[0], long_perm)
    assert torch.equal(vc_token_permutation(long_v)[0], long_perm)
    # The tiles of a cluster are spread over the sequence. The running sum of
    # the tile means then stays near the largest tile mean. In cluster order it
    # grows with the sequence and the kernel's truncating adds lose accuracy.
    tile_means = (
        long_v[0, long_perm[0, 0], 0]
        .float()
        .view(-1, vca.VC_K_BLOCK_SIZE, _HEAD_DIM)
        .mean(1)
    )
    peak = tile_means.cumsum(0).abs().amax(0) / tile_means.abs().amax(0)
    assert peak.median() < 32
    # Under FP16 autocast the cluster sums stay in fp32. The sum of 16384 rows
    # of 4 or 5 is past the fp16 range.
    two_rows = torch.tensor([4.0, 5.0], device="cuda").repeat(16384)
    two_rows = two_rows.view(1, -1, 1, 1).expand(1, -1, 1, _HEAD_DIM)
    with torch.autocast("cuda", dtype=torch.float16):
        centroids = vc_token_permutation(
            two_rows.to(torch.bfloat16).contiguous(), num_clusters=2
        )[1]
    assert centroids.unique().tolist() == [4.0, 5.0]
    out = wrappers[step0.v_smoothing].run(step0.q, step0.k, step0.v, vc=step0.params)
    assert (
        _relative_error(out.float(), vca.vc_reference(step0, sm_scale=sm_scale)) < 6e-2
    )
    step1 = prep.prepare(q, k, v, denoise_step=(1, 40))
    assert torch.equal(step1.perm, perm0)  # no refresh at step 1
    perm_ptr = prep.groupings[(1, 1024, 2, None)]["perm"].data_ptr()
    step4 = prep.prepare(q, k, v.flip(1), denoise_step=(4, 40))
    assert not torch.equal(step4.perm, perm0)  # refreshed at step 4
    # The new grouping lands in the existing buffer so a captured CUDA graph reads it.
    assert prep.groupings[(1, 1024, 2, None)]["perm"].data_ptr() == perm_ptr
    v_smoothing_late, perm_late = prep.step(v, denoise_step=(20, 40))  # V-Smooth off
    late = wrappers[v_smoothing_late].prepare_vc(q, k, v, perm=perm_late)
    assert not late.v_smoothing
    assert torch.equal(late.perm, step4.perm)
    # A later generation that begins before the last refresh starts cold, as
    # for a sampler that starts late. The grouping matches a fresh
    # preprocessor's.
    prep.step(v.flip(1), denoise_step=(8, 40))
    assert torch.equal(prep.step(v, denoise_step=(4, 40))[1], perm0)
    # The same holds after the previous generation ran past the smooth window
    # and the new one begins at a step that is not a refresh step.
    prep.step(v.flip(1), denoise_step=(20, 40))
    assert torch.equal(prep.step(v, denoise_step=(1, 16))[1], perm0)
    # Outside the smooth window a new generation runs in input order instead of
    # on the previous generation's permutation.
    prep.step(v, denoise_step=(20, 40))
    stale_v_smoothing, stale_perm = prep.step(v, denoise_step=(19, 40))
    assert not stale_v_smoothing
    assert torch.equal(stale_perm, torch.arange(1024).to(stale_perm).expand(1, 2, -1))
    # A CUDA graph runner names the step kind in place of a step. There is no
    # step bookkeeping and a missing grouping starts cold. The cold graph
    # replays the fixed seed rows and matches the eager grouping.
    runner_prep = VCAttentionPreprocessor()
    assert torch.equal(runner_prep.step(v, mode="keep")[1], perm0)
    warm_v_smoothing, warm_perm = runner_prep.step(v.flip(1), mode="warm")
    assert warm_v_smoothing and not torch.equal(warm_perm, perm0)
    plain_v_smoothing, plain_perm = runner_prep.step(v, mode="plain")
    assert not plain_v_smoothing and torch.equal(plain_perm, warm_perm)
    assert torch.equal(runner_prep.step(v, mode="cold")[1], perm0)
    assert runner_prep.last_step is None
    static_v = v.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            runner_prep.prepare(q, k, static_v, mode="cold")
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = runner_prep.prepare(q, k, static_v, mode="cold")
    static_v.copy_(v.flip(1))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        captured.perm, VCAttentionPreprocessor().step(v.flip(1), mode="cold")[1]
    )
    static_v.copy_(v)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.perm, perm0)
    out_late = wrappers[late.v_smoothing].run(late.q, late.k, late.v, vc=late.params)
    assert _relative_error(out_late.float(), exact) < 1e-1
    # The same schedule drives QK8 preparation for any planned QK8 dtype.
    qk8_wrapper = BatchPrefillTSWrapper()
    _plan(
        qk8_wrapper,
        batch_size=1,
        seq_len=1024,
        num_heads=2,
        sm_scale=sm_scale,
        qk_dtype=_QK8,
    )
    qk8_v_smoothing, qk8_perm = VCAttentionPreprocessor().step(v, denoise_step=(0, 40))
    qk8 = qk8_wrapper.prepare_vc(q, k, v, perm=qk8_perm)
    assert (
        qk8_v_smoothing
        and qk8.q.dtype == _QK8
        and qk8.q_scale is not None
        and qk8.v_smoothing
    )
    assert torch.equal(
        qk8.v_scale, vc_quantize(q, k, v, qk_dtype=_FP8, perm=qk8.perm).v_scale
    )
    # A token range groups only the tokens inside it. The others follow in
    # input order.
    ranged = VCAttentionPreprocessor().step(v, grouped_tokens=(200, 900))[1]
    assert torch.equal(
        ranged[..., :700].sort(dim=-1).values,
        torch.arange(200, 900).to(ranged).expand(1, 2, -1),
    )
    rest = torch.cat([torch.arange(200), torch.arange(900, 1024)]).to(ranged)
    assert torch.equal(ranged[..., 700:], rest.expand(1, 2, -1))
    # A refresh with the range warm-starts from the range's centroids.
    ranged_prep = VCAttentionPreprocessor()
    ranged_prep.step(v, grouped_tokens=(200, 900), denoise_step=(0, 40))
    _, refreshed = ranged_prep.step(
        v.flip(1), grouped_tokens=(200, 900), denoise_step=(4, 40)
    )
    assert torch.equal(refreshed[..., 700:], rest.expand(1, 2, -1))
    # A new generation seen through one grouping cold-starts the others too.
    # The range here last refreshed at step 4 of the previous generation.
    ranged_prep.step(v, denoise_step=(20, 40))
    ranged_prep.step(v, denoise_step=(0, 40))
    assert torch.equal(
        ranged_prep.step(v, grouped_tokens=(200, 900), denoise_step=(1, 40))[1],
        ranged,
    )


@pytest.mark.parametrize(
    "capability", list(vca.VC_NON_TCGEN05_COMPUTE_CAPABILITIES), ids=["sm90", "sm120"]
)
def test_vc_non_tcgen05_dispatch_and_validation(monkeypatch, capability):
    """SM90 and SM120 route VC plans for bf16, E4M3 and INT8 Q/K, select
    persistent scheduling above one wave, and reject non-VC and Sage+VC plans
    before workspace sizing or compilation."""
    from flashinfer.attention.prims_ts.variants.context import (
        BatchPrefillPagedTSWrapper,
        compile as context_compile,
        geometry as context_geometry,
        get_prims_ts_batch_prefill_workspace_size,
    )
    from flashinfer.attention.prims_ts.variants.sage.config import SageAttentionConfig
    from flashinfer.attention.prims_ts.variants.vc_attention.kernel import attention

    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *_a, **_k: capability
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "device", lambda *_a, **_k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        context_geometry, "get_max_active_clusters", lambda *_a, **_k: 132
    )
    assert vca.vc_qk8_dtype("cuda") is _INT8

    dispatched = []

    def record(spec):
        dispatched.append((spec.qk_dtype, spec.scheduler, spec.vc))
        attention._validate_vc_spec(spec)
        return (lambda *a, **kw: None, (("vc_attention", True),))

    monkeypatch.setattr(attention, "compile_vc_context", record)
    context_compile.get_compiled_context.cache_clear()
    context_compile.context_compile_spec.cache_clear()

    try:
        for qk_dtype in (torch.bfloat16, _FP8, _INT8):
            geom = context_geometry.resolve_context_plan_geometry(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                qk_dtype=qk_dtype,
                pv_dtype=_FP8,
                packed_query=False,
                mask_type="dense",
                window_left=-1,
                out_dtype=torch.bfloat16,
                vc=_MEAN_CONFIG,
            )
            spec = context_compile.context_compile_spec(geom)
            context_compile.get_compiled_context(spec)
        assert [dt for dt, _, _ in dispatched] == [torch.bfloat16, _FP8, _INT8]
        assert all(sched == "nonpersistent" for _, sched, _ in dispatched)

        # Oversized work exceeding one wave selects static_persistent.
        large_geom = context_geometry.resolve_context_plan_geometry(
            device="cuda",
            batch_size=2,
            max_q_len=4096,
            max_kv_len=4096,
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=_HEAD_DIM,
            qk_dtype=torch.bfloat16,
            pv_dtype=_FP8,
            packed_query=False,
            mask_type="dense",
            window_left=-1,
            out_dtype=torch.bfloat16,
            vc=_MEAN_CONFIG,
        )
        large_spec = context_compile.context_compile_spec(large_geom)
        assert large_spec.scheduler == "static_persistent"

        # Workspace sizing succeeds for VC plans and rejects non-VC plans
        # before sizing or allocation.
        assert (
            get_prims_ts_batch_prefill_workspace_size(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                q_dtype=torch.bfloat16,
                k_dtype=torch.bfloat16,
                v_dtype=_FP8,
                out_dtype=torch.bfloat16,
                vc_config=_MEAN_CONFIG,
            )
            > 0
        )
        with pytest.raises(NotImplementedError, match="VC-Attention recipe"):
            get_prims_ts_batch_prefill_workspace_size(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                q_dtype=torch.bfloat16,
                k_dtype=torch.bfloat16,
                v_dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
            )
        with pytest.raises(NotImplementedError, match="VC-Attention recipe"):
            BatchPrefillTSWrapper().plan(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                q_dtype=torch.bfloat16,
                k_dtype=torch.bfloat16,
                v_dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
            )
        with pytest.raises(NotImplementedError, match="VC-Attention recipe"):
            BatchPrefillPagedTSWrapper().plan(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                page_size=32,
                q_dtype=torch.bfloat16,
                k_dtype=torch.bfloat16,
                v_dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
            )
        # Combined Sage + VC recipe is rejected at workspace sizing and plan time.
        with pytest.raises(ValueError, match="cannot be combined with sage"):
            get_prims_ts_batch_prefill_workspace_size(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                q_dtype=_FP8,
                k_dtype=_FP8,
                v_dtype=_FP8,
                out_dtype=torch.bfloat16,
                sage=SageAttentionConfig(),
                vc_config=_MEAN_CONFIG,
            )
        with pytest.raises(ValueError, match="cannot be combined with sage"):
            BatchPrefillTSWrapper().plan(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                q_dtype=_FP8,
                k_dtype=_FP8,
                v_dtype=_FP8,
                out_dtype=torch.bfloat16,
                sage=SageAttentionConfig(),
                vc_config=_MEAN_CONFIG,
            )
        # SM107 rejects VC plans before workspace sizing.
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda *_a, **_k: (10, 7)
        )
        with pytest.raises(ValueError, match="SM107"):
            get_prims_ts_batch_prefill_workspace_size(
                device="cuda",
                batch_size=1,
                max_q_len=256,
                max_kv_len=256,
                num_qo_heads=2,
                num_kv_heads=2,
                head_dim=_HEAD_DIM,
                q_dtype=torch.bfloat16,
                k_dtype=torch.bfloat16,
                v_dtype=_FP8,
                out_dtype=torch.bfloat16,
                vc_config=_MEAN_CONFIG,
            )
    finally:
        context_compile.get_compiled_context.cache_clear()
        context_compile.context_compile_spec.cache_clear()

    # VCAttentionConfig derives v_smoothing=False when repair_tokens > 0 and computes
    # repair_tiles / repair_tail_len from repair_tokens.
    cfg_partial = VCAttentionConfig(repair_tokens=3)
    assert (
        not cfg_partial.v_smoothing
        and cfg_partial.repair_tiles == 1
        and cfg_partial.repair_tail_len == 3
    )
    cfg_full = VCAttentionConfig(repair_tokens=128)
    assert (
        not cfg_full.v_smoothing
        and cfg_full.repair_tiles == 1
        and cfg_full.repair_tail_len == 0
    )
    cfg_multi = VCAttentionConfig(repair_tokens=200)
    assert (
        not cfg_multi.v_smoothing
        and cfg_multi.repair_tiles == 2
        and cfg_multi.repair_tail_len == 72
    )
    with pytest.raises(ValueError, match="repair_tokens must be >= 0"):
        VCAttentionConfig(v_smoothing=False, repair_tokens=-1)
    with pytest.raises(ValueError, match="repair_tokens requires v_smoothing=False"):
        VCAttentionConfig(v_smoothing=True, repair_tokens=3)
    with pytest.raises(TypeError, match="repair_tokens must be an integer"):
        VCAttentionConfig(v_smoothing=False, repair_tokens=True)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        VCAttentionConfig(v_smoothing=False, repair_tiles=1)
    # Legacy positional (v_smoothing, repair_tiles) calls fail visibly instead of
    # silently interpreting tiles as tokens.
    with pytest.raises(TypeError, match="positional argument"):
        VCAttentionConfig(False, 1)


@_REQUIRES_VC_GPU
def test_vc_long_kv_fp22_and_int64_prepare():
    """Verify >262k KV accuracy under biased and correlated V and 64-bit prepare extents."""
    import cutlass
    from flashinfer.attention.prims_ts.variants.vc_attention.kernel import prepare

    assert prepare.fake1d(cutlass.BFloat16).shape[0].width == 64

    seq_kv, seq_q = 270000, 256
    sm_scale = 1.0 / math.sqrt(_HEAD_DIM)
    q, k, v = _random_inputs(1, seq_kv, 1, seq_len_q=seq_q)
    perm = torch.arange(seq_kv, device=k.device, dtype=torch.int32).view(1, 1, -1)

    # Biased V with v_smoothing=False catches Hopper FP22 under-accumulation.
    v_bias = (v.float() + 2.0).to(torch.bfloat16)
    w_plain = BatchPrefillTSWrapper()
    _plan(
        w_plain,
        batch_size=1,
        seq_len=seq_kv,
        num_heads=1,
        sm_scale=sm_scale,
        qk_dtype=_FP8,
        seq_len_q=seq_q,
        vc_config=VCAttentionConfig(v_smoothing=False),
    )
    ops_plain = w_plain.prepare_vc(q, k, v_bias, perm=perm)
    out_plain = w_plain.run(ops_plain.q, ops_plain.k, ops_plain.v, vc=ops_plain.params)
    ref_plain = vca.vc_reference(ops_plain, sm_scale=sm_scale)
    assert torch.isfinite(out_plain).all()
    assert _relative_error(out_plain.float(), ref_plain) < 3e-2

    # Correlated Q/K/V with v_smoothing=True catches FP22 drift on non-zero-mean weighted residuals.
    sign = (torch.arange(seq_kv, device=k.device) % 2 * 2 - 1).view(1, seq_kv, 1, 1)
    q_corr = (q.float() + 0.5).to(torch.bfloat16)
    k_corr = (k.float() + 0.5 * sign).to(torch.bfloat16)
    v_corr = (v.float() * 0.2 + 2.0 * sign).to(torch.bfloat16)
    w_corr = BatchPrefillTSWrapper()
    _plan(
        w_corr,
        batch_size=1,
        seq_len=seq_kv,
        num_heads=1,
        sm_scale=sm_scale,
        qk_dtype=_FP8,
        seq_len_q=seq_q,
        vc_config=VCAttentionConfig(v_smoothing=True),
    )
    ops_corr = w_corr.prepare_vc(q_corr, k_corr, v_corr, perm=perm)
    out_corr = w_corr.run(ops_corr.q, ops_corr.k, ops_corr.v, vc=ops_corr.params)
    ref_corr = vca.vc_reference(ops_corr, sm_scale=sm_scale)
    assert torch.isfinite(out_corr).all()
    assert _relative_error(out_corr.float(), ref_corr) < 3e-2


@_REQUIRES_VC_GPU
def test_vc_expcast_large_logits():
    """FP32 ExpCast affine stays finite and accurate under large uniform and spike logits."""
    device = torch.device("cuda")
    # Uniform large logits (s = 32768, softmax_scale = 1.0): BF16 affine rounding would
    # cancel every probability to 0 and divide 0 / 0 -> NaN.
    q = torch.full((1, 1, 1, _HEAD_DIM), 16.0, device=device, dtype=torch.bfloat16)
    k = torch.full((1, 128, 1, _HEAD_DIM), 16.0, device=device, dtype=torch.bfloat16)
    v = torch.ones((1, 128, 1, _HEAD_DIM), device=device, dtype=torch.bfloat16)
    perm = torch.arange(128, device=device, dtype=torch.int32).view(1, 1, -1)
    w = BatchPrefillTSWrapper()
    _plan(
        w,
        batch_size=1,
        seq_len=128,
        num_heads=1,
        sm_scale=1.0,
        qk_dtype=torch.bfloat16,
        seq_len_q=1,
        vc_config=VCAttentionConfig(v_smoothing=False),
    )
    ops = w.prepare_vc(q, k, v, perm=perm)
    out = w.run(ops.q, ops.k, ops.v, vc=ops.params)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(
        out.float(), torch.ones_like(out, dtype=torch.float32), rtol=0, atol=2e-2
    )

    # Huge uniform finite BF16 logits (Q=K=8192, default scale -> s = 2^33):
    # -8*m + VC_EXPCAST_CODE_BIAS would round away the bias in FP32 without row-max shift.
    if torch.cuda.get_device_capability() in vca.VC_NON_TCGEN05_COMPUTE_CAPABILITIES:
        q_huge = torch.full(
            (1, 1, 1, _HEAD_DIM), 8192.0, device=device, dtype=torch.bfloat16
        )
        k_huge = torch.full(
            (1, 128, 1, _HEAD_DIM), 8192.0, device=device, dtype=torch.bfloat16
        )
        w_huge = BatchPrefillTSWrapper()
        _plan(
            w_huge,
            batch_size=1,
            seq_len=128,
            num_heads=1,
            sm_scale=1.0 / math.sqrt(_HEAD_DIM),
            qk_dtype=torch.bfloat16,
            seq_len_q=1,
            vc_config=VCAttentionConfig(v_smoothing=False),
        )
        ops_huge = w_huge.prepare_vc(q_huge, k_huge, v, perm=perm)
        out_huge = w_huge.run(ops_huge.q, ops_huge.k, ops_huge.v, vc=ops_huge.params)
        assert torch.isfinite(out_huge).all()
        torch.testing.assert_close(
            out_huge.float(),
            torch.ones_like(out_huge, dtype=torch.float32),
            rtol=0,
            atol=2e-2,
        )

    # Default 1/sqrt(128) scale with differing logits near 116 (where BF16 affine rounding
    # overflows magic-128 +128 -> 0x437f into E4M3 NaN) and varying V across keys so
    # incorrect finite weights change the output.
    sm_scale = 1.0 / math.sqrt(_HEAD_DIM)
    q_s = torch.full(
        (1, 16, 1, _HEAD_DIM), 3.203125, device=device, dtype=torch.bfloat16
    )
    k_s = torch.empty((1, 128, 1, _HEAD_DIM), device=device, dtype=torch.bfloat16)
    k_s[:, :16] = 3.203125
    k_s[:, 16:48] = 3.171875
    k_s[:, 48:] = 3.125
    v_s = torch.empty((1, 128, 1, _HEAD_DIM), device=device, dtype=torch.bfloat16)
    v_s[:, :16] = 2.0
    v_s[:, 16:48] = 0.5
    v_s[:, 48:] = 0.125
    w_s = BatchPrefillTSWrapper()
    _plan(
        w_s,
        batch_size=1,
        seq_len=128,
        num_heads=1,
        sm_scale=sm_scale,
        qk_dtype=torch.bfloat16,
        seq_len_q=16,
        vc_config=VCAttentionConfig(v_smoothing=False),
    )
    ops_s = w_s.prepare_vc(q_s, k_s, v_s, perm=perm)
    out_s = w_s.run(ops_s.q, ops_s.k, ops_s.v, vc=ops_s.params)
    ref_s = vca.vc_reference(ops_s, sm_scale=sm_scale)
    assert torch.isfinite(out_s).all()
    assert _relative_error(out_s.float(), ref_s) < 6e-2

    # Tiny-scale INT8 Q/K on partial final tiles (both even and odd tail lengths):
    # padded tail positions must emit exact zero probability even when
    # INT32_MIN * tile_scale is close to zero.
    if torch.cuda.get_device_capability() in vca.VC_INT8_QK_COMPUTE_CAPABILITIES:
        for sk_tail in (130, 131):
            perm_tail = torch.arange(sk_tail, device=device, dtype=torch.int32).view(
                1, 1, -1
            )
            q_tiny = torch.full(
                (1, 16, 1, _HEAD_DIM), 1e-6, device=device, dtype=torch.bfloat16
            )
            k_tiny = torch.full(
                (1, sk_tail, 1, _HEAD_DIM), 1e-6, device=device, dtype=torch.bfloat16
            )
            v_tiny = torch.ones(
                (1, sk_tail, 1, _HEAD_DIM), device=device, dtype=torch.bfloat16
            )
            w_tiny = BatchPrefillTSWrapper()
            _plan(
                w_tiny,
                batch_size=1,
                seq_len=sk_tail,
                num_heads=1,
                sm_scale=sm_scale,
                qk_dtype=_INT8,
                seq_len_q=16,
                vc_config=VCAttentionConfig(v_smoothing=False),
            )
            ops_tiny = w_tiny.prepare_vc(q_tiny, k_tiny, v_tiny, perm=perm_tail)
            out_tiny = w_tiny.run(
                ops_tiny.q, ops_tiny.k, ops_tiny.v, vc=ops_tiny.params
            )
            ref_tiny = vca.vc_reference(ops_tiny, sm_scale=sm_scale)
            assert torch.isfinite(out_tiny).all()
            assert _relative_error(out_tiny.float(), ref_tiny) < 3e-2


@_REQUIRES_VC_GPU
@pytest.mark.parametrize("seq_kv", [64, 128, 200], ids=["short", "exact", "partial"])
def test_vc_repair_unused_slots_masked(seq_kv):
    """Unused zero-key repair slots must not raise the softmax max and underflow
    the original-token denominator when all valid logits are strongly negative."""
    device = torch.device("cuda")
    sm_scale = 1.0 / math.sqrt(_HEAD_DIM)
    q = torch.full((1, 16, 1, _HEAD_DIM), 4.0, device=device, dtype=torch.bfloat16)
    k = torch.full((1, seq_kv, 1, _HEAD_DIM), -4.0, device=device, dtype=torch.bfloat16)
    v = torch.ones((1, seq_kv, 1, _HEAD_DIM), device=device, dtype=torch.bfloat16)

    repair_tokens = vca.vc_repair_tokens(seq_kv, 0.02)
    wrapper = BatchPrefillTSWrapper()
    _plan(
        wrapper,
        batch_size=1,
        seq_len=seq_kv,
        num_heads=1,
        sm_scale=sm_scale,
        qk_dtype=torch.bfloat16,
        seq_len_q=16,
        vc_config=VCAttentionConfig(repair_tokens=repair_tokens),
    )
    ops = wrapper.prepare_vc(q, k, v)
    assert 0 < ops.repair_tokens < ops.repair_tiles * vca.VC_K_BLOCK_SIZE
    out = wrapper.run(ops.q, ops.k, ops.v, vc=ops.params)
    ref = vca.vc_reference(ops, sm_scale=sm_scale)
    assert torch.isfinite(out).all()
    assert torch.isfinite(ref).all()
    torch.testing.assert_close(out.float(), ref, rtol=0, atol=2e-2)
    torch.testing.assert_close(
        out.float(), torch.ones_like(out, dtype=torch.float32), rtol=0, atol=2e-2
    )


import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.runtime import from_dlpack

from flashinfer.attention.prims_ts.device import packing as _packing
from flashinfer.attention.prims_ts.variants.context.kernel.device import (
    expcast as _expcast,
)


@cute.kernel
def _common_packing_kernel(
    x_in: cute.Tensor,
    x_out: cute.Tensor,
    bf16_out: cute.Tensor,
    pack_out: cute.Tensor,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    idx = bid * 256 + tid
    if idx < x_in.shape[0]:
        x_out[idx] = _expcast.ceil_eighth(Float32(x_in[idx]))
    if idx < 256:
        pair = Int32(idx) | (Int32((idx ^ 0x55) & 0xFF) << Int32(8))
        bf16_out[idx] = _packing.e4m3x2_to_bf16x2(pair)
    if idx < 65536:
        w = Int32(idx) | (Int32(idx ^ 0x8000) << Int32(16))
        pack_out[idx] = _expcast.pack_f16x2x2_to_fp8_e4m3(w, w)


@cute.jit
def _run_common_packing(x_in, x_out, bf16_out, pack_out):
    _common_packing_kernel(x_in, x_out, bf16_out, pack_out).launch(
        grid=(256, 1, 1), block=(256, 1, 1)
    )


@cute.kernel
def _fp4_packing_kernel(
    words_in: cute.Tensor,
    sfs_in: cute.Tensor,
    cvt0_out: cute.Tensor,
    cvt1_out: cute.Tensor,
    mul_out: cute.Tensor,
    sc0_out: cute.Tensor,
    sc1_out: cute.Tensor,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    idx = bid * 256 + tid
    if idx < words_in.shape[0]:
        w = Int32(words_in[idx])
        sf = Int32(sfs_in[idx])
        # Dirty upper bytes (including 0x7F NaN) must be ignored by cvt_e2m1_word_to_e4m3_words.
        w0, w1 = _packing.cvt_e2m1_word_to_e4m3_words(
            w, (sf & Int32(0xFF)) | Int32(0xFF7F7F00)
        )
        cvt0_out[idx] = w0
        cvt1_out[idx] = w1
        mul_out[idx] = _packing.mul_e2m1x4_e4m3x4(w, sf)
        sf_bcast = (sf & Int32(0xFF)) * Int32(0x01010101)
        s0, s1 = _packing.scale_e2m1x8_to_e4m3x8(w, sf_bcast)
        sc0_out[idx] = s0
        sc1_out[idx] = s1


@cute.jit
def _run_fp4_packing(wi, si, c0, c1, mo, s0, s1):
    _fp4_packing_kernel(wi, si, c0, c1, mo, s0, s1).launch(
        grid=(16, 1, 1), block=(256, 1, 1)
    )


@_REQUIRES_VC_GPU
def test_vc_packing_and_expcast_helpers(monkeypatch):
    """Verify shared packing.py and expcast.py CuTe DSL helpers against exact references."""
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(device)

    # Check fallback path of e4m3x2_to_bf16x2 alongside ceil_eighth and pack_f16x2x2_to_fp8_e4m3.
    monkeypatch.setattr(_packing, "has_direct_bf16_fp4_fp8_cvt", lambda: False)
    ceil_vals = torch.tensor(
        [
            -1024.0,
            -3.1,
            -0.125,
            0.0,
            0.001,
            0.125,
            1.3,
            65536.0,
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float32,
        device=device,
    )
    ceil_out = torch.empty_like(ceil_vals)
    bf16_out = torch.empty(256, dtype=torch.int32, device=device)
    pack_out = torch.empty(65536, dtype=torch.int32, device=device)
    fn_common = cute.compile(
        _run_common_packing,
        from_dlpack(ceil_vals),
        from_dlpack(ceil_out),
        from_dlpack(bf16_out),
        from_dlpack(pack_out),
    )
    fn_common(
        from_dlpack(ceil_vals),
        from_dlpack(ceil_out),
        from_dlpack(bf16_out),
        from_dlpack(pack_out),
    )
    torch.cuda.synchronize()

    expected_ceil = torch.tensor(
        [
            v if not math.isfinite(v) else math.ceil(v * 8.0) * 0.125
            for v in ceil_vals.tolist()
        ],
        dtype=torch.float32,
        device=device,
    )
    assert torch.equal(ceil_out, expected_ceil)

    # e4m3x2_to_bf16x2 across all 256 byte values (low & high halves).
    e4_bytes = torch.arange(256, dtype=torch.uint8, device=device)
    e4_lo = e4_bytes.view(torch.float8_e4m3fn)
    e4_hi = (e4_bytes ^ 0x55).view(torch.float8_e4m3fn)
    got_bf16 = bf16_out.view(torch.bfloat16).view(256, 2)
    ref_bf16 = torch.stack((e4_lo.to(torch.bfloat16), e4_hi.to(torch.bfloat16)), dim=1)
    finite_mask = ~ref_bf16.isnan()
    assert torch.equal(
        got_bf16.view(torch.int16)[finite_mask],
        ref_bf16.view(torch.int16)[finite_mask],
    )
    assert got_bf16[~finite_mask].isnan().all()

    # pack_f16x2x2_to_fp8_e4m3 across all 65536 FP16 bit patterns (satfinite).
    f16_all = (
        torch.arange(65536, dtype=torch.int32, device=device)
        .to(torch.int16)
        .view(torch.float16)
    )
    f16_sat = torch.where(f16_all.isnan(), f16_all, f16_all.clamp(-448.0, 448.0))
    ref_e4 = f16_sat.to(torch.float8_e4m3fn).view(torch.uint8)
    got_e4 = pack_out.view(torch.uint8).view(65536, 4)
    non_nan = ~f16_all.isnan()
    assert torch.equal(got_e4[non_nan, 0], ref_e4[non_nan])
    assert torch.equal(got_e4[non_nan, 2], ref_e4[non_nan])
    assert got_e4[~non_nan, 0].view(torch.float8_e4m3fn).isnan().all()

    # FP4 -> FP8 shared decode/MLA conversion helpers require Blackwell (SM100+).
    if cap < (10, 0):
        return

    monkeypatch.setattr(_packing, "has_packed_e4m3_e2m1_mul", lambda: False)

    # All 16*256 = 4096 (e2m1 nibble, e4m3 scale) combinations plus distinct nibble words.
    nibs = torch.arange(4096, dtype=torch.int32, device=device) & 15
    sfs = (torch.arange(4096, dtype=torch.int32, device=device) >> 4) & 255
    words = torch.zeros(4096, dtype=torch.int32, device=device)
    for k_nib in range(8):
        words = words | (((nibs + k_nib) & 15) << (4 * k_nib))
    sf_words = (
        sfs
        | (((sfs + 1) & 255) << 8)
        | (((sfs + 2) & 255) << 16)
        | (((sfs + 3) & 255) << 24)
    )
    c0, c1 = torch.empty_like(words), torch.empty_like(words)
    mo = torch.empty_like(words)
    s0, s1 = torch.empty_like(words), torch.empty_like(words)
    fn_fp4 = cute.compile(
        _run_fp4_packing,
        from_dlpack(words),
        from_dlpack(sf_words),
        from_dlpack(c0),
        from_dlpack(c1),
        from_dlpack(mo),
        from_dlpack(s0),
        from_dlpack(s1),
    )
    fn_fp4(
        from_dlpack(words),
        from_dlpack(sf_words),
        from_dlpack(c0),
        from_dlpack(c1),
        from_dlpack(mo),
        from_dlpack(s0),
        from_dlpack(s1),
    )
    torch.cuda.synchronize()

    # scale_e2m1x8_to_e4m3x8 with broadcast sf must match cvt_e2m1_word_to_e4m3_words bit-for-bit.
    assert torch.equal(s0, c0)
    assert torch.equal(s1, c1)

    # Exact FP16-multiply + satfinite-E4M3 reference for all 8 nibbles and mul_e2m1x4_e4m3x4.
    e2m1_lut = torch.tensor(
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
        dtype=torch.float16,
        device=device,
    )
    sf0_f16 = sfs.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float16)
    got_c_bytes = torch.cat(
        (c0.view(torch.uint8).view(4096, 4), c1.view(torch.uint8).view(4096, 4)), dim=1
    )
    for k_nib in range(8):
        prod = e2m1_lut[(nibs + k_nib) & 15] * sf0_f16
        sat = torch.where(prod.isnan(), prod, prod.clamp(-448.0, 448.0))
        ref_b = sat.to(torch.float8_e4m3fn).view(torch.uint8)
        ok = ~prod.isnan()
        assert torch.equal(got_c_bytes[ok, k_nib], ref_b[ok])
        assert got_c_bytes[~ok, k_nib].view(torch.float8_e4m3fn).isnan().all()

    got_m_bytes = mo.view(torch.uint8).view(4096, 4)
    for k_lane in range(4):
        sf_lane = (
            ((sfs + k_lane) & 255)
            .to(torch.uint8)
            .view(torch.float8_e4m3fn)
            .to(torch.float16)
        )
        prod = e2m1_lut[(nibs + 2 * k_lane) & 15] * sf_lane
        sat = torch.where(prod.isnan(), prod, prod.clamp(-448.0, 448.0))
        ref_b = sat.to(torch.float8_e4m3fn).view(torch.uint8)
        ok = ~prod.isnan()
        assert torch.equal(got_m_bytes[ok, k_lane], ref_b[ok])
        assert got_m_bytes[~ok, k_lane].view(torch.float8_e4m3fn).isnan().all()
