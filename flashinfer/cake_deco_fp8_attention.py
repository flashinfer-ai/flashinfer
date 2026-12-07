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
"""Host runtime for Cake FP8 DeCo-Attention across SM90, SM100, SM103 and SM107.

Implements the five-stage single-pass block-scaled FP8 DeCo-Attention pipeline
(tile K/V statistics -> head/block finalize -> online Hadamard-space principal
basis estimation -> fused Hadamard rotation, E4M3 quantization and rank-``r``
residual compensation -> FP8 attention) with zero per-launch host syncs and
optional caller-owned workspaces for CUDA Graph capture and replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, Optional

import torch
import tvm_ffi

if TYPE_CHECKING:
    from .jit import cake_program

__all__ = [
    "DecoFP8AttentionRunner",
    "deco_fp8_attention_launch",
    "deco_fp8_attention_workspace_bytes",
    "is_cake_deco_fp8_attention_available",
]

_BLOCK = 128
_SM90_ROWS_PER_CTA = 64
_SM100_WORK_ROWS = 256
_ALIGN = 128
_SUPPORTED_HEAD_DIMS = (64, 128)
_SUPPORTED_TARGETS = ("sm_90a", "sm_100a", "sm_103a", "sm_107a")


@lru_cache(maxsize=1)
def _program_tables() -> tuple[
    dict[tuple[int, str, int], cake_program.CakeProgram],
    dict[tuple[int, str, int], cake_program.CakeProgram],
    dict[tuple[int, int], cake_program.CakeProgram],
    dict[tuple[int, int], dict[str, cake_program.CakeProgram]],
    dict[int, dict[str, cake_program.CakeProgram]],
    dict[int, dict[str, cake_program.CakeProgram]],
    dict[tuple[int, int], dict[str, cake_program.CakeProgram]],
]:
    from .jit import cake_deco_fp8_attention as _jit

    sm90_quant: dict[tuple[int, str, int], cake_program.CakeProgram] = {
        (16, "head", 128): _jit.SM90_QUANT_R16_HEAD_D128,
        (32, "head", 128): _jit.SM90_QUANT_R32_HEAD_D128,
        (0, "head", 128): _jit.SM90_QUANT_R0_HEAD_D128,
        (16, "block", 128): _jit.SM90_QUANT_R16_BLOCK_D128,
        (32, "block", 128): _jit.SM90_QUANT_R32_BLOCK_D128,
        (16, "head", 64): _jit.SM90_QUANT_R16_HEAD_D64,
        (32, "head", 64): _jit.SM90_QUANT_R32_HEAD_D64,
        (0, "head", 64): _jit.SM90_QUANT_R0_HEAD_D64,
        (16, "block", 64): _jit.SM90_QUANT_R16_BLOCK_D64,
        (32, "block", 64): _jit.SM90_QUANT_R32_BLOCK_D64,
    }
    sm90_attn: dict[tuple[int, str, int], cake_program.CakeProgram] = {
        (16, "head", 128): _jit.SM90_ATTN_R16_HEAD_D128,
        (32, "head", 128): _jit.SM90_ATTN_R32_HEAD_D128,
        (0, "head", 128): _jit.SM90_ATTN_R0_HEAD_D128,
        (16, "block", 128): _jit.SM90_ATTN_R16_BLOCK_D128,
        (32, "block", 128): _jit.SM90_ATTN_R32_BLOCK_D128,
        (16, "head", 64): _jit.SM90_ATTN_R16_HEAD_D64,
        (32, "head", 64): _jit.SM90_ATTN_R32_HEAD_D64,
        (0, "head", 64): _jit.SM90_ATTN_R0_HEAD_D64,
        (16, "block", 64): _jit.SM90_ATTN_R16_BLOCK_D64,
        (32, "block", 64): _jit.SM90_ATTN_R32_BLOCK_D64,
    }
    sm100_quant: dict[tuple[int, int], cake_program.CakeProgram] = {
        (16, 128): _jit.SM100_QUANT_R16_D128,
        (32, 128): _jit.SM100_QUANT_R32_D128,
        (0, 128): _jit.SM100_QUANT_R0_D128,
        (16, 64): _jit.SM100_QUANT_R16_D64,
        (32, 64): _jit.SM100_QUANT_R32_D64,
        (0, 64): _jit.SM100_QUANT_R0_D64,
    }
    sm100_attn: dict[tuple[int, int], dict[str, cake_program.CakeProgram]] = {
        (16, 128): _jit.SM100_ATTN_R16_D128,
        (32, 128): _jit.SM100_ATTN_R32_D128,
        (0, 128): _jit.SM100_ATTN_R0_D128,
        (16, 64): _jit.SM100_ATTN_R16_D64,
        (32, 64): _jit.SM100_ATTN_R32_D64,
        (0, 64): _jit.SM100_ATTN_R0_D64,
    }
    stats_partials: dict[int, dict[str, cake_program.CakeProgram]] = {
        128: _jit.STATS_PARTIALS_D128,
        64: _jit.STATS_PARTIALS_D64,
    }
    stats_finalize: dict[int, dict[str, cake_program.CakeProgram]] = {
        128: _jit.STATS_FINALIZE_D128,
        64: _jit.STATS_FINALIZE_D64,
    }
    basis: dict[tuple[int, int], dict[str, cake_program.CakeProgram]] = {
        (16, 128): _jit.BASIS_R16_D128,
        (32, 128): _jit.BASIS_R32_D128,
        (16, 64): _jit.BASIS_R16_D64,
        (32, 64): _jit.BASIS_R32_D64,
    }
    return (
        sm90_quant,
        sm90_attn,
        sm100_quant,
        sm100_attn,
        stats_partials,
        stats_finalize,
        basis,
    )


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(n: int, align: int = _ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _resolve_target(device: torch.device) -> str:
    from .jit import cake_program

    cap = torch.cuda.get_device_capability(device)
    target = cake_program.CAPABILITY_TARGET.get((int(cap[0]), int(cap[1])))
    if target not in _SUPPORTED_TARGETS:
        raise RuntimeError(
            f"Cake FP8 DeCo-Attention has no build for compute capability {cap}; "
            f"supported targets are {list(_SUPPORTED_TARGETS)}"
        )
    return target


def _resolve_rank(target: str, rank: Optional[int]) -> int:
    if rank is None:
        return 32 if target == "sm_107a" else 16
    r = int(rank)
    allowed = (0, 32) if target == "sm_107a" else (0, 16, 32)
    if r not in allowed:
        raise ValueError(
            f"rank={r} is not supported on {target}; supported ranks are {list(allowed)}"
        )
    return r


def _validate_variant(target: str, head_dim: int, rank: int, v_smooth: str) -> None:
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"head_dim={head_dim} is not supported; expected one of {list(_SUPPORTED_HEAD_DIMS)}"
        )
    if v_smooth not in ("head", "block"):
        raise ValueError(
            f"v_smooth={v_smooth!r} is not supported; expected 'head' or 'block'"
        )
    if v_smooth == "block" and (target != "sm_90a" or rank == 0):
        raise ValueError(
            f"v_smooth='block' is only supported on sm_90a with rank in (16, 32); "
            f"got target={target!r}, rank={rank}"
        )


def is_cake_deco_fp8_attention_available(
    device: torch.device | str | int | None = None,
    *,
    head_dim: int = 128,
    rank: Optional[int] = None,
    v_smooth: Literal["head", "block"] = "head",
) -> bool:
    """Return True when the device and variant are supported by Cake FP8 DeCo-Attention."""
    if not torch.cuda.is_available():
        return False
    from .jit import cake_program

    dev = torch.device("cuda" if device is None else device)
    cap = torch.cuda.get_device_capability(dev)
    target = cake_program.CAPABILITY_TARGET.get((int(cap[0]), int(cap[1])))
    if target not in _SUPPORTED_TARGETS:
        return False
    try:
        r = _resolve_rank(target, rank)
        _validate_variant(target, head_dim, r, v_smooth)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class _PlanGeometry:
    target: str
    batch_size: int
    max_seqlen_q: int
    max_seqlen_kv: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rank: int
    v_smooth: str
    num_live_kv_blocks: int
    num_q_blocks: int
    num_kv_blocks: int
    num_kv_slabs: int
    s_q_pad: int
    s_kv_pad: int
    q8_rows: int
    k8_rows: int
    q8_cols: int
    qc_bytes: int
    num_work: int


def _plan_geometry(
    target: str,
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rank: int,
    v_smooth: str,
) -> _PlanGeometry:
    sq = max(1, max_seqlen_q)
    skv = max(1, max_seqlen_kv)
    num_live = _cdiv(skv, _BLOCK)
    if target == "sm_90a":
        tps = (128 // (2 * rank)) if rank > 0 else 1
        if head_dim == 64:
            tps = max(2, tps)
        num_q_blocks = _cdiv(sq, _BLOCK)
        num_kv_slabs = _cdiv(skv, _BLOCK * tps)
        num_kv_blocks = num_kv_slabs * tps
        s_q_pad = num_q_blocks * _BLOCK
        s_kv_pad = num_kv_blocks * _BLOCK
        q8_rows = (s_q_pad // 2) if head_dim == 64 else s_q_pad
        k8_rows = (s_kv_pad // 2) if head_dim == 64 else s_kv_pad
        q8_cols = 128
        qc_bytes = (2 * rank) if rank > 0 else 4
        num_work = _cdiv(sq, _SM90_ROWS_PER_CTA) * batch_size * num_q_heads
    else:
        s_q_pad = _cdiv(sq, _SM100_WORK_ROWS) * _SM100_WORK_ROWS
        s_kv_pad = _cdiv(skv, _SM100_WORK_ROWS) * _SM100_WORK_ROWS
        num_q_blocks = s_q_pad // _BLOCK
        num_kv_blocks = s_kv_pad // _BLOCK
        num_kv_slabs = 1
        q8_rows = s_q_pad
        k8_rows = s_kv_pad
        q8_cols = head_dim
        qc_bytes = (2 * rank) if rank > 0 else 32
        num_work = _cdiv(sq, _SM100_WORK_ROWS) * batch_size * num_q_heads
    return _PlanGeometry(
        target=target,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rank=rank,
        v_smooth=v_smooth,
        num_live_kv_blocks=num_live,
        num_q_blocks=num_q_blocks,
        num_kv_blocks=num_kv_blocks,
        num_kv_slabs=num_kv_slabs,
        s_q_pad=s_q_pad,
        s_kv_pad=s_kv_pad,
        q8_rows=q8_rows,
        k8_rows=k8_rows,
        q8_cols=q8_cols,
        qc_bytes=qc_bytes,
        num_work=num_work,
    )


def _workspace_specs(
    g: _PlanGeometry,
) -> tuple[dict[str, tuple[int, tuple[int, ...], torch.dtype]], int]:
    bh_q = g.batch_size * g.num_q_heads
    bh_kv = g.batch_size * g.num_kv_heads
    entries: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        ("partials", (bh_kv, g.num_live_kv_blocks, 5, g.head_dim), torch.float32),
        ("v_mean_blk", (bh_kv, g.num_live_kv_blocks, g.head_dim), torch.float32),
        ("mean_k", (bh_kv, g.head_dim), torch.float32),
        ("v_scale_blk", (bh_kv, g.head_dim), torch.float32),
        ("v_mean_head", (bh_kv, g.head_dim), torch.float32),
        ("v_scale_head", (bh_kv, g.head_dim), torch.float32),
        ("b_rot", (bh_kv, g.head_dim, max(1, g.rank)), torch.float32),
        ("q_scale", (bh_q, g.num_q_blocks), torch.float32),
        ("k_scale", (bh_kv, g.num_kv_blocks), torch.float32),
        ("dummy_cu_q", (g.batch_size + 1,), torch.int32),
        ("dummy_cu_kv", (g.batch_size + 1,), torch.int32),
    ]
    if g.target == "sm_90a":
        entries.extend(
            [
                ("q8", (bh_q, g.q8_rows, g.q8_cols), torch.float8_e4m3fn),
                ("qc8", (bh_q, g.s_q_pad, g.qc_bytes), torch.uint8),
                ("k8", (bh_kv, g.k8_rows, g.q8_cols), torch.float8_e4m3fn),
                ("kc8", (bh_kv, g.num_kv_slabs * _BLOCK, 128), torch.float8_e4m3fn),
                ("vt8", (bh_kv, g.head_dim, g.s_kv_pad), torch.float8_e4m3fn),
                ("v_mean_scaled", (bh_kv, g.num_kv_blocks, g.head_dim), torch.float32),
            ]
        )
    else:
        entries.extend(
            [
                ("q8", (bh_q, g.s_q_pad, g.head_dim), torch.uint8),
                ("qc8", (bh_q, g.s_q_pad, g.qc_bytes), torch.uint8),
                ("k8", (bh_kv, g.s_kv_pad, g.head_dim), torch.uint8),
                ("kc8", (bh_kv, g.s_kv_pad, g.qc_bytes), torch.uint8),
                ("v8", (bh_kv, g.s_kv_pad, g.head_dim), torch.uint8),
            ]
        )
    layout: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
    offset = 0
    for name, shape, dtype in entries:
        n_elem = 1
        for dim in shape:
            n_elem *= dim
        nbytes = n_elem * torch.empty((), dtype=dtype).element_size()
        layout[name] = (offset, shape, dtype)
        offset = _align_up(offset + max(1, nbytes))
    return layout, offset


def deco_fp8_attention_workspace_bytes(
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    rank: Optional[int] = None,
    v_smooth: Literal["head", "block"] = "head",
    target: Optional[str] = None,
    device: torch.device | str | int | None = None,
) -> int:
    """Return the exact uint8 workspace size in bytes required for a launch."""
    if target is None:
        dev = torch.device("cuda" if device is None else device)
        target = _resolve_target(dev)
    r = _resolve_rank(target, rank)
    _validate_variant(target, head_dim, r, v_smooth)
    geom = _plan_geometry(
        target,
        batch_size,
        max_seqlen_q,
        max_seqlen_kv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        r,
        v_smooth,
    )
    _, total = _workspace_specs(geom)
    return total


def _slice_workspace(
    workspace: torch.Tensor,
    specs: dict[str, tuple[int, tuple[int, ...], torch.dtype]],
) -> dict[str, torch.Tensor]:
    views: dict[str, torch.Tensor] = {}
    for name, (off, shape, dtype) in specs.items():
        n_elem = 1
        for dim in shape:
            n_elem *= dim
        nbytes = n_elem * torch.empty((), dtype=dtype).element_size()
        views[name] = workspace[off : off + nbytes].view(dtype).view(shape)
    return views


def _select_programs(
    target: str, head_dim: int, rank: int, v_smooth: str
) -> tuple[
    cake_program.CakeProgram,
    cake_program.CakeProgram,
    Optional[cake_program.CakeProgram],
    cake_program.CakeProgram,
    cake_program.CakeProgram,
]:
    (
        sm90_quant,
        sm90_attn,
        sm100_quant,
        sm100_attn,
        stats_partials,
        stats_finalize,
        basis,
    ) = _program_tables()
    p_part = stats_partials[head_dim][target]
    p_fin = stats_finalize[head_dim][target]
    p_basis = None if rank == 0 else basis[(rank, head_dim)][target]
    if target == "sm_90a":
        p_quant = sm90_quant[(rank, v_smooth, head_dim)]
        p_attn = sm90_attn[(rank, v_smooth, head_dim)]
    else:
        p_quant = sm100_quant[(rank, head_dim)]
        p_attn = sm100_attn[(rank, head_dim)][target]
    return p_part, p_fin, p_basis, p_quant, p_attn


def _parse_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_kv: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_kv: Optional[int],
    kv_layout: Literal["NHD", "HND"],
) -> tuple[
    bool,
    int,
    int,
    int,
    int,
    int,
    int,
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
]:
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"Cake FP8 DeCo-Attention requires bfloat16 Q, K, V; got {q.dtype}, {k.dtype}, {v.dtype}"
        )
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("Q, K, V must be CUDA tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q, K, V must live on the same CUDA device")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError(
            "Q, K, V must be contiguous in their declared layout (NHD, HND, or ragged THD)"
        )
    is_varlen = cu_seqlens_q is not None or cu_seqlens_kv is not None
    if is_varlen:
        if cu_seqlens_q is None or cu_seqlens_kv is None:
            raise ValueError(
                "both cu_seqlens_q and cu_seqlens_kv must be provided for varlen"
            )
        if max_seqlen_q is None or max_seqlen_kv is None:
            raise ValueError(
                "max_seqlen_q and max_seqlen_kv must be provided for varlen"
            )
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError(
                f"varlen Q, K, V must be 3-D [total, H, D]; got {q.ndim}D, {k.ndim}D, {v.ndim}D"
            )
        if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_kv.dtype != torch.int32:
            raise ValueError("cu_seqlens_q and cu_seqlens_kv must be int32 tensors")
        if (
            cu_seqlens_q.ndim != 1
            or cu_seqlens_kv.ndim != 1
            or cu_seqlens_q.shape != cu_seqlens_kv.shape
        ):
            raise ValueError(
                "cu_seqlens_q and cu_seqlens_kv must be 1-D tensors of equal length [B + 1]"
            )
        if not (
            cu_seqlens_q.is_cuda
            and cu_seqlens_kv.is_cuda
            and cu_seqlens_q.is_contiguous()
            and cu_seqlens_kv.is_contiguous()
        ):
            raise ValueError(
                "cu_seqlens_q and cu_seqlens_kv must be contiguous CUDA tensors"
            )
        if cu_seqlens_q.device != q.device or cu_seqlens_kv.device != q.device:
            raise ValueError(
                "cu_seqlens_q and cu_seqlens_kv must be on the same CUDA device as Q"
            )
        batch_size = int(cu_seqlens_q.shape[0]) - 1
        if batch_size < 1:
            raise ValueError(
                "cu_seqlens must have at least 2 elements (batch_size >= 1)"
            )
        num_q_heads, head_dim = int(q.shape[1]), int(q.shape[2])
        num_kv_heads = int(k.shape[1])
        if k.shape != v.shape or int(k.shape[2]) != head_dim:
            raise ValueError(
                f"K shape {tuple(k.shape)} and V shape {tuple(v.shape)} mismatch head_dim={head_dim}"
            )
        sq, skv = int(max_seqlen_q), int(max_seqlen_kv)
        q_strides = (0, int(q.stride(0)), int(q.stride(1)))
        k_strides = (0, int(k.stride(0)), int(k.stride(1)))
        v_strides = (0, int(v.stride(0)), int(v.stride(1)))
    else:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                f"dense Q, K, V must be 4-D ({kv_layout}); got {q.ndim}D, {k.ndim}D, {v.ndim}D"
            )
        if kv_layout == "NHD":
            batch_size, sq, num_q_heads, head_dim = map(int, q.shape)
            bk, skv, num_kv_heads, dk = map(int, k.shape)
            q_strides = (int(q.stride(0)), int(q.stride(1)), int(q.stride(2)))
            k_strides = (int(k.stride(0)), int(k.stride(1)), int(k.stride(2)))
            v_strides = (int(v.stride(0)), int(v.stride(1)), int(v.stride(2)))
        elif kv_layout == "HND":
            batch_size, num_q_heads, sq, head_dim = map(int, q.shape)
            bk, num_kv_heads, skv, dk = map(int, k.shape)
            q_strides = (int(q.stride(0)), int(q.stride(2)), int(q.stride(1)))
            k_strides = (int(k.stride(0)), int(k.stride(2)), int(k.stride(1)))
            v_strides = (int(v.stride(0)), int(v.stride(2)), int(v.stride(1)))
        else:
            raise ValueError(f"kv_layout must be 'NHD' or 'HND', got {kv_layout!r}")
        if bk != batch_size or dk != head_dim or k.shape != v.shape:
            raise ValueError(
                f"K shape {tuple(k.shape)} and V shape {tuple(v.shape)} do not match Q shape {tuple(q.shape)}"
            )
    if (
        num_kv_heads < 1
        or num_q_heads < num_kv_heads
        or num_q_heads % num_kv_heads != 0
    ):
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
        )
    return (
        is_varlen,
        batch_size,
        sq,
        skv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_strides,
        k_strides,
        v_strides,
    )


class DecoFP8AttentionRunner:
    """Prepared zero-allocation runner for Cake FP8 DeCo-Attention (CUDA Graph safe).

    Prepare once for a fixed shape/target configuration (allocating or binding a
    caller-owned uint8 workspace), then call :meth:`run` repeatedly—including
    inside a CUDA Graph capture—with zero memory allocation and zero host sync.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        max_seqlen_q: int,
        max_seqlen_kv: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rank: Optional[int] = None,
        v_smooth: Literal["head", "block"] = "head",
        causal: bool = False,
        kv_layout: Literal["NHD", "HND"] = "NHD",
        is_varlen: bool = False,
        softmax_scale: Optional[float] = None,
        workspace_buffer: Optional[torch.Tensor] = None,
        device: torch.device | str | int | None = None,
    ) -> None:
        self.device = torch.device("cuda" if device is None else device)
        self.target = _resolve_target(self.device)
        self.rank = _resolve_rank(self.target, rank)
        self.v_smooth = v_smooth
        self.causal = bool(causal)
        self.kv_layout = kv_layout
        self.is_varlen = bool(is_varlen)
        _validate_variant(self.target, head_dim, self.rank, v_smooth)
        if (
            num_kv_heads < 1
            or num_q_heads < num_kv_heads
            or num_q_heads % num_kv_heads != 0
        ):
            raise ValueError(
                f"num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
            )

        self.geom = _plan_geometry(
            self.target,
            batch_size,
            max_seqlen_q,
            max_seqlen_kv,
            num_q_heads,
            num_kv_heads,
            head_dim,
            self.rank,
            v_smooth,
        )
        self._specs, self.workspace_bytes = _workspace_specs(self.geom)
        if workspace_buffer is None:
            self.workspace = torch.empty(
                self.workspace_bytes, dtype=torch.uint8, device=self.device
            )
        else:
            if (
                not workspace_buffer.is_cuda
                or workspace_buffer.device != self.device
                or workspace_buffer.dtype != torch.uint8
                or not workspace_buffer.is_contiguous()
                or workspace_buffer.numel() < self.workspace_bytes
            ):
                raise ValueError(
                    f"workspace_buffer must be a contiguous uint8 CUDA tensor on {self.device} "
                    f"with at least {self.workspace_bytes} bytes"
                )
            if workspace_buffer.data_ptr() % _ALIGN != 0:
                raise ValueError(
                    f"workspace_buffer data_ptr must be {_ALIGN}-byte aligned"
                )
            self.workspace = workspace_buffer
        self._views = _slice_workspace(self.workspace, self._specs)

        p_part, p_fin, p_basis, p_quant, p_attn = _select_programs(
            self.target, head_dim, self.rank, v_smooth
        )
        self._e_part = p_part.entry(self.target)
        self._e_fin = p_fin.entry(self.target)
        self._e_basis = None if p_basis is None else p_basis.entry(self.target)
        self._e_quant = p_quant.entry(self.target)
        self._e_attn = p_attn.entry(self.target)
        scale = (head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
        self.softmax_scale_log2 = scale / math.log(2.0)

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        softmax_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Execute the prepared 5-stage pipeline without allocating workspace memory."""
        (
            is_varlen,
            B,
            sq,
            skv,
            H_q,
            H_kv,
            D,
            q_st,
            k_st,
            v_st,
        ) = _parse_inputs(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            max_seqlen_q=self.geom.max_seqlen_q if self.is_varlen else None,
            max_seqlen_kv=self.geom.max_seqlen_kv if self.is_varlen else None,
            kv_layout=self.kv_layout,
        )
        g = self.geom
        if (
            is_varlen != self.is_varlen
            or g.batch_size != B
            or sq != g.max_seqlen_q
            or skv != g.max_seqlen_kv
            or H_q != g.num_q_heads
            or H_kv != g.num_kv_heads
            or g.head_dim != D
        ):
            raise ValueError(
                "Input geometry does not match the prepared DecoFP8AttentionRunner"
            )
        if out is None:
            out = torch.empty_like(q)
        else:
            if (
                out.shape != q.shape
                or out.dtype != torch.bfloat16
                or out.device != q.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"out must be a contiguous bfloat16 CUDA tensor matching Q shape {tuple(q.shape)}"
                )
        if q.numel() == 0 or sq == 0:
            return out
        if k.numel() == 0 or skv == 0:
            out.zero_()
            return out

        o_st = q_st
        scale_log2 = (
            self.softmax_scale_log2
            if softmax_scale is None
            else (float(softmax_scale) / math.log(2.0))
        )
        views = self._views
        cu_q = cu_seqlens_q if is_varlen else views["dummy_cu_q"]
        cu_kv = cu_seqlens_kv if is_varlen else views["dummy_cu_kv"]
        bh_q = B * H_q
        bh_kv = B * H_kv
        is_vl = 1 if is_varlen else 0
        is_c = 1 if self.causal else 0

        with tvm_ffi.use_torch_stream():
            self._e_part(
                k,
                v,
                views["partials"],
                views["v_mean_blk"],
                cu_kv,
                skv,
                H_kv,
                g.num_live_kv_blocks,
                is_vl,
                k_st[0],
                k_st[1],
                k_st[2],
                v_st[0],
                v_st[1],
                v_st[2],
                bh_kv * g.num_live_kv_blocks,
                1,
                1,
            )
            self._e_fin(
                views["partials"],
                views["mean_k"],
                views["v_scale_blk"],
                views["v_mean_head"],
                views["v_scale_head"],
                cu_kv,
                skv,
                H_kv,
                g.num_live_kv_blocks,
                is_vl,
                bh_kv,
                1,
                1,
            )
            if self._e_basis is not None:
                self._e_basis(
                    q,
                    k,
                    views["mean_k"],
                    views["b_rot"],
                    cu_q,
                    cu_kv,
                    sq,
                    skv,
                    H_q,
                    H_kv,
                    is_vl,
                    q_st[0],
                    q_st[1],
                    q_st[2],
                    k_st[0],
                    k_st[1],
                    k_st[2],
                    bh_kv,
                    1,
                    1,
                )

            max_blocks = max(g.num_q_blocks, g.num_kv_blocks)
            if self.target == "sm_90a":
                block_vs = self.v_smooth == "block"
                vs_in = views["v_scale_blk"] if block_vs else views["v_scale_head"]
                vm_in = views["v_mean_blk"] if block_vs else views["v_mean_head"]
                vm_aux = views["v_mean_scaled"] if block_vs else views["v_mean_head"]
                q8_u32 = views["q8"].view(torch.uint8).view(torch.uint32)
                qc8_u32 = views["qc8"].view(torch.uint32)
                k8_u32 = views["k8"].view(torch.uint8).view(torch.uint32)
                kc8_u32 = views["kc8"].view(torch.uint8).view(torch.uint32)
                vt8_u32 = views["vt8"].view(torch.uint8).view(torch.uint32)
                self._e_quant(
                    q,
                    k,
                    v,
                    views["mean_k"],
                    vs_in,
                    vm_in,
                    views["b_rot"],
                    q8_u32,
                    qc8_u32,
                    k8_u32,
                    kc8_u32,
                    vt8_u32,
                    views["q_scale"],
                    views["k_scale"],
                    views["v_mean_scaled"],
                    cu_q,
                    cu_kv,
                    sq,
                    skv,
                    H_q,
                    H_kv,
                    g.num_q_blocks,
                    g.num_kv_blocks,
                    g.num_live_kv_blocks,
                    g.num_kv_slabs,
                    is_vl,
                    q_st[0],
                    q_st[1],
                    q_st[2],
                    k_st[0],
                    k_st[1],
                    k_st[2],
                    v_st[0],
                    v_st[1],
                    v_st[2],
                    bh_q * max_blocks,
                    1,
                    1,
                )
                self._e_attn(
                    views["q8"],
                    qc8_u32,
                    views["k8"],
                    views["kc8"],
                    views["vt8"],
                    out,
                    views["q_scale"],
                    views["k_scale"],
                    vs_in,
                    vm_aux,
                    cu_q,
                    cu_kv,
                    sq,
                    skv,
                    H_q,
                    H_kv,
                    g.num_q_blocks,
                    g.num_kv_blocks,
                    is_c,
                    is_vl,
                    o_st[0],
                    o_st[1],
                    o_st[2],
                    scale_log2,
                    g.num_work,
                    1,
                    1,
                )
            else:
                self._e_quant(
                    q,
                    k,
                    v,
                    views["mean_k"],
                    views["v_scale_head"],
                    views["v_mean_head"],
                    views["b_rot"],
                    views["q8"].view(torch.uint32),
                    views["qc8"].view(torch.uint32),
                    views["k8"].view(torch.uint32),
                    views["kc8"].view(torch.uint32),
                    views["v8"].view(torch.uint32),
                    views["q_scale"],
                    views["k_scale"],
                    cu_q,
                    cu_kv,
                    sq,
                    skv,
                    H_q,
                    H_kv,
                    g.num_q_blocks,
                    g.num_kv_blocks,
                    is_vl,
                    q_st[0],
                    q_st[1],
                    q_st[2],
                    k_st[0],
                    k_st[1],
                    k_st[2],
                    v_st[0],
                    v_st[1],
                    v_st[2],
                    bh_q * max_blocks,
                    1,
                    1,
                )
                if is_varlen:
                    o_tma = out.unsqueeze(0).permute(0, 2, 1, 3)
                else:
                    o_tma = out if self.kv_layout == "HND" else out.permute(0, 2, 1, 3)
                self._e_attn(
                    views["q8"],
                    views["qc8"],
                    views["k8"],
                    views["kc8"],
                    views["v8"],
                    o_tma,
                    out,
                    views["q_scale"],
                    views["k_scale"],
                    views["v_scale_head"],
                    views["v_mean_head"],
                    cu_q,
                    cu_kv,
                    sq,
                    skv,
                    H_q,
                    H_kv,
                    g.num_q_blocks,
                    g.num_kv_blocks,
                    g.num_work,
                    is_c,
                    is_vl,
                    o_st[0],
                    o_st[1],
                    o_st[2],
                    scale_log2,
                    2 * g.num_work,
                    1,
                    1,
                )
        return out


def deco_fp8_attention_launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    kv_layout: Literal["NHD", "HND"] = "NHD",
    softmax_scale: Optional[float] = None,
    rank: Optional[int] = None,
    v_smooth: Literal["head", "block"] = "head",
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_kv: Optional[int] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One-shot Cake FP8 DeCo-Attention forward launch."""
    (
        is_varlen,
        B,
        sq,
        skv,
        H_q,
        H_kv,
        D,
        _,
        _,
        _,
    ) = _parse_inputs(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        kv_layout=kv_layout,
    )
    runner = DecoFP8AttentionRunner(
        batch_size=B,
        max_seqlen_q=sq,
        max_seqlen_kv=skv,
        num_q_heads=H_q,
        num_kv_heads=H_kv,
        head_dim=D,
        rank=rank,
        v_smooth=v_smooth,
        causal=causal,
        kv_layout=kv_layout,
        is_varlen=is_varlen,
        softmax_scale=softmax_scale,
        workspace_buffer=workspace_buffer,
        device=q.device,
    )
    return runner.run(
        q,
        k,
        v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        softmax_scale=softmax_scale,
    )
