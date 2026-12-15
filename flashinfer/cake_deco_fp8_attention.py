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
_DTYPE_BYTES = {
    torch.float32: 4,
    torch.int32: 4,
    torch.uint8: 1,
    torch.float8_e4m3fn: 1,
}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(n: int, align: int = _ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _nbytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    return math.prod(shape) * _DTYPE_BYTES[dtype]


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
    if v_smooth == "block" and rank == 0:
        raise ValueError(
            f"v_smooth='block' requires rank > 0 (16 or 32); "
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
    try:
        target = _resolve_target(torch.device("cuda" if device is None else device))
        _validate_variant(target, head_dim, _resolve_rank(target, rank), v_smooth)
    except (RuntimeError, ValueError):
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
    sq, skv = max(1, max_seqlen_q), max(1, max_seqlen_kv)
    num_live = _cdiv(skv, _BLOCK)
    if target == "sm_90a":
        tps = (128 // (2 * rank)) if rank > 0 else 1
        if head_dim == 64:
            tps = max(2, tps)
        num_q_blocks = _cdiv(sq, _BLOCK)
        num_kv_slabs = _cdiv(skv, _BLOCK * tps)
        num_kv_blocks = num_kv_slabs * tps
        s_q_pad, s_kv_pad = num_q_blocks * _BLOCK, num_kv_blocks * _BLOCK
        q8_rows = (s_q_pad // 2) if head_dim == 64 else s_q_pad
        k8_rows = (s_kv_pad // 2) if head_dim == 64 else s_kv_pad
        q8_cols, qc_bytes = 128, (2 * rank) if rank > 0 else 4
        num_work = _cdiv(sq, _SM90_ROWS_PER_CTA) * batch_size * num_q_heads
    else:
        s_q_pad = _cdiv(sq, _SM100_WORK_ROWS) * _SM100_WORK_ROWS
        s_kv_pad = _cdiv(skv, _SM100_WORK_ROWS) * _SM100_WORK_ROWS
        num_q_blocks, num_kv_blocks, num_kv_slabs = (
            s_q_pad // _BLOCK,
            s_kv_pad // _BLOCK,
            1,
        )
        q8_rows, k8_rows, q8_cols = s_q_pad, s_kv_pad, head_dim
        qc_bytes = (2 * rank) if rank > 0 else 32
        num_work = _cdiv(sq, _SM100_WORK_ROWS) * batch_size * num_q_heads
    return _PlanGeometry(
        target,
        batch_size,
        max_seqlen_q,
        max_seqlen_kv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rank,
        v_smooth,
        num_live,
        num_q_blocks,
        num_kv_blocks,
        num_kv_slabs,
        s_q_pad,
        s_kv_pad,
        q8_rows,
        k8_rows,
        q8_cols,
        qc_bytes,
        num_work,
    )


def _workspace_specs(
    g: _PlanGeometry,
) -> tuple[dict[str, tuple[int, tuple[int, ...], torch.dtype]], int]:
    bh_q, bh_kv = g.batch_size * g.num_q_heads, g.batch_size * g.num_kv_heads
    num_stats = (
        g.num_kv_blocks
        if (g.target != "sm_90a" and g.v_smooth == "block")
        else g.num_live_kv_blocks
    )
    entries: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        ("partials", (bh_kv, num_stats, 5, g.head_dim), torch.float32),
        ("v_mean_blk", (bh_kv, num_stats, g.head_dim), torch.float32),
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
        layout[name] = (offset, shape, dtype)
        offset = _align_up(offset + max(1, _nbytes(shape, dtype)))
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
        target = _resolve_target(torch.device("cuda" if device is None else device))
    r = _resolve_rank(target, rank)
    _validate_variant(target, head_dim, r, v_smooth)
    _, total = _workspace_specs(
        _plan_geometry(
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
    )
    return total


def _slice_workspace(
    workspace: torch.Tensor,
    specs: dict[str, tuple[int, tuple[int, ...], torch.dtype]],
) -> dict[str, torch.Tensor]:
    return {
        name: workspace[off : off + _nbytes(shape, dtype)].view(dtype).view(shape)
        for name, (off, shape, dtype) in specs.items()
    }


def _select_programs(
    target: str, head_dim: int, rank: int, v_smooth: str
) -> tuple[
    cake_program.CakeProgram,
    cake_program.CakeProgram,
    Optional[cake_program.CakeProgram],
    cake_program.CakeProgram,
    cake_program.CakeProgram,
]:
    from .jit import cake_deco_fp8_attention as _jit

    p_part: cake_program.CakeProgram = getattr(_jit, f"STATS_PARTIALS_D{head_dim}")[
        target
    ]
    p_fin: cake_program.CakeProgram = getattr(_jit, f"STATS_FINALIZE_D{head_dim}")[
        target
    ]
    p_basis: Optional[cake_program.CakeProgram] = (
        None if rank == 0 else getattr(_jit, f"BASIS_R{rank}_D{head_dim}")[target]
    )
    if target == "sm_90a":
        vs = v_smooth.upper()
        p_quant: cake_program.CakeProgram = getattr(
            _jit, f"SM90_QUANT_R{rank}_{vs}_D{head_dim}"
        )
        p_attn: cake_program.CakeProgram = getattr(
            _jit, f"SM90_ATTN_R{rank}_{vs}_D{head_dim}"
        )
    else:
        vs_sfx = "_BLOCK" if v_smooth == "block" else ""
        p_quant = getattr(_jit, f"SM100_QUANT_R{rank}{vs_sfx}_D{head_dim}")
        raw_attn = getattr(_jit, f"SM100_ATTN_R{rank}{vs_sfx}_D{head_dim}")
        p_attn = raw_attn[target] if isinstance(raw_attn, dict) else raw_attn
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
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise ValueError(
            f"Cake FP8 DeCo-Attention requires bfloat16 Q, K, V; got {q.dtype}, {k.dtype}, {v.dtype}"
        )
    if not all(t.is_cuda for t in (q, k, v)):
        raise ValueError("Q, K, V must be CUDA tensors")
    if k.device != q.device or v.device != q.device:
        raise ValueError("Q, K, V must live on the same CUDA device")
    if not all(t.is_contiguous() for t in (q, k, v)):
        raise ValueError(
            "Q, K, V must be contiguous in their declared layout (NHD, HND, or ragged THD)"
        )
    if any(t.numel() > 0 and (t.data_ptr() % 16) != 0 for t in (q, k, v)):
        raise ValueError("Q, K, V data pointers must be 16-byte aligned")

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
        if any(t.ndim != 3 for t in (q, k, v)):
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
        if not all(
            t.is_cuda and t.is_contiguous() and t.device == q.device
            for t in (cu_seqlens_q, cu_seqlens_kv)
        ):
            raise ValueError(
                "cu_seqlens_q and cu_seqlens_kv must be contiguous CUDA tensors on Q's device"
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
        q_st, k_st, v_st = ((0, int(t.stride(0)), int(t.stride(1))) for t in (q, k, v))
    else:
        if any(t.ndim != 4 for t in (q, k, v)):
            raise ValueError(
                f"dense Q, K, V must be 4-D ({kv_layout}); got {q.ndim}D, {k.ndim}D, {v.ndim}D"
            )
        if kv_layout == "NHD":
            batch_size, sq, num_q_heads, head_dim = map(int, q.shape)
            bk, skv, num_kv_heads, dk = map(int, k.shape)
            s_dim, h_dim = 1, 2
        elif kv_layout == "HND":
            batch_size, num_q_heads, sq, head_dim = map(int, q.shape)
            bk, num_kv_heads, skv, dk = map(int, k.shape)
            s_dim, h_dim = 2, 1
        else:
            raise ValueError(f"kv_layout must be 'NHD' or 'HND', got {kv_layout!r}")
        if bk != batch_size or dk != head_dim or k.shape != v.shape:
            raise ValueError(
                f"K shape {tuple(k.shape)} and V shape {tuple(v.shape)} do not match Q shape {tuple(q.shape)}"
            )
        q_st, k_st, v_st = (
            (int(t.stride(0)), int(t.stride(s_dim)), int(t.stride(h_dim)))
            for t in (q, k, v)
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
        q_st,
        k_st,
        v_st,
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

    @property
    def b_rot(self) -> torch.Tensor:
        """View of the workspace ``b_rot`` tensor ``[B * H_kv, D, max(1, rank)]``."""
        return self._views["b_rot"]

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
        b_rot: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute the prepared 5-stage pipeline without allocating workspace memory."""
        is_varlen, B, sq, skv, H_q, H_kv, D, q_st, k_st, v_st = _parse_inputs(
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
        if (is_varlen, B, sq, skv, H_q, H_kv, D) != (
            self.is_varlen,
            g.batch_size,
            g.max_seqlen_q,
            g.max_seqlen_kv,
            g.num_q_heads,
            g.num_kv_heads,
            g.head_dim,
        ):
            raise ValueError(
                "Input geometry does not match the prepared DecoFP8AttentionRunner"
            )
        if out is None:
            out = torch.empty_like(q)
        elif (
            out.shape != q.shape
            or out.dtype != torch.bfloat16
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be a contiguous bfloat16 CUDA tensor matching Q shape {tuple(q.shape)}"
            )
        views = self._views
        bh_kv = B * H_kv
        if b_rot is not None:
            if self.rank == 0:
                raise ValueError("b_rot cannot be provided when rank == 0")
            want_shape = (bh_kv, D, self.rank)
            if (
                tuple(b_rot.shape) != want_shape
                or b_rot.dtype != torch.float32
                or b_rot.device != q.device
                or not b_rot.is_contiguous()
            ):
                raise ValueError(
                    f"b_rot must be a contiguous float32 CUDA tensor on {q.device} "
                    f"with shape {want_shape}; got shape={tuple(b_rot.shape)}, dtype={b_rot.dtype}"
                )
            b_lo = b_rot.data_ptr()
            b_hi = b_lo + b_rot.numel() * b_rot.element_size()
            ws_lo = self.workspace.data_ptr()
            ws_hi = ws_lo + self.workspace.numel()
            if b_lo < ws_hi and b_hi > ws_lo:
                wb = views["b_rot"]
                wb_lo = wb.data_ptr()
                wb_hi = wb_lo + wb.numel() * wb.element_size()
                if b_lo != wb_lo or b_hi != wb_hi:
                    raise ValueError(
                        "b_rot must not overlap writable workspace buffers; "
                        "clone runner.b_rot before reusing a workspace across shapes"
                    )
            b_rot_in = b_rot
        else:
            b_rot_in = views["b_rot"]

        if q.numel() == 0 or sq == 0:
            return out
        if k.numel() == 0 or skv == 0:
            out.zero_()
            return out

        scale_log2 = (
            self.softmax_scale_log2
            if softmax_scale is None
            else (float(softmax_scale) / math.log(2.0))
        )
        cu_q = cu_seqlens_q if is_varlen else views["dummy_cu_q"]
        cu_kv = cu_seqlens_kv if is_varlen else views["dummy_cu_kv"]
        is_vl, is_c = int(is_varlen), int(self.causal)
        block_vs = self.v_smooth == "block"
        num_stats = (
            g.num_kv_blocks
            if (self.target != "sm_90a" and block_vs)
            else g.num_live_kv_blocks
        )
        grid_qkv = B * (H_q * g.num_q_blocks + 2 * H_kv * g.num_kv_blocks)

        with tvm_ffi.use_torch_stream():
            self._e_part(
                k,
                v,
                views["partials"],
                views["v_mean_blk"],
                cu_kv,
                skv,
                H_kv,
                num_stats,
                is_vl,
                *k_st,
                *v_st,
                bh_kv * num_stats,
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
                num_stats,
                is_vl,
                bh_kv,
                1,
                1,
            )
            if self._e_basis is not None and b_rot is None:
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
                    *q_st,
                    *k_st,
                    bh_kv,
                    1,
                    1,
                )
            if self.target == "sm_90a":
                vs_in = views["v_scale_blk"] if block_vs else views["v_scale_head"]
                vm_in = views["v_mean_blk"] if block_vs else views["v_mean_head"]
                vm_aux = views["v_mean_scaled"] if block_vs else views["v_mean_head"]
                qc8_u32 = views["qc8"].view(torch.uint32)
                self._e_quant(
                    q,
                    k,
                    v,
                    views["mean_k"],
                    vs_in,
                    vm_in,
                    b_rot_in,
                    views["q8"].view(torch.uint8).view(torch.uint32),
                    qc8_u32,
                    views["k8"].view(torch.uint8).view(torch.uint32),
                    views["kc8"].view(torch.uint8).view(torch.uint32),
                    views["vt8"].view(torch.uint8).view(torch.uint32),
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
                    *q_st,
                    *k_st,
                    *v_st,
                    grid_qkv,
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
                    *q_st,
                    scale_log2,
                    g.num_work,
                    1,
                    1,
                )
            else:
                vs_in = views["v_scale_blk"] if block_vs else views["v_scale_head"]
                vm_in = views["v_mean_blk"] if block_vs else views["v_mean_head"]
                self._e_quant(
                    q,
                    k,
                    v,
                    views["mean_k"],
                    vs_in,
                    vm_in,
                    b_rot_in,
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
                    *q_st,
                    *k_st,
                    *v_st,
                    grid_qkv,
                    1,
                    1,
                )
                o_tma = (
                    out.unsqueeze(0).permute(0, 2, 1, 3)
                    if is_varlen
                    else (out if self.kv_layout == "HND" else out.permute(0, 2, 1, 3))
                )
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
                    vs_in,
                    vm_in,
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
                    *q_st,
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
    b_rot: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One-shot Cake FP8 DeCo-Attention forward launch."""
    is_varlen, B, sq, skv, H_q, H_kv, D, _, _, _ = _parse_inputs(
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
        b_rot=b_rot,
    )
