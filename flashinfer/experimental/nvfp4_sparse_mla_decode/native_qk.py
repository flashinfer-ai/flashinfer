# SPDX-License-Identifier: Apache-2.0
"""JIT-only native NVFP4 QK with selectable FP8 or NVFP4 PV on 352-byte KV."""

from __future__ import annotations

import functools
import math
import operator
from ctypes import c_float
from dataclasses import dataclass
from typing import Literal, Optional

import torch

from .backend import ARCH_BY_COMPUTE_CAPABILITY, HEAD_DIM, LOG2E, ROW_BYTES, V_HEAD_DIM
from .jit import gen_native_qk_module

_TOPK = 2048
_LOG2E_FP32 = c_float(LOG2E).value
_WAVE = 148  # One resident CTA per SM on a 148-SM SM103 GPU.
_HEADS = (12, 16, 64, 96, 128)
_SPLITS = (1, 2, 3, 4, 6, 8, 16)


def _num_splits(tokens: int, heads: int, requested: int) -> int:
    splits = operator.index(requested)
    if splits == 0:
        # Keep the workspace query device-independent. The breakpoints model
        # waves of 148 CTAs on a 148-SM SM103 GPU. H96 also tiles its heads at low T.
        if (heads <= 16 and tokens <= 9) or (heads == 96 and tokens <= 4):
            return 16
        for count in (8, 6, 4, 3, 2):
            if tokens * count <= _WAVE:
                return count
        # Once two splits would need two waves, three splits fit in the
        # same two waves through T=98. Their longest path is 2 * 6 tiles
        # instead of 16 for an unsplit row. At T=99 a third wave is needed.
        if heads in (12, 16, 96) and tokens * 3 <= 2 * _WAVE:
            return 3
        return 1
    if splits not in _SPLITS:
        raise ValueError(f"num_splits must be 0 (automatic) or one of {_SPLITS}")
    return splits


def _split_plan(tokens: int, heads: int, requested: int) -> tuple[int, int]:
    """Return the direct prefix length and split count for the remaining rows."""
    requested = operator.index(requested)
    if requested == 0 and heads in (12, 16, 96) and tokens > _WAVE:
        tail = tokens % _WAVE
        # Leave full waves alone. A tail of at most half a wave can still
        # split every row at least twice without scheduling another wave.
        if 0 < tail <= _WAVE // 2:
            return tokens - tail, _num_splits(tail, heads, 0)
    return 0, _num_splits(tokens, heads, requested)


def workspace_size(num_tokens: int, num_heads: int, num_splits: int = 0) -> int:
    """Return bytes for BF16 numerators and FP32 maxima and masses of all partials."""
    tokens, heads = operator.index(num_tokens), operator.index(num_heads)
    if tokens < 0:
        raise ValueError("num_tokens must be non-negative")
    if heads not in _HEADS:
        raise ValueError(f"num_heads must be one of {_HEADS}")
    prefix, splits = _split_plan(tokens, heads, num_splits)
    return (
        0 if splits == 1 else (tokens - prefix) * heads * splits * (V_HEAD_DIM * 2 + 8)
    )


def _native_qk_arch(device: torch.device) -> str:
    capability = torch.cuda.get_device_capability(device)
    arch = ARCH_BY_COMPUTE_CAPABILITY.get(capability)
    if arch != "sm_103a":
        raise ValueError(
            f"native-QK requires SM103 (compute capability 10.3), got {capability}"
        )
    return arch


@functools.cache
def _get_module(arch: str):
    return gen_native_qk_module(arch).build_and_load()


@dataclass(frozen=True)
class _Plan:
    max_tokens: int
    num_heads: int
    device: torch.device
    num_split: int
    pv_dtype: Literal["fp8", "nvfp4"]


class Nvfp4SparseMlaDecodeRunner:
    """Reusable native-QK buffers for one bucket and one stream at a time."""

    def __init__(
        self,
        *,
        max_tokens: int,
        num_heads: int,
        device: Optional[torch.device] = None,
        num_splits: int = 0,
        pv_dtype: Literal["fp8", "nvfp4"] = "fp8",
    ):
        tokens, heads = operator.index(max_tokens), operator.index(num_heads)
        if not 0 < tokens <= 2**31 - 1:
            raise ValueError("max_tokens must be a positive int32")
        if pv_dtype not in ("fp8", "nvfp4"):
            raise ValueError("pv_dtype must be 'fp8' or 'nvfp4'")
        # Resolve automatic splitting once. A smaller call always fits in
        # this allocation, even across the functional API's wave boundaries.
        splits = _num_splits(tokens, heads, num_splits)
        size = workspace_size(tokens, heads, splits)
        device = torch.device("cuda" if device is None else device)
        if device.type != "cuda":
            raise ValueError("device must be a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            _get_module(_native_qk_arch(device))
        self.plan = _Plan(tokens, heads, device, splits, pv_dtype)
        self.workspace = (
            torch.empty(size, dtype=torch.uint8, device=device) if size else None
        )
        self._out = torch.empty(
            (tokens, heads, V_HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        self._lse = torch.empty((tokens, heads), dtype=torch.float32, device=device)

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        topk_length: Optional[torch.Tensor] = None,
        *,
        sm_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
    ):
        """Decode up to max_tokens rows. Default results alias reusable storage."""
        plan = self.plan
        if q.device != plan.device:
            raise ValueError(f"q must be on the prepared device {plan.device}")
        if q.ndim not in (3, 4) or q.shape[-2] != plan.num_heads:
            raise ValueError(f"q must have num_heads={plan.num_heads}")
        tokens = q.shape[0]
        if tokens > plan.max_tokens:
            raise ValueError(f"q exceeds max_tokens={plan.max_tokens}")
        # Converting a device scalar to a Python float or bool would synchronize.
        if isinstance(sm_scale, torch.Tensor) or not isinstance(return_lse, bool):
            raise TypeError("sm_scale and return_lse must be host scalars")
        if return_lse and lse is None:
            lse = self._lse[:tokens]
        return run(
            q,
            kv_cache,
            indices,
            topk_length,
            sm_scale=sm_scale,
            pv_dtype=plan.pv_dtype,
            num_splits=plan.num_split,
            workspace=self.workspace,
            out=self._out[:tokens] if out is None else out,
            lse=lse,
            return_lse=return_lse,
        )

    __call__ = run


def _cache_view(kv: torch.Tensor) -> torch.Tensor:
    """Fold packed pages or preserve the page stride, without copying any KV."""
    if kv.ndim == 4:
        if kv.shape[2] == 1:
            kv = kv.squeeze(2)
        elif kv.shape[1] == 1:
            kv = kv.squeeze(1)
        else:
            raise ValueError("kv_cache must have a single KV head")
    if kv.ndim not in (2, 3) or kv.shape[-1] != ROW_BYTES or kv.stride(-1) != 1:
        raise ValueError(f"kv_cache must have contiguous {ROW_BYTES}-byte rows")
    if kv.ndim == 2:
        if kv.shape[0] > 1 and kv.stride(0) != ROW_BYTES:
            raise ValueError("flat kv_cache must be contiguous")
        return kv
    page_size = kv.shape[1]
    if not 1 <= page_size <= 2**31 - 1 or (page_size > 1 and kv.stride(1) != ROW_BYTES):
        raise ValueError("kv_cache pages must contain contiguous 352-byte rows")
    if kv.shape[0] > 1 and (kv.stride(0) < page_size * ROW_BYTES or kv.stride(0) % 16):
        raise ValueError("kv_cache pages must be non-overlapping and 16-byte aligned")
    if kv.stride(0) == page_size * ROW_BYTES:
        return kv.view(-1, ROW_BYTES)
    return kv


def run(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor] = None,
    *,
    sm_scale: Optional[float] = None,
    pv_dtype: Literal["fp8", "nvfp4"] = "fp8",
    num_splits: int = 0,
    workspace: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
):
    if pv_dtype not in ("fp8", "nvfp4"):
        raise ValueError("pv_dtype must be 'fp8' or 'nvfp4'")
    scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
    # Match both FP32 roundings in the launcher's scale_log2 calculation.
    scale_log2 = c_float(c_float(scale).value * _LOG2E_FP32).value
    if not math.isfinite(scale_log2) or scale_log2 <= 0.0:
        raise ValueError("sm_scale must stay positive and finite in FP32 log2 space")
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    arch = _native_qk_arch(q.device)
    if q.ndim == 4 and q.shape[1] == 1:
        q = q.squeeze(1)
    if q.ndim != 3 or q.shape[-1] != HEAD_DIM or q.shape[1] not in _HEADS:
        raise ValueError(f"q must be [T,H,576] or [T,1,H,576] with H in {_HEADS}")
    tokens, heads, _ = q.shape
    prefix, splits = _split_plan(tokens, heads, num_splits)
    size = workspace_size(tokens - prefix, heads, splits)

    def check(name, tensor, dtype, shape=None, *, aligned=False, contiguous=True):
        if tensor.device != q.device or tensor.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype} on {q.device}")
        if shape is not None and tensor.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if contiguous and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if aligned and tensor.data_ptr() % 16:
            raise ValueError(f"{name} must be 16-byte aligned")

    if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError("q must have dtype torch.bfloat16 or torch.float8_e4m3fn")
    check("q", q, q.dtype, aligned=True)
    check("kv_cache", kv_cache, torch.uint8, aligned=True, contiguous=False)
    kv_cache = _cache_view(kv_cache)
    check("indices", indices, torch.int32, (tokens, _TOPK), contiguous=False)
    if indices.stride(1) != 1 or (tokens > 1 and indices.stride(0) < _TOPK):
        raise ValueError("indices must have contiguous, non-overlapping rows")
    if topk_length is not None:
        check("topk_length", topk_length, torch.int32, (tokens,))
    if workspace is not None:
        check("workspace", workspace, torch.uint8, aligned=True)
        if workspace.ndim != 1 or workspace.numel() < size:
            raise ValueError(f"workspace must be 1-D with at least {size} bytes")
    elif size:
        workspace = torch.empty(size, dtype=torch.uint8, device=q.device)
    out_shape = (tokens, heads, V_HEAD_DIM)
    if out is None:
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=q.device)
    else:
        check("out", out, torch.bfloat16, out_shape, aligned=True)
    if lse is not None:
        check("lse", lse, torch.float32, (tokens, heads))
    elif return_lse:
        lse = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)

    if tokens:
        module = _get_module(arch)
        # A single grid can start work on the two-way tail as soon as any
        # direct CTA retires. The combine kernel still sees just the tail.
        if (
            prefix
            and splits == 2
            and pv_dtype == "nvfp4"
            and heads in (12, 96)
            and tokens + (tokens - prefix) <= 2**31 - 1
        ):
            module.run_mixed(
                q, kv_cache, indices, topk_length, out, lse, workspace, scale, prefix
            )
            return (out, lse) if return_lse else out

        # Separate launches use the same stream and write disjoint output rows.
        # Keep the public output objects intact, including for graph replay.
        if prefix:
            module.run(
                q[:prefix],
                kv_cache,
                indices[:prefix],
                topk_length[:prefix] if topk_length is not None else None,
                out[:prefix],
                lse[:prefix] if lse is not None else None,
                None,
                scale,
                1,
                pv_dtype == "nvfp4",
            )
            q = q[prefix:]
            indices = indices[prefix:]
            if topk_length is not None:
                topk_length = topk_length[prefix:]
        module.run(
            q,
            kv_cache,
            indices,
            topk_length,
            out[prefix:] if prefix else out,
            lse[prefix:] if prefix and lse is not None else lse,
            workspace,
            scale,
            splits,
            pv_dtype == "nvfp4",
        )
    return (out, lse) if return_lse else out
