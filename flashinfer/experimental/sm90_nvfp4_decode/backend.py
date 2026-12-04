"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Backend of the experimental SM90 NVFP4 paged decode: supported surface, validation, the JIT module and its
# cache, workspace carving and the decode launch. The thin public entry point lives in flashinfer/decode.py.

from __future__ import annotations

import functools
import math
from typing import Optional, Tuple, Union

import torch

from .jit import gen_sm90_nvfp4_decode_module
from .layout import HEAD_DIM, PAGE_BYTES

# Supported surface (also stated in README.md and in the public docstrings).
SUPPORTED_GROUP_SIZES = (4, 8)  # num_qo_heads // num_kv_heads
COMPUTE_CAPABILITY = (9, 0)  # sm_90a: H100 / H200
MAX_NUM_SPLITS = 16
_WORKSPACE_ALIGN = 256


@functools.cache
def _module():
    return gen_sm90_nvfp4_decode_module().build_and_load()


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _check_device(t: torch.Tensor, name: str) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    cc = torch.cuda.get_device_capability(t.device)
    if cc != COMPUTE_CAPABILITY:
        raise RuntimeError(
            f"sm90_nvfp4_decode supports compute capability 9.0 (sm_90a) only, got {cc[0]}.{cc[1]}"
        )


def _check_global_scale(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"{name} must be a positive finite global decode scale, got {value}"
        )
    # the kernel folds 2^14 (E2M1 bit placement) into the scale in fp32
    if value * 16384.0 > 3.0e38:
        raise ValueError(
            f"{name} is too large for fp32 after the 2^14 factor, got {value}"
        )
    return value


def kv_cache_shape(num_pages: int, num_kv_heads: int) -> Tuple[int, int, int]:
    """Shape of the uint8 cache tensor: ``(num_pages, num_kv_heads, 9216)``, 64 tokens per page."""
    return (num_pages, num_kv_heads, PAGE_BYTES)


def check_kv_cache(kv_cache: torch.Tensor) -> None:
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.dim() != 3
        or kv_cache.shape[2] != PAGE_BYTES
    ):
        raise ValueError(
            "kv_cache must be a uint8 tensor [num_pages, num_kv_heads, 9216] (64-token pages in the "
            f"sm90_nvfp4_decode layout), got {tuple(kv_cache.shape)} {kv_cache.dtype}"
        )
    if not kv_cache.is_contiguous():
        raise ValueError("kv_cache must be contiguous")
    if kv_cache.data_ptr() % 16 != 0:  # TMA bulk copies need a 16-byte-aligned source
        raise ValueError("kv_cache must start at a 16-byte-aligned address")


def default_num_splits(batch_size: int, num_kv_heads: int, device: torch.device) -> int:
    """Split-KV count: about two CTAs per SM over (split, kv head, request), at most 16."""
    ctas = max(1, batch_size * num_kv_heads)
    return max(1, min(MAX_NUM_SPLITS, (2 * _num_sms(device.index or 0)) // ctas))


def _align(n: int) -> int:
    return (n + _WORKSPACE_ALIGN - 1) // _WORKSPACE_ALIGN * _WORKSPACE_ALIGN


def workspace_size(
    batch_size: int, num_kv_heads: int, group_size: int, num_splits: int
) -> int:
    """Bytes of ``workspace_buffer`` the decode needs: the per-split fp32 partial outputs and their (max, sum)
    pairs (read by the split merge; unused with one split)."""
    bh = batch_size * num_kv_heads
    return _align(bh * num_splits * group_size * HEAD_DIM * 4) + _align(
        bh * num_splits * group_size * 2 * 4
    )


def _carve(
    workspace: torch.Tensor,
    batch_size: int,
    num_kv_heads: int,
    group_size: int,
    num_splits: int,
):
    bh = batch_size * num_kv_heads
    sizes = (
        (bh * num_splits * group_size * HEAD_DIM * 4, torch.float32),
        (bh * num_splits * group_size * 2 * 4, torch.float32),
    )
    views, off = [], 0
    for nbytes, dtype in sizes:
        views.append(workspace[off : off + nbytes].view(dtype))
        off += _align(nbytes)
    return views


def decode(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    workspace_buffer: Optional[torch.Tensor],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_scale: float,
    v_scale: float,
    *,
    sm_scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    _check_device(query, "query")
    if query.dtype != torch.bfloat16 or query.dim() != 3 or query.shape[2] != HEAD_DIM:
        raise ValueError(
            f"query must be bfloat16 [batch_size, num_qo_heads, {HEAD_DIM}]"
        )
    check_kv_cache(kv_cache)
    batch_size, num_qo_heads = query.shape[:2]
    if batch_size > 65535:  # the launch puts the batch in grid.z
        raise ValueError(f"batch_size must be at most 65535, got {batch_size}")
    num_kv_heads = kv_cache.shape[1]
    if num_kv_heads == 0 or num_qo_heads % num_kv_heads != 0:
        raise ValueError("num_qo_heads must be a multiple of num_kv_heads")
    group_size = num_qo_heads // num_kv_heads
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"num_qo_heads / num_kv_heads must be one of {SUPPORTED_GROUP_SIZES}, got {group_size}"
        )
    if (
        block_tables.dtype != torch.int32
        or block_tables.dim() != 2
        or block_tables.shape[0] != batch_size
    ):
        raise ValueError("block_tables must be int32 [batch_size, max_num_pages]")
    if (
        seq_lens.dtype != torch.int32
        or seq_lens.dim() != 1
        or seq_lens.shape[0] != batch_size
    ):
        raise ValueError("seq_lens must be int32 [batch_size]")
    k_scale = _check_global_scale("k_scale", k_scale)
    v_scale = _check_global_scale("v_scale", v_scale)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    if num_splits is None:
        num_splits = default_num_splits(batch_size, num_kv_heads, query.device)
    if num_splits < 1:
        raise ValueError("num_splits must be >= 1")
    need = workspace_size(batch_size, num_kv_heads, group_size, num_splits)
    if workspace_buffer is None:
        workspace_buffer = torch.empty(need, dtype=torch.uint8, device=query.device)
    elif workspace_buffer.dtype != torch.uint8 or workspace_buffer.numel() < need:
        raise ValueError(f"workspace_buffer must be uint8 with at least {need} bytes")
    elif workspace_buffer.device != query.device:
        raise ValueError("workspace_buffer must be on the query's device")
    elif workspace_buffer.data_ptr() % 16 != 0:
        raise ValueError("workspace_buffer must start at a 16-byte-aligned address")
    o_partial, ml_partial = _carve(
        workspace_buffer.view(-1), batch_size, num_kv_heads, group_size, num_splits
    )
    if out is None:
        # contiguous even when query is a strided view
        out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    elif (
        out.shape != query.shape
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous bfloat16 tensor shaped like query")
    if return_lse and lse is None:
        lse = torch.empty(
            batch_size, num_qo_heads, dtype=torch.float32, device=query.device
        )
    elif lse is not None and (
        lse.shape != (batch_size, num_qo_heads)
        or lse.dtype != torch.float32
        or lse.device != query.device
        or not lse.is_contiguous()
    ):
        raise ValueError(
            "lse must be a contiguous float32 tensor [batch_size, num_qo_heads] on the query's device"
        )
    _module().sm90_nvfp4_paged_decode(
        query.contiguous(),
        kv_cache,
        block_tables.contiguous(),
        seq_lens.contiguous(),
        o_partial,
        ml_partial,
        out,
        lse,
        float(sm_scale),
        k_scale,
        v_scale,
        int(num_splits),
    )
    return (out, lse) if return_lse else out
