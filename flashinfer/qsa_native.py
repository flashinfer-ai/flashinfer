# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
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

"""Native CUDA C++ QSA kernels for compute capabilities 7.5 through 9.x.

The existing FlashInfer QSA sparse paged attention kernel uses instructions
unavailable below its minimum compute capability (cp.async, native BF16 MMA)
and requires BF16 Q/gate/out. This module provides native implementations of
the same algorithms -- sparse paged GQA attention with split-K max/sum merge and
the paged MQA indexer scoring kernel -- for compute capabilities 7.5 through
9.x, identified by ``qsa_native_arch_supported``. Capabilities from 10.x
onward keep their dedicated QSA implementations and are not targeted here.
The tensor-core path uses the K=16 fragment
layout everywhere: targets with native K=16 MMA emit m16n8k16/m16n16k16
instructions for float16 and bfloat16 operands, while other supported targets
use FlashInfer's mma.cuh compatibility fallback composed from m16n8k8
instructions for float16/FP8 inputs; FP8-e4m3 decoding goes through
FlashInfer's shared vec_cast converter. Bfloat16 inputs, and FP8 combinations
with a single low-precision format, use native BF16 MMA when the compiled
target provides it and scalar CUDA-core FP32-accumulation fallback kernels
otherwise. Float16 and bfloat16 inputs cannot be mixed within a call. The
existing flashinfer.sparse.qsa_sparse_paged_attention API
routes calls outside the default kernel's contract here on the supported
compute capabilities.
"""

from __future__ import annotations

import functools
import math
import numbers
from typing import Any, Optional

import torch

from .api_logging import flashinfer_api
from .jit.qsa_native import gen_qsa_native_module, qsa_native_arch_supported
from .trace.templates.qsa import (
    qsa_native_sparse_paged_attention_trace,
    qsa_paged_mqa_logits_trace,
    qsa_paged_mqa_prefill_logits_trace,
)
from .utils import get_compute_capability

_QSA_HEAD_DIM = 256
_QSA_MAX_GROUP_SIZE = 16
_INDEXER_HEAD_DIM = 128
_INDEXER_MAX_HEADS = 8
_MAX_SPLITS = 128


@functools.cache
def get_qsa_native_module() -> Any:
    return gen_qsa_native_module().build_and_load()


_RESOLVED_QSA_NATIVE_MODULES: dict[tuple[int, int], tuple[Any, Any]] = {}


def _resolve_qsa_native_module(device: torch.device) -> Any:
    """Return the concrete native module for ``device``.

    On homogeneous hosts the cached module is already concrete. On mixed-GPU
    hosts where a heterogeneous AOT loader dispatches by device, resolve the
    input device's implementation (building the JIT fallback when needed) so
    tensor-free metadata queries and launches target the input GPU.
    """
    module = get_qsa_native_module()
    resolver = getattr(module, "_resolve_for_current_device", None)
    if resolver is None:
        return module
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (id(module), index)
    cached = _RESOLVED_QSA_NATIVE_MODULES.get(key)
    if cached is not None and cached[0] is module:
        return cached[1]
    with torch.cuda.device(index):
        resolved = resolver()
    _RESOLVED_QSA_NATIVE_MODULES[key] = (module, resolved)
    return resolved


@flashinfer_api
def warmup_qsa_native() -> None:
    """Compile and load the native QSA module (used during engine warmup).

    Returns without building when CUDA is unavailable, and validates the
    current device's capability before compiling so unsupported devices fail
    with the same clear error as the launch APIs. The module is built for
    every visible supported target, and the current device's concrete module
    is resolved (including any JIT fallback) so warmup establishes device
    readiness. This does not launch per-shape kernels or preallocate split-K
    scratch, which is allocated per launch. Run each shape once eagerly before
    CUDA graph capture.
    """
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    _check_capability(device, "warmup_qsa_native")
    _resolve_qsa_native_module(device)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_compatible_input_dtypes(
    tensors: tuple[torch.Tensor, ...], op_name: str
) -> None:
    dtypes = {
        tensor.dtype
        for tensor in tensors
        if tensor.dtype in (torch.float16, torch.bfloat16)
    }
    _check(
        len(dtypes) <= 1,
        f"{op_name} received an unsupported input dtype combination",
    )


def _check_int(value: Any, name: str, *, minimum: Optional[int] = None) -> int:
    _check(
        isinstance(value, numbers.Integral) and not isinstance(value, bool),
        f"{name} must be an integer",
    )
    result = int(value)
    if minimum is not None:
        _check(result >= minimum, f"{name} must be at least {minimum}")
    return result


def _check_capability(device: torch.device, op_name: str) -> None:
    _check(device.type == "cuda", f"{op_name} requires CUDA tensors")
    major, minor = get_compute_capability(device)
    if qsa_native_arch_supported(major, minor):
        return
    raise RuntimeError(
        f"{op_name} requires a supported CUDA device, got compute capability "
        f"{major}.{minor}"
    )


def _check_aligned(tensor: torch.Tensor, name: str, num_bytes: int) -> None:
    *outer_strides, last_stride = tensor.stride()
    *outer_sizes, last_size = tensor.shape
    outer = [
        stride
        for stride, size in zip(outer_strides, outer_sizes, strict=True)
        if size > 1 and stride != 0
    ]
    if (last_size > 1 and last_stride != 1) or (
        math.gcd(
            tensor.data_ptr(),
            tensor.element_size() * math.gcd(*outer) if outer else 0,
        )
        % num_bytes
    ):
        raise ValueError(
            f"{name} needs a contiguous last dim and {num_bytes}-byte aligned "
            "base and outer strides"
        )


def _check_no_aliased_rows(tensor: torch.Tensor, name: str) -> None:
    _check(
        all(
            stride != 0 or size <= 1
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        ),
        f"{name} must not alias rows through a zero stride",
    )
    if tensor.ndim < 2:
        return
    width = tensor.shape[-1] if tensor.shape[-1] > 1 else 1
    active = [
        (size, abs(stride))
        for size, stride in zip(tensor.shape[:-1], tensor.stride()[:-1], strict=True)
        if size > 1
    ]
    if not active:
        return
    if len(active) > 2:
        raise ValueError(f"{name} has too many strided outer dimensions")
    if any(stride < width for _, stride in active):
        raise ValueError(f"{name} must not have overlapping logical elements")
    if len(active) == 1:
        return
    (size_a, stride_a), (size_b, stride_b) = active
    if size_a > size_b:
        size_a, stride_a, size_b, stride_b = size_b, stride_b, size_a, stride_a
    # Adjacent slots in the iterated dimension are at least width apart.
    # Check whether any slot of the other dimension lands closer than width.
    for index in range(1, size_a):
        target = index * stride_a
        quotient, remainder = divmod(target, stride_b)
        if 2 * remainder >= stride_b:
            quotient += 1
        other = min(max(quotient, 1), size_b - 1)
        if abs(target - other * stride_b) < width:
            raise ValueError(f"{name} must not have overlapping logical elements")


def _q_format(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 0
    if dtype == torch.float8_e4m3fn:
        return 1
    if dtype == torch.bfloat16:
        return 2
    raise ValueError(
        f"native QSA q dtype must be float16, bfloat16 or float8_e4m3fn, got {dtype}"
    )


def _kv_format(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 0
    if dtype == torch.float8_e4m3fn:
        return 1
    if dtype == torch.bfloat16:
        return 2
    raise ValueError(
        "native QSA k_cache/v_cache dtype must be float16, bfloat16 or "
        f"float8_e4m3fn (view uint8 FP8 storage as float8_e4m3fn), got {dtype}"
    )


def _out_format(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 0
    if dtype == torch.bfloat16:
        return 1
    raise ValueError(
        f"native QSA out/gate dtype must be float16 or bfloat16, got {dtype}"
    )


def _native_num_splits(
    num_rows: int,
    num_kv_heads: int,
    num_tiles: int,
    kv_format: int,
    device: torch.device,
) -> int:
    props = torch.cuda.get_device_properties(device)
    num_sms = props.multi_processor_count
    # K and V share one tile buffer in AttnSmemLayout<KVFmt>; ask the module
    # for that layout's byte count so the split rule cannot drift from the
    # kernel. FP8 is 18 KiB (up to 3 CTAs/SM at 64 KiB shared memory), FP16 is
    # 26.5 KiB (up to 2 CTAs/SM).
    smem_bytes = int(_resolve_qsa_native_module(device).attn_smem_bytes(kv_format))
    _check(smem_bytes > 0, f"unsupported native QSA kv_format {kv_format}")
    ctas_per_sm = max(1, min(4, props.shared_memory_per_multiprocessor // smem_bytes))
    work = max(1, num_rows * num_kv_heads)
    splits = min(num_tiles, max(1, ctas_per_sm * num_sms // work))
    splits = min(splits, _MAX_SPLITS)
    # Fewest splits with the same tiles per split.
    return math.ceil(num_tiles / math.ceil(num_tiles / splits))


@flashinfer_api(trace=qsa_native_sparse_paged_attention_trace)
def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool = False,
    out: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    *,
    output_gate: torch.Tensor,
    k_sf: Optional[torch.Tensor] = None,
    v_sf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sparse paged QSA attention on supported devices.

    Matches the semantics of ``flashinfer.sparse.qsa_sparse_paged_attention``
    and accepts float16, bfloat16 or FP8-e4m3 Q and caches, and matching
    float16/bfloat16 gate/output. Float16/FP8 combinations use the tensor-core
    path on every supported device; bfloat16 and FP8/low-precision combinations
    use native BF16 tensor-core MMA when the compiled target provides it and
    the scalar CUDA-core fallback otherwise. Float8_e4m3fn may be combined
    with float16 or bfloat16, but float16 and bfloat16 cannot be mixed within
    a call.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``[rows, num_qo_heads, 256]`` in float16, bfloat16 or
        float8_e4m3fn. ``num_qo_heads`` must be a multiple of
        ``num_kv_heads`` with a group size of 1 to 16.
    k_cache, v_cache : torch.Tensor
        Paged KV caches ``[num_blocks, page_size, num_kv_heads, 256]`` with the
        same dtype, shape and strides. The dense 16-bit dtypes and
        float8_e4m3fn are supported, with a contiguous last dim when its size
        exceeds one and 16-byte aligned base and outer strides.
    logical_indices : torch.Tensor
        int32 ``[rows, selection_width + 1]`` with the last column holding
        each row's valid token count. Must have a unit last stride when its
        last dimension exceeds one.
    block_table : torch.Tensor
        Non-empty int32 ``[num_requests, max_blocks]`` mapping logical pages
        to cache blocks. Must have a unit last stride when its last dimension
        exceeds one.
    token_to_req : torch.Tensor
        Contiguous int32 ``[rows]`` request index of each row.
    use_prefill_config : bool, optional
        Accepted for signature compatibility; it does not change the result.
        Defaults to ``False``.
    out : torch.Tensor, optional
        Optional output matching ``q`` in shape, ``output_gate`` in dtype
        (float16 or bfloat16), and on the same device. A new tensor is
        allocated when omitted. Must not have internally overlapping elements.
    k_scale : float, optional
        Score scale for FP8 caches; required with ``v_scale`` when the cache
        dtype is float8_e4m3fn. Ignored and forced to 1.0 for 16-bit caches.
        Defaults to ``None``.
    v_scale : float, optional
        Value scale for FP8 caches, applied after softmax normalization;
        required with ``k_scale`` when the cache dtype is float8_e4m3fn.
        Ignored and forced to 1.0 for 16-bit caches. Defaults to ``None``.
    output_gate : torch.Tensor
        Contiguous float16 or bfloat16 ``[rows, num_qo_heads, 256]`` gate with
        the shape of ``q``.
    k_sf, v_sf : torch.Tensor, optional
        Not used by native QSA; must be ``None``. Default to ``None``.

    Returns
    -------
    torch.Tensor
        The output tensor ``out``.
    """
    del use_prefill_config
    device = q.device
    _check_capability(device, "qsa_sparse_paged_attention")
    _check(q.ndim == 3 and k_cache.ndim == 4, "q must be 3D and k_cache 4D")
    num_rows, num_qo_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, cache_dim = k_cache.shape
    _check(head_dim == _QSA_HEAD_DIM, f"head_dim must be {_QSA_HEAD_DIM}")
    _check(
        q.dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn),
        "q must be float16, bfloat16 or float8_e4m3fn",
    )
    _check(
        k_cache.dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn),
        "k_cache must be float16, bfloat16 or float8_e4m3fn",
    )
    _check(cache_dim == head_dim, "cache last dim must equal head_dim")
    _check(k_sf is None and v_sf is None, "k_sf/v_sf are not used by native QSA")
    _check(
        v_cache.shape == k_cache.shape
        and v_cache.dtype == k_cache.dtype
        and v_cache.stride() == k_cache.stride(),
        "k_cache and v_cache must have the same dtype, shape and strides",
    )
    _check(num_blocks > 0 and page_size > 0, "k_cache must not be empty")
    _check(num_kv_heads > 0, "k_cache must have at least one KV head")
    _check(
        num_qo_heads % num_kv_heads == 0
        and 1 <= num_qo_heads // num_kv_heads <= _QSA_MAX_GROUP_SIZE,
        f"num_qo_heads must be a multiple of num_kv_heads, at most "
        f"{_QSA_MAX_GROUP_SIZE}x",
    )
    _check(
        logical_indices.ndim == 2
        and logical_indices.shape[0] == num_rows
        and logical_indices.shape[1] >= 2
        and logical_indices.dtype == torch.int32
        and (logical_indices.shape[1] <= 1 or logical_indices.stride(1) == 1),
        "logical_indices must be int32 [rows, selection_width + 1] with a "
        "contiguous last dim",
    )
    _check(
        block_table.ndim == 2
        and block_table.numel() > 0
        and block_table.dtype == torch.int32
        and (block_table.shape[1] <= 1 or block_table.stride(1) == 1),
        "block_table must be a non-empty int32 2D tensor with a contiguous last dim",
    )
    _check(
        token_to_req.shape == (num_rows,)
        and token_to_req.dtype == torch.int32
        and token_to_req.is_contiguous(),
        "token_to_req must be contiguous int32 [rows]",
    )
    if k_cache.dtype in (torch.float16, torch.bfloat16):
        k_scale = v_scale = 1.0
    _check(
        k_scale is not None and v_scale is not None,
        "k_scale and v_scale are required for FP8 caches",
    )
    _check(
        output_gate.shape == q.shape
        and output_gate.dtype in (torch.float16, torch.bfloat16)
        and output_gate.is_contiguous(),
        "output_gate must be contiguous float16/bfloat16 with the shape of q",
    )
    _check_compatible_input_dtypes(
        (q, k_cache, v_cache, output_gate),
        "native QSA sparse paged attention",
    )
    if out is None:
        out = torch.empty(q.shape, dtype=output_gate.dtype, device=device)
    _check(
        out.shape == q.shape and out.dtype == output_gate.dtype,
        "out must match q in shape and output_gate in dtype",
    )
    tensors = (q, k_cache, v_cache, logical_indices, block_table, token_to_req)
    _check(
        all(x.device == device for x in (*tensors, output_gate, out)),
        "all tensors must be on the same device",
    )
    _check_aligned(q, "q", 4)
    _check_aligned(k_cache, "k_cache", 16)
    _check_aligned(v_cache, "v_cache", 16)
    _check_aligned(output_gate, "output_gate", 4)
    _check_aligned(out, "out", 4)
    _check_no_aliased_rows(out, "out")
    if num_rows == 0:
        return out

    q_format = _q_format(q.dtype)
    kv_format = _kv_format(k_cache.dtype)
    out_format = _out_format(out.dtype)
    module = _resolve_qsa_native_module(device)
    tile_tokens = int(module.attn_tile_tokens())
    num_tiles = math.ceil((logical_indices.shape[1] - 1) / tile_tokens)
    num_splits = _native_num_splits(
        num_rows, num_kv_heads, num_tiles, kv_format, device
    )
    score_scale = float(k_scale) * math.log2(math.e) / math.sqrt(head_dim)
    output_scale = float(v_scale)
    module.run(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
        score_scale,
        output_scale,
        q_format,
        kv_format,
        out_format,
        num_splits,
    )
    return out


@flashinfer_api(trace=qsa_paged_mqa_logits_trace)
def qsa_paged_mqa_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    decode_query_len: int,
) -> torch.Tensor:
    """Paged MQA indexer logits for QSA: sum_h relu(q[row,h] dot k[col]).

    Rows are request major with ``decode_query_len`` queries per request.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``[num_rows, num_heads, 128]`` in float16, bfloat16 or
        float8_e4m3fn, where ``1 <= num_heads <= 8``.
    k_cache : torch.Tensor
        Paged keys ``[num_blocks, page_size, 1, 128]`` in float16 or bfloat16
        with a contiguous last dim when its size exceeds one and 16-byte
        aligned base and outer strides.
    page_table : torch.Tensor
        Non-empty int32 ``[num_requests, table_width]`` mapping logical pages
        to cache blocks. Must have a unit last stride when its last dimension
        exceeds one.
    visible_blocks : torch.Tensor
        Contiguous int32 ``[num_rows]`` visible column count of each row.
    logits : torch.Tensor
        FP32 ``[num_rows, logits_width]`` output with
        ``logits_width >= table_width * page_size`` and a unit last stride when
        its last dimension exceeds one. Written in place and returned; must not
        have internally overlapping elements.
    decode_query_len : int
        Number of decode queries per request; must be at least 1 and satisfy
        ``num_rows == num_requests * decode_query_len``.

    Returns
    -------
    torch.Tensor
        The ``logits`` tensor written in place.
    """
    _check_capability(q.device, "qsa_paged_mqa_logits")
    decode_query_len = _check_int(decode_query_len, "decode_query_len", minimum=1)
    _check(q.ndim == 3 and k_cache.ndim == 4, "q must be 3D and k_cache 4D")
    num_rows, num_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, cache_dim = k_cache.shape
    _check(
        head_dim == _INDEXER_HEAD_DIM, f"indexer head_dim must be {_INDEXER_HEAD_DIM}"
    )
    _check(
        q.dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn),
        "indexer q must be float16, bfloat16 or float8_e4m3fn",
    )
    _check(
        k_cache.dtype in (torch.float16, torch.bfloat16),
        "indexer k_cache must be float16 or bfloat16",
    )
    _check_compatible_input_dtypes((q, k_cache), "native QSA indexer")
    _check(cache_dim == head_dim, "indexer cache last dim must equal head_dim")
    _check(num_kv_heads == 1, "indexer cache must have one KV head")
    _check(num_blocks > 0 and page_size > 0, "k_cache must not be empty")
    _check(
        page_table.ndim == 2
        and page_table.numel() > 0
        and page_table.dtype == torch.int32
        and (page_table.shape[1] <= 1 or page_table.stride(1) == 1),
        "page_table must be a non-empty int32 2D tensor with a contiguous last dim",
    )
    num_requests = page_table.shape[0]
    columns = page_table.shape[1] * page_size
    _check(
        num_requests * decode_query_len == num_rows,
        "q rows must equal num_requests * decode_query_len",
    )
    _check(
        visible_blocks.shape == (num_rows,)
        and visible_blocks.dtype == torch.int32
        and visible_blocks.is_contiguous(),
        "visible_blocks must be contiguous int32 [num_rows]",
    )
    _check(
        logits.ndim == 2
        and logits.shape[0] == num_rows
        and logits.shape[1] >= columns
        and logits.dtype == torch.float32
        and (logits.shape[1] <= 1 or logits.stride(1) == 1),
        "logits must be float32 [num_rows, columns] with a contiguous last dim",
    )
    _check(
        1 <= num_heads <= _INDEXER_MAX_HEADS,
        f"indexer num_heads must be in [1, {_INDEXER_MAX_HEADS}]",
    )
    _check(
        all(
            x.device == q.device for x in (k_cache, page_table, visible_blocks, logits)
        ),
        "all tensors must be on the same device",
    )
    _check_aligned(q, "q", 4)
    _check_aligned(k_cache, "k_cache", 16)
    _check_aligned(logits, "logits", 4)
    _check_no_aliased_rows(logits, "logits")
    q_format = _q_format(q.dtype)
    kv_format = _kv_format(k_cache.dtype)
    _resolve_qsa_native_module(q.device).logits(
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        decode_query_len,
        q_format,
        kv_format,
    )
    return logits


@flashinfer_api(trace=qsa_paged_mqa_prefill_logits_trace)
def qsa_paged_mqa_prefill_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    max_query_len: int,
    query_offset: int,
    num_queries: int,
) -> torch.Tensor:
    """Packed-prefill paged MQA indexer logits for QSA.

    Request rows are the offsets in ``query_start_loc`` relative to
    ``query_start_loc[0]``, so a non-zero base is allowed; ``q`` and
    ``visible_blocks`` are indexed by the resulting 0-based relative rows. The
    chunk of relative rows ``[query_offset, query_offset + num_queries)`` is
    written to ``logits`` starting at row 0. Only columns below each row's
    visible count are written. ``max_query_len`` bounds the per-request query
    length used to size the launch grid; passing the true upper bound avoids
    extra grid-stride iterations, and a smaller value remains correct.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``[num_rows, num_heads, 128]`` in float16, bfloat16 or
        float8_e4m3fn, where ``1 <= num_heads <= 8``.
    k_cache : torch.Tensor
        Paged keys ``[num_blocks, page_size, 1, 128]`` in float16 or bfloat16
        with a contiguous last dim when its size exceeds one and 16-byte
        aligned base and outer strides.
    page_table : torch.Tensor
        Non-empty int32 ``[num_requests, table_width]`` mapping logical pages
        to cache blocks. Must have a unit last stride when its last dimension
        exceeds one.
    query_start_loc : torch.Tensor
        Contiguous int32 ``[num_requests + 1]`` offsets of each request's rows.
    visible_blocks : torch.Tensor
        Contiguous int32 ``[num_rows]`` visible column count of each row.
    logits : torch.Tensor
        FP32 ``[num_queries, logits_width]`` output with a unit last stride
        when its last dimension exceeds one. Written in place and returned;
        must not have internally overlapping elements.
    max_query_len : int
        Upper bound on the per-request query length used to size the launch
        grid; must be at least 1.
    query_offset : int
        First relative query row written to ``logits``; must be at least 0.
    num_queries : int
        Number of query rows written; must be at least 0 and satisfy
        ``query_offset + num_queries <= num_rows``.

    Returns
    -------
    torch.Tensor
        The ``logits`` tensor written in place.
    """
    _check_capability(q.device, "qsa_paged_mqa_prefill_logits")
    max_query_len = _check_int(max_query_len, "max_query_len", minimum=1)
    query_offset = _check_int(query_offset, "query_offset", minimum=0)
    num_queries = _check_int(num_queries, "num_queries", minimum=0)
    _check(q.ndim == 3 and k_cache.ndim == 4, "q must be 3D and k_cache 4D")
    num_rows, num_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, cache_dim = k_cache.shape
    _check(
        head_dim == _INDEXER_HEAD_DIM, f"indexer head_dim must be {_INDEXER_HEAD_DIM}"
    )
    _check(
        q.dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn),
        "indexer q must be float16, bfloat16 or float8_e4m3fn",
    )
    _check(
        k_cache.dtype in (torch.float16, torch.bfloat16),
        "indexer k_cache must be float16 or bfloat16",
    )
    _check_compatible_input_dtypes((q, k_cache), "native QSA prefill indexer")
    _check(cache_dim == head_dim, "indexer cache last dim must equal head_dim")
    _check(num_kv_heads == 1, "indexer cache must have one KV head")
    _check(num_blocks > 0 and page_size > 0, "k_cache must not be empty")
    _check(
        page_table.ndim == 2
        and page_table.numel() > 0
        and page_table.dtype == torch.int32
        and (page_table.shape[1] <= 1 or page_table.stride(1) == 1),
        "page_table must be a non-empty int32 2D tensor with a contiguous last dim",
    )
    num_requests = page_table.shape[0]
    _check(
        query_start_loc.shape == (num_requests + 1,)
        and query_start_loc.dtype == torch.int32
        and query_start_loc.is_contiguous(),
        "query_start_loc must be contiguous int32 [num_requests + 1]",
    )
    _check(
        visible_blocks.shape == (num_rows,)
        and visible_blocks.dtype == torch.int32
        and visible_blocks.is_contiguous(),
        "visible_blocks must be contiguous int32 [num_rows]",
    )
    _check(
        logits.ndim == 2
        and logits.shape[0] == num_queries
        and logits.shape[1] > 0
        and logits.dtype == torch.float32
        and (logits.shape[1] <= 1 or logits.stride(1) == 1),
        "logits must be float32 [num_queries, logits_width] with a contiguous last dim",
    )
    _check(
        1 <= num_heads <= _INDEXER_MAX_HEADS,
        f"indexer num_heads must be in [1, {_INDEXER_MAX_HEADS}]",
    )
    _check(
        query_offset + num_queries <= num_rows,
        "query chunk must lie within q rows",
    )
    _check(
        all(
            x.device == q.device
            for x in (
                k_cache,
                page_table,
                query_start_loc,
                visible_blocks,
                logits,
            )
        ),
        "all tensors must be on the same device",
    )
    _check_aligned(q, "q", 4)
    _check_aligned(k_cache, "k_cache", 16)
    _check_aligned(logits, "logits", 4)
    _check_no_aliased_rows(logits, "logits")
    if num_queries == 0:
        return logits
    q_format = _q_format(q.dtype)
    kv_format = _kv_format(k_cache.dtype)
    _resolve_qsa_native_module(q.device).prefill_logits(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        max_query_len,
        query_offset,
        num_queries,
        q_format,
        kv_format,
    )
    return logits


__all__ = [
    "get_qsa_native_module",
    "qsa_paged_mqa_logits",
    "qsa_paged_mqa_prefill_logits",
    "qsa_sparse_paged_attention",
    "warmup_qsa_native",
]
