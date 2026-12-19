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
FlashInfer's shared vec_cast converter. Bfloat16 inputs, outputs and gates
require native bfloat16 support (compute capability 8.0+) and are rejected on
older supported targets, which support float16 and float8_e4m3fn formats. Float16
and bfloat16 inputs cannot be mixed within a call. The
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
_INPUT_FORMAT_CODES = {torch.float16: 0, torch.float8_e4m3fn: 1, torch.bfloat16: 2}
_OUTPUT_FORMAT_CODES = {torch.float16: 0, torch.bfloat16: 1}
_INPUT_DTYPES = tuple(_INPUT_FORMAT_CODES)
_OUTPUT_DTYPES = tuple(_OUTPUT_FORMAT_CODES)
_FLOAT32_MIN_SUBNORMAL = 2.0**-149
_FLOAT32_MAX = float(torch.finfo(torch.float32).max)
_INT32_MAX = 2**31 - 1


@functools.cache
def get_qsa_native_module() -> Any:
    """Return the compiled native QSA module, building it on first use."""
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


def _check_int32_range(*values: int) -> None:
    _check(
        max(values) <= _INT32_MAX,
        "QSA dimensions exceed the int32 kernel range",
    )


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


def _check_int(
    value: Any,
    name: str,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    _check(
        isinstance(value, numbers.Integral) and not isinstance(value, bool),
        f"{name} must be an integer",
    )
    result = int(value)
    if minimum is not None:
        _check(result >= minimum, f"{name} must be at least {minimum}")
    if maximum is not None:
        _check(result <= maximum, f"{name} must be at most {maximum}")
    return result


def _check_scale(
    value: Any, name: str, op_name: str, *, scale_factor: float = 1.0
) -> float:
    message = f"{op_name} {name} must be a positive finite number"
    _check(not isinstance(value, bool), message)
    try:
        scale = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    folded = scale * scale_factor
    _check(
        math.isfinite(scale)
        and scale > 0
        and _FLOAT32_MIN_SUBNORMAL <= folded <= _FLOAT32_MAX,
        message,
    )
    return scale


def _check_capability(device: torch.device, op_name: str) -> tuple[int, int]:
    _check(device.type == "cuda", f"{op_name} requires CUDA tensors")
    major, minor = get_compute_capability(device)
    if qsa_native_arch_supported(major, minor):
        return major, minor
    raise RuntimeError(
        f"{op_name} requires a supported CUDA device, got compute capability "
        f"{major}.{minor}"
    )


def _check_bf16_capability(
    capability: tuple[int, int],
    dtypes: tuple[torch.dtype, ...],
    op_name: str,
) -> None:
    major, minor = capability
    if major < 8 and torch.bfloat16 in dtypes:
        raise RuntimeError(
            f"{op_name} requires compute capability 8.0 or newer for native "
            f"bfloat16, got compute capability {major}.{minor}"
        )


def _check_aligned(
    tensor: torch.Tensor,
    name: str,
    num_bytes: int,
    stride: Optional[tuple[int, ...]] = None,
) -> None:
    *outer_strides, last_stride = tensor.stride() if stride is None else stride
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


def _tensor_byte_range(tensor: torch.Tensor) -> Optional[tuple[int, int]]:
    if tensor.numel() == 0:
        return None
    first = tensor.data_ptr()
    elem_size = tensor.element_size()
    offsets = [
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        if size > 1
    ]
    low = sum(min(0, offset) for offset in offsets)
    high = sum(max(0, offset) for offset in offsets)
    return first + low * elem_size, first + (high + 1) * elem_size


def _check_no_storage_overlap(
    output: torch.Tensor,
    output_name: str,
    inputs: tuple[tuple[str, Optional[torch.Tensor]], ...],
) -> None:
    output_range = _tensor_byte_range(output)
    if output_range is None:
        return
    start, end = output_range
    for name, tensor in inputs:
        if tensor is None:
            continue
        other_range = _tensor_byte_range(tensor)
        if other_range is None:
            continue
        other_start, other_end = other_range
        if start < other_end and other_start < end:
            raise ValueError(f"{output_name} must not overlap {name}")


def _format_code(
    dtype: torch.dtype, formats: dict[torch.dtype, int], message: str
) -> int:
    code = formats.get(dtype)
    if code is None:
        raise ValueError(f"{message}, got {dtype}")
    return code


def _q_format(dtype: torch.dtype) -> int:
    return _format_code(
        dtype,
        _INPUT_FORMAT_CODES,
        "native QSA q dtype must be float16, bfloat16 or float8_e4m3fn",
    )


def _kv_format(dtype: torch.dtype) -> int:
    return _format_code(
        dtype,
        _INPUT_FORMAT_CODES,
        "native QSA k_cache/v_cache dtype must be float16, bfloat16 or "
        "float8_e4m3fn (view uint8 FP8 storage as float8_e4m3fn)",
    )


def _out_format(dtype: torch.dtype) -> int:
    return _format_code(
        dtype,
        _OUTPUT_FORMAT_CODES,
        "native QSA out/gate dtype must be float16 or bfloat16",
    )


def _check_same_device(device: torch.device, *tensors: torch.Tensor) -> None:
    _check(
        all(tensor.device == device for tensor in tensors),
        "all tensors must be on the same device",
    )


def _check_aligned_tensors(
    specs: tuple[tuple[torch.Tensor, str, int], ...],
) -> None:
    for tensor, name, num_bytes in specs:
        _check_aligned(tensor, name, num_bytes)


def _check_pth_scale(
    tensor: torch.Tensor, name: str, shape: tuple[int, int, int]
) -> None:
    """Validate a per-(token, head) FP8 float32 scale view.

    The view is commonly carved out of an inline cache slot, so the last dim
    need not be contiguous; only shape, dtype, alignment and non-overlapping
    positive strides are required.
    """
    _check(
        tensor.shape == shape and tensor.dtype == torch.float32,
        f"{name} must be float32 with shape {shape}, got "
        f"{tensor.dtype} {tuple(tensor.shape)}",
    )
    _check(tensor.data_ptr() % 4 == 0, f"{name} needs a 4-byte aligned base")
    # The inline slot can place the token dim inside a head-major layout, so
    # active strides need not be monotonic; sort them widest-last to check
    # that no two active dims overlap.
    active = sorted(
        (stride, size)
        for size, stride in zip(shape, tensor.stride(), strict=True)
        if size > 1
    )
    span = 1
    for stride, size in active:
        _check(
            stride > 0 and stride >= span,
            f"{name} must have positive, non-overlapping strides",
        )
        span = (size - 1) * stride + 1


def _check_indexer_common(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    op_name: str,
) -> tuple[int, int, int, int]:
    _check(q.ndim == 3 and k_cache.ndim == 4, "q must be 3D and k_cache 4D")
    num_rows, num_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, cache_dim = k_cache.shape
    _check(
        head_dim == _INDEXER_HEAD_DIM, f"indexer head_dim must be {_INDEXER_HEAD_DIM}"
    )
    _check(
        q.dtype in _INPUT_DTYPES,
        "indexer q must be float16, bfloat16 or float8_e4m3fn",
    )
    _check(
        k_cache.dtype in _OUTPUT_DTYPES,
        "indexer k_cache must be float16 or bfloat16",
    )
    _check_compatible_input_dtypes((q, k_cache), op_name)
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
    _check(
        visible_blocks.shape == (num_rows,)
        and visible_blocks.dtype == torch.int32
        and visible_blocks.is_contiguous(),
        "visible_blocks must be contiguous int32 [num_rows]",
    )
    _check_int32_range(
        num_rows,
        num_heads,
        num_blocks,
        page_size,
        page_table.shape[0],
        page_table.shape[1],
        page_table.shape[1] * page_size,
    )
    return num_rows, num_heads, page_size, page_table.shape[0]


def _check_indexer_layout(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    query_start_loc: Optional[torch.Tensor] = None,
) -> None:
    _check_aligned_tensors(
        (
            (q, "q", 4),
            (k_cache, "k_cache", 16),
            (page_table, "page_table", 4),
            (visible_blocks, "visible_blocks", 4),
            (logits, "logits", 4),
        )
    )
    if query_start_loc is not None:
        _check_aligned(query_start_loc, "query_start_loc", 4)
    _check_no_aliased_rows(logits, "logits")
    inputs = [
        ("q", q),
        ("k_cache", k_cache),
        ("page_table", page_table),
        ("visible_blocks", visible_blocks),
    ]
    if query_start_loc is not None:
        inputs.append(("query_start_loc", query_start_loc))
    _check_no_storage_overlap(logits, "logits", tuple(inputs))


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
    # kernel. FP8 is 18.3 KiB (up to 3 CTAs/SM at 64 KiB shared memory), FP16 is
    # 26.3 KiB (up to 2 CTAs/SM).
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
    float16/bfloat16 gate/output. All supported devices use the tensor-core
    path; bfloat16 inputs, outputs and gates require native bfloat16 support
    (compute capability 8.0+) and are rejected on older supported devices,
    which support float16 and float8_e4m3fn formats. Float8_e4m3fn may be combined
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
        allocated when omitted. Must not have internally overlapping elements
        or overlap any input tensor.
    k_scale : float, optional
        Positive finite score scale for FP8 caches; required with ``v_scale``
        when the cache dtype is float8_e4m3fn and ``k_sf``/``v_sf`` are not
        given. Ignored and forced to 1.0 for 16-bit caches; must be omitted or
        1.0 with per-token-head scales. Defaults to ``None``.
    v_scale : float, optional
        Positive finite value scale for FP8 caches, applied after softmax
        normalization; required with ``k_scale`` when the cache dtype is
        float8_e4m3fn and ``k_sf``/``v_sf`` are not given. Ignored and forced
        to 1.0 for 16-bit caches; must be omitted or 1.0 with per-token-head
        scales. Defaults to ``None``.
    output_gate : torch.Tensor
        Contiguous float16 or bfloat16 ``[rows, num_qo_heads, 256]`` gate with
        the shape of ``q``.
    k_sf, v_sf : torch.Tensor, optional
        Float32 per-(token, KV head) scales ``[num_blocks, page_size,
        num_kv_heads]`` for an FP8 per-token-head cache (``k_cache.dtype``
        float8_e4m3fn). They may be non-contiguous inline views of the cache
        slots and multiply the FP8 data per token and KV head: K scores by
        ``k_sf`` and V values by ``v_sf``. Must be provided together, with a
        float16 or bfloat16 ``q`` and
        omitted/unit ``k_scale``/``v_scale``. Default to ``None``.

    Returns
    -------
    torch.Tensor
        The output tensor ``out``.
    """
    del use_prefill_config
    device = q.device
    capability = _check_capability(device, "qsa_sparse_paged_attention")
    _check(q.ndim == 3 and k_cache.ndim == 4, "q must be 3D and k_cache 4D")
    num_rows, num_qo_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, cache_dim = k_cache.shape
    _check(head_dim == _QSA_HEAD_DIM, f"head_dim must be {_QSA_HEAD_DIM}")
    _check(
        q.dtype in _INPUT_DTYPES,
        "q must be float16, bfloat16 or float8_e4m3fn",
    )
    _check(
        k_cache.dtype in _INPUT_DTYPES,
        "k_cache must be float16, bfloat16 or float8_e4m3fn",
    )
    _check(cache_dim == head_dim, "cache last dim must equal head_dim")
    _check(
        v_cache.shape == k_cache.shape
        and v_cache.dtype == k_cache.dtype
        and v_cache.stride() == k_cache.stride(),
        "k_cache and v_cache must have the same dtype, shape and strides",
    )
    pth = k_sf is not None or v_sf is not None
    if pth:
        _check(
            k_sf is not None and v_sf is not None,
            "k_sf and v_sf must be provided together",
        )
        _check(
            k_cache.dtype == torch.float8_e4m3fn
            and v_cache.dtype == torch.float8_e4m3fn,
            "k_sf/v_sf require float8_e4m3fn caches",
        )
        _check(
            q.dtype in (torch.float16, torch.bfloat16),
            "per-token-head FP8 QSA (k_sf/v_sf) requires float16 or bfloat16 q",
        )
    _check(num_blocks > 0 and page_size > 0, "k_cache must not be empty")
    _check(num_kv_heads > 0, "k_cache must have at least one KV head")
    if pth:
        scale_shape = (num_blocks, page_size, num_kv_heads)
        _check_pth_scale(k_sf, "k_sf", scale_shape)
        _check_pth_scale(v_sf, "v_sf", scale_shape)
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
    _check_int32_range(
        num_rows,
        num_qo_heads,
        num_kv_heads,
        num_blocks,
        page_size,
        block_table.shape[0],
        block_table.shape[1],
        logical_indices.shape[1] - 1,
    )
    if k_cache.dtype in (torch.float16, torch.bfloat16):
        k_scale = v_scale = 1.0
    score_factor = math.log2(math.e) / math.sqrt(head_dim)
    if pth:
        for name, value in (("k_scale", k_scale), ("v_scale", v_scale)):
            if value is not None:
                scale = _check_scale(value, name, "qsa_sparse_paged_attention")
                _check(
                    scale == 1.0,
                    f"{name} must be omitted or 1.0 with k_sf/v_sf",
                )
        k_scale_value = v_scale_value = 1.0
    else:
        _check(
            k_scale is not None and v_scale is not None,
            "k_scale and v_scale are required for FP8 caches",
        )
        k_scale_value = _check_scale(
            k_scale, "k_scale", "qsa_sparse_paged_attention", scale_factor=score_factor
        )
        v_scale_value = _check_scale(v_scale, "v_scale", "qsa_sparse_paged_attention")
    _check(
        output_gate.shape == q.shape
        and output_gate.dtype in _OUTPUT_DTYPES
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
    same_device_tensors = [
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
    ]
    if pth:
        same_device_tensors.extend((k_sf, v_sf))
    _check_same_device(device, *same_device_tensors)
    _check_aligned_tensors(
        (
            (q, "q", 4),
            (k_cache, "k_cache", 16),
            (v_cache, "v_cache", 16),
            (logical_indices, "logical_indices", 4),
            (block_table, "block_table", 4),
            (token_to_req, "token_to_req", 4),
            (output_gate, "output_gate", 4),
            (out, "out", 4),
        )
    )
    _check_no_aliased_rows(out, "out")
    _check_no_storage_overlap(
        out,
        "out",
        (
            ("q", q),
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("logical_indices", logical_indices),
            ("block_table", block_table),
            ("token_to_req", token_to_req),
            ("output_gate", output_gate),
            ("k_sf", k_sf),
            ("v_sf", v_sf),
        ),
    )
    _check_bf16_capability(
        capability,
        (q.dtype, k_cache.dtype, v_cache.dtype, output_gate.dtype),
        "qsa_sparse_paged_attention",
    )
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
    score_scale = k_scale_value * score_factor
    output_scale = v_scale_value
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
        k_sf,
        v_sf,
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
    Bfloat16 queries or caches require compute capability 8.0 or newer.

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
        have internally overlapping elements or overlap any input tensor.
    decode_query_len : int
        Number of decode queries per request; must be at least 1 and satisfy
        ``num_rows == num_requests * decode_query_len``.

    Returns
    -------
    torch.Tensor
        The ``logits`` tensor written in place.
    """
    capability = _check_capability(q.device, "qsa_paged_mqa_logits")
    decode_query_len = _check_int(
        decode_query_len, "decode_query_len", minimum=1, maximum=_INT32_MAX
    )
    num_rows, num_heads, page_size, num_requests = _check_indexer_common(
        q, k_cache, page_table, visible_blocks, logits, "native QSA indexer"
    )
    columns = page_table.shape[1] * page_size
    _check(
        num_requests * decode_query_len == num_rows,
        "q rows must equal num_requests * decode_query_len",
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
    _check_same_device(q.device, k_cache, page_table, visible_blocks, logits)
    _check_indexer_layout(q, k_cache, page_table, visible_blocks, logits)
    _check_bf16_capability(capability, (q.dtype, k_cache.dtype), "qsa_paged_mqa_logits")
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

    Bfloat16 queries or caches require compute capability 8.0 or newer.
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
        must not have internally overlapping elements or overlap any input
        tensor.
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
    capability = _check_capability(q.device, "qsa_paged_mqa_prefill_logits")
    max_query_len = _check_int(max_query_len, "max_query_len", minimum=1)
    query_offset = _check_int(
        query_offset, "query_offset", minimum=0, maximum=_INT32_MAX
    )
    num_queries = _check_int(num_queries, "num_queries", minimum=0, maximum=_INT32_MAX)
    num_rows, num_heads, _, num_requests = _check_indexer_common(
        q, k_cache, page_table, visible_blocks, logits, "native QSA prefill indexer"
    )
    _check(
        query_start_loc.shape == (num_requests + 1,)
        and query_start_loc.dtype == torch.int32
        and query_start_loc.is_contiguous(),
        "query_start_loc must be contiguous int32 [num_requests + 1]",
    )
    _check(
        logits.ndim == 2
        and logits.shape[0] == num_queries
        and logits.shape[1] > 0
        and logits.shape[1] <= _INT32_MAX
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
    _check_same_device(
        q.device, k_cache, page_table, query_start_loc, visible_blocks, logits
    )
    _check_indexer_layout(
        q, k_cache, page_table, visible_blocks, logits, query_start_loc
    )
    _check_bf16_capability(
        capability, (q.dtype, k_cache.dtype), "qsa_paged_mqa_prefill_logits"
    )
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
        min(max_query_len, num_queries),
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
