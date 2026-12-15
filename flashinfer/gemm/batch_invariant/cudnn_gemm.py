# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN graphs for batch-invariant GEMMs."""

import threading
from collections import OrderedDict

import torch

from .. import gemm_base
from ..gemm_base import UIDs
from ...batch_invariant.support import BatchInvariantUnsupportedError
from .api import (
    CLASS,
    _binding_layout,
    _check_plan_options,
    _require_disjoint,
    prepare_bias,
    prepare_operands,
)

_BF16_UIDS = (UIDs.A_UID.value, UIDs.B_UID.value, UIDs.O_UID.value)
_BIASED_BF16_UIDS = (*_BF16_UIDS, UIDs.BIAS_UID.value)
_BF16_LAYOUTS: OrderedDict[tuple, tuple] = OrderedDict()
_BF16_LAYOUT_LOCK = threading.Lock()


def clear_bf16_layouts():
    with _BF16_LAYOUT_LOCK:
        _BF16_LAYOUTS.clear()


def bf16_gemm(a, b, out, bias, config, chunks, workspace):
    # Cache only validated metadata and the arguments to the existing graph LRU.
    # Pointers, tensor ownership and overlap checks remain per execution.
    try:
        key = (
            _binding_layout(a),
            _binding_layout(b),
            None if bias is None else _binding_layout(bias),
            None if out is None else _binding_layout(out),
        )
        geometry = _BF16_LAYOUTS.get(key)
    except (AttributeError, RuntimeError, TypeError):
        key = geometry = None

    original_a = None
    if geometry is None:
        input_a, input_out = a, out
        a, out, _, m, n, k = prepare_operands(a, b, out)
        bias = prepare_bias(bias, n, a)
        if m == 0:
            return out
        if a.stride(0) < k:
            a = a.as_strided((1, k), (k, 1)) if m == 1 else a.contiguous()
        if a is not input_a and (input_out is not None or workspace is not None):
            original_a = input_a
        geometry = (
            a.shape,
            a.stride(),
            b.shape,
            b.stride(),
            a.device,
            () if bias is None else bias.shape,
            () if bias is None else bias.stride(),
        )
        # Inputs which required a copy or a normalized view must be prepared
        # again on every call. They still share the same compiled graph.
        if key is not None and a is input_a and (input_out is None or out is input_out):
            with _BF16_LAYOUT_LOCK:
                _BF16_LAYOUTS[key] = geometry
                if len(_BF16_LAYOUTS) > 512:
                    _BF16_LAYOUTS.popitem(last=False)

    a_shape, a_stride, b_shape, b_stride, device, bias_shape, bias_stride = geometry
    if out is None:
        out = torch.empty((a_shape[0], b_shape[1]), dtype=torch.bfloat16, device=device)
    if config is not None or chunks is not None:
        _check_plan_options(CLASS, config, chunks, b_shape[1], b_shape[0], "bf16")
    gemm_base._require_cudnn_batch_invariant(CLASS)
    with gemm_base._batch_invariant_device(device):
        try:
            graph = gemm_base.build_cudnn_gemm_bf16_graph(
                a_shape,
                a_stride,
                b_shape,
                b_stride,
                gemm_base.cudnn.data_type.BFLOAT16,
                device,
                bias is not None,
                bias_shape,
                bias_stride,
                batch_invariant=True,
            )
        except gemm_base.cudnn.cudnnGraphNotSupportedError as exc:
            raise gemm_base._batch_invariant_plan_error(CLASS, exc) from exc
        buffers = (a, b, out) if bias is None else (a, b, out, bias)
        uids = _BF16_UIDS if bias is None else _BIASED_BF16_UIDS
        try:
            return gemm_base._execute_cudnn_batch_invariant(
                graph, buffers, uids, out, workspace, CLASS, original_a
            )
        except ValueError as exc:
            if isinstance(exc, BatchInvariantUnsupportedError) or "disjoint" not in str(
                exc
            ):
                raise
            writes = [(out, "the output")]
            if workspace is not None and graph._fi_bi_workspace_size:
                used = gemm_base._used_workspace(workspace, graph)
                writes.append((used, "the workspace"))
            reads = [(a, "A"), (b, "B")]
            if bias is not None:
                reads.append((bias, "bias"))
            _require_disjoint(CLASS, writes, reads)
            raise


_PER_TENSOR_UIDS = (
    UIDs.A_UID.value,
    UIDs.B_UID.value,
    UIDs.A_SCALE_UID.value,
    UIDs.B_SCALE_UID.value,
    UIDs.O_UID.value,
)
_BLOCK_SCALED_UIDS = (
    UIDs.A_UID.value,
    UIDs.B_UID.value,
    UIDs.BLOCK_DESCALE_A_UID.value,
    UIDs.BLOCK_DESCALE_B_UID.value,
    UIDs.O_UID.value,
)
_BLOCK_SCALED_ALPHA_UIDS = (*_BLOCK_SCALED_UIDS, UIDs.ALPHA_UID.value)
_PACKED_FP4 = (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None))
_UNIT_ALPHA: dict = {}


def _unit_alpha(device):
    # torch.tensor() copies from the host, which capture forbids, and a fill
    # captured into a graph runs only on replay. Cache the 1.0 only outside
    # capture, after its fill completes, so any stream may read it.
    alpha = _UNIT_ALPHA.get(device)
    if alpha is not None:
        return alpha
    alpha = torch.ones(1, dtype=torch.float32, device=device)
    if torch.cuda.is_current_stream_capturing():
        return alpha
    torch.cuda.current_stream(device).synchronize()
    return _UNIT_ALPHA.setdefault(device, alpha)


def _batched(t):
    # The gemm_base builders describe singleton-batch rank-3 operands.
    shape, stride = tuple(t.shape), t.stride()
    if t.dtype in _PACKED_FP4:
        # Packed FP4 strides in torch are in bytes, in cuDNN in elements.
        return gemm_base._real_fp4_shape_stride(shape, stride)
    if len(shape) == 3:
        return shape, stride
    return (1, *shape), (
        max(d * s for d, s in zip(shape, stride, strict=True)),
        *stride,
    )


def _swizzled_scale(rows, k, block_size, transpose):
    padded_rows = (rows + 127) // 128 * 128
    padded_blocks = (k // block_size + 3) // 4 * 4
    shape = (1, padded_rows, padded_blocks)
    stride = (padded_rows * padded_blocks, padded_blocks, 1)
    if transpose:
        shape, stride = (1, padded_blocks, padded_rows), (stride[0], 1, padded_blocks)
    return shape, stride


def _build_quantized_graph(a, b, out, block_size, enable_pdl):
    to_cudnn = gemm_base._torch_data_type_to_cudnn_data_type
    a_shape, a_stride = _batched(a)
    b_shape, b_stride = _batched(b)
    o_type = to_cudnn(out.dtype)
    if not block_size:
        return gemm_base.build_cudnn_gemm_fp8_graph(
            a_shape,
            a_stride,
            b_shape,
            b_stride,
            to_cudnn(a.dtype),
            to_cudnn(b.dtype),
            o_type,
            a.device,
            batch_invariant=True,
            out_stride=out.stride() if out.dim() == 3 else None,
        )
    if b.dtype not in _PACKED_FP4:
        return gemm_base.build_cudnn_gemm_mxfp8_graph(
            a_shape,
            a_stride,
            to_cudnn(a.dtype),
            b_shape,
            b_stride,
            to_cudnn(b.dtype),
            block_size,
            o_type,
            a.device,
            batch_invariant=True,
        )
    m, k, n = a_shape[-2], b_shape[-2], b_shape[-1]
    fp4 = gemm_base.cudnn.data_type.FP4_E2M1
    return gemm_base.build_cudnn_gemm_fp4_graph(
        a_shape,
        a_stride,
        b_shape,
        b_stride,
        *_swizzled_scale(m, k, block_size, transpose=False),
        *_swizzled_scale(n, k, block_size, transpose=True),
        fp4 if a.dtype in _PACKED_FP4 else to_cudnn(a.dtype),
        o_type,
        block_size,
        a.device,
        True,
        block_size == 16,
        b_type=fp4,
        batch_invariant=True,
        enable_pdl=enable_pdl,
    )


def quantized_gemm(
    cls,
    a,
    b,
    sa,
    sb,
    out,
    out_fresh,
    *,
    caller_a,
    block_size=0,
    alpha=None,
    enable_pdl=False,
    workspace=None,
    oversized_scales=False,
):
    """Execute the FE graph using the public entry's validated tensors."""
    gemm_base._require_cudnn_batch_invariant(cls)

    if a.stride(-2) < a.size(-1):
        # Expanded or overlapping A rows have the same scalar values when
        # materialized. Give the GEMM a complete row pitch for the TMA load.
        if a.size(-2) == 1:
            stride = list(a.stride())
            stride[-2] = a.size(-1)
            a = a.as_strided(a.shape, stride)
        else:
            if a.dtype == _PACKED_FP4[1]:
                # Some PyTorch builds have no CUDA copy for the native FP4 dtype.
                a = a.view(torch.uint8)
            a = a.contiguous()
    # Both operand preparation and row materialization may replace A before
    # cuDNN sees it. Caller-provided writes must also be disjoint from its source.
    original_a = (
        caller_a
        if a is not caller_a and (not out_fresh or workspace is not None)
        else None
    )
    with gemm_base._batch_invariant_device(a.device):
        try:
            graph = _build_quantized_graph(a, b, out, block_size, enable_pdl)
        except gemm_base.cudnn.cudnnGraphNotSupportedError as exc:
            raise gemm_base._batch_invariant_plan_error(cls, exc) from exc
        # The cuDNN tensor descriptors specify the FP4 pairs and scale format
        # stored in these byte tensors. Bind their original buffers directly.
        buffers = (a, b, sa, sb, out)
        if not block_size:
            uids = _PER_TENSOR_UIDS
        elif b.dtype in _PACKED_FP4:
            if alpha is None:
                alpha = _unit_alpha(a.device)
            buffers += (alpha,)
            uids = _BLOCK_SCALED_ALPHA_UIDS
        else:
            uids = _BLOCK_SCALED_UIDS
        try:
            if oversized_scales and (not out_fresh or workspace is not None):
                return gemm_base._execute_cudnn_batch_invariant(
                    graph,
                    buffers,
                    uids,
                    out,
                    workspace,
                    cls,
                    original_a,
                    extra_reads=((sa, "A's scales"), (sb, "B's scales")),
                )
            return gemm_base._execute_cudnn_batch_invariant(
                graph, buffers, uids, out, workspace, cls, original_a
            )
        except ValueError as exc:
            if isinstance(exc, BatchInvariantUnsupportedError) or "disjoint" not in str(
                exc
            ):
                raise
            writes = [(out, "the output")]
            if workspace is not None and graph._fi_bi_workspace_size:
                used = gemm_base._used_workspace(workspace, graph)
                writes.append((used, "the workspace"))
            if not block_size:
                sa_name, sb_name = "a_scale", "b_scale"
            else:
                sa_name, sb_name = "A's scales", "B's scales"
            reads = [(a, "A"), (b, "B"), (sa, sa_name), (sb, sb_name)]
            if alpha is not None:
                reads.append((alpha, "alpha"))
            _require_disjoint(cls, writes, reads)
            raise
