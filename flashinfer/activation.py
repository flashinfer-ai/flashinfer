"""
Copyright (c) 2024 by FlashInfer team.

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

import functools
from types import SimpleNamespace
from typing import Optional

import torch

from .api_logging import flashinfer_api
from .jit import gen_act_and_mul_module
from .trace.templates.activation import (
    gelu_and_mul_trace,
    gelu_tanh_and_mul_trace,
    silu_and_mul_scaled_nvfp4_experts_quantize_trace,
    silu_and_mul_trace,
)
from .utils import (
    device_support_pdl,
    register_custom_op,
    register_fake_op,
    get_compute_capability,
)
from .quantization.fp4_quantization import get_fp4_quantization_module
from .quantization.nvfp4_quantization_utils import (
    NVFP44Over6Config,
    _UNSET,
    nvfp4_4over6_code,
    resolve_nvfp4_4over6,
)


@functools.cache
def get_act_and_mul_module(act_func_name: str):
    module = gen_act_and_mul_module(act_func_name).build_and_load()

    # torch library for act_and_mul
    fname = f"{act_func_name}_and_mul"
    fn = getattr(module, fname)

    @register_custom_op(f"flashinfer::{fname}", mutates_args=("out",))
    def _act_and_mul(
        out: torch.Tensor, input: torch.Tensor, enable_pdl: Optional[bool] = None
    ) -> None:
        if enable_pdl is None:
            enable_pdl = device_support_pdl(input.device)
        if _tensors_overlap(input, out):
            input = input.clone(memory_format=torch.contiguous_format)
        fn(out, input, enable_pdl)

    @register_fake_op(f"flashinfer::{fname}")
    def _fake_act_and_mul(
        out: torch.Tensor, input: torch.Tensor, enable_pdl: Optional[bool] = None
    ) -> None:
        pass

    # Register the module
    return SimpleNamespace(**{fname: _act_and_mul})


def _has_foldable_rows(tensor: torch.Tensor, min_row_stride: int = 0) -> bool:
    """Return whether ``tensor`` can be addressed as ``(num_tokens, width)`` with a uniform row stride.

    Mirrors ``resolve_row_stride`` in ``flashinfer/jit/activation.py``, which remains
    the authoritative check for direct FFI callers.
    """
    if tensor.ndim == 0:
        return False
    if tensor.numel() == 0:
        return True
    if min_row_stride <= tensor.shape[-1] and tensor.is_contiguous():
        return True
    if tensor.shape[-1] > 1 and tensor.stride(-1) != 1:
        return False
    non_singleton = [i for i in range(tensor.ndim - 1) if tensor.shape[i] > 1]
    if not non_singleton:
        return True
    inner_lead = non_singleton[-1]
    row_stride = tensor.stride(inner_lead)
    if row_stride < min_row_stride:
        return False
    expected = row_stride
    prev_axis = inner_lead
    for axis in reversed(non_singleton[:-1]):
        expected *= tensor.shape[prev_axis]
        if tensor.stride(axis) != expected:
            return False
        prev_axis = axis
    return True


def _fold_row_layout(tensor: torch.Tensor) -> tuple[int, int]:
    """Return ``(num_tokens, row_stride)`` for a foldable non-empty tensor."""
    num_tokens = 1
    inner_lead = -1
    for axis in range(tensor.ndim - 1):
        size = tensor.shape[axis]
        num_tokens *= size
        if size > 1:
            inner_lead = axis
    if num_tokens <= 1:
        return num_tokens, 0
    return num_tokens, tensor.stride(inner_lead)


def _tensors_overlap(input: torch.Tensor, out: torch.Tensor) -> bool:
    """Return whether foldable ``input`` and ``out`` may overlap in memory.

    Mirrors the byte-span overlap check in ``flashinfer/jit/activation.py`` so
    ``_act_and_mul`` can snapshot overlapping inputs at runtime (including under
    ``torch.compile`` without forcing a clone on disjoint ``out`` buffers).
    """
    if input.is_contiguous() and out.is_contiguous():
        try:
            in_start = input.data_ptr()
            out_start = out.data_ptr()
        except RuntimeError:
            return True
        if in_start == 0 or out_start == 0:
            return input.numel() > 0 and out.numel() > 0
        in_nbytes = input.numel() * input.element_size()
        out_nbytes = out.numel() * out.element_size()
        if in_start + in_nbytes <= out_start or out_start + out_nbytes <= in_start:
            return False
        return in_nbytes > 0 and out_nbytes > 0 and input.device == out.device

    if input.numel() == 0 or out.numel() == 0 or input.device != out.device:
        return False
    if input.is_meta or out.is_meta:
        return True
    try:
        in_start = input.data_ptr()
        out_start = out.data_ptr()
    except RuntimeError:
        return True
    if in_start == 0 or out_start == 0:
        return True

    in_elem_bytes = input.element_size()
    out_elem_bytes = out.element_size()
    in_tokens, in_row_stride = _fold_row_layout(input)
    out_tokens, out_row_stride = _fold_row_layout(out)
    in_width_bytes = input.shape[-1] * in_elem_bytes
    out_width_bytes = out.shape[-1] * out_elem_bytes
    in_end = in_start + (in_tokens - 1) * in_row_stride * in_elem_bytes + in_width_bytes
    out_end = (
        out_start + (out_tokens - 1) * out_row_stride * out_elem_bytes + out_width_bytes
    )
    if in_end <= out_start or out_end <= in_start:
        return False
    if (
        in_tokens == out_tokens
        and in_tokens > 1
        and in_elem_bytes == out_elem_bytes
        and in_row_stride == out_row_stride
        and in_row_stride > 0
    ):
        period = in_row_stride * in_elem_bytes
        if in_width_bytes + out_width_bytes <= period:
            rem = (out_start - in_start) % period
            if rem >= in_width_bytes and period - rem >= out_width_bytes:
                return False
    return True


def _check_act_and_mul_input(input: torch.Tensor) -> None:
    # The kernel picks a vector width from d, pointer alignment, and row strides,
    # so any rank >= 1 tensor with an even last dimension (2 * hidden_size) is valid.
    if input.ndim == 0 or input.shape[-1] % 2 != 0:
        raise ValueError("The last dimension must be even (2 * hidden_size).")


def _prepare_act_and_mul_input(input: torch.Tensor) -> torch.Tensor:
    # Foldable unit-inner-stride views (1D/2D/foldable-ND row/column slices,
    # broadcast views, and unaligned offset views) run zero-copy in the kernel.
    # Materialize a contiguous copy only for inner-strided or non-foldable views;
    # overlapping `input`/`out` snapshots happen inside `_act_and_mul` at runtime.
    if (
        not input.is_contiguous()
        and input.numel() > 0
        and not _has_foldable_rows(input, min_row_stride=0)
    ):
        return input.contiguous()
    return input


def _check_shape(input: torch.Tensor, output: torch.Tensor) -> None:
    if input.ndim != output.ndim:
        raise ValueError(
            f"input and out must have matching rank, got {input.ndim} != {output.ndim}."
        )
    if input.shape[:-1] != output.shape[:-1]:
        raise ValueError(
            f"input and out leading shapes must match, got {input.shape[:-1]} != {output.shape[:-1]}."
        )
    if input.shape[-1] != 2 * output.shape[-1]:
        raise ValueError(
            f"input last dimension must equal 2 * out last dimension, got {input.shape[-1]} != {2 * output.shape[-1]}."
        )
    if (
        not output.is_contiguous()
        and output.numel() > 0
        and not _has_foldable_rows(output, min_row_stride=output.shape[-1])
    ):
        raise ValueError(
            "out must have unit innermost stride and foldable non-overlapping leading dimensions."
        )


@flashinfer_api(trace=silu_and_mul_trace)
def silu_and_mul(
    input: torch.Tensor, out: torch.Tensor = None, enable_pdl: Optional[bool] = None
) -> torch.Tensor:
    r"""Fused SiLU and Mul operation.

    ``silu(input[..., :hidden_size]) * input[..., hidden_size:]``

    Parameters
    ----------
    input: torch.Tensor
        Input tensor, shape (..., 2 * hidden_size).

    out: Optional[torch.Tensor]
        The output tensor, if specified, the kernel will update this tensor in place.

    enable_pdl: Optional[bool]
        Whether to enable `programmatic dependent launch
        <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>`_

    Returns
    -------
    output: torch.Tensor
        Output tensor, shape (..., hidden_size).

    Notes
    -----
    Foldable unit-inner-stride views run zero-copy; inner-strided or non-foldable
    inputs fall back to a contiguous copy, and overlapping ``input``/``out`` views
    snapshot ``input``. Vector load/store width is chosen from the joint alignment
    of ``hidden_size``, effective base pointers, and active row strides, so
    unaligned offsets or odd row strides degrade down to scalar (``vec_size = 1``)
    accesses across the tensor; pass 16-byte-aligned views and row strides for
    peak memory bandwidth.
    """
    if enable_pdl is None:
        enable_pdl = device_support_pdl(input.device)
    _check_act_and_mul_input(input)
    if out is not None:
        _check_shape(input, out)
    input = _prepare_act_and_mul_input(input)
    if out is None:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )
    get_act_and_mul_module("silu").silu_and_mul(
        out,
        input,
        enable_pdl,
    )
    return out


@flashinfer_api(trace=gelu_tanh_and_mul_trace)
def gelu_tanh_and_mul(
    input: torch.Tensor, out: torch.Tensor = None, enable_pdl: Optional[bool] = None
) -> torch.Tensor:
    r"""Fused GeLU Tanh and Mul operation.

    ``gelu(tanh(input[..., :hidden_size])) * input[..., hidden_size:]``

    Parameters
    ----------
    input: torch.Tensor
        Input tensor, shape (..., 2 * hidden_size).

    out: Optional[torch.Tensor]
        The output tensor, if specified, the kernel will update this tensor in place.

    enable_pdl: Optional[bool]
        Whether to enable `programmatic dependent launch
        <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>`_

    Returns
    -------
    output: torch.Tensor
        Output tensor, shape (..., hidden_size).

    Notes
    -----
    Foldable unit-inner-stride views run zero-copy; inner-strided or non-foldable
    inputs fall back to a contiguous copy, and overlapping ``input``/``out`` views
    snapshot ``input``. Vector load/store width is chosen from the joint alignment
    of ``hidden_size``, effective base pointers, and active row strides, so
    unaligned offsets or odd row strides degrade down to scalar (``vec_size = 1``)
    accesses across the tensor; pass 16-byte-aligned views and row strides for
    peak memory bandwidth.
    """
    if enable_pdl is None:
        enable_pdl = device_support_pdl(input.device)
    _check_act_and_mul_input(input)
    if out is not None:
        _check_shape(input, out)
    input = _prepare_act_and_mul_input(input)
    if out is None:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )
    get_act_and_mul_module("gelu_tanh").gelu_tanh_and_mul(out, input, enable_pdl)
    return out


@flashinfer_api(trace=gelu_and_mul_trace)
def gelu_and_mul(
    input: torch.Tensor, out: torch.Tensor = None, enable_pdl: Optional[bool] = None
) -> torch.Tensor:
    r"""Fused GeLU and Mul operation.

    ``gelu(input[..., :hidden_size]) * input[..., hidden_size:]``

    Parameters
    ----------
    input: torch.Tensor
        Input tensor, shape (..., 2 * hidden_size).

    out: Optional[torch.Tensor]
        The output tensor, if specified, the kernel will update this tensor in place.

    enable_pdl: Optional[bool]
        Whether to enable `programmatic dependent launch
        <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>`_

    Returns
    -------
    output: torch.Tensor
        Output tensor, shape (..., hidden_size).

    Notes
    -----
    Foldable unit-inner-stride views run zero-copy; inner-strided or non-foldable
    inputs fall back to a contiguous copy, and overlapping ``input``/``out`` views
    snapshot ``input``. Vector load/store width is chosen from the joint alignment
    of ``hidden_size``, effective base pointers, and active row strides, so
    unaligned offsets or odd row strides degrade down to scalar (``vec_size = 1``)
    accesses across the tensor; pass 16-byte-aligned views and row strides for
    peak memory bandwidth.
    """
    if enable_pdl is None:
        enable_pdl = device_support_pdl(input.device)
    _check_act_and_mul_input(input)
    if out is not None:
        _check_shape(input, out)
    input = _prepare_act_and_mul_input(input)
    if out is None:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )
    get_act_and_mul_module("gelu").gelu_and_mul(out, input, enable_pdl)
    return out


@flashinfer_api(trace=silu_and_mul_scaled_nvfp4_experts_quantize_trace)
def silu_and_mul_scaled_nvfp4_experts_quantize(
    a,
    mask,
    a_global_sf,
    # Appended last so existing positional construction keeps working.
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
):
    r"""Fused SiLU + mul + per-expert NVFP4 quantization with a per-row mask.

    Used by mixture-of-experts pipelines to fuse the SiLU-gated activation
    of each expert with NVFP4 quantization, applying ``mask`` to skip rows
    that do not belong to the current expert.

    Parameters
    ----------
    a : torch.Tensor
        Input tensor of shape ``[B, M, 2 * K]`` with dtype fp16/bf16: the
        gate half followed by the up half along the last dimension. The
        output covers ``K`` columns, ``silu(gate) * up``.
    mask : torch.Tensor
        Valid row count per expert, shape ``[B]``, dtype ``int32``. Only the
        first ``mask[b]`` rows of expert ``b`` are quantized; the entries of
        ``x_q`` and ``sf`` for the remaining rows are unspecified.
    a_global_sf : torch.Tensor
        Global scale factor, one per expert: shape ``[B]``, dtype ``float32``.
    nvfp4_4over6 : NVFP44Over6Config or None
        NVFP4 "4over6" scale-candidate search. Requires fp16 / bf16 input.

        - omitted (the default): read the legacy ``FLASHINFER_NVFP4_4OVER6*``
          environment variables.
        - ``None``: 4over6 off. The environment is ignored.
        - :class:`NVFP44Over6Config`: on with exactly that recipe. The
          environment is ignored.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(x_q, sf)`` where ``x_q`` has logical shape ``[M, K/2, B]``
        with dtype ``FLOAT4_E2M1X2`` (the implementation permutes the
        ``[B, M, K/2]`` physical layout so that the batch dim is last,
        matching the grouped-GEMM expectation) and ``sf`` is the 6D
        swizzled scale-factor tensor of logical shape
        ``[32, 4, padded_M // 128, 4, padded_K // 64, B]`` viewed as
        ``float8_e4m3fn``.  ``padded_M`` rounds ``M`` up to a multiple
        of 128 and ``padded_K`` rounds ``K // sf_vec_size`` up to a
        multiple of 4.  Here ``sf_vec_size`` is fixed at ``16`` (NVFP4),
        matching :func:`flashinfer.quantization.nvfp4_quantize`.
    """
    nvfp4_4over6_config = resolve_nvfp4_4over6(nvfp4_4over6)
    major, minor = get_compute_capability(a.device)
    device_arch = f"{major * 10 + minor}"
    a_fp4, a_sf = get_fp4_quantization_module(
        device_arch
    ).silu_and_mul_scaled_nvfp4_experts_quantize_sm100(
        a,
        mask,
        a_global_sf,
        nvfp4_4over6_code(nvfp4_4over6_config),
    )
    return a_fp4, a_sf
