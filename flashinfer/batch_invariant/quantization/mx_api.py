# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Torch-facing entry points of the MX quantizer, delegating to ``cudnn.ops`` and ``cudnn.quantize.batch_invariant``.

After a successful forward on a device, contiguous nonempty matrices that need no padding use the same cuDNN row API directly.

:func:`mxfp8_quantize_batch_invariant` is what :func:`flashinfer.mxfp8_quantize` runs under ``batch_invariant=True``
(``backend="auto"``): the class ``mxfp8.quant`` served by :func:`cudnn.ops.mxfp8_quantize_forward`.
:func:`mxfp4_quantize_batch_invariant` is what :func:`flashinfer.mxfp4_quantize` runs under ``batch_invariant=True``:
the class ``mxfp4.quant`` served by :func:`cudnn.ops.mxfp4_quantize_forward`. Every unsupported input raises
:class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`; nothing falls back.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch

from ..support import check_device, unsupported
from .layout import layout_name, padded_sf_cols
from .mx_schedule import BLOCK, MXQuantConfig
from .mx_spec import DEFAULT_RULE, FORMATS, MXFormat, ScaleRule

CLASS_MXFP8 = "mxfp8.quant"
CLASS_MXFP4 = "mxfp4.quant"
#: The compute capabilities the class is stated and tested for: SM100 (B200), SM103 (B300), SM107 (Rubin).
MXFP8_QUANT_ARCHS = ((10, 0), (10, 3), (10, 7))
#: The enumerated configuration space covers rows of up to this many input bytes (K <= 65536 for bf16 / f16, 32768 for fp32).
MAX_ROW_BYTES = 131072
_DTYPE_STR = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
_LAYOUT_NAMES = {
    "128x4": "128x4",
    "layout_128x4": "128x4",
    "swizzled": "128x4",
    "swizzled_128x4": "128x4",
    "8x4": "8x4",
    "layout_8x4": "8x4",
    "swizzled_8x4": "8x4",
    "linear": "linear",
    "layout_linear": "linear",
}
_sm_count_cache: dict = {}


def layout_of(layout) -> str:
    """The scale-factor layout name: ``"128x4"`` (``None`` / ``True`` / FlashInfer's ``SfLayout.layout_128x4``), ``"8x4"``
    (``SfLayout.layout_8x4``) or ``"linear"`` (``False`` / ``SfLayout.layout_linear``)."""
    if layout is None or layout is True:
        return "128x4"
    if layout is False:
        return "linear"
    if isinstance(layout, str):
        if layout in _LAYOUT_NAMES:
            return _LAYOUT_NAMES[layout]
        raise ValueError(
            f"unsupported scale-factor layout {layout!r} (128x4 / 8x4 swizzled or linear)"
        )
    name = getattr(layout, "name", None)  # flashinfer.SfLayout
    if name in _LAYOUT_NAMES:
        return _LAYOUT_NAMES[name]
    raise ValueError(
        f"unsupported scale-factor layout {layout!r} (128x4 / 8x4 swizzled or linear)"
    )


def device_sm_count(device) -> int:
    key = torch.device(device).index
    if key not in _sm_count_cache:
        _sm_count_cache[key] = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
    return _sm_count_cache[key]


@functools.cache
def _pdl_default(device) -> bool:
    from ...utils import device_support_pdl

    return device_support_pdl(device)


def _rows(t: torch.Tensor, K: int, name: str) -> torch.Tensor:
    if t.dim() == 2 and t.stride(1) == 1 and t.shape[1] == K:
        return t
    try:
        t2 = t.view(-1, K)
    except RuntimeError:
        raise ValueError(
            f"{name} of shape {tuple(t.shape)} with strides {tuple(t.stride())} cannot be viewed as "
            f"(rows, {K}) without a copy; pass a contiguous (or row-strided 2-D) tensor"
        ) from None
    if t2.stride(-1) != 1:
        raise ValueError(f"{name} must have a unit stride along the last dimension")
    return t2


@functools.cache
def _mx_api():
    from cudnn.quantize.batch_invariant import api

    return api


# A successful public forward validates the device and the provider's DSL / compiler.
# Cache only that fact. Dynamic input checks still run on every call, and the row
# functions still select the kernel, stream, scale buffers and PDL policy each time.
_checked_devices: set[tuple[str, torch.device]] = set()


def _ready_rows(x: torch.Tensor, cls: str) -> bool:
    return (
        x.dim() == 2
        and x.is_contiguous()
        and x.numel() > 0
        and (cls, x.device) in _checked_devices
    )


def _cudnn_mx_rule(rule: ScaleRule):
    if rule == DEFAULT_RULE:
        return _mx_api().DEFAULT_RULE
    from cudnn.quantize.batch_invariant import mx_spec as cudnn_mx_spec

    return cudnn_mx_spec.ScaleRule(
        norm=rule.norm,
        round=rule.round,
        inv=rule.inv,
        sat=rule.sat,
        zero=rule.zero,
    )


def _cudnn_mx_config(config: Optional[MXQuantConfig]):
    if config is None:
        return None
    from cudnn.quantize.batch_invariant.mx_schedule import (
        MXQuantConfig as CudnnMXQuantConfig,
    )

    return CudnnMXQuantConfig(
        threads_per_row=config.threads_per_row,
        rows_per_cta=config.rows_per_cta,
        elems_per_thread=config.elems_per_thread,
        blk_order=config.blk_order,
        mode=config.mode,
        tile_warps=config.tile_warps,
        tile_bpt=config.tile_bpt,
    )


def _raise_provider_unsupported(cls: str, exc: Exception):
    raise unsupported(
        cls,
        f"the installed nvidia-cudnn-frontend runtime ({exc})",
        "nvidia-cudnn-frontend>=1.36.0 with batch-invariant quantizer support and a compatible CuTe DSL compiler",
    ) from exc


def mx_quantize(
    x: torch.Tensor,
    fmt: MXFormat,
    swizzled="128x4",
    *,
    rule: ScaleRule = DEFAULT_RULE,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    config: Optional[MXQuantConfig] = None,
    enable_pdl: bool = False,
    sm_count: Optional[int] = None,
    valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` (bf16 / f16 / fp32, last dim ``K`` a multiple of 32) to the MX format ``fmt`` via cuDNN."""
    if x.dtype not in _DTYPE_STR:
        raise ValueError(f"input dtype {x.dtype} not supported (bf16 / f16 / fp32)")
    swizzled = layout_name(swizzled)
    cls = CLASS_MXFP8 if fmt.name == "mxfp8" else CLASS_MXFP4
    try:
        api = _mx_api()
        codes, sf = api.mx_quantize(
            x,
            api.FORMATS[fmt.name],
            swizzled,
            rule=_cudnn_mx_rule(rule),
            out=out,
            config=_cudnn_mx_config(config),
            enable_pdl=enable_pdl,
            sm_count=sm_count,
            valid=valid,
        )
    except (ImportError, NotImplementedError) as exc:
        _raise_provider_unsupported(cls, exc)
    return codes, sf


def mxfp8_quantize_batch_invariant(
    input: torch.Tensor,
    sf_swizzle_layout=None,
    alignment: int = 32,
    enable_pdl: Optional[bool] = None,
    *,
    config: Optional[MXQuantConfig] = None,
    sm_count: Optional[int] = None,
    valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``flashinfer.mxfp8_quantize(input, ..., backend="auto", batch_invariant=True)``: delegates to
    :func:`cudnn.ops.mxfp8_quantize_forward`."""
    check_device(input.device, CLASS_MXFP8, MXFP8_QUANT_ARCHS)
    if input.dtype not in _DTYPE_STR:
        raise unsupported(
            CLASS_MXFP8, f"input dtype {input.dtype}", "bf16, f16 or fp32 inputs"
        )
    if input.dim() < 1:
        raise unsupported(
            CLASS_MXFP8, f"a {input.dim()}-D input", "inputs of shape (..., K)"
        )
    K = int(input.shape[-1])
    if K <= 0 or K % BLOCK:
        raise unsupported(CLASS_MXFP8, f"K = {K}", f"K a positive multiple of {BLOCK}")
    if alignment <= 0 or alignment % BLOCK:
        raise unsupported(
            CLASS_MXFP8, f"alignment = {alignment}", f"a positive multiple of {BLOCK}"
        )
    padded_k = -(-K // alignment) * alignment
    if padded_k * input.element_size() > MAX_ROW_BYTES:
        raise unsupported(
            CLASS_MXFP8,
            f"K = {K} (padded to {padded_k}) for {input.dtype}",
            f"rows of at most {MAX_ROW_BYTES} bytes (padded K <= {MAX_ROW_BYTES // input.element_size()})",
        )
    try:
        layout = layout_of(sf_swizzle_layout)
    except ValueError:
        raise unsupported(
            CLASS_MXFP8,
            f"the scale-factor layout {sf_swizzle_layout!r}",
            "SfLayout.layout_128x4, SfLayout.layout_8x4 or SfLayout.layout_linear",
        ) from None
    try:
        cfg = _cudnn_mx_config(config)
        if padded_k == K and _ready_rows(input, CLASS_MXFP8):
            api = _mx_api()
            codes, sf = api.mx_quantize(
                input,
                api.MXFP8,
                layout,
                config=cfg,
                sm_count=sm_count,
                enable_pdl=_pdl_default(input.device)
                if enable_pdl is None
                else enable_pdl,
                valid=valid,
            )
            return codes.view(torch.float8_e4m3fn), sf
        import cudnn

        out = cudnn.ops.mxfp8_quantize_forward(
            input,
            layout,
            enable_pdl,
            alignment,
            config=cfg,
            sm_count=sm_count,
            valid=valid,
        )
        _checked_devices.add((CLASS_MXFP8, input.device))
    except (ImportError, NotImplementedError) as exc:
        _raise_provider_unsupported(CLASS_MXFP8, exc)
    return out["x_q"], out["sf"]


def mxfp4_quantize_batch_invariant(
    a: torch.Tensor,
    sfLayout=None,
    enable_pdl: Optional[bool] = None,
    *,
    config: Optional[MXQuantConfig] = None,
    sm_count: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``flashinfer.mxfp4_quantize(a, ..., backend="auto", batch_invariant=True)``: delegates to
    :func:`cudnn.ops.mxfp4_quantize_forward`."""
    check_device(a.device, CLASS_MXFP4, MXFP8_QUANT_ARCHS)
    if a.dtype not in _DTYPE_STR:
        raise unsupported(
            CLASS_MXFP4, f"input dtype {a.dtype}", "bf16, f16 or fp32 inputs"
        )
    if a.dim() < 1:
        raise unsupported(
            CLASS_MXFP4, f"a {a.dim()}-D input", "inputs of shape (..., K)"
        )
    K = int(a.shape[-1])
    if K <= 0 or K % BLOCK:
        raise unsupported(CLASS_MXFP4, f"K = {K}", f"K a positive multiple of {BLOCK}")
    if K * a.element_size() > MAX_ROW_BYTES:
        raise unsupported(
            CLASS_MXFP4,
            f"K = {K} for {a.dtype}",
            f"rows of at most {MAX_ROW_BYTES} bytes (K <= {MAX_ROW_BYTES // a.element_size()})",
        )
    try:
        layout = layout_of(sfLayout)
    except ValueError:
        raise unsupported(
            CLASS_MXFP4,
            f"the scale-factor layout {sfLayout!r}",
            "SfLayout.layout_128x4, SfLayout.layout_8x4 or SfLayout.layout_linear",
        ) from None
    try:
        cfg = _cudnn_mx_config(config)
        if _ready_rows(a, CLASS_MXFP4):
            api = _mx_api()
            codes, sf = api.mx_quantize(
                a,
                api.MXFP4,
                layout,
                config=cfg,
                sm_count=sm_count,
                enable_pdl=_pdl_default(a.device) if enable_pdl is None else enable_pdl,
            )
            return codes, sf.view(-1, padded_sf_cols(K, BLOCK, layout))
        import cudnn

        out = cudnn.ops.mxfp4_quantize_forward(
            a,
            layout,
            enable_pdl,
            config=cfg,
            sm_count=sm_count,
        )
        _checked_devices.add((CLASS_MXFP4, a.device))
    except (ImportError, NotImplementedError) as exc:
        _raise_provider_unsupported(CLASS_MXFP4, exc)
    return out["fp4"], out["sf"]


def format_of(name: str) -> MXFormat:
    return FORMATS[name]
