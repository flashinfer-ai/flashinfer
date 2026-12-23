# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Torch-facing entry points of the NVFP4 quantizer, delegating to ``cudnn.ops.nvfp4_quantize_forward`` and
``cudnn.quantize.batch_invariant.nvfp4_api.nvfp4_quantize_rows``.

:func:`nvfp4_quantize_batch_invariant` is what :func:`flashinfer.nvfp4_quantize` runs under ``batch_invariant=True``
(``backend="auto"``): the per-tensor class ``nvfp4.quant``, the per-token class ``nvfp4.quant.pertoken``, or the
explicit 4over6 classes ``nvfp4.quant.4over6.<mae|mse>`` / ``nvfp4.quant.4over6.<mae|mse>.pertoken.e4m3max<448|256>``,
served by :func:`cudnn.ops.nvfp4_quantize_forward`. ``do_shuffle`` applies FlashInfer's host-side row shuffles to the
linear-layout bytes. Every unsupported input raises :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`;
nothing falls back.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from ..support import check_device, unsupported
from .classes import err_mode_name
from .mx_api import (
    CLASS_MXFP4,
    MAX_ROW_BYTES,
    _cudnn_supports_param,
    _pdl_default,
    _raise_provider_unsupported,
    layout_of,
    mxfp4_quantize_batch_invariant,
)
from .nvfp4_schedule import BLOCK, QuantConfig
from .nvfp4_spec import Recipe, Variant

CLASS_NVFP4 = "nvfp4.quant"
#: The compute capabilities the class is stated and tested for: SM100 (B200), SM103 (B300), SM107 (Rubin).
NVFP4_QUANT_ARCHS = ((10, 0), (10, 3), (10, 7))
_DTYPE_STR = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
_SHUFFLE_TILE_M = 128
_SHUFFLE_ROWS = 32


def recipe_of(nvfp4_4over6, cls: str) -> Optional[Recipe]:
    """The 4over6 recipe of a call: ``None`` (the plain classes), a :class:`nvfp4_spec.Recipe`, or FlashInfer's resolved
    ``NVFP44Over6Config`` by its fields (``err_mode`` an enum member or a string, ``e4m3_max``, ``err_use_fast_math``)."""
    if nvfp4_4over6 is None:
        return None
    if isinstance(nvfp4_4over6, Recipe):
        return nvfp4_4over6
    missing = [
        f
        for f in ("err_mode", "e4m3_max", "err_use_fast_math")
        if not hasattr(nvfp4_4over6, f)
    ]
    if missing:
        raise unsupported(
            cls,
            f"the 4over6 recipe object {nvfp4_4over6!r} (no {', '.join(missing)})",
            "a Recipe or NVFP44Over6Config (err_mode, e4m3_max, err_use_fast_math)",
        )
    if nvfp4_4over6.err_use_fast_math:
        raise unsupported(
            cls,
            "the 4over6 recipe with err_use_fast_math=True",
            "err_use_fast_math=False: the exact error evaluation (fp16 candidate decoding is approximate arithmetic)",
        )
    mode = err_mode_name(nvfp4_4over6.err_mode)
    e4m3_max = nvfp4_4over6.e4m3_max
    if (
        isinstance(e4m3_max, bool)
        or mode not in ("mae", "mse")
        or e4m3_max not in (448, 256)
    ):
        raise unsupported(
            cls,
            f"the 4over6 recipe {nvfp4_4over6!r}",
            "err_mode MAE / MSE with e4m3_max 448 / 256",
        )
    return Recipe(mode, e4m3_max)


def _check_per_token_scale_pairing(a_global_sf, recipe: Recipe) -> None:
    from ...quantization.nvfp4_quantization_utils import NVFP4_PER_TOKEN_SCALE_RTOL

    if isinstance(a_global_sf, torch.Tensor):
        if a_global_sf.is_cuda or a_global_sf.numel() != 1:
            return
    value = float(a_global_sf)
    expected = 1.0 / (6.0 * recipe.e4m3_max)
    if not abs(value - expected) <= NVFP4_PER_TOKEN_SCALE_RTOL * expected:
        raise ValueError(
            f"a_global_sf={value!r} does not match the requested NVFP4 4over6 recipe (e4m3_max={recipe.e4m3_max}), which "
            f"implies a_global_sf={expected!r} (1 / (6 e4m3_max)). Build the scale from the same recipe: "
            "flashinfer.make_nvfp4_global_scale(a, per_token_activation=True, nvfp4_4over6_config=<the same value>)."
        )


def _cudnn_nvfp4_config(config: Optional[QuantConfig]):
    if config is None:
        return None
    from cudnn.quantize.batch_invariant.nvfp4_schedule import (
        QuantConfig as CudnnQuantConfig,
    )

    return CudnnQuantConfig(
        threads_per_row=config.threads_per_row,
        rows_per_cta=config.rows_per_cta,
        elems_per_thread=config.elems_per_thread,
        blk_order=config.blk_order,
        stage=config.stage,
        mode=config.mode,
        tile_warps=config.tile_warps,
        tile_bpt=config.tile_bpt,
    )


def _cudnn_nvfp4_recipe(recipe: Optional[Recipe]):
    if recipe is None:
        return None
    from cudnn.quantize.batch_invariant.nvfp4_spec import Recipe as CudnnRecipe

    return CudnnRecipe(recipe.err_mode, recipe.e4m3_max)


def nvfp4_quantize_rows(
    a: torch.Tensor,
    a_global_sf: Union[float, torch.Tensor],
    layout="128x4",
    *,
    per_token: bool = False,
    out: Optional[Tuple[torch.Tensor, ...]] = None,
    config: Optional[QuantConfig] = None,
    enable_pdl: bool = False,
    sm_count: Optional[int] = None,
    recipe: Optional[Recipe] = None,
):
    """Quantize ``a`` (bf16 / f16 / fp32, last dim ``K`` a multiple of 16) to NVFP4 via cuDNN."""
    cls = (
        Variant(per_token, recipe).class_name
        if recipe is not None
        else (CLASS_NVFP4 + (".pertoken" if per_token else ""))
    )
    try:
        from cudnn.quantize.batch_invariant.nvfp4_api import (
            nvfp4_quantize_rows as cudnn_nvfp4_quantize_rows,
        )
    except (ImportError, NotImplementedError) as exc:
        _raise_provider_unsupported(cls, exc)

    kwargs = dict(
        per_token=per_token,
        out=out,
        config=_cudnn_nvfp4_config(config),
        enable_pdl=enable_pdl,
        sm_count=sm_count,
    )
    if recipe is not None:
        if not _cudnn_supports_param(cudnn_nvfp4_quantize_rows, "recipe"):
            raise unsupported(
                cls,
                "an NVFP4 4over6 recipe on the installed nvidia-cudnn-frontend build",
                "nvidia-cudnn-frontend>=1.36.0 with NVFP4 4over6 support",
            )
        kwargs["recipe"] = _cudnn_nvfp4_recipe(recipe)
    elif _cudnn_supports_param(cudnn_nvfp4_quantize_rows, "recipe"):
        kwargs["recipe"] = None

    try:
        fp4, sf, pts = cudnn_nvfp4_quantize_rows(
            a,
            a_global_sf,
            layout,
            **kwargs,
        )
    except (ImportError, NotImplementedError) as exc:
        _raise_provider_unsupported(cls, exc)
    if per_token:
        return fp4, sf, pts
    return fp4, sf


def nvfp4_quantize_batch_invariant(
    a: torch.Tensor,
    a_global_sf: Union[float, torch.Tensor],
    sfLayout=None,
    do_shuffle: bool = False,
    sf_vec_size: int = 16,
    enable_pdl: Optional[bool] = None,
    per_token_activation: bool = False,
    expanded_idx_to_permuted_idx: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    nvfp4_4over6=None,
    *,
    config: Optional[QuantConfig] = None,
    sm_count: Optional[int] = None,
    nvfp4_4over6_is_explicit: bool = True,
):
    """``flashinfer.nvfp4_quantize(a, a_global_sf, ..., backend="auto", batch_invariant=True)``: delegates to
    :func:`cudnn.ops.nvfp4_quantize_forward`."""
    cls = CLASS_NVFP4 + (".pertoken" if per_token_activation else "")
    check_device(a.device, cls, NVFP4_QUANT_ARCHS)
    if nvfp4_4over6 is not None and not nvfp4_4over6_is_explicit:
        raise unsupported(
            cls,
            "an NVFP4 4over6 recipe enabled only through the FLASHINFER_NVFP4_4OVER6 environment",
            "an explicit nvfp4_4over6=NVFP44Over6Config(...) for a 4over6 class, or nvfp4_4over6=None for this one: the "
            "class is selected by the call's arguments, never by the environment",
        )
    recipe = recipe_of(nvfp4_4over6, cls)
    if recipe is not None:
        cls = Variant(per_token_activation, recipe).class_name
    if a.dtype not in _DTYPE_STR:
        raise unsupported(cls, f"input dtype {a.dtype}", "bf16, f16 or fp32 inputs")
    if a.dim() < 1:
        raise unsupported(cls, f"a {a.dim()}-D input", "inputs of shape (..., K)")
    K = int(a.shape[-1])
    if K <= 0 or K % BLOCK:
        raise unsupported(cls, f"K = {K}", f"K a positive multiple of {BLOCK}")
    if K * a.element_size() > MAX_ROW_BYTES:
        raise unsupported(
            cls,
            f"K = {K} for {a.dtype}",
            f"rows of at most {MAX_ROW_BYTES} bytes (K <= {MAX_ROW_BYTES // a.element_size()})",
        )
    if sf_vec_size != BLOCK:
        raise unsupported(
            cls,
            f"sf_vec_size = {sf_vec_size}",
            f"sf_vec_size = {BLOCK} (one e4m3 scale per {BLOCK} elements)",
        )
    if expanded_idx_to_permuted_idx is not None:
        raise unsupported(
            cls,
            "expanded_idx_to_permuted_idx",
            "no row map (the scales are stored at the input's rows)",
        )
    if out_scale is not None:
        raise unsupported(
            cls,
            "out_scale",
            "the per-token scale as the class returns it (fold out_scale in the caller)",
        )
    if isinstance(a_global_sf, torch.Tensor):
        if a_global_sf.numel() != 1:
            raise unsupported(
                cls,
                f"a global scale of {a_global_sf.numel()} elements",
                "one scalar global scale",
            )
    else:
        try:
            float(a_global_sf)
        except (TypeError, ValueError):
            raise unsupported(
                cls,
                f"a global scale of type {type(a_global_sf).__name__}",
                "a float or a 1-element tensor",
            ) from None
    if recipe is not None and per_token_activation:
        _check_per_token_scale_pairing(a_global_sf, recipe)
    try:
        layout = layout_of(sfLayout)
    except ValueError:
        raise unsupported(
            cls,
            f"the scale-factor layout {sfLayout!r}",
            "SfLayout.layout_128x4, SfLayout.layout_8x4 or SfLayout.layout_linear",
        ) from None
    if do_shuffle and layout != "128x4":
        raise unsupported(
            cls,
            f"do_shuffle with the {layout} layout",
            "do_shuffle with SfLayout.layout_128x4 (as FlashInfer's backends)",
        )
    store_layout = "linear" if do_shuffle else layout
    M = a.numel() // K
    if do_shuffle and M % _SHUFFLE_ROWS:
        raise unsupported(
            cls,
            f"do_shuffle with {M} rows",
            f"do_shuffle with a multiple of {_SHUFFLE_ROWS} rows (FlashInfer's shuffled layout permutes rows in blocks of "
            f"{_SHUFFLE_ROWS}; its backends assert the same)",
        )
    try:
        import cudnn

        fwd = cudnn.ops.nvfp4_quantize_forward
    except (ImportError, NotImplementedError) as exc:
        _raise_provider_unsupported(cls, exc)

    kwargs = dict(
        enable_pdl=enable_pdl,
        per_token=per_token_activation,
        config=_cudnn_nvfp4_config(config),
        sm_count=sm_count,
    )
    if recipe is not None:
        if not _cudnn_supports_param(fwd, "nvfp4_4over6"):
            raise unsupported(
                cls,
                "an NVFP4 4over6 recipe on the installed nvidia-cudnn-frontend build",
                "nvidia-cudnn-frontend>=1.36.0 with NVFP4 4over6 support",
            )
        kwargs["nvfp4_4over6"] = _cudnn_nvfp4_recipe(recipe)
    elif _cudnn_supports_param(fwd, "nvfp4_4over6"):
        kwargs["nvfp4_4over6"] = None

    try:
        out = fwd(
            a,
            a_global_sf,
            store_layout,
            **kwargs,
        )
    except (ImportError, NotImplementedError) as exc:
        _raise_provider_unsupported(cls, exc)
    fp4, sf = out["fp4"], out["sf"]
    if do_shuffle and M > 0:
        from ...quantization.fp4_quantization import (
            get_shuffle_matrix_a_row_indices,
            shuffle_matrix_a,
            shuffle_matrix_sf_a,
        )

        lead = a.shape[:-1]
        fp4_2d = fp4.view(M, K // 2)
        if per_token_activation:
            row_indices = get_shuffle_matrix_a_row_indices(fp4_2d, _SHUFFLE_TILE_M).to(
                fp4.device
            )
            fp4_2d = fp4_2d[row_indices]
            pts = out["per_token_scale"][row_indices]
        else:
            fp4_2d = shuffle_matrix_a(fp4_2d, _SHUFFLE_TILE_M)
        fp4 = fp4_2d.view(*lead, K // 2)
        sf = shuffle_matrix_sf_a(sf, _SHUFFLE_TILE_M).reshape(sf.shape)
        if per_token_activation:
            return fp4, sf, pts
        return fp4, sf
    if per_token_activation:
        return fp4, sf, out["per_token_scale"]
    return fp4, sf


def fp4_quantize_batch_invariant(
    input: torch.Tensor,
    global_scale: Optional[torch.Tensor],
    sf_vec_size: int,
    sf_use_ue8m0: bool,
    is_sf_swizzled_layout: bool,
    is_sf_8x4_layout: bool,
    is_global_scale_inversed: bool,
    enable_pdl: Optional[bool],
    nvfp4_4over6_config,
    nvfp4_4over6_is_explicit: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``flashinfer.fp4_quantize(..., backend="auto", batch_invariant=True)``, delegating to ``cudnn.ops``."""
    is_nvfp4 = sf_vec_size == BLOCK and not sf_use_ue8m0
    is_mxfp4 = sf_vec_size == 2 * BLOCK and sf_use_ue8m0
    if not (is_nvfp4 or is_mxfp4):
        raise unsupported(
            f"{CLASS_NVFP4} / {CLASS_MXFP4}",
            f"sf_vec_size = {sf_vec_size} with sf_use_ue8m0 = {sf_use_ue8m0}",
            "sf_vec_size = 16 with e4m3 scales (the NVFP4 class) or sf_vec_size = 32 with UE8M0 scales (the MXFP4 class)",
        )
    cls = CLASS_NVFP4 if is_nvfp4 else CLASS_MXFP4
    if nvfp4_4over6_config is not None and is_mxfp4:
        raise unsupported(
            cls,
            "a 4over6 recipe with MXFP4 (UE8M0 scales)",
            "the 4over6 recipes with the NVFP4 class (e4m3 block scales, sf_vec_size = 16)",
        )
    if is_sf_swizzled_layout:
        layout = "8x4" if is_sf_8x4_layout else "128x4"
    else:
        layout = "linear"
    if enable_pdl is None:
        enable_pdl = _pdl_default(input.device)
    column_major = input.dim() >= 2 and input.stride(-2) == 1 and input.stride(-1) != 1
    x = input.transpose(-2, -1) if column_major else input
    if is_mxfp4:
        codes, sf = mxfp4_quantize_batch_invariant(x, layout, bool(enable_pdl))
    else:
        if global_scale is None:
            gs: Union[float, torch.Tensor] = 1.0
        elif is_global_scale_inversed:
            gs = 1.0 / global_scale.to(device=x.device, dtype=torch.float32)
        else:
            gs = global_scale
        codes, sf = nvfp4_quantize_batch_invariant(
            x,
            gs,
            layout,
            enable_pdl=bool(enable_pdl),
            nvfp4_4over6=nvfp4_4over6_config,
            nvfp4_4over6_is_explicit=nvfp4_4over6_is_explicit,
        )
    K = int(x.shape[-1])
    cols = (
        -(-(K // sf_vec_size) // 4) * 4 if is_sf_swizzled_layout else K // sf_vec_size
    )
    sf = sf.reshape(-1, cols)
    if column_major:
        codes, sf = codes.transpose(-2, -1), sf.transpose(-2, -1)
    return codes, sf
