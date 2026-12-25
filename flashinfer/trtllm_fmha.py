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

from typing import Literal, Optional, Tuple, Union

import torch

from .api_logging import flashinfer_api
from .utils import get_compute_capability, get_device_sm_count

_TRTLLM_FMHA_SUPPORTED_CCS = ((10, 0), (10, 3), (10, 7))

_DTYPE_TO_TRTLLM_NAME = {
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.int8: "int8",
    torch.uint8: "e2m1",
}

_STR_DTYPE_TO_TRTLLM_NAME = {
    "fp32": "fp32",
    "float32": "fp32",
    "fp16": "fp16",
    "float16": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "e4m3": "e4m3",
    "fp8": "e4m3",
    "fp8_e4m3": "e4m3",
    "float8_e4m3fn": "e4m3",
    "e5m2": "e5m2",
    "fp8_e5m2": "e5m2",
    "float8_e5m2": "e5m2",
    "int8": "int8",
    "nvfp4": "e2m1",
    "fp4": "e2m1",
    "e2m1": "e2m1",
}

_QKV_LAYOUT_SEPARATE = 0
_QKV_LAYOUT_PAGED = 2

_MASK_DENSE = 0
_MASK_CAUSAL = 1
_MASK_SLIDING_OR_CHUNKED_CAUSAL = 2
_MASK_VARIABLE_WINDOW = 5

_TRANSFORM_MODE_FULL = 0
_TRANSFORM_MODE_K_ONLY = 1
_TRANSFORM_MODE_SEPARATE_KV = 2


def _normalize_trtllm_dtype(dtype: Union[torch.dtype, str], name: str) -> Optional[str]:
    if isinstance(dtype, torch.dtype):
        return _DTYPE_TO_TRTLLM_NAME.get(dtype)
    if isinstance(dtype, str):
        return _STR_DTYPE_TO_TRTLLM_NAME.get(dtype.strip().lower())
    raise TypeError(
        f"{name} must be a torch.dtype or dtype string, got {type(dtype).__name__}"
    )


def _get_trtllm_gen_fmha_module():
    from .decode import get_trtllm_gen_fmha_module

    return get_trtllm_gen_fmha_module()


def _resolve_device(
    device: Optional[Union[torch.device, str, int]],
) -> Tuple[Optional[torch.device], Optional[str]]:
    if device is None:
        if not torch.cuda.is_available():
            return None, "CUDA is not available"
        return torch.device("cuda", torch.cuda.current_device()), None
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"device index must be non-negative, got {device}")
        dev = torch.device("cuda", device)
    else:
        dev = torch.device(device)
    if dev.type != "cuda":
        return None, f"trtllm-gen FMHA requires a CUDA device, got {dev}"
    if not torch.cuda.is_available():
        return None, "CUDA is not available"
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev, None


@flashinfer_api
def is_trtllm_fmha_supported(
    phase: Literal["decode", "context"],
    q_dtype: Union[torch.dtype, str],
    kv_dtype: Union[torch.dtype, str],
    head_dim_qk: int,
    head_dim_v: Optional[int] = None,
    *,
    out_dtype: Optional[Union[torch.dtype, str]] = None,
    layout: Literal["paged", "ragged", "HND", "NHD"] = "paged",
    page_size: int = 16,
    num_qo_heads: int = 16,
    num_kv_heads: int = 1,
    causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    has_variable_window: bool = False,
    q_len_per_req: int = 1,
    max_kv_len: Optional[int] = None,
    batch_size: int = 1,
    sparse_top_k: int = 0,
    dynamic_sparse_top_k: bool = False,
    uses_shared_paged_kv_idx: bool = True,
    skip_softmax: bool = False,
    bf16q_fp8kv_transform_mode: Optional[Literal["k_only", "separate_kv"]] = None,
    use_fp16_softmax: bool = False,
    uses_spcompress: bool = False,
    device: Optional[Union[torch.device, str, int]] = None,
    return_info: bool = False,
) -> Union[bool, Tuple[bool, str]]:
    """Query whether a shipped ``trtllm-gen`` FMHA kernel exists for a configuration.

    Performs a metadata-only check backed by the launcher's
    ``TllmGenFmhaRunner::isSupportedWithInfo`` registry lookup without
    allocating GPU tensors, downloading cubins, or launching kernels. On
    non-SM100/SM103/SM107 devices (or when CUDA is unavailable), returns
    ``False`` immediately without building or loading the ``fmha_gen`` module.

    This checks the launcher's initial kernel selection for the supplied
    parameters (runtime reselections inside ``run()`` are not simulated).
    Because GQA/MLA tile selection and head-divisibility checks depend on the
    head ratio, query length, batch size, and KV length, serving frameworks
    should pass their deployment's actual ``num_qo_heads``, ``num_kv_heads``,
    ``q_len_per_req``, and representative ``batch_size`` / ``max_kv_len``
    values rather than relying on the defaults.

    Parameters
    ----------
    phase : Literal["decode", "context"]
        Attention phase to probe: ``"decode"`` (corresponding to
        :func:`flashinfer.decode.trtllm_batch_decode_with_kv_cache` /
        :func:`flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla`) or
        ``"context"`` (corresponding to
        :func:`flashinfer.prefill.trtllm_batch_context_with_kv_cache` /
        :func:`flashinfer.prefill.trtllm_ragged_attention_deepseek`).
    q_dtype : Union[torch.dtype, str]
        Query data type (e.g. ``torch.bfloat16``, ``torch.float16``,
        ``torch.float8_e4m3fn``, or string aliases such as ``"bf16"``,
        ``"fp16"``, ``"e4m3"``).
    kv_dtype : Union[torch.dtype, str]
        Key/value cache data type. Pass ``torch.uint8`` or ``"nvfp4"`` for
        NVFP4 KV cache.
    head_dim_qk : int
        Query/key head dimension (e.g. 64, 80, 128, 256, 512, or 576 for MLA).
    head_dim_v : Optional[int] = None
        Value head dimension. Defaults to ``head_dim_qk``.
    out_dtype : Optional[Union[torch.dtype, str]] = None
        Output data type. Defaults to ``q_dtype``. Pass ``"nvfp4"`` for NVFP4
        output.
    layout : Literal["paged", "ragged", "HND", "NHD"] = "paged"
        KV cache layout. ``"paged"``, ``"HND"``, and ``"NHD"`` probe the paged
        KV kernels (``QkvLayout::PagedKv``); ``"ragged"`` probes separate
        ragged Q/K/V kernels (``QkvLayout::SeparateQkv``, context phase only).
    page_size : int = 16
        Number of tokens per KV page when ``layout`` is paged. Ignored for
        ``layout="ragged"``.
    num_qo_heads : int = 16
        Number of query heads (used for GQA/MLA tile and divisibility checks).
    num_kv_heads : int = 1
        Number of KV heads. Must divide ``num_qo_heads``.
    causal : bool = True
        Whether attention is causal (context phase; decode kernels always use
        causal or sliding-window masking unless MLA/token-sparse).
    window_left : int = -1
        Left sliding-window bound (``-1`` means unbounded).
    window_right : int = -1
        Right sliding-window bound (``-1`` means unbounded; causal attention
        with ``window_left >= 0`` treats ``window_right=-1`` as ``0``).
    has_variable_window : bool = False
        Whether per-token variable windows are supplied (context phase only).
    q_len_per_req : int = 1
        Query tokens per request (e.g. speculative-decoding / MTP depth).
    max_kv_len : Optional[int] = None
        Optional representative maximum KV sequence length. When ``None``, a
        representative length large enough for any requested sliding window to
        bind is used.
    batch_size : int = 1
        Representative batch size for tile selection.
    sparse_top_k : int = 0
        Static or dynamic token-sparse Top-K count (``0`` disables sparsity).
    dynamic_sparse_top_k : bool = False
        Whether per-token top-k lengths are used (dynamic token-sparse MLA).
    uses_shared_paged_kv_idx : bool = True
        Whether K and V share a single page table (``True``) or use separate
        K/V indices (``False``, required by token-sparse MQA).
    skip_softmax : bool = False
        Whether skip-softmax sparsity is enabled.
    bf16q_fp8kv_transform_mode : Optional[Literal["k_only", "separate_kv"]] = None
        Transform mode for BF16 query + FP8 E4M3 KV decode. ``None`` matches
        :func:`flashinfer.decode.trtllm_batch_decode_with_kv_cache` by
        selecting ``"separate_kv"`` for BF16 Q / FP8 KV / BF16 O decode and
        full mode otherwise.
    use_fp16_softmax : bool = False
        Whether the SM107 FP16 softmax accumulator cubin variant is requested.
    uses_spcompress : bool = False
        Whether the SM107 sparse-compression cubin variant is requested.
    device : Optional[Union[torch.device, str, int]] = None
        CUDA device to probe. Defaults to the current CUDA device.
    return_info : bool = False
        When ``True``, return ``(supported, info)`` where ``info`` describes
        either the matched kernel traits or why no kernel is available.

    Returns
    -------
    supported : bool
        ``True`` if a matching ``trtllm-gen`` kernel is available for the
        requested configuration on ``device``, ``False`` otherwise.
    info : str, optional
        Diagnostic kernel traits or rejection reason, returned only when
        ``return_info=True``.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> flashinfer.is_trtllm_fmha_supported(
    ...     "decode",
    ...     torch.bfloat16,
    ...     torch.bfloat16,
    ...     head_dim_qk=96,
    ...     page_size=16,
    ...     num_qo_heads=32,
    ...     num_kv_heads=8,
    ... )
    False
    """

    def _result(supported: bool, info: str) -> Union[bool, Tuple[bool, str]]:
        return (supported, info) if return_info else supported

    if phase not in ("decode", "context"):
        raise ValueError(f"phase must be 'decode' or 'context', got {phase!r}")

    if layout in ("paged", "HND", "NHD"):
        qkv_layout = _QKV_LAYOUT_PAGED
    elif layout == "ragged":
        qkv_layout = _QKV_LAYOUT_SEPARATE
    else:
        raise ValueError(
            f"layout must be 'paged', 'ragged', 'HND', or 'NHD', got {layout!r}"
        )

    if isinstance(window_left, bool) or not isinstance(window_left, int):
        raise TypeError("window_left must be an integer")
    if isinstance(window_right, bool) or not isinstance(window_right, int):
        raise TypeError("window_right must be an integer")
    if window_left < -1 or window_right < -1:
        raise ValueError("window_left and window_right must be at least -1")

    if bf16q_fp8kv_transform_mode is not None and bf16q_fp8kv_transform_mode not in (
        "k_only",
        "separate_kv",
    ):
        raise ValueError(
            "bf16q_fp8kv_transform_mode must be None, 'k_only', or 'separate_kv', "
            f"got {bf16q_fp8kv_transform_mode!r}"
        )

    resolved_head_dim_v = head_dim_qk if head_dim_v is None else head_dim_v
    resolved_out_dtype = q_dtype if out_dtype is None else out_dtype

    q_name = _normalize_trtllm_dtype(q_dtype, "q_dtype")
    kv_name = _normalize_trtllm_dtype(kv_dtype, "kv_dtype")
    o_name = _normalize_trtllm_dtype(resolved_out_dtype, "out_dtype")

    if q_name is None:
        return _result(False, f"Unsupported q_dtype: {q_dtype!r}")
    if kv_name is None:
        return _result(False, f"Unsupported kv_dtype: {kv_dtype!r}")
    if o_name is None:
        return _result(False, f"Unsupported out_dtype: {resolved_out_dtype!r}")

    if phase == "decode" and qkv_layout != _QKV_LAYOUT_PAGED:
        return _result(False, "trtllm-gen decode requires paged KV layout")

    if head_dim_qk <= 0 or resolved_head_dim_v <= 0:
        return _result(
            False,
            f"head dimensions must be positive, got head_dim_qk={head_dim_qk}, "
            f"head_dim_v={resolved_head_dim_v}",
        )
    if num_qo_heads <= 0 or num_kv_heads <= 0 or num_qo_heads % num_kv_heads != 0:
        return _result(
            False,
            f"num_qo_heads ({num_qo_heads}) must be a positive multiple of "
            f"num_kv_heads ({num_kv_heads})",
        )
    if q_len_per_req <= 0 or batch_size <= 0:
        return _result(
            False,
            f"q_len_per_req ({q_len_per_req}) and batch_size ({batch_size}) "
            "must be positive",
        )
    if sparse_top_k < 0:
        return _result(False, f"sparse_top_k must be non-negative, got {sparse_top_k}")
    if qkv_layout == _QKV_LAYOUT_PAGED and page_size <= 0:
        return _result(
            False, f"page_size must be positive for paged layout, got {page_size}"
        )

    if o_name == "e2m1" and q_name != "e4m3":
        return _result(
            False, "nvfp4 output requires float8_e4m3fn query for trtllm-gen FMHA"
        )
    if o_name != "e2m1" and o_name not in (q_name, "fp16", "bf16"):
        return _result(
            False,
            f"Unsupported out_dtype {resolved_out_dtype!r} for q_dtype {q_dtype!r}",
        )

    if has_variable_window:
        if phase != "context" or qkv_layout != _QKV_LAYOUT_PAGED:
            return _result(
                False,
                "variable windows are only supported for paged context attention",
            )
        if window_left != -1 or window_right != -1:
            return _result(
                False,
                "variable windows cannot be combined with fixed window bounds",
            )
        effective_window_right = -1
    elif phase == "decode":
        if window_right not in (-1, 0):
            return _result(
                False, "decode attention requires window_right to be -1 or 0"
            )
        effective_window_right = 0 if window_left >= 0 else -1
    elif causal:
        if window_right not in (-1, 0):
            return _result(
                False, "causal attention requires window_right to be -1 or 0"
            )
        effective_window_right = 0 if window_left >= 0 else -1
    else:
        if window_left == -1 and window_right >= 0:
            return _result(False, "right-only non-causal windows are unsupported")
        if window_left >= 0 and window_right == -1:
            return _result(
                False,
                "non-causal fixed-window attention requires window_right >= 0",
            )
        effective_window_right = window_right

    if max_kv_len is not None:
        if max_kv_len <= 0:
            return _result(False, f"max_kv_len must be positive, got {max_kv_len}")
        effective_max_kv_len = max_kv_len
    else:
        window_bound = max(window_left, effective_window_right)
        min_kv = max(window_bound + 2, 1024) if window_bound >= 0 else 1024
        effective_max_kv_len = max(
            min_kv,
            page_size * 16 if qkv_layout == _QKV_LAYOUT_PAGED else 1024,
        )

    if has_variable_window:
        mask_type = _MASK_VARIABLE_WINDOW
    else:
        left_binds = window_left >= 0 and effective_max_kv_len > window_left + 1
        right_binds = (
            not causal
            and phase == "context"
            and effective_window_right >= 0
            and effective_max_kv_len > effective_window_right + 1
        )
        if left_binds or right_binds:
            mask_type = _MASK_SLIDING_OR_CHUNKED_CAUSAL
        elif phase == "decode" or causal:
            mask_type = _MASK_CAUSAL
        else:
            mask_type = _MASK_DENSE

    uses_bf16q_fp8kv_decode = (
        phase == "decode"
        and q_name == "bf16"
        and kv_name == "e4m3"
        and o_name == "bf16"
    )
    if bf16q_fp8kv_transform_mode is None:
        transform_mode = (
            _TRANSFORM_MODE_SEPARATE_KV
            if uses_bf16q_fp8kv_decode
            else _TRANSFORM_MODE_FULL
        )
    elif bf16q_fp8kv_transform_mode == "k_only":
        transform_mode = _TRANSFORM_MODE_K_ONLY
    else:
        transform_mode = _TRANSFORM_MODE_SEPARATE_KV

    if transform_mode != _TRANSFORM_MODE_FULL and not uses_bf16q_fp8kv_decode:
        return _result(
            False,
            "bf16q_fp8kv_transform_mode is only supported for BF16 query, "
            "FP8 E4M3 KV, BF16 output decode",
        )

    if sparse_top_k > 0:
        if phase != "decode":
            return _result(False, "sparse_top_k is only supported for decode phase")
        is_mla = (
            (head_dim_qk == 576 and resolved_head_dim_v == 512)
            or (head_dim_qk == 320 and resolved_head_dim_v == 256)
            or (head_dim_qk == 512 and resolved_head_dim_v == 512)
        )
        if not is_mla:
            if dynamic_sparse_top_k:
                return _result(
                    False,
                    "dynamic_sparse_top_k is only supported for sparse MLA decode",
                )
            if q_len_per_req != 1:
                return _result(False, "sparse_top_k MQA requires q_len_per_req == 1")
            if window_left != -1:
                return _result(
                    False, "sparse_top_k MQA does not support sliding window"
                )
            if uses_shared_paged_kv_idx or page_size != 1 or num_kv_heads != 1:
                return _result(
                    False,
                    "sparse_top_k MQA requires uses_shared_paged_kv_idx=False, "
                    "page_size=1, and num_kv_heads=1",
                )
            if sparse_top_k % 4 != 0 or num_qo_heads > 128 or batch_size > 65535:
                return _result(
                    False,
                    "sparse_top_k MQA requires sparse_top_k divisible by 4, "
                    "num_qo_heads <= 128, and batch_size <= 65535",
                )
        sparse_mla_type = 2 if dynamic_sparse_top_k else 1
    else:
        if dynamic_sparse_top_k:
            return _result(False, "dynamic_sparse_top_k requires sparse_top_k > 0")
        sparse_mla_type = 0

    resolved_device, dev_err = _resolve_device(device)
    if resolved_device is None:
        return _result(False, dev_err or "CUDA device unavailable")

    cc = get_compute_capability(resolved_device)
    if cc not in _TRTLLM_FMHA_SUPPORTED_CCS:
        return _result(
            False,
            f"trtllm-gen FMHA requires SM100, SM103, or SM107, got SM{cc[0]}{cc[1]}",
        )

    if use_fp16_softmax and cc != (10, 7):
        return _result(
            False,
            f"use_fp16_softmax is only supported on SM107, got SM{cc[0]}{cc[1]}",
        )
    if uses_spcompress and cc != (10, 7):
        return _result(
            False,
            f"uses_spcompress is only supported on SM107, got SM{cc[0]}{cc[1]}",
        )

    sm_count = get_device_sm_count(resolved_device)
    mod = _get_trtllm_gen_fmha_module()
    supported, info = mod.trtllm_fmha_is_supported(
        resolved_device.index,
        0 if phase == "context" else 1,
        q_name,
        kv_name,
        kv_name,
        o_name,
        head_dim_qk,
        resolved_head_dim_v,
        qkv_layout,
        page_size if qkv_layout == _QKV_LAYOUT_PAGED else 0,
        num_qo_heads,
        num_kv_heads,
        mask_type,
        q_len_per_req,
        effective_max_kv_len,
        batch_size,
        sm_count,
        sparse_mla_type,
        sparse_top_k,
        skip_softmax,
        transform_mode,
        use_fp16_softmax,
        uses_spcompress,
        uses_shared_paged_kv_idx,
        window_left,
        effective_window_right,
    )
    return _result(bool(supported), str(info))
