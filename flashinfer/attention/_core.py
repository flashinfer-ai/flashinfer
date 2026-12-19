"""
Copyright (c) 2025 by FlashInfer team.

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
import inspect
import math
from typing import Any, Literal, Optional, Tuple, Union, overload

import torch

from ..api_logging import flashinfer_api
from ..jit import gen_batch_attention_module as gen_batch_attention_module
from ..jit.attention.modules import (
    _gen_batch_attention_primary_module,
    _gen_batch_attention_independent_module,
)
from ..jit.attention._lazy import _LazyPagedKVStrideModule
from ..trace.templates.attention import batch_attention_run_trace
from ..utils import (
    MaskMode,
    canonicalize_torch_dtype,
    PosEncodingMode,
    TensorLayout,
    _check_kv_layout,
    _unpack_paged_kv_cache,
    determine_attention_backend,
)
from ..decode import BatchDecodeWithPagedKVCacheWrapper
from ..prefill import BatchPrefillWithPagedKVCacheWrapper
from ..jit.attention.variants import attention_sink_decl, relative_bias_fa3_decl
from ..jit.attention.modules import (
    batch_prefill_bidirectional_ranges_jit_args,
    get_batch_prefill_bidirectional_ranges_spec,
)
from ..jit.utils import dtype_map, filename_safe_dtype_map, filename_safe_dtype_map_kv


@functools.cache
def get_holistic_attention_module(*args):
    return _gen_batch_attention_primary_module(*args).build_and_load()


class _LazyBatchAttentionIndependentModule(_LazyPagedKVStrideModule):
    _module_name = "BatchAttention"


@functools.cache
def get_holistic_attention_independent_module(*args):
    return _LazyBatchAttentionIndependentModule(
        _gen_batch_attention_independent_module(*args)
    )


class BatchAttention:
    r"""Holistic batched attention wrapper that fuses paged-prefill and paged-decode requests
    into a single kernel launch.

    ``BatchAttention`` dispatches between prefill-style and decode-style execution per
    request based on the ``qo_indptr`` / ``kv_indptr`` ranges supplied to :meth:`plan`, so a
    serving stack can submit a mixed batch (e.g. some prompts in prefill, others in decode)
    without splitting it into two separate wrappers.  Workspace buffers are owned by the
    instance and reused across :meth:`plan` / :meth:`run` calls.

    Parameters
    ----------
    kv_layout : str
        Layout of the paged KV-cache tensors, either ``"NHD"`` (token-major) or
        ``"HND"`` (head-major).  Defaults to ``"NHD"``.
    device : str
        CUDA device that owns the internal workspace buffers, e.g. ``"cuda"`` or
        ``"cuda:0"``.  Defaults to ``"cuda"``.
    """

    @flashinfer_api
    def __init__(
        self,
        kv_layout: str = "NHD",
        device: str = "cuda",
    ):
        r"""Allocate workspace buffers and bind the wrapper to a CUDA device.

        See :class:`BatchAttention` for the meaning of each parameter.
        """
        _check_kv_layout(kv_layout)
        self._kv_layout = kv_layout

        self.float_workspace_buffer = torch.empty(
            384 * 1024 * 1024,
            dtype=torch.uint8,
            device=torch.device(device),
        )
        self.int_workspace_buffer = torch.empty(
            8 * 1024 * 1024,
            dtype=torch.uint8,
            device=torch.device(device),
        )
        self.page_locked_int_workspace_buffer = torch.empty(
            8 * 1024 * 1024,
            dtype=torch.uint8,
            device=torch.device("cpu"),
            pin_memory=True,
        )

    @flashinfer_api
    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_len_arr: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int,
        page_size: int,
        causal: bool = False,
        sm_scale: Optional[float] = None,
        logits_soft_cap: Optional[float] = None,
        q_data_type: torch.dtype = torch.bfloat16,
        kv_data_type: torch.dtype = torch.bfloat16,
        use_profiler: bool = False,
    ) -> None:
        r"""Plan the holistic attention kernel for a specific batch shape.

        Should be called before any :meth:`run` call.  The plan is cached on the
        instance and reused across subsequent :meth:`run` invocations with the same
        layout.

        Parameters
        ----------
        qo_indptr : torch.Tensor
            CSR-style query offsets, shape ``[batch_size + 1]``, dtype ``int32``.
        kv_indptr : torch.Tensor
            CSR-style page offsets into ``kv_indices``, shape ``[batch_size + 1]``,
            dtype ``int32``.
        kv_indices : torch.Tensor
            Page indices into the paged KV-cache, shape ``[kv_indptr[-1]]``,
            dtype ``int32``.
        kv_len_arr : torch.Tensor
            Per-request KV-cache lengths in tokens, shape ``[batch_size]``,
            dtype ``int32``.
        num_qo_heads : int
            Number of query / output heads.
        num_kv_heads : int
            Number of key / value heads.  Must divide ``num_qo_heads``.
        head_dim_qk : int
            Per-head dimension of the query / key tensors.
        head_dim_vo : int
            Per-head dimension of the value / output tensors.
        page_size : int
            Page size of the paged KV-cache.
        causal : bool
            Whether to apply a causal mask.  Defaults to ``False``.
        sm_scale : Optional[float]
            Softmax scale.  If ``None``, defaults to ``1/sqrt(head_dim_qk)``.
        logits_soft_cap : Optional[float]
            Logits soft-cap value.  ``None`` or ``0`` disables capping.
        q_data_type : torch.dtype
            Dtype of the query tensor.  Defaults to ``torch.bfloat16``.
        kv_data_type : torch.dtype
            Dtype of the key / value tensors.  Defaults to ``torch.bfloat16``.
        use_profiler : bool
            Whether to compile the profiler-enabled variant of the kernel.  Defaults
            to ``False``.
        """
        if logits_soft_cap is None:
            logits_soft_cap = 0.0
        self._logits_soft_cap = logits_soft_cap

        # head_dim > 256 is for holistic (persistent) kernel.
        if head_dim_qk > 256 or head_dim_vo > 256:
            raise ValueError(
                "BatchAttention (holistic persistent kernel) does not support "
                f"head_dim > 256 (got head_dim_qk={head_dim_qk}, "
                f"head_dim_vo={head_dim_vo}). Use "
                "BatchPrefillWithPagedKVCacheWrapper(backend='fa2') or "
                "BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True) instead."
            )

        # get jit module
        get_module_args = (
            q_data_type,
            kv_data_type,
            q_data_type,
            kv_indptr.dtype,
            head_dim_qk,
            head_dim_vo,
            PosEncodingMode["NONE"].value,
            logits_soft_cap > 0.0,
            use_profiler,  # different compiler path
        )
        self.module = get_holistic_attention_module(*get_module_args)
        self._independent_module = get_holistic_attention_independent_module(
            *get_module_args
        )

        qo_indptr_host = qo_indptr.to(torch.device("cpu"), non_blocking=True)
        kv_indptr_host = kv_indptr.to(torch.device("cpu"), non_blocking=True)
        kv_len_arr_host = kv_len_arr.to(torch.device("cpu"), non_blocking=True)
        torch.cuda.synchronize()

        batch_size = kv_len_arr.shape[0]
        self._page_size = page_size
        self._sm_scale = sm_scale
        self._mask_mode = MaskMode.CAUSAL.value if causal else MaskMode.NON_CAUSAL.value
        self._num_qo_heads = num_qo_heads
        self._num_kv_heads = num_kv_heads
        self._page_size = page_size
        self._use_profiler = use_profiler

        # No addtional buf allocated for CUDA graph tensor
        # Allocate outside FlashInfer
        self._kv_indices = kv_indices
        self._plan_info = self.module.plan(
            self.float_workspace_buffer,
            self.int_workspace_buffer,
            self.page_locked_int_workspace_buffer,
            qo_indptr_host,
            kv_indptr_host,
            kv_len_arr_host,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            head_dim_vo,
            causal,
        )

    @flashinfer_api
    def prewarm_paged_kv_stride_variant(self, variant: str = "independent") -> None:
        r"""Load the independent data-stride variant after :meth:`plan`.

        Call this before CUDA graph capture when K and V will have different
        page, token, or head strides. The only supported variant is
        ``"independent"``. The equal-stride primary is loaded by :meth:`plan`.

        The independent module is compiled on demand and is not included in
        the default precompiled cache. With JIT disabled, a compatible cache
        provider must supply it, or it must already be loaded in this process.

        Parameters
        ----------
        variant : str, optional
            The variant to prewarm. The only supported value is
            ``"independent"``, which is also the default.
        """
        if variant != "independent":
            raise ValueError(f"variant must be 'independent', got {variant!r}")
        if getattr(self, "_plan_info", None) is None:
            raise RuntimeError(
                "plan() must complete before prewarming a paged-KV-stride variant."
            )
        self._independent_module.prewarm(self.float_workspace_buffer.device)

    @flashinfer_api(trace=batch_attention_run_trace)
    def run(
        self,
        q: torch.Tensor,
        kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
        logits_soft_cap: float = 0.0,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Run the planned holistic attention kernel.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor, shape ``[total_qo_tokens, num_qo_heads, head_dim_qk]``.
        kv_cache : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            Either a single packed paged KV-cache tensor (when K and V share storage) or a
            ``(k_cache, v_cache)`` pair.  Layout must match the ``kv_layout`` passed to
            :meth:`__init__`. Unequal K/V data strides load a separate module
            on first use. Call :meth:`prewarm_paged_kv_stride_variant` before
            CUDA graph capture when these strides differ.
        out : Optional[torch.Tensor]
            Optional output buffer.  If ``None``, a new tensor is allocated with the same
            shape as ``q``.
        lse : Optional[torch.Tensor]
            Optional log-sum-exp buffer, shape ``[total_qo_tokens, num_qo_heads]``, dtype
            ``float32``.  Allocated if ``None``.
        k_scale : Optional[torch.Tensor]
            FP8 dequantization scale for ``k``.  Pre-multiplied into ``sm_scale``.
        v_scale : Optional[torch.Tensor]
            FP8 dequantization scale for ``v``.  Applied to the output.
        logits_soft_cap : float
            Logits soft-cap value.  Must be consistent with the ``logits_soft_cap``
            passed to :meth:`plan` (a non-zero value here requires a non-zero plan-time
            value too).
        profiler_buffer : Optional[torch.Tensor]
            Profiler buffer.  Required if the wrapper was planned with
            ``use_profiler=True``.
        kv_cache_sf : Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]
            Optional scale tensors for NVFP4 KV-cache (one tensor or a ``(k_sf, v_sf)``
            pair, mirroring the structure of ``kv_cache``).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            ``(out, lse)`` — the attention output and its log-sum-exp.
        """
        if profiler_buffer is None:
            if self._use_profiler:
                raise ValueError(
                    "Profiler is enabled, profiler_buffer must be provided"
                )
        if logits_soft_cap > 0.0 and self._logits_soft_cap <= 0.0:
            raise ValueError(
                "logits_soft_cap used in kernel run but not provided in plan(). This will cause template deduction error."
            )

        k_cache, v_cache = _unpack_paged_kv_cache(kv_cache, self._kv_layout)
        if out is None:
            out = torch.empty_like(q)
        if lse is None:
            # lse shape: [batch_size, num_qo_heads]
            lse = torch.empty(
                q.shape[0], q.shape[1], device=q.device, dtype=torch.float32
            )
        head_dim_qk = q.shape[2]
        sm_scale = self._sm_scale
        if sm_scale is None:
            sm_scale = 1.0 / math.sqrt(head_dim_qk)
        if k_scale is not None:
            sm_scale *= k_scale
        if v_scale is None:
            v_scale = 1.0
        # profiler_buffer is optional
        profiler_args = (profiler_buffer,) if self._use_profiler else ()

        # Unpack kv_cache_sf for NVFP4 (maybe_k_cache_sf, maybe_v_cache_sf)
        k_cache_sf, v_cache_sf = (
            _unpack_paged_kv_cache(kv_cache_sf, self._kv_layout)
            if kv_cache_sf is not None
            else (None, None)
        )

        module = self.module
        if k_cache.stride()[:3] != v_cache.stride()[:3]:
            module = self._independent_module.get(q.device)

        module.run(
            self.float_workspace_buffer,
            self.int_workspace_buffer,
            self._plan_info,
            q,
            k_cache,
            v_cache,
            self._kv_indices,
            out,
            lse,
            self._mask_mode,
            TensorLayout[self._kv_layout].value,
            self._num_qo_heads,
            self._num_kv_heads,
            self._page_size,
            v_scale,
            sm_scale,
            logits_soft_cap,
            # ADDITIONAL_FUNC_PARAMS (maybe_k_cache_sf, maybe_v_cache_sf)
            k_cache_sf,
            v_cache_sf,
            # PROFILER_FUNC_PARAMS
            *profiler_args,
        )

        return out, lse


def _fold_qk_scale(args: tuple, q_scale: Any, k_scale: Any) -> Tuple[tuple, Any, Any]:
    # The sink kernel reads sm_scale from run(q, paged_kv_cache, sinks, sm_scale). The parents
    # fold q_scale and k_scale only into their own sm_scale, which the kernel never sees once
    # the caller passes one, so the positional sm_scale has to carry them.
    if len(args) < 2:
        return args, q_scale, k_scale
    sm_scale = args[1]
    for scale in (q_scale, k_scale):
        if scale is not None:
            sm_scale *= scale
    return (args[0], sm_scale, *args[2:]), None, None


class BatchAttentionWithAttentionSinkWrapper(BatchPrefillWithPagedKVCacheWrapper):
    r"""
    Wrapper for prefill and decode attention with paged KV-cache that adds support for
    attention sinks. This class extends `BatchPrefillWithPagedKVCacheWrapper`, providing
    a convenient interface for using attention sinks during prefill or decode attention.
    """

    # No @flashinfer_api here: parent class BatchPrefillWithPagedKVCacheWrapper
    # already decorates __init__, so decorating again produces double log entries.
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        qo_indptr_buf: Optional[torch.Tensor] = None,
        paged_kv_indptr_buf: Optional[torch.Tensor] = None,
        paged_kv_indices_buf: Optional[torch.Tensor] = None,
        paged_kv_last_page_len_buf: Optional[torch.Tensor] = None,
        custom_mask_buf: Optional[torch.Tensor] = None,
        mask_indptr_buf: Optional[torch.Tensor] = None,
        backend: str = "auto",
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        q_data_type: torch.dtype = torch.bfloat16,
        kv_data_type: torch.dtype = torch.bfloat16,
        head_dim_qk: int = 128,
        head_dim_vo: int = 128,
        window_left: int = -1,
    ) -> None:
        r"""Create an attention-sink wrapper with a sink-specific JIT variant.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            Workspace buffer for split-K intermediate results.
        kv_layout : str
            KV-cache layout, either ``"NHD"`` or ``"HND"``.
        use_cuda_graph : bool
            Whether the wrapper will be used with CUDA Graph capture.
        qo_indptr_buf : torch.Tensor, optional
            CUDA Graph buffer for the query/output indptr array.
        paged_kv_indptr_buf : torch.Tensor, optional
            CUDA Graph buffer for the paged-KV indptr array.
        paged_kv_indices_buf : torch.Tensor, optional
            CUDA Graph buffer for the paged-KV indices array.
        paged_kv_last_page_len_buf : torch.Tensor, optional
            CUDA Graph buffer for last-page lengths.
        custom_mask_buf : torch.Tensor, optional
            CUDA Graph buffer for a packed custom mask.
        mask_indptr_buf : torch.Tensor, optional
            CUDA Graph buffer for the custom-mask indptr array.
        backend : str
            Attention backend. ``"auto"`` selects a supported backend.
        pos_encoding_mode : str
            Positional-encoding mode for the sink attention variant.
        use_fp16_qk_reduction : bool
            Whether to use FP16 QK accumulation.
        q_data_type : torch.dtype
            Query data type used to specialize the sink attention variant.
        kv_data_type : torch.dtype
            KV-cache data type used to specialize the sink attention variant.
        head_dim_qk : int
            Query/key head dimension.
        head_dim_vo : int
            Value/output head dimension.
        window_left : int
            Left sliding-window size. ``-1`` disables sliding-window masking.
        """
        backend, jit_args, jit_kwargs = self._sink_jit_args(
            float_workspace_buffer.device,
            backend,
            q_data_type,
            kv_data_type,
            head_dim_qk,
            head_dim_vo,
            window_left,
            pos_encoding_mode,
            use_fp16_qk_reduction,
            custom_mask_buf is not None,
        )

        super().__init__(
            float_workspace_buffer=float_workspace_buffer,
            kv_layout=kv_layout,
            use_cuda_graph=use_cuda_graph,
            qo_indptr_buf=qo_indptr_buf,
            paged_kv_indptr_buf=paged_kv_indptr_buf,
            paged_kv_indices_buf=paged_kv_indices_buf,
            paged_kv_last_page_len_buf=paged_kv_last_page_len_buf,
            custom_mask_buf=custom_mask_buf,
            mask_indptr_buf=mask_indptr_buf,
            backend=backend,
            jit_args=jit_args,
            jit_kwargs=jit_kwargs,
        )

    @staticmethod
    def _sink_jit_args(
        device: torch.device,
        backend: str,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        head_dim_qk: int,
        head_dim_vo: int,
        window_left: int,
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        use_custom_mask: bool = False,
    ) -> Tuple[str, list, dict]:
        # trtllm is separate code path
        assert backend in ["fa2", "fa3", "auto"]
        if backend == "auto":
            # dispatch backend before init jit module
            backend = determine_attention_backend(
                device,
                PosEncodingMode[pos_encoding_mode].value,
                use_fp16_qk_reduction,  # use_fp16_qk_reduction
                use_custom_mask,
                q_data_type,
                kv_data_type,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
            )

        tensor_names, tensor_dtypes = ["sink"], ["float"]
        if kv_data_type == torch.uint8 and backend == "fa2":
            # NVFP4 KV reads its block scales through these tensors.
            tensor_names += ["maybe_k_cache_sf", "maybe_v_cache_sf"]
            tensor_dtypes += ["uint8_t", "uint8_t"]
        jit_args = [
            f"batch_prefill_attention_sink_{filename_safe_dtype_map[q_data_type]}_{filename_safe_dtype_map_kv(kv_data_type)}_{head_dim_qk}_{head_dim_vo}_posenc_{PosEncodingMode[pos_encoding_mode].value}_f16qk_{use_fp16_qk_reduction}_swa_{window_left >= 0}_{backend}",  # uri
            q_data_type,  # dtype_q
            kv_data_type,  # dtype_kv
            q_data_type,  # dtype_o
            torch.int32,  # idtype
            head_dim_qk,  # hidden_dim_qk
            head_dim_vo,  # hidden_dim_vo
            tensor_names,  # additional_tensor_names
            tensor_dtypes,  # additional_tensor_dtypes
            ["sm_scale"],  # additional_scalar_names
            ["double"],  # additional_scalar_dtypes
            "AttentionSink",
            attention_sink_decl[backend],
        ]
        jit_kwargs = {
            "use_sliding_window": window_left >= 0,
            "use_fp16_qk_reduction": use_fp16_qk_reduction,
            "pos_encoding_mode": PosEncodingMode[pos_encoding_mode].value,
            "paged_kv_stride_mode": ("independent" if backend == "fa2" else "runtime"),
            "module_surface": "full",
        }
        return backend, jit_args, jit_kwargs

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args: Any,
        q_scale: Optional[Union[float, torch.Tensor]] = None,
        k_scale: Optional[Union[float, torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Any:
        args, q_scale, k_scale = _fold_qk_scale(args, q_scale, k_scale)
        return super().run(
            q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale, **kwargs
        )

    run_return_lse = functools.partialmethod(run, return_lse=True)


class BatchDecodeWithAttentionSinkWrapper(BatchDecodeWithPagedKVCacheWrapper):
    r"""Decode counterpart of :class:`BatchAttentionWithAttentionSinkWrapper`.

    It runs the same attention-sink kernel through the tensor-core decode path, so it is
    planned and captured in CUDA graphs like :class:`BatchDecodeWithPagedKVCacheWrapper`,
    which receives the remaining keyword arguments. Call
    ``run(q, paged_kv_cache, sinks, sm_scale, ...)``.
    """

    # No @flashinfer_api here: parent class BatchDecodeWithPagedKVCacheWrapper
    # already decorates __init__, so decorating again produces double log entries.
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        backend: str = "auto",
        q_data_type: torch.dtype = torch.bfloat16,
        kv_data_type: torch.dtype = torch.bfloat16,
        head_dim_qk: int = 128,
        head_dim_vo: int = 128,
        window_left: int = -1,
        **kwargs: Any,
    ) -> None:
        backend, jit_args, jit_kwargs = (
            BatchAttentionWithAttentionSinkWrapper._sink_jit_args(
                float_workspace_buffer.device,
                backend,
                q_data_type,
                kv_data_type,
                head_dim_qk,
                head_dim_vo,
                window_left,
            )
        )
        super().__init__(
            float_workspace_buffer,
            kv_layout,
            use_tensor_cores=True,
            backend=backend,
            jit_args=jit_args,
            jit_kwargs=jit_kwargs,
            **kwargs,
        )

    def plan(self, *args: Any, **kwargs: Any) -> None:
        super().plan(*args, **kwargs)
        if self._pos_encoding_mode != "NONE":
            raise NotImplementedError(
                "Attention-sink decode applies no position encoding; "
                "pos_encoding_mode must be 'NONE'."
            )

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args: Any,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        **kwargs: Any,
    ) -> Any:
        args, q_scale, k_scale = _fold_qk_scale(args, q_scale, k_scale)
        return super().run(
            q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale, **kwargs
        )

    run_return_lse = functools.partialmethod(run, return_lse=True)


# The parent's ``run`` carries ``@flashinfer_api(trace=gqa_paged_prefill_trace)``.
# That template describes a plain causal prefill -- no ranges, no windows -- and
# is tagged ``status:verified``; its definition name is built from the head
# counts, head dimension and page size alone, so it cannot tell this wrapper's
# mask from an ordinary causal one.
#
# Two things follow from calling it through ``super().run``. Under
# ``FLASHINFER_TRACE_DUMP=1`` the decorator dumps that causal trace for a call
# it does not describe, and ``trace_apply.enable_apply`` replaces the parent's
# class attribute, which ``super()`` reaches through the MRO, so a solution
# registered from an ordinary causal prefill at the same axes would be
# substituted for this kernel.
#
# Binding the undecorated implementation here keeps both away from this
# wrapper without touching the parent, the template, or the apply machinery.
# It is resolved at import time, which is before any caller can enable Trace
# Apply, so the attribute it reads is still the original. A trace identity of
# this wrapper's own is a separate piece of work: it needs a template that
# describes the ranges and a reference to earn a ``status``, and neither
# belongs in a fix whose job is to stop the wrong one being used.
_PARENT_RUN_IMPL = getattr(
    BatchPrefillWithPagedKVCacheWrapper.run,
    "__wrapped__",
    BatchPrefillWithPagedKVCacheWrapper.run,
)


class BatchPrefillWithRelativeBiasWrapper(BatchPrefillWithPagedKVCacheWrapper):
    r"""Paged batch prefill with a query-dependent relative-position bias (fa3, SM90).

    For a query token ``t`` of head ``h`` at position ``p`` and a key at position ``k`` of
    the same request, the scaled logit gets ``B[t, h, p - k]`` added when
    ``0 <= p - k < rel_extent``, and nothing otherwise. Only the KV tiles that meet this
    band read the bias, together with their keys.

    ``rel_bias`` holds ``B`` sheared in 128-token query tiles, so that the bias of one query
    tile and one KV tile is a single rectangle that the kernel loads with aligned copies.
    It has shape ``[total_q, num_qo_heads, width]``, one row per query token in the order
    of ``q``. For a token whose tile ends at query index ``e`` of its request (exclusive,
    clipped to the request's query length), column ``c`` holds the bias of key
    ``c + base`` with ``base = cdiv(kv_len - qo_len + e, 128) * 128 - width``, i.e.
    ``rel_bias[t, h, c] = B[t, h, p - c - base]``. ``width`` must be a multiple of 8 and at
    least ``rel_extent + 256``, so that the band of every token lies in its row; rows must
    be 16-byte aligned, and columns outside the band may hold any value. Inkling 2's
    attention prologue in vLLM writes this layout.

    ``window_left`` is compiled into the kernel and must match the one given to
    :meth:`plan`. ``lse`` (``return_lse=True``) is base 2, as in the other prefill
    wrappers.
    """

    # No @flashinfer_api here: the parent class already decorates __init__, plan and run.
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        qo_indptr_buf: Optional[torch.Tensor] = None,
        paged_kv_indptr_buf: Optional[torch.Tensor] = None,
        paged_kv_indices_buf: Optional[torch.Tensor] = None,
        paged_kv_last_page_len_buf: Optional[torch.Tensor] = None,
        q_data_type: torch.dtype = torch.bfloat16,
        head_dim: int = 128,
        window_left: int = -1,
    ) -> None:
        r"""Create the wrapper and its fa3 JIT module.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            Workspace buffer, as for :class:`BatchPrefillWithPagedKVCacheWrapper`.
        kv_layout : str
            KV-cache layout, either ``"NHD"`` or ``"HND"``.
        use_cuda_graph : bool
            Whether the wrapper will be used with CUDA Graph capture.
        qo_indptr_buf, paged_kv_indptr_buf, paged_kv_indices_buf, paged_kv_last_page_len_buf : torch.Tensor, optional
            CUDA Graph buffers, as for :class:`BatchPrefillWithPagedKVCacheWrapper`.
        q_data_type : torch.dtype
            Data type of the query, the KV cache, the bias and the output
            (``torch.float16`` or ``torch.bfloat16``).
        head_dim : int
            Query/key/value head dimension; only 128 is supported.
        window_left : int
            Left sliding-window size, ``-1`` for none.
        """
        self._rel_bias_window = window_left >= 0
        self._rel_bias_dtype = canonicalize_torch_dtype(q_data_type)
        self._rel_bias_head_dim = head_dim
        jit_args, jit_kwargs = self._jit_args(
            q_data_type, head_dim, self._rel_bias_window
        )
        super().__init__(
            float_workspace_buffer=float_workspace_buffer,
            kv_layout=kv_layout,
            use_cuda_graph=use_cuda_graph,
            qo_indptr_buf=qo_indptr_buf,
            paged_kv_indptr_buf=paged_kv_indptr_buf,
            paged_kv_indices_buf=paged_kv_indices_buf,
            paged_kv_last_page_len_buf=paged_kv_last_page_len_buf,
            backend="fa3",
            jit_args=jit_args,
            jit_kwargs=jit_kwargs,
        )

    @staticmethod
    def _jit_args(
        q_data_type: torch.dtype, head_dim: int, sliding_window: bool
    ) -> Tuple[list, dict]:
        q_data_type = canonicalize_torch_dtype(q_data_type)
        if head_dim != 128:
            raise NotImplementedError(
                f"relative bias supports head_dim 128, got {head_dim}"
            )
        if q_data_type not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"q_data_type must be float16 or bfloat16, got {q_data_type}"
            )
        jit_args = [
            f"batch_prefill_relative_bias_{filename_safe_dtype_map[q_data_type]}_"
            f"{head_dim}_swa_{sliding_window}",
            q_data_type,  # dtype_q
            q_data_type,  # dtype_kv
            q_data_type,  # dtype_o
            torch.int32,  # idtype
            head_dim,
            head_dim,
            ["rel_bias"],
            [dtype_map[q_data_type]],
            [
                "sm_scale",
                "rel_extent",
                "rel_bias_stride_n",
                "rel_bias_stride_h",
                "rel_bias_width",
            ],
            ["double", "int64_t", "int64_t", "int64_t", "int64_t"],
            "RelativeBias",
            relative_bias_fa3_decl,
        ]
        jit_kwargs = {
            "use_sliding_window": sliding_window,
            "paged_kv_stride_mode": "runtime",
            "module_surface": "full",
        }
        return jit_args, jit_kwargs

    _PARENT_PLAN_SIGNATURE = inspect.signature(BatchPrefillWithPagedKVCacheWrapper.plan)
    # The parent's plan arguments this wrapper honours. Any other one with a
    # non-default value (custom mask, multi-item scoring, positional encoding,
    # backend-specific inputs, ...) is rejected: the JIT module is not built for it.
    _PLAN_ARGUMENTS = frozenset(
        {
            "self",
            "qo_indptr",
            "paged_kv_indptr",
            "paged_kv_indices",
            "paged_kv_last_page_len",
            "num_qo_heads",
            "num_kv_heads",
            "head_dim_qk",
            "page_size",
            "head_dim_vo",
            "causal",
            "sm_scale",
            "window_left",
            "logits_soft_cap",
            "q_data_type",
            "kv_data_type",
            "o_data_type",
            "non_blocking",
        }
    )

    def plan(self, *args: Any, **kwargs: Any) -> None:
        r"""Plan as :meth:`BatchPrefillWithPagedKVCacheWrapper.plan`.

        Omitted or ``None`` dtypes take the constructor's ``q_data_type``. Arguments
        the JIT module was not compiled for (another dtype, head dimension or
        sliding-window mode, a soft cap, and every parent option outside the paged
        causal/windowed prefill) are rejected rather than ignored.
        """
        bound = self._PARENT_PLAN_SIGNATURE.bind(self, *args, **kwargs)
        a = bound.arguments
        for name, value in a.items():
            default = self._PARENT_PLAN_SIGNATURE.parameters[name].default
            if name not in self._PLAN_ARGUMENTS and value is not default:
                if not isinstance(default, (bool, int, str)) or value != default:
                    raise ValueError(f"{name} is not supported by this wrapper")
        if (a.get("window_left", -1) >= 0) != self._rel_bias_window:
            raise ValueError("window_left must match the one given to the constructor")
        if a.get("logits_soft_cap"):
            raise ValueError("logits_soft_cap is not supported")
        if a.get("sm_scale") is not None and not a["sm_scale"] > 0:
            raise ValueError(f"sm_scale must be positive, got {a['sm_scale']}")
        for name in ("head_dim_qk", "head_dim_vo"):
            if a.get(name) not in (None, self._rel_bias_head_dim):
                raise ValueError(f"{name} must be {self._rel_bias_head_dim}")
        for name in ("q_data_type", "kv_data_type", "o_data_type"):
            if a.get(name) is None:
                a[name] = self._rel_bias_dtype
            elif canonicalize_torch_dtype(a[name]) != self._rel_bias_dtype:
                raise ValueError(f"{name} must be {self._rel_bias_dtype}")
        super().plan(*bound.args[1:], **bound.kwargs)

    # Narrower than the parent on purpose: only the options this kernel honours.
    @overload  # type: ignore[override]
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        rel_bias: torch.Tensor,
        rel_extent: int,
        sm_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[False] = False,
        enable_pdl: Optional[bool] = None,
    ) -> torch.Tensor: ...

    @overload
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        rel_bias: torch.Tensor,
        rel_extent: int,
        sm_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[True] = True,
        enable_pdl: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        rel_bias: torch.Tensor,
        rel_extent: int,
        sm_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        enable_pdl: Optional[bool] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Run attention with ``rel_bias`` (see the class docstring) over keys at
        distance ``[0, rel_extent)``. ``sm_scale`` must be positive and defaults to
        the planned one, else ``1 / sqrt(head_dim)``. ``out``, ``lse``, ``return_lse``
        and ``enable_pdl`` are those of :meth:`BatchPrefillWithPagedKVCacheWrapper.run`.
        """
        width = rel_bias.shape[-1]
        if (
            rel_bias.dim() != 3
            or rel_bias.dtype != q.dtype
            or rel_bias.shape[0] < q.shape[0]
            or rel_bias.shape[1] != q.shape[1]
        ):
            raise ValueError(
                "rel_bias must be [total_q, num_qo_heads, width] in the query dtype, got "
                f"{tuple(rel_bias.shape)} {rel_bias.dtype}"
            )
        if rel_bias.device != q.device:
            raise ValueError(
                f"rel_bias must be on the query device {q.device}, got {rel_bias.device}"
            )
        if not 0 < rel_extent <= width - 256:
            raise ValueError(
                f"need 0 < rel_extent <= width - 256, got {rel_extent}, {width}"
            )
        if (
            rel_bias.stride(2) != 1
            or width % 8
            or rel_bias.stride(0) % 8
            or rel_bias.stride(1) % 8
            or rel_bias.data_ptr() % 16
        ):
            raise ValueError("rel_bias rows must be contiguous and 16-byte aligned")
        if sm_scale is None:
            sm_scale = getattr(self, "_sm_scale", None) or 1.0 / math.sqrt(q.shape[-1])
        elif not sm_scale > 0:
            raise ValueError(f"sm_scale must be positive, got {sm_scale}")
        args = (
            q,
            paged_kv_cache,
            rel_bias,
            float(sm_scale),
            int(rel_extent),
            rel_bias.stride(0),
            rel_bias.stride(1),
            width,
        )
        # The undecorated parent, so that the plain-prefill trace is neither dumped
        # nor replaced for this call (see _PARENT_RUN_IMPL).
        if return_lse:
            return _PARENT_RUN_IMPL(
                self, *args, out=out, lse=lse, return_lse=True, enable_pdl=enable_pdl
            )
        return _PARENT_RUN_IMPL(
            self, *args, out=out, lse=lse, return_lse=False, enable_pdl=enable_pdl
        )

    run_return_lse = functools.partialmethod(run, return_lse=True)


class BatchPrefillWithCausalBidirectionalRangesWrapper(
    BatchPrefillWithPagedKVCacheWrapper
):
    r"""Paged batch prefill with a causal mask plus per-query bidirectional ranges.

    The mask this wrapper applies is

    .. code-block:: text

        (causal AND causal_window) OR (in_range AND range_window)

    where ``in_range`` is decided per query token from an inclusive
    ``[start, end]`` key span supplied by the caller. Tokens inside their own
    span see each other in both directions; everything else stays causal. This
    is the shape a prefix-style batch produces, but the wrapper knows nothing
    about what the spans mean.

    The mask is never materialized. A custom fa2 attention variant owns the
    whole expression and evaluates it on every KV tile from the compact range
    tensor, so nothing here grows with ``qo_len * kv_len``.

    Ranges are passed to :meth:`run` as a contiguous ``int32`` tensor of shape
    ``[total_q, 2]`` on the query device, one row per scheduled query token in
    the same order as the query tensor. Row ``i`` is the inclusive
    ``[start, end]`` span of query ``i`` in absolute key positions within its
    request; ``(-1, -1)`` marks a query with no span, which then keeps the
    plain causal mask.

    The wrapper is fa2 only, because fa2 is the only backend whose kernels
    evaluate a custom ``LogitsMask`` per KV tile. It is not related to, and
    cannot be combined with, ``prefix_len_ptr`` (multi-item scoring), which
    selects a different mask mode and owns the mask itself.

    The JIT module is specialized in the constructor on the query, KV and
    output dtypes, both head dimensions and the positional-encoding mode.
    :meth:`plan` and :meth:`workspace_size` reject any value that differs from
    what was compiled, and reject the inherited options that would otherwise be
    accepted and silently ignored. ``v_sf_swizzled`` reads the V scale factors
    of a packed NVFP4 cache in the trtllm-gen per-page swizzle.

    ``batch_invariant=True`` (keyword-only) runs the same mask under the
    batch-invariant attention class with ranges
    (``flashinfer.batch_invariant``): a token's output bits depend on its own
    position, head, windows, range and keys alone, never on the batch, and a
    token without a range gets the bits the causal batch-invariant wrappers
    give it. The mode takes bf16 queries, keys, values and output at head
    dimensions 64 / 128 / 256 on SM100 / SM103 / SM107; everything else this
    wrapper accepts (a quantized or packed NVFP4 KV cache, calibration scales
    other than 1, CUDA-graph buffers) raises
    :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`, and
    nothing falls back. ``return_lse=True`` returns the class's log-sum-exp
    member (fp32, base 2; the output bits are the same with and without it). :meth:`run` reads the range tensor back to the host
    once per call to build the work units for it; the units of the eight most
    recent range tensor and window pairs are kept until the next :meth:`plan`
    or a new workspace buffer, so the layers of one forward pass plan once. The readback makes :meth:`run` an eager call under
    the mode: capturing it in a CUDA graph raises the same error.

    Example
    -------
    >>> import torch, flashinfer
    >>> workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    >>> wrapper = flashinfer.BatchPrefillWithCausalBidirectionalRangesWrapper(
    ...     workspace, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
    ...     head_dim_qk=128, head_dim_vo=128,
    ... )  # doctest: +SKIP
    """

    # No @flashinfer_api on the overrides here: the parent class already
    # decorates __init__, plan, workspace_size and run.
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        qo_indptr_buf: Optional[torch.Tensor] = None,
        paged_kv_indptr_buf: Optional[torch.Tensor] = None,
        paged_kv_indices_buf: Optional[torch.Tensor] = None,
        paged_kv_last_page_len_buf: Optional[torch.Tensor] = None,
        pos_encoding_mode: str = "NONE",
        q_data_type: torch.dtype = torch.bfloat16,
        kv_data_type: torch.dtype = torch.bfloat16,
        o_data_type: Optional[torch.dtype] = None,
        head_dim_qk: int = 128,
        head_dim_vo: int = 128,
        v_sf_swizzled: bool = False,
        *,
        batch_invariant: bool = False,
    ) -> None:
        if batch_invariant:
            self._init_batch_invariant(
                float_workspace_buffer,
                kv_layout,
                use_cuda_graph,
                pos_encoding_mode,
                q_data_type,
                kv_data_type,
                o_data_type,
                head_dim_qk,
                head_dim_vo,
                v_sf_swizzled,
                qo_indptr_buf=qo_indptr_buf,
                paged_kv_indptr_buf=paged_kv_indptr_buf,
                paged_kv_indices_buf=paged_kv_indices_buf,
                paged_kv_last_page_len_buf=paged_kv_last_page_len_buf,
            )
            return
        if pos_encoding_mode != "NONE":
            # POS_ENCODING_MODE is a compile-time constant of the customize
            # config, and a rotary mode makes the kernel read rope parameters
            # that this variant does not declare as additional scalars.
            raise NotImplementedError(
                "pos_encoding_mode must be 'NONE' for this wrapper: the variant "
                "declares no rope scalars, so any other mode would not compile. "
                f"Got {pos_encoding_mode!r}."
            )
        q_data_type = canonicalize_torch_dtype(q_data_type)
        kv_data_type = canonicalize_torch_dtype(kv_data_type)
        o_data_type = (
            q_data_type
            if o_data_type is None
            else canonicalize_torch_dtype(o_data_type)
        )

        self._spec = get_batch_prefill_bidirectional_ranges_spec(
            q_data_type,
            kv_data_type,
            o_data_type,
            torch.int32,
            head_dim_qk,
            head_dim_vo,
            v_sf_swizzled,
        )

        super().__init__(
            float_workspace_buffer=float_workspace_buffer,
            kv_layout=kv_layout,
            use_cuda_graph=use_cuda_graph,
            qo_indptr_buf=qo_indptr_buf,
            paged_kv_indptr_buf=paged_kv_indptr_buf,
            paged_kv_indices_buf=paged_kv_indices_buf,
            paged_kv_last_page_len_buf=paged_kv_last_page_len_buf,
            backend=self._spec["backend"],
            jit_args=batch_prefill_bidirectional_ranges_jit_args(self._spec),
            jit_kwargs=self._spec["jit_kwargs"],
            variant_owns_mask=True,
        )

    _BATCH_INVARIANT_KIND = "ranges"

    def _init_batch_invariant(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str,
        use_cuda_graph: bool,
        pos_encoding_mode: str,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        o_data_type: Optional[torch.dtype],
        head_dim_qk: int,
        head_dim_vo: int,
        v_sf_swizzled: bool,
        **metadata_bufs: Optional[torch.Tensor],
    ) -> None:
        """The constructor under ``batch_invariant=True``: no fa2 module is built; the parent constructs the
        batch-invariant delegate of kind ``"ranges"``, and what the ranged class does not cover raises its typed error."""
        from ..batch_invariant.support import unsupported
        from .batch_invariant.spec import HEAD_DIMS
        from .batch_invariant.wrappers import CLASS

        q_data_type = canonicalize_torch_dtype(q_data_type)
        kv_data_type = canonicalize_torch_dtype(kv_data_type)
        o_data_type = (
            q_data_type
            if o_data_type is None
            else canonicalize_torch_dtype(o_data_type)
        )
        if pos_encoding_mode != "NONE":
            raise unsupported(
                CLASS,
                f"pos_encoding_mode {pos_encoding_mode!r}",
                'pos_encoding_mode "NONE" (apply RoPE to q / k beforehand)',
            )
        for name, dtype in (
            ("q_data_type", q_data_type),
            ("kv_data_type", kv_data_type),
            ("o_data_type", o_data_type),
        ):
            if dtype != torch.bfloat16:
                raise unsupported(
                    CLASS,
                    f"{name} {dtype}",
                    "bf16 queries, keys, values and output (no quantized or packed NVFP4 KV cache)",
                )
        if v_sf_swizzled:
            raise unsupported(
                CLASS, "v_sf_swizzled", "a bf16 KV cache (no scale factors)"
            )
        if head_dim_qk not in HEAD_DIMS or head_dim_vo != head_dim_qk:
            raise unsupported(
                CLASS,
                f"head_dim_qk {head_dim_qk} with head_dim_vo {head_dim_vo}",
                f"equal query and value head dims in {list(HEAD_DIMS)}",
            )
        for name, buf in metadata_bufs.items():
            if buf is not None:
                raise unsupported(
                    CLASS,
                    name,
                    "no CUDA-graph metadata buffers (the mode's run() is an eager call: it reads the range tensor back)",
                )
        # what plan() and workspace_size() check their arguments against (``_check_specialization``)
        self._spec = {
            "dtype_q": q_data_type,
            "dtype_kv": kv_data_type,
            "dtype_o": o_data_type,
            "head_dim_qk": head_dim_qk,
            "head_dim_vo": head_dim_vo,
            "packed_fp4_kv": False,
            "jit_kwargs": {"pos_encoding_mode": PosEncodingMode.NONE.value},
        }
        super().__init__(
            float_workspace_buffer=float_workspace_buffer,
            kv_layout=kv_layout,
            use_cuda_graph=use_cuda_graph,
            batch_invariant=True,
        )

    @staticmethod
    def _reject_max_sequence_kv(max_sequence_kv: Optional[int]) -> None:
        """Refuse a knob the parent cannot honour.

        ``BatchPrefillWithPagedKVCacheWrapper.plan`` takes an early branch when
        this is given and never binds the host-side kv indptr or length arrays
        it goes on to read, so the call dies with an ``UnboundLocalError`` from
        inside the parent. That is the parent's to fix; until it is, refusing
        the argument here names it instead of failing somewhere that does not.
        """
        if max_sequence_kv is not None:
            raise NotImplementedError(
                "max_sequence_kv is not supported by this wrapper: the parent's "
                "plan() does not bind the arrays it needs when this is set, so "
                "it would fail inside the parent rather than here. Leave it "
                "unset and let the KV lengths be derived from the indptr."
            )

    def _check_specialization(
        self,
        head_dim_qk: int,
        head_dim_vo: Optional[int],
        pos_encoding_mode: str,
        q_data_type: Optional[Union[str, torch.dtype]],
        kv_data_type: Optional[Union[str, torch.dtype]],
        o_data_type: Optional[Union[str, torch.dtype]],
        custom_mask: Optional[torch.Tensor],
        packed_custom_mask: Optional[torch.Tensor],
        causal: bool,
        use_fp16_qk_reduction: bool,
        window_left: int,
        logits_soft_cap: Optional[float],
        prefix_len_ptr: Optional[torch.Tensor],
        token_pos_in_items_ptr: Optional[torch.Tensor],
        token_pos_in_items_len: int,
        max_item_len_ptr: Optional[torch.Tensor],
    ) -> Tuple[torch.dtype, torch.dtype, torch.dtype, int]:
        """Validate one ``plan``/``workspace_size`` call against the built module.

        An omitted dtype or ``head_dim_vo`` is taken from the specialization the
        constructor compiled, not from a generic default, so a caller never has
        to restate what it already said once. Only a value that was actually
        passed is compared, and a mismatch is refused rather than quietly
        planned for a kernel that was never built.

        Returns the ``(q, kv, o)`` dtypes and ``head_dim_vo`` of the built
        module, so both callers hand the parent exactly what it was compiled
        for.
        """
        spec = self._spec
        for name, value, key in (
            ("q_data_type", q_data_type, "dtype_q"),
            ("kv_data_type", kv_data_type, "dtype_kv"),
            ("o_data_type", o_data_type, "dtype_o"),
            ("head_dim_qk", head_dim_qk, "head_dim_qk"),
            ("head_dim_vo", head_dim_vo, "head_dim_vo"),
        ):
            if value is None:
                continue
            got = (
                value if key.startswith("head_dim") else canonicalize_torch_dtype(value)
            )
            if got != spec[key]:
                raise ValueError(
                    f"{name}={got} does not match the value this wrapper was "
                    f"constructed with ({spec[key]}). The JIT module is "
                    "specialized in the constructor; build a second wrapper for "
                    "a second configuration."
                )
        q_data_type = spec["dtype_q"]
        kv_data_type = spec["dtype_kv"]
        o_data_type = spec["dtype_o"]
        head_dim_vo = spec["head_dim_vo"]
        if (
            PosEncodingMode[pos_encoding_mode].value
            != spec["jit_kwargs"]["pos_encoding_mode"]
        ):
            raise ValueError(
                f"pos_encoding_mode={pos_encoding_mode!r} does not match the "
                "value this wrapper was constructed with."
            )

        # Inherited options that this wrapper would otherwise accept and then
        # ignore, because the variant owns the mask or because the module was
        # not compiled for them.
        for name, value in (
            ("custom_mask", custom_mask),
            ("packed_custom_mask", packed_custom_mask),
            ("prefix_len_ptr", prefix_len_ptr),
            ("token_pos_in_items_ptr", token_pos_in_items_ptr),
            ("max_item_len_ptr", max_item_len_ptr),
        ):
            if value is not None:
                raise ValueError(
                    f"{name} is not supported: the attention variant owns the "
                    "whole mask, so a caller-supplied mask would be ignored. "
                    "Pass the spans through run(bidirectional_ranges=...)."
                )
        if token_pos_in_items_len != 0:
            raise ValueError(
                "token_pos_in_items_len is not supported: multi-item scoring "
                "owns the mask itself and cannot be combined with this variant."
            )
        if causal:
            raise ValueError(
                "causal=True is not supported: causality is already part of "
                "this variant's mask and the flag would be ignored. Use "
                "run(causal_window_left=...) to bound the causal part."
            )
        if use_fp16_qk_reduction:
            raise ValueError(
                "use_fp16_qk_reduction=True is not supported: the module was "
                "compiled with fp16 QK reduction off."
            )
        if window_left != -1:
            raise ValueError(
                "window_left is not supported here: the variant applies its own "
                "windows. Use run(causal_window_left=..., range_window_left=...), "
                "which bound the causal and bidirectional parts separately."
            )
        if logits_soft_cap:
            raise ValueError(
                "logits_soft_cap is not supported: the module was compiled with "
                "the soft-cap path off."
            )
        return q_data_type, kv_data_type, o_data_type, head_dim_vo

    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        page_size: int,
        head_dim_vo: Optional[int] = None,
        custom_mask: Optional[torch.Tensor] = None,
        packed_custom_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        sm_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        q_data_type: Optional[Union[str, torch.dtype]] = None,
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Optional[Union[str, torch.dtype]] = None,
        non_blocking: bool = True,
        prefix_len_ptr: Optional[torch.Tensor] = None,
        token_pos_in_items_ptr: Optional[torch.Tensor] = None,
        token_pos_in_items_len: int = 0,
        max_item_len_ptr: Optional[torch.Tensor] = None,
        max_token_per_sequence: Optional[int] = None,
        max_sequence_kv: Optional[int] = None,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
    ) -> None:
        r"""Plan a batch whose mask this variant owns.

        The signature mirrors the parent wrapper so that a caller can swap the
        two, but every argument that the variant makes meaningless is rejected
        instead of ignored, and the dtypes and head dimensions must match what
        the constructor compiled. Backend-specific planning arguments of the
        parent (``seq_lens``, ``block_tables``, ``rope_scale``, ...) are absent
        here: this wrapper is fa2 only and applies no positional encoding.
        """
        self._reject_max_sequence_kv(max_sequence_kv)
        q_data_type, kv_data_type, o_data_type, head_dim_vo = (
            self._check_specialization(
                head_dim_qk,
                head_dim_vo,
                pos_encoding_mode,
                q_data_type,
                kv_data_type,
                o_data_type,
                custom_mask,
                packed_custom_mask,
                causal,
                use_fp16_qk_reduction,
                window_left,
                logits_soft_cap,
                prefix_len_ptr,
                token_pos_in_items_ptr,
                token_pos_in_items_len,
                max_item_len_ptr,
            )
        )
        return super().plan(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            page_size,
            head_dim_vo=head_dim_vo,
            causal=False,
            pos_encoding_mode=pos_encoding_mode,
            sm_scale=sm_scale,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            o_data_type=o_data_type,
            non_blocking=non_blocking,
            max_token_per_sequence=max_token_per_sequence,
            max_sequence_kv=max_sequence_kv,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
        )

    def workspace_size(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        page_size: int,
        head_dim_vo: Optional[int] = None,
        custom_mask: Optional[torch.Tensor] = None,
        packed_custom_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
        pos_encoding_mode: str = "NONE",
        use_fp16_qk_reduction: bool = False,
        sm_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        q_data_type: Optional[Union[str, torch.dtype]] = None,
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Optional[Union[str, torch.dtype]] = None,
        prefix_len_ptr: Optional[torch.Tensor] = None,
        token_pos_in_items_ptr: Optional[torch.Tensor] = None,
        token_pos_in_items_len: int = 0,
        max_item_len_ptr: Optional[torch.Tensor] = None,
        max_token_per_sequence: Optional[int] = None,
        max_sequence_kv: Optional[int] = None,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
    ) -> Tuple[int, int]:
        r"""Caller-owned workspace size for a :meth:`plan` with these arguments.

        Validates exactly what :meth:`plan` validates, so a caller cannot size a
        workspace for a configuration that :meth:`plan` would then reject.
        """
        self._reject_max_sequence_kv(max_sequence_kv)
        q_data_type, kv_data_type, o_data_type, head_dim_vo = (
            self._check_specialization(
                head_dim_qk,
                head_dim_vo,
                pos_encoding_mode,
                q_data_type,
                kv_data_type,
                o_data_type,
                custom_mask,
                packed_custom_mask,
                causal,
                use_fp16_qk_reduction,
                window_left,
                logits_soft_cap,
                prefix_len_ptr,
                token_pos_in_items_ptr,
                token_pos_in_items_len,
                max_item_len_ptr,
            )
        )
        return super().workspace_size(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            page_size,
            head_dim_vo=head_dim_vo,
            causal=False,
            pos_encoding_mode=pos_encoding_mode,
            sm_scale=sm_scale,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            o_data_type=o_data_type,
            max_token_per_sequence=max_token_per_sequence,
            max_sequence_kv=max_sequence_kv,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
        )

    # Deliberately narrower than the parent: the range tensor and the two
    # windows are positional here, and the parent's `*args` plus the options
    # this variant cannot honour are not accepted at all. Widening the
    # signature back to be Liskov-substitutable would reintroduce exactly the
    # silently-ignored arguments this wrapper exists to reject.
    @overload  # type: ignore[override]
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        bidirectional_ranges: torch.Tensor,
        causal_window_left: int = -1,
        range_window_left: int = -1,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[False] = False,
        enable_pdl: Optional[bool] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> torch.Tensor: ...

    @overload
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        bidirectional_ranges: torch.Tensor,
        causal_window_left: int = -1,
        range_window_left: int = -1,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[True] = True,
        enable_pdl: Optional[bool] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        bidirectional_ranges: torch.Tensor,
        causal_window_left: int = -1,
        range_window_left: int = -1,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        enable_pdl: Optional[bool] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Run causal + bidirectional-ranges attention.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor, shape ``[total_q, num_qo_heads, head_dim_qk]``.
        paged_kv_cache : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            The paged KV cache, as accepted by the parent wrapper.
        bidirectional_ranges : torch.Tensor
            Contiguous ``int32`` tensor of shape ``[total_q, 2]`` on the query
            device. Row ``i`` is the inclusive ``[start, end]`` key span that
            query ``i`` attends bidirectionally, or ``(-1, -1)`` for none. A
            contiguous row slice of a larger ``[N, 2]`` buffer is accepted; a
            non-contiguous tensor is rejected rather than copied, so the kernel
            argument stays a stable pointer under CUDA graph capture.
        causal_window_left : int
            Sliding window on the causal part, with the same meaning as
            ``window_left`` everywhere else in FlashInfer: a key is kept when
            ``q_abs - kv <= causal_window_left``, so ``N`` keeps ``N + 1`` keys
            and ``0`` keeps the diagonal alone. A negative value disables the
            window and leaves the causal part unbounded. Pass the value you
            would pass to any other prefill wrapper; no conversion is needed.
        range_window_left : int
            Sliding window on the bidirectional part, as a count of keys rather
            than as a left bound: a key inside a span is kept when
            ``q_abs - kv < range_window_left``, so ``N`` keeps the ``N`` nearest
            backward distances, ``0..N-1``. ``0`` and any negative value leave
            the spans unclamped, which is what a span normally wants. Only the
            backward edge is clamped; a span's forward side is untouched.

            This is deliberately not ``causal_window_left``'s contract. That one
            carries FlashInfer's ``window_left``, where ``N`` keeps ``0..N`` and
            ``0`` keeps the diagonal alone. The same number therefore means one
            fewer key here, and ``0`` means the opposite of what it means there.
        q_scale, k_scale : Optional[float]
            Scalar calibration scales folded into ``sm_scale``. Per-head scale
            tensors are rejected: this variant declares a single ``double``
            ``sm_scale``, so a tensor could not be folded into it.
        v_scale : Optional[float]
            Scalar calibration scale of the value cache. It never reaches the
            variant: the parent rescales the output once the kernel has
            returned. Only a scalar is exposed here, so the public contract of
            this wrapper stays a single output rescaling; per-head tensors are
            rejected.
        out : Optional[torch.Tensor]
            Output tensor; allocated internally when omitted. Its dtype must be
            the ``o_data_type`` this wrapper was constructed with.
        lse : Optional[torch.Tensor]
            Log-sum-exp tensor, allocated internally when omitted.
        return_lse : bool
            Whether to return the log-sum-exp alongside the output.
        enable_pdl : Optional[bool]
            Programmatic dependent launch, as in the parent wrapper.
        kv_cache_sf : Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]
            Scale factors for a packed NVFP4 KV cache. Required when the
            wrapper was constructed with a packed fp4 ``kv_data_type``, and
            meaningless otherwise.

        Notes
        -----
        ``window_left``, ``sinks`` and the parent's remaining keyword arguments
        are deliberately absent. Each of them either contradicts the mask this
        variant owns or falls outside the contract this specialized wrapper
        offers, so it is not exposed rather than accepted and then ignored.
        """
        if bidirectional_ranges.dtype != torch.int32:
            raise ValueError(
                f"bidirectional_ranges must be int32, got {bidirectional_ranges.dtype}"
            )
        if bidirectional_ranges.dim() != 2 or bidirectional_ranges.size(-1) != 2:
            raise ValueError(
                "bidirectional_ranges must have shape [total_q, 2], got "
                f"{tuple(bidirectional_ranges.shape)}"
            )
        if bidirectional_ranges.size(0) != q.size(0):
            raise ValueError(
                "bidirectional_ranges must have one row per query token: got "
                f"{bidirectional_ranges.size(0)} rows for {q.size(0)} queries"
            )
        if bidirectional_ranges.device != q.device:
            raise ValueError(
                "bidirectional_ranges must live on the query device, got "
                f"{bidirectional_ranges.device} and {q.device}"
            )
        if not bidirectional_ranges.is_contiguous():
            raise ValueError(
                "bidirectional_ranges must be contiguous. Copying it here would "
                "hand the kernel a fresh pointer on every call, which a captured "
                "CUDA graph would then replay against freed memory; call "
                ".contiguous() at the call site if that is what you want."
            )
        for name, value in (("q_scale", q_scale), ("k_scale", k_scale)):
            if isinstance(value, torch.Tensor):
                raise ValueError(
                    f"{name} must be a scalar for this wrapper: the variant "
                    "declares a single sm_scale double, so a per-head tensor "
                    "cannot be folded into it."
                )
        if isinstance(v_scale, torch.Tensor):
            raise ValueError(
                "v_scale must be a scalar for this wrapper: its public contract "
                "is a single scalar rescaling of the output, not a per-head one."
            )
        if q.dtype != self._spec["dtype_q"]:
            raise ValueError(
                f"q has dtype {q.dtype}, but this wrapper was built for "
                f"{self._spec['dtype_q']}."
            )
        if self._batch_invariant is not None:
            # The batch-invariant class checks the tensors against its own
            # plan and raises its typed error; nothing below is reached.
            k_cache, v_cache = _unpack_paged_kv_cache(paged_kv_cache, self._kv_layout)
            bi_out = self._batch_invariant.run_ranges(
                q,
                k_cache,
                v_cache,
                bidirectional_ranges,
                causal_window_left=causal_window_left,
                range_window_left=range_window_left,
                out=out,
                return_lse=return_lse,
                lse=lse,
                scales=(q_scale, k_scale, v_scale),
                kv_cache_sf=kv_cache_sf,
                enable_pdl=enable_pdl,
            )
            return bi_out
        self._check_runtime_shapes(q, paged_kv_cache)

        # The kernel indexes the rows flat; the 2-D shape is the public
        # contract, and this view keeps the caller's pointer.
        ranges_flat = bidirectional_ranges.view(-1)
        # causal_window_left carries the library's window_left contract, so a
        # negative value disables it and has to survive as one. range_window_left
        # is this wrapper's own clamp, whose documented off value is 0.
        causal_n = float(causal_window_left)
        range_n = float(max(range_window_left, 0))
        # The parent's overloads key on a literal ``return_lse``, so branch
        # here rather than forwarding the bool: that is what makes each call
        # resolve to one of them and keeps the return type exact.
        if return_lse:
            return _PARENT_RUN_IMPL(
                self,
                q,
                paged_kv_cache,
                ranges_flat,
                causal_n,
                range_n,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                out=out,
                lse=lse,
                return_lse=True,
                enable_pdl=enable_pdl,
                kv_cache_sf=kv_cache_sf,
            )
        return _PARENT_RUN_IMPL(
            self,
            q,
            paged_kv_cache,
            ranges_flat,
            causal_n,
            range_n,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            out=out,
            lse=lse,
            return_lse=False,
            enable_pdl=enable_pdl,
            kv_cache_sf=kv_cache_sf,
        )

    def _check_runtime_shapes(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Close the specialization contract before the kernel is dispatched.

        ``HEAD_DIM_QK`` and ``HEAD_DIM_VO`` are compile-time constants of the
        module this wrapper built, and the head counts were fixed by
        :meth:`plan`. Nothing downstream compares either against the tensors
        actually handed over, so a mismatch reads past the end of a row rather
        than raising.
        """
        num_qo_heads = getattr(self, "_num_qo_heads", None)
        num_kv_heads = getattr(self, "_num_kv_heads", None)
        if num_qo_heads is None or num_kv_heads is None:
            raise ValueError("plan() must be called before run().")

        if q.dim() != 3:
            raise ValueError(
                "q must have shape [total_q, num_qo_heads, head_dim_qk], got "
                f"{tuple(q.shape)}"
            )
        if q.size(1) != num_qo_heads:
            raise ValueError(
                f"q has {q.size(1)} query heads, but plan() was given {num_qo_heads}."
            )
        if q.size(2) != self._spec["head_dim_qk"]:
            raise ValueError(
                f"q has head_dim_qk {q.size(2)}, but this wrapper was built for "
                f"{self._spec['head_dim_qk']}."
            )

        k_cache, v_cache = _unpack_paged_kv_cache(paged_kv_cache, self._kv_layout)
        head_axis = 2 if self._kv_layout == "NHD" else 1
        # A packed NVFP4 cache stores two values per byte, so its last axis is
        # half the head dimension the module was compiled for.
        divisor = 2 if self._spec["packed_fp4_kv"] else 1
        for name, cache, head_dim in (
            ("k", k_cache, self._spec["head_dim_qk"]),
            ("v", v_cache, self._spec["head_dim_vo"]),
        ):
            if cache.size(head_axis) != num_kv_heads:
                raise ValueError(
                    f"{name} cache has {cache.size(head_axis)} kv heads, but "
                    f"plan() was given {num_kv_heads}."
                )
            expected = head_dim // divisor
            if cache.size(-1) != expected:
                raise ValueError(
                    f"{name} cache has width {cache.size(-1)}, but this wrapper "
                    f"was built for head_dim {head_dim}"
                    + (" packed two values per byte" if divisor == 2 else "")
                    + f", which is {expected}."
                )

    # Bound to this class's ``run``, not the parent's. ``functools.partialmethod``
    # captures the function object it is given, so inheriting the parent's
    # binding would send every ``run_return_lse`` call into the parent body and
    # skip every check the override exists to make.
    run_return_lse = functools.partialmethod(run, return_lse=True)

    # The parent's class body has a second alias of the same shape,
    # ``begin_forward = plan``, which captures the parent's ``plan`` function.
    # Inheriting it would let a caller plan without ``_check_specialization``,
    # without the ``max_sequence_kv`` refusal, and without any of the option
    # refusals: the parent's ``q_data_type`` default is ``"float16"``, so a
    # wrapper built for bf16 would cache the wrong dtype, and ``window_left``
    # would reach a scheduler that truncates its per-request KV in pages while
    # the variant pins ``window_left = kv_len``, which on the split path leaves
    # the tail of the KV unvisited and the partial writes striding past what
    # the host reserved. Bind it to this class's ``plan`` instead.
    begin_forward = plan

    def forward(  # type: ignore[override]
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        bidirectional_ranges: torch.Tensor,
        causal_window_left: int = -1,
        range_window_left: int = -1,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        enable_pdl: Optional[bool] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> torch.Tensor:
        r"""Warning: deprecated, use :meth:`run` instead.

        The parent's ``forward`` sets plan state from keyword arguments this
        wrapper refuses and has no parameter for the ranges, so it is replaced
        rather than inherited: reaching it would assign ``_causal``,
        ``_window_left``, ``_logits_soft_cap`` and ``_sm_scale`` and only then
        fail inside ``prepare_jit_additional_args``.
        """
        return self.run(
            q,
            paged_kv_cache,
            bidirectional_ranges,
            causal_window_left=causal_window_left,
            range_window_left=range_window_left,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            enable_pdl=enable_pdl,
            kv_cache_sf=kv_cache_sf,
        )

    def forward_return_lse(  # type: ignore[override]
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        bidirectional_ranges: torch.Tensor,
        causal_window_left: int = -1,
        range_window_left: int = -1,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        enable_pdl: Optional[bool] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Warning: deprecated, use :meth:`run_return_lse` instead.

        Replaced for the same reason as :meth:`forward`.
        """
        return self.run(
            q,
            paged_kv_cache,
            bidirectional_ranges,
            causal_window_left=causal_window_left,
            range_window_left=range_window_left,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            return_lse=True,
            enable_pdl=enable_pdl,
            kv_cache_sf=kv_cache_sf,
        )
