"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
"""

import functools
import math
import warnings
from dataclasses import replace
from typing import Any, ClassVar, Literal, Optional, Protocol, Tuple, Union, overload

import torch

from ._decode_fp8_sm90 import (
    _mla_dec_fp8q_sm90_dispatch,
    _mla_dec_fp8q_sm90_prepare,
)

from ...api_logging import (
    _warn_from_external_caller,
    flashinfer_api,
    warn_experimental_backend_once,
)
from ...trace.templates.attention import mla_paged_decode_trace_dispatch
from ...utils import get_compute_capability
from ._backends._capabilities import (
    _BackendPlanUnsupportedError,
    MLAPlanCapabilities,
    plan_capability_rejection_reason,
)
from ._backends.cutlass_backend import _BatchMLAPagedAttentionCutlassBackend
from ._backends.cute_dsl_modular_backend import (
    _BatchMLAPagedAttentionCuteDslModularBackend,
)
from ._backends.cute_dsl_monolithic_backend import (
    _BatchMLAPagedAttentionCuteDslMonolithicBackend,
)
from ._backends.cute_dsl_rubin_mtp_backend import (
    _BatchMLAPagedAttentionCuteDslRubinMtpBackend,
)
from ._backends.cutile_backend import (
    _BatchMLAPagedAttentionCutileBackend,
)
from ._backends.fa2_backend import _BatchMLAPagedAttentionFa2Backend
from ._backends.fa3_backend import _BatchMLAPagedAttentionFa3Backend
from ._backends.trtllm_gen_backend import _BatchMLAPagedAttentionTrtllmGenBackend
from ._backends.xqa_backend import _BatchMLAPagedAttentionXqaBackend
from ._contracts import (
    MLABmmScale,
    MLAInputContract,
    MLAPlanMetadata,
    _resolve_structural_mla_input,
    _structural_mla_input_facts,
)
from ._planning import _MLAPlanArguments
from ._auto_policy import (
    _BatchMLAPagedAttentionAutoBackend,
    _BatchMLAPagedAttentionAutotuneBackend,
)


class _PlannedBackend(Protocol):
    _backend: str
    _plan_capabilities: ClassVar[MLAPlanCapabilities]

    def run_from_wrapper(
        self,
        *,
        query: object,
        kv_cache: object,
        out: Optional[torch.Tensor],
        lse: Optional[torch.Tensor],
        return_lse: bool,
        profiler_buffer: Optional[torch.Tensor],
        kv_len: Optional[torch.Tensor],
        page_table: Optional[torch.Tensor],
        return_lse_base_on_e: bool,
        o_scale: Optional[float],
        ckv_scale: Optional[float],
        ckv_scale_arr: Optional[torch.Tensor],
        kpe_scale: Optional[float],
        sinks: Optional[torch.Tensor],
        skip_softmax_threshold_scale_factor: Optional[float],
        bmm1_scale: Optional[MLABmmScale],
        bmm2_scale: Optional[MLABmmScale],
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]: ...


class _WrapperBackendType(Protocol):
    @classmethod
    def plan_from_wrapper(cls, args: _MLAPlanArguments) -> _PlannedBackend: ...


class _ConcreteWrapperBackendType(_WrapperBackendType, Protocol):
    _plan_capabilities: ClassVar[MLAPlanCapabilities]


def _get_compute_capability(device: torch.device):
    return get_compute_capability(device)


class _BatchMLAPagedAttentionCuteDslBackend:
    """Compatibility planner for the ``cute-dsl`` backend family alias."""

    _candidate_types: ClassVar[tuple[type[_ConcreteWrapperBackendType], ...]] = (
        _BatchMLAPagedAttentionCuteDslMonolithicBackend,
        _BatchMLAPagedAttentionCuteDslModularBackend,
        _BatchMLAPagedAttentionCuteDslRubinMtpBackend,
    )

    @classmethod
    def plan_from_wrapper(cls, plan_args: _MLAPlanArguments) -> _PlannedBackend:
        """Lower the family alias to one concrete CuTe DSL backend."""
        candidate_types = cls._candidate_types

        if plan_args.use_sinks:
            sink_candidate_types = tuple(
                backend_type
                for backend_type in candidate_types
                if backend_type._plan_capabilities.supports_sinks
            )
            if sink_candidate_types:
                candidate_types = sink_candidate_types

        typed_rejections: list[str] = []
        for backend_type in candidate_types:
            capabilities = backend_type._plan_capabilities
            try:
                if reason := plan_capability_rejection_reason(plan_args, capabilities):
                    raise _BackendPlanUnsupportedError(reason)
                return backend_type.plan_from_wrapper(plan_args)
            except _BackendPlanUnsupportedError as exc:
                typed_rejections.append(f"{capabilities.backend_name}: {exc}")
                continue

        raise _BackendPlanUnsupportedError("; ".join(typed_rejections))


_BACKEND_TYPES: dict[str, type[_WrapperBackendType]] = {
    "fa2": _BatchMLAPagedAttentionFa2Backend,
    "fa3": _BatchMLAPagedAttentionFa3Backend,
    "cutlass": _BatchMLAPagedAttentionCutlassBackend,
    "cutile": _BatchMLAPagedAttentionCutileBackend,
    "trtllm-gen": _BatchMLAPagedAttentionTrtllmGenBackend,
    "xqa": _BatchMLAPagedAttentionXqaBackend,
    "cute-dsl-monolithic": _BatchMLAPagedAttentionCuteDslMonolithicBackend,
    "cute-dsl-modular": _BatchMLAPagedAttentionCuteDslModularBackend,
    "cute-dsl-rubin-mtp": _BatchMLAPagedAttentionCuteDslRubinMtpBackend,
    "autotune": _BatchMLAPagedAttentionAutotuneBackend,  # dispatch wrapper, see _auto_policy.py
    "auto": _BatchMLAPagedAttentionAutoBackend,  # dispatch wrapper, see _auto_policy.py
    "cute-dsl": _BatchMLAPagedAttentionCuteDslBackend,  # dispatch wrapper
}


_MIRRORED_BACKEND_ATTRS = (
    "_cached_module",
    "_int_workspace_buffer",
    "_pin_memory_int_workspace_buffer",
)


def _query_plan_characteristics(
    query_indptr: torch.Tensor,
) -> tuple[bool, Optional[int]]:
    """Return whether every request has one query and the total query count."""

    values = query_indptr.to(device="cpu", dtype=torch.int64)
    if values.numel() == 0:
        return False, None
    query_lengths = values[1:] - values[:-1]
    all_query_lengths_one = bool(
        query_lengths.numel() > 0
        and values[0].item() == 0
        and (query_lengths == 1).all().item()
    )
    return all_query_lengths_one, int(values[-1].item())


def _warn_on_positional_mla_arguments(method: Any) -> Any:
    """Warn once per wrapper while preserving positional-call compatibility."""

    @functools.wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if args:
            self._warn_deprecated_positional_arguments()
        return method(self, *args, **kwargs)

    return wrapped


class BatchMLAPagedAttentionWrapper:
    r"""Wrapper for MLA PagedAttention on DeepSeek models.

    This wrapper is intended for decode and incremental prefill with the
    Matrix Absorption formulation of MLA, where the query/key and value/output
    projections are absorbed before attention. For the non-absorbed MLA
    prefill path, use the appropriate prefill wrapper instead.

    The planned-wrapper surface owns FA2, FA3, CUTLASS, cuTile, TRTLLM-GEN,
    XQA, and CuTe DSL planning and execution. Call :meth:`plan` once with
    canonical metadata before invoking :meth:`run`; the plan captures the
    supported input/output contract and the concrete backend's metadata
    representation.

    See :ref:`MLA Page Layout <mla-page-layout>` for the paged KV-cache layout
    and the `FlashInfer 0.2 release post
    <https://flashinfer.ai/2024/12/16/flashinfer-v02-release.html#fused-multi-head-latent-attention-mla-decoding-kernel>`_ for the
    computation and Matrix Absorption background.
    """

    _legacy_plan_warned: bool = False

    @classmethod
    def _warn_legacy_plan_once(cls) -> None:
        if cls._legacy_plan_warned:
            return
        cls._legacy_plan_warned = True
        _warn_from_external_caller(
            "Passing flat BatchMLAPagedAttentionWrapper.plan metadata tensors is "
            "deprecated; pass metadata=flashinfer.mla.MLAPlanMetadata.csr(...) "
            "or metadata=flashinfer.mla.MLAPlanMetadata.dense(...).",
            DeprecationWarning,
        )

    def _warn_deprecated_positional_arguments(self) -> None:
        """Emit the historical positional-argument warning once per instance."""

        if getattr(self, "_warned_positional_arguments", False):
            return
        warnings.warn(
            "Positional MLA arguments are deprecated; pass plan() and run() "
            "arguments by keyword instead. Positional calling will be removed "
            "in a future release.",
            DeprecationWarning,
            stacklevel=3,
        )
        self._warned_positional_arguments = True

    def _warn_deprecated_legacy_tensor_arguments(self) -> None:
        """Warn once when the legacy separate-tensor run form is accepted."""

        if getattr(self, "_warned_legacy_tensor_arguments", False):
            return
        _warn_from_external_caller(
            "Legacy MLA tensor arguments q_nope/q_pe and ckv_cache/kpe_cache "
            "are deprecated; pass query= and kv_cache= structural values instead. "
            "This compatibility path will be removed in a future release.",
            DeprecationWarning,
        )
        self._warned_legacy_tensor_arguments = True

    def _warn_legacy_dynamic_lse_once(self) -> None:
        """Warn when a legacy CSR plan relies on its historical LSE behavior."""

        if getattr(self, "_warned_legacy_dynamic_lse", False):
            return
        _warn_from_external_caller(
            "Legacy flat CSR MLA plans temporarily allow dynamic LSE at run time. "
            "Pass lse_mode= to plan() before migrating to canonical metadata; "
            "this compatibility path will be removed with flat-plan support.",
            DeprecationWarning,
        )
        self._warned_legacy_dynamic_lse = True

    def _publish_backend_mirrors(self, backend: object) -> None:
        """Expose backend fast-replay attrs without retaining stale mirrors."""

        for name in _MIRRORED_BACKEND_ATTRS:
            if hasattr(backend, name):
                setattr(self, name, getattr(backend, name))
            elif hasattr(self, name):
                delattr(self, name)

    @flashinfer_api
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        use_cuda_graph: bool = False,
        qo_indptr: Optional[torch.Tensor] = None,
        kv_indptr: Optional[torch.Tensor] = None,
        kv_indices: Optional[torch.Tensor] = None,
        kv_len_arr: Optional[torch.Tensor] = None,
        backend: str = "auto",
        fp8q_backend: str = "auto",
    ) -> None:
        r"""Construct a planned MLA wrapper.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            Caller-owned workspace for intermediate attention results. A 128 MiB
            buffer is the usual starting point; it must be on the same device as
            the query and KV-cache tensors.
        use_cuda_graph : bool, optional
            Enable CUDA-graph-compatible planning. When enabled, the optional
            metadata buffers below are copied at :meth:`plan` time to preserve
            capture-time pointers. The captured batch shape cannot change.
        qo_indptr, kv_indptr : Optional[torch.Tensor]
            Caller-reserved ``int32`` buffers of shape ``[batch_size + 1]`` for
            CSR metadata. Used only with ``use_cuda_graph=True``.
        kv_indices : Optional[torch.Tensor]
            Caller-reserved ``int32`` CSR page-index buffer, sized for the
            maximum planned number of pages. Used only with CUDA graphs.
        kv_len_arr : Optional[torch.Tensor]
            Caller-reserved ``int32`` buffer of shape ``[batch_size]`` for CSR
            KV lengths. Used only with CUDA graphs.
        backend : {"auto", "autotune", "fa2", "fa3", "cutlass", "cutile", "trtllm-gen", "xqa", "cute-dsl", "cute-dsl-monolithic", "cute-dsl-modular", "cute-dsl-rubin-mtp"}
            Requested policy or concrete backend. ``"auto"`` selects a backend
            in :meth:`plan` based on architecture and request facts.
            See ``_auto_policy.py``.
            Explicit requests remain strict; ``"cute-dsl"`` is a family alias.
            ``"cute-dsl-rubin-mtp"`` supports SM107 causal absorbed MLA with
            uniform Q=2/4, 128 heads, latent/RoPE widths 512/64, page size
            64/128, and FP8 E4M3 query, KV, and output tensors. It requires
            a CuTe DSL compiler with native SM107 and mixed-CGA support.
            ``"autotune"`` benchmarks and selects among eligible backends during
            :meth:`run` inside ``with flashinfer.autotune(True):``.
            See ``_auto_policy.py``.
            Canonical dense or CSR metadata is accepted; independent split query
            or KV storage requires a backend with native split-input support.
            Existing non-FA graph plans allow one plan per wrapper. Use a new
            wrapper when preparing a different backend for a new capture.
        fp8q_backend : {"auto", "specialized", "dequant"}
            Execution selector for the SM90 E4M3-query/E4M3-cache route with
            BF16 output; separate from the planner ``backend``. ``"auto"``
            uses the all-FP8 kernel when eligible, otherwise dequantises Q for
            the stock plan. ``"specialized"`` raises rather than substituting
            that fallback. ``"dequant"`` never prepares the all-FP8 kernel.
        """
        if fp8q_backend not in ("auto", "specialized", "dequant"):
            raise ValueError(
                "fp8q_backend must be one of ('auto', 'specialized', "
                "'dequant'), got %r" % (fp8q_backend,)
            )
        # SM90 fp8-query fast-path selector (orthogonal to `backend`, which
        # names the PLANNER backend): 'auto' = guarded dispatch with
        # fail-closed dequant fallback; 'specialized' = explicit selection,
        # never silently swapped (ineligible plans/calls raise); 'dequant' =
        # never prepare the fast path.
        self._fp8q_backend = fp8q_backend
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._use_cuda_graph = use_cuda_graph
        self._qo_indptr_buf = qo_indptr
        self._kv_indptr_buf = kv_indptr
        self._kv_indices_buf = kv_indices
        self._kv_len_arr_buf = kv_len_arr
        if backend in _BACKEND_TYPES:
            self._backend_type = _BACKEND_TYPES[backend]
            self._backend = backend
        else:
            accepted = sorted(_BACKEND_TYPES)
            raise ValueError(
                "backend must be one of "
                + ", ".join(repr(name) for name in accepted)
                + f", got {backend!r}."
            )
        self._planned_backend: Optional[_PlannedBackend] = None
        self._planned_backend_name: Optional[str] = None
        self._planned_backend_capabilities: Optional[MLAPlanCapabilities] = None
        self._input_contract: Optional[MLAInputContract] = None
        self._planned_query_layout: Optional[Literal["packed", "split"]] = None
        self._planned_kv_cache_layout: Optional[Literal["packed", "split"]] = None
        self._all_query_lengths_one: Optional[bool] = None
        self._planned_total_q: Optional[int] = None
        self._warned_positional_arguments = False
        self._warned_legacy_tensor_arguments = False
        self._legacy_flat_csr_plan = False
        self._warned_legacy_dynamic_lse = False

    # Preferred canonical metadata form.
    @overload
    def plan(
        self,
        *,
        metadata: MLAPlanMetadata,
        num_heads: int,
        head_dim_ckv: int,
        head_dim_kpe: int,
        page_size: int,
        causal: bool,
        sm_scale: float,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        use_profiler: bool = False,
        query_layout: Literal["packed", "split"] = "packed",
        kv_cache_layout: Literal["packed", "split"] = "packed",
        lse_mode: Literal["none", "base2", "basee"] = "none",
        output_dtype: Optional[torch.dtype] = None,
        output_scale: Literal["none", "per-tensor"] = "none",
        scale_mode: Literal[
            "default", "kv-per-tensor", "bmm-scalar", "bmm-tensor"
        ] = "default",
        skip_softmax: bool = False,
        enable_pdl: Optional[bool] = None,
        use_sinks: bool = False,
    ) -> None: ...

    # Legacy flat-metadata compatibility: canonical CSR metadata, native for
    # FA2 and FA3. This form is deprecated; positional arguments also warn.
    @overload
    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_len_arr: torch.Tensor,
        num_heads: int,
        head_dim_ckv: int,
        head_dim_kpe: int,
        page_size: int,
        causal: bool,
        sm_scale: float,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        use_profiler: bool = False,
        *,
        query_layout: Literal["packed", "split"] = "split",
        kv_cache_layout: Literal["packed", "split"] = "split",
        lse_mode: Literal["none", "base2", "basee"] = "none",
        output_dtype: Optional[torch.dtype] = None,
        output_scale: Literal["none", "per-tensor"] = "none",
        scale_mode: Literal[
            "default", "kv-per-tensor", "bmm-scalar", "bmm-tensor"
        ] = "default",
        skip_softmax: bool = False,
        enable_pdl: Optional[bool] = None,
        use_sinks: bool = False,
    ) -> None: ...

    # Legacy flat-metadata compatibility: canonical dense page-table metadata,
    # native for CUTLASS and cuTile. This keyword-only form is deprecated.
    @overload
    def plan(
        self,
        *,
        cum_seq_lens_q: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        num_heads: int,
        head_dim_ckv: int,
        head_dim_kpe: int,
        page_size: int,
        causal: bool,
        sm_scale: float,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        max_q_len: Optional[int] = None,
        use_profiler: bool = False,
        query_layout: Literal["packed", "split"] = "split",
        kv_cache_layout: Literal["packed", "split"] = "split",
        lse_mode: Literal["none", "base2", "basee"] = "none",
        output_dtype: Optional[torch.dtype] = None,
        output_scale: Literal["none", "per-tensor"] = "none",
        scale_mode: Literal[
            "default", "kv-per-tensor", "bmm-scalar", "bmm-tensor"
        ] = "default",
        skip_softmax: bool = False,
        enable_pdl: Optional[bool] = None,
        use_sinks: bool = False,
    ) -> None: ...

    @_warn_on_positional_mla_arguments
    @flashinfer_api
    def plan(
        self,
        qo_indptr: Optional[torch.Tensor] = None,
        kv_indptr: Optional[torch.Tensor] = None,
        kv_indices: Optional[torch.Tensor] = None,
        kv_len_arr: Optional[torch.Tensor] = None,
        num_heads: Optional[int] = None,
        head_dim_ckv: Optional[int] = None,
        head_dim_kpe: Optional[int] = None,
        page_size: Optional[int] = None,
        causal: Optional[bool] = None,
        sm_scale: Optional[float] = None,
        q_data_type: Optional[torch.dtype] = None,
        kv_data_type: Optional[torch.dtype] = None,
        use_profiler: bool = False,
        *,
        metadata: Optional[MLAPlanMetadata] = None,
        cum_seq_lens_q: Optional[torch.Tensor] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        max_q_len: Optional[int] = None,
        query_layout: Optional[Literal["packed", "split"]] = None,
        kv_cache_layout: Optional[Literal["packed", "split"]] = None,
        lse_mode: Literal["none", "base2", "basee"] = "none",
        output_dtype: Optional[torch.dtype] = None,
        output_scale: Literal["none", "per-tensor"] = "none",
        scale_mode: Literal[
            "default", "kv-per-tensor", "bmm-scalar", "bmm-tensor"
        ] = "default",
        skip_softmax: bool = False,
        enable_pdl: Optional[bool] = None,
        use_sinks: bool = False,
    ) -> None:
        r"""Plan a concrete MLA backend from canonical metadata.

        Prefer ``metadata=MLAPlanMetadata.csr(...)`` for the CSR form or
        ``metadata=MLAPlanMetadata.dense(...)`` for the dense page-table form.
        ``MLAPlanMetadata.dual(...)`` may be used when both representations
        already exist; the planner verifies that they describe the same
        requests and page mapping before publishing the plan. FA2 and FA3
        consume CSR metadata natively, while CUTLASS and cuTile consume dense
        metadata.

        Metadata tensors may be on CPU or the wrapper device. They are
        normalized to the device required by the selected backend; tensors on
        another accelerator device are rejected. Passing flat CSR or dense
        metadata fields remains supported for compatibility, but is deprecated
        in favor of the ``metadata=`` object form. TRTLLM-GEN, XQA, and CuTe
        DSL CUDA graph plans require supplied contiguous ``int32`` dense
        metadata on the wrapper device. Retain and update those device tensors
        in place for replay; CPU and CSR-only graph metadata are rejected.
        Query offsets and lengths must remain fixed after graph planning,
        except for the CuTe DSL monolithic case described under ``max_q_len``.
        ``backend="autotune"`` instead snapshots metadata during planning;
        modifying caller metadata does not update that plan. Replan eagerly,
        or create a new wrapper for a different CUDA graph workload.

        SM90 fp8-query fast path under CUDA graphs: on a
        ``use_cuda_graph=True`` wrapper the fast path's prepared metadata
        (block table, sequence lengths) lives in wrapper-owned buffers whose
        addresses never change. A successful replan at the prepared buffer
        geometry (same batch size, query length, and table width) refreshes
        those buffers' contents in place, so previously captured graphs
        replay the NEW plan. A successful replan that cannot be refreshed
        through those buffers — a different geometry, or a plan outside the
        fast-path contract — leaves their contents untouched and INVALIDATES
        previously captured graphs: their replays keep computing the
        previous plan's values, so discard them and capture anew. A FAILED
        (backend-rejected) replan restores the buffer contents, and existing
        captures stay valid.

        The plan also declares the later :meth:`run` contract. In particular,
        ``query_layout``, ``kv_cache_layout``, ``lse_mode``, ``output_dtype``,
        ``output_scale``, ``scale_mode``, ``skip_softmax``, and ``use_sinks``
        must agree with the subsequent call. Backends may also consume
        ``enable_pdl`` at plan time. Sequence variability is inferred from
        canonical metadata by backends that require a specialized plan.
        Canonical metadata defaults to packed inputs; the legacy flat forms
        retain their historical split-input defaults. Deprecated flat CSR plans
        also temporarily retain dynamic LSE behavior on FA2/FA3 and emit a
        warning when it is used.

        Parameters
        ----------
        metadata : Optional[MLAPlanMetadata]
            Preferred canonical CSR, dense, or dual metadata representation.
        qo_indptr, kv_indptr, kv_indices, kv_len_arr : Optional[torch.Tensor]
            Deprecated flat CSR metadata fields.
        cum_seq_lens_q, block_tables, seq_lens : Optional[torch.Tensor]
            Deprecated flat dense page-table metadata fields.
        max_q_len : Optional[int]
            Maximum dense query length; inferred from query metadata when
            omitted. For CuTe DSL monolithic plans created with nonuniform
            query lengths, this also sets the per-request CUDA graph launch
            capacity. Those plans may update query offsets in place while
            preserving batch size, total tokens, tensor addresses/shapes, and
            positive request lengths within this capacity. Initially uniform
            plans keep query lengths fixed. Other selected backends retain
            their own graph contracts; automatic selection does not guarantee
            support for query redistribution. Direct graph replay does not
            validate updated offsets in Python.
        num_heads : Optional[int]
            Number of query heads.
        head_dim_ckv, head_dim_kpe : Optional[int]
            Compressed-KV and RoPE feature widths.
        page_size : Optional[int]
            Number of KV tokens in a cache page.
        causal : Optional[bool]
            Whether the planned attention is causal.
        sm_scale : Optional[float]
            Softmax scale captured by the plan.
        q_data_type, kv_data_type : Optional[torch.dtype]
            Query and KV-cache dtypes accepted by the selected backend.
        use_profiler : bool
            Whether to enable backend profiler support.
        query_layout, kv_cache_layout : Optional[{"packed", "split"}]
            Tensor representations accepted by subsequent :meth:`run` calls.
        lse_mode : {"none", "base2", "basee"}
            Required log-sum-exp output mode.
        output_dtype : Optional[torch.dtype]
            Required output dtype; defaults to ``q_data_type``.
            Set ``torch.float8_e4m3fn`` for Rubin MTP; monolithic CuTe also
            supports this output dtype, while modular CuTe requires FP16/BF16.
        output_scale : {"none", "per-tensor"}
            Required output scaling mode.
        scale_mode : {"default", "kv-per-tensor", "bmm-scalar", "bmm-tensor"}
            Required KV or BMM scale mode for subsequent :meth:`run` calls.
            TRTLLM-GEN supports ``"bmm-tensor"`` for FP8 query/KV inputs.
        skip_softmax : bool
            Whether the plan must support the skip-softmax threshold feature.
        enable_pdl, use_sinks : optional
            Backend-specific planning controls. A backend that does not support
            a non-default value rejects it during planning.

        Notes
        -----
        Positional arguments are deprecated; use keyword arguments for all
        ``plan()`` parameters. Flat metadata arguments are also deprecated;
        use an ``MLAPlanMetadata`` object instead.
        """
        previous_backend = getattr(self, "_planned_backend", None)
        previous_backend_name = getattr(self, "_planned_backend_name", None)
        previous_backend_capabilities = getattr(
            self, "_planned_backend_capabilities", None
        )
        if (
            self._use_cuda_graph
            and previous_backend is not None
            and (
                previous_backend_capabilities is None
                or not previous_backend_capabilities.supports_cuda_graph_replan
            )
        ):
            raise RuntimeError(
                f"CUDA graph plans for backend {previous_backend_name!r} "
                "cannot replan because captured metadata pointers must remain "
                "stable."
            )

        # ---------------------------------------------------------------------------
        # Normalize metadata and handle legacy forms
        # ---------------------------------------------------------------------------
        flat_values = (
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_len_arr,
            cum_seq_lens_q,
            block_tables,
            seq_lens,
            max_q_len,
        )
        if metadata is not None:
            if not isinstance(metadata, MLAPlanMetadata):
                raise TypeError("metadata must be an MLAPlanMetadata instance.")
            if any(value is not None for value in flat_values):
                raise ValueError(
                    "Both metadata object and flat metadata arguments were provided; "
                    "only one representation may be supplied."
                )
            plan_metadata = metadata
            legacy_flat = False
            legacy_flat_csr = False
        else:
            csr_present = any(
                value is not None
                for value in (qo_indptr, kv_indptr, kv_indices, kv_len_arr)
            )
            dense_present = any(
                value is not None
                for value in (cum_seq_lens_q, block_tables, seq_lens, max_q_len)
            )
            if csr_present and dense_present:
                raise ValueError("flat CSR and dense metadata forms cannot be mixed.")
            if not csr_present and not dense_present:
                raise TypeError("plan() requires metadata or flat metadata arguments.")
            plan_metadata = MLAPlanMetadata(
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                kv_len_arr=kv_len_arr,
                cum_seq_lens_q=cum_seq_lens_q,
                block_tables=block_tables,
                seq_lens=seq_lens,
                max_q_len=max_q_len,
            )
            legacy_flat = True
            legacy_flat_csr = csr_present
            self._warn_legacy_plan_once()

        # ---------------------------------------------------------------------------
        # Normalize the declared run contract
        # ---------------------------------------------------------------------------
        required = {
            "num_heads": num_heads,
            "head_dim_ckv": head_dim_ckv,
            "head_dim_kpe": head_dim_kpe,
            "page_size": page_size,
            "causal": causal,
            "sm_scale": sm_scale,
            "q_data_type": q_data_type,
            "kv_data_type": kv_data_type,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise TypeError("plan() missing required arguments: " + ", ".join(missing))
        if query_layout is None:
            query_layout = "split" if legacy_flat else "packed"
        if kv_cache_layout is None:
            kv_cache_layout = "split" if legacy_flat else "packed"
        _fp8q_sm90_explicit_output_dtype = output_dtype
        output_dtype = q_data_type if output_dtype is None else output_dtype
        # mla_decode_fp8_paged_sm90: fp8 Q over an fp8 packed paged cache on
        # SM90, where no stock backend has an fp8-Q MLA form. The underlying
        # plan is made for the exact bf16-dequantised query (bf16 holds every
        # e4m3 value exactly) with bf16 output; run() dispatches the
        # specialized all-fp8 kernel at the supported contract and otherwise
        # dequantises Q into this stock plan (see
        # flashinfer/mla/_batch_mla/_decode_fp8_sm90.py).
        self._mla_dec_fp8q_sm90_state = None
        self._mla_dec_fp8q_sm90_requested = False
        _fp8q_sm90_prospective = False
        _fp8q_sm90_prospective_state = None
        _fp8q_sm90_graph_buf_snapshot = None

        def _fp8q_restore_graph_bufs() -> None:
            # A rejected replan must leave every buffer a captured graph
            # reads unchanged, WHATEVER step rejected it: the fp8-Q prepare
            # itself, plan-argument validation (_MLAPlanArguments), or the
            # backend plan. The specialized state is only held in locals
            # until the backend plan succeeds, but prepare rewrites the
            # reused block-table and sequence-length buffer CONTENTS in
            # place; restore the snapshot so a graph captured from the
            # previous plan does not replay with the rejected plan's page
            # IDs and lengths.
            if _fp8q_sm90_graph_buf_snapshot:
                _fp8q_bufs = getattr(self, "_mla_dec_fp8q_sm90_bufs", None) or {}
                for _name, _saved in _fp8q_sm90_graph_buf_snapshot.items():
                    _live = _fp8q_bufs.get(_name)
                    if (
                        isinstance(_live, torch.Tensor)
                        and _live.shape == _saved.shape
                        and _live.dtype == _saved.dtype
                    ):
                        _live.copy_(_saved)

        if (
            q_data_type == torch.float8_e4m3fn
            and kv_data_type == torch.float8_e4m3fn
            and _fp8q_sm90_explicit_output_dtype in (None, torch.bfloat16)
            and _get_compute_capability(self.device) == (9, 0)
        ):
            _fp8q_sm90_prospective = True
            if self._use_cuda_graph:
                # prepare below rewrites the reused block-table and
                # sequence-length buffers IN PLACE when the geometry matches.
                # A graph captured from the previous plan reads those
                # buffers, so snapshot their contents: if ANY later step
                # rejects this plan — prepare itself, plan-argument
                # validation (_MLAPlanArguments), or the backend plan — they
                # are restored (_fp8q_restore_graph_bufs) and the old
                # capture stays valid.
                _fp8q_bufs = getattr(self, "_mla_dec_fp8q_sm90_bufs", None) or {}
                _fp8q_sm90_graph_buf_snapshot = {
                    name: _fp8q_bufs[name].clone()
                    for name in ("block_table", "seq_lens")
                    if isinstance(_fp8q_bufs.get(name), torch.Tensor)
                }
            try:
                _mla_dec_fp8q_sm90_prepare(
                    self,
                    plan_metadata,
                    num_heads,
                    head_dim_ckv,
                    head_dim_kpe,
                    page_size,
                    causal,
                    sm_scale,
                    lse_mode,
                    skip_softmax,
                    use_sinks,
                    _fp8q_sm90_explicit_output_dtype,
                    use_profiler=use_profiler,
                )
            except Exception:
                # e.g. fp8q_backend='specialized' raising after a partial
                # in-place refresh: the capture must keep its plan intact.
                _fp8q_restore_graph_bufs()
                raise
            # Hold the prospective fast-path decision in locals until the
            # backend plan below validates and succeeds: a plan the backend
            # rejects must not leave fresh specialized state (or the
            # requested flag) next to the previous backend plan, which run()
            # would then mix.
            _fp8q_sm90_prospective_state = self._mla_dec_fp8q_sm90_state
            self._mla_dec_fp8q_sm90_state = None
            q_data_type = torch.bfloat16
            output_dtype = torch.bfloat16
        if (
            kv_data_type == torch.float8_e4m3fn
            and scale_mode == "default"
            and not (
                q_data_type == torch.float8_e4m3fn
                and _get_compute_capability(self.device) in ((10, 0), (10, 3), (10, 7))
            )
        ):
            # Existing FP8 callers always supply CKV/KPE scales at run time.
            scale_mode = "kv-per-tensor"

        graph_plan_int_workspace_buffer = None
        if (
            self._use_cuda_graph
            and previous_backend is not None
            and self._backend in ("fa2", "fa3")
            and getattr(previous_backend, "_backend", None) in ("fa2", "fa3")
        ):
            graph_plan_int_workspace_buffer = previous_backend._int_workspace_buffer

        # Everything from here through the backend plan is one rollback
        # transaction for the fp8-Q graph buffers: the input contract,
        # plan-argument VALIDATION (_MLAPlanArguments.__post_init__, e.g. an
        # unsupported scale_mode), and the backend plan itself can all reject
        # the plan AFTER prepare refreshed the captured buffers in place.
        try:
            input_contract = MLAInputContract(
                lse_mode=lse_mode,
                output_dtype=output_dtype,
                output_scale=output_scale,
                scale_mode=scale_mode,
                query_layout=query_layout,
                kv_cache_layout=kv_cache_layout,
                head_dim_ckv=head_dim_ckv,
                head_dim_kpe=head_dim_kpe,
                skip_softmax=skip_softmax,
                use_sinks=use_sinks,
            )

            # -----------------------------------------------------------------------
            # Lower wrapper inputs to backend plan arguments
            # -----------------------------------------------------------------------
            kv_layout: Literal["combined", "independent-split"] = (
                "combined" if kv_cache_layout == "packed" else "independent-split"
            )
            plan_args = _MLAPlanArguments(
                metadata=plan_metadata,
                num_heads=num_heads,
                head_dim_ckv=head_dim_ckv,
                head_dim_kpe=head_dim_kpe,
                page_size=page_size,
                causal=causal,
                sm_scale=sm_scale,
                q_data_type=q_data_type,
                kv_data_type=kv_data_type,
                query_kind=(
                    "packed" if query_layout == "packed" else "independent-split"
                ),
                kv_kind=(
                    "packed" if kv_cache_layout == "packed" else "independent-split"
                ),
                query_layout=query_layout,
                kv_cache_layout=kv_cache_layout,
                lse_mode=lse_mode,
                kv_layout=kv_layout,
                output_dtype=output_dtype,
                output_scale=output_scale,
                scale_mode=scale_mode,
                skip_softmax=skip_softmax,
                enable_pdl=enable_pdl,
                use_sinks=use_sinks,
                use_profiler=use_profiler,
                legacy_flat_csr=legacy_flat_csr,
                _float_workspace_buffer=self._float_workspace_buffer,
                _use_cuda_graph=self._use_cuda_graph,
                _qo_indptr_buf=self._qo_indptr_buf,
                _kv_indptr_buf=self._kv_indptr_buf,
                _kv_indices_buf=self._kv_indices_buf,
                _kv_len_arr_buf=self._kv_len_arr_buf,
                _graph_plan_int_workspace_buffer=graph_plan_int_workspace_buffer,
                _previous_backend_name=previous_backend_name,
            )

            # -----------------------------------------------------------------------
            # Plan with the selected backend
            # -----------------------------------------------------------------------
            planned_backend = self._backend_type.plan_from_wrapper(plan_args)
        except Exception:
            _fp8q_restore_graph_bufs()
            raise
        capabilities = planned_backend._plan_capabilities
        if capabilities.is_experimental:
            warn_experimental_backend_once(
                "BatchMLAPagedAttentionWrapper",
                capabilities.backend_name,
                automatic=self._backend_type is _BatchMLAPagedAttentionAutoBackend,
            )

        query_indptr = (
            plan_metadata.qo_indptr
            if plan_metadata.qo_indptr is not None
            else plan_metadata.cum_seq_lens_q
        )
        assert query_indptr is not None
        all_query_lengths_one, planned_total_q = _query_plan_characteristics(
            query_indptr
        )

        # ---------------------------------------------------------------------------
        # Publish the successful plan state
        # ---------------------------------------------------------------------------
        if _fp8q_sm90_prospective:
            self._mla_dec_fp8q_sm90_requested = True
            self._mla_dec_fp8q_sm90_state = _fp8q_sm90_prospective_state
        self._backend = planned_backend._backend
        self._planned_backend = planned_backend
        self._planned_backend_name = planned_backend._backend
        self._planned_backend_capabilities = planned_backend._plan_capabilities
        self._input_contract = input_contract
        self._planned_query_layout = (
            "packed"
            if planned_backend._plan_capabilities.requires_packed_query
            else "split"
        )
        self._planned_kv_cache_layout = (
            "packed"
            if planned_backend._plan_capabilities.requires_packed_kv_cache
            else "split"
        )
        if self._backend_type is _BatchMLAPagedAttentionAutotuneBackend:
            # A policy has no selected backend layout at plan time. Preserve
            # the declared representation for each candidate's adapter.
            self._planned_query_layout = query_layout
            self._planned_kv_cache_layout = kv_cache_layout
        self._all_query_lengths_one = all_query_lengths_one
        self._planned_total_q = planned_total_q
        self._publish_backend_mirrors(planned_backend)
        self._legacy_flat_csr_plan = legacy_flat_csr
        self._qo_indptr_buf = getattr(
            planned_backend, "_qo_indptr_buf", self._qo_indptr_buf
        )
        self._kv_indptr_buf = getattr(
            planned_backend, "_kv_indptr_buf", self._kv_indptr_buf
        )
        self._kv_indices_buf = getattr(
            planned_backend, "_kv_indices_buf", self._kv_indices_buf
        )
        self._kv_len_arr_buf = getattr(
            planned_backend, "_kv_len_arr_buf", self._kv_len_arr_buf
        )
        self._sm_scale = sm_scale
        self._causal = causal
        self._page_size = page_size
        self._head_dim_ckv = head_dim_ckv
        self._q_data_type = q_data_type
        self._kv_data_type = kv_data_type
        self._use_profiler = use_profiler
        self._plan_info = getattr(planned_backend, "_plan_info", None)

    # Output-only form -- ``return_lse=False`` returns the output tensor.
    # Preferred structural-input form.
    @overload
    def run(
        self,
        *,
        query: object,
        kv_cache: object,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[False] = False,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        o_scale: Optional[float] = None,
        ckv_scale: Optional[float] = None,
        ckv_scale_arr: Optional[torch.Tensor] = None,
        kpe_scale: Optional[float] = None,
        sinks: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        bmm1_scale: Optional[MLABmmScale] = None,
        bmm2_scale: Optional[MLABmmScale] = None,
        q_scale: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor: ...

    # Output-and-LSE form -- ``return_lse=True`` returns ``(output, lse)``.
    # This form must be requested by an LSE-capable plan; CUTLASS rejects it.
    @overload
    def run(
        self,
        *,
        query: object,
        kv_cache: object,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[True],
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        o_scale: Optional[float] = None,
        ckv_scale: Optional[float] = None,
        ckv_scale_arr: Optional[torch.Tensor] = None,
        kpe_scale: Optional[float] = None,
        sinks: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        bmm1_scale: Optional[MLABmmScale] = None,
        bmm2_scale: Optional[MLABmmScale] = None,
        q_scale: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    # Deprecated separate-tensor output-only form. Pass split pairs through
    # ``query=`` and ``kv_cache=`` instead; positional arguments also warn.
    @overload
    def run(
        self,
        q_nope: Optional[torch.Tensor] = None,
        q_pe: Optional[torch.Tensor] = None,
        ckv_cache: Optional[torch.Tensor] = None,
        kpe_cache: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[False] = False,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        o_scale: Optional[float] = None,
        *,
        ckv_scale: Optional[float] = None,
        ckv_scale_arr: Optional[torch.Tensor] = None,
        kpe_scale: Optional[float] = None,
        sinks: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        bmm1_scale: Optional[MLABmmScale] = None,
        bmm2_scale: Optional[MLABmmScale] = None,
        q_scale: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor: ...

    # Deprecated separate-tensor output-and-LSE form. Pass split pairs through
    # ``query=`` and ``kv_cache=`` instead; positional arguments also warn.
    @overload
    def run(
        self,
        q_nope: Optional[torch.Tensor] = None,
        q_pe: Optional[torch.Tensor] = None,
        ckv_cache: Optional[torch.Tensor] = None,
        kpe_cache: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[True] = True,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        o_scale: Optional[float] = None,
        *,
        ckv_scale: Optional[float] = None,
        ckv_scale_arr: Optional[torch.Tensor] = None,
        kpe_scale: Optional[float] = None,
        sinks: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        bmm1_scale: Optional[MLABmmScale] = None,
        bmm2_scale: Optional[MLABmmScale] = None,
        q_scale: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    @_warn_on_positional_mla_arguments
    @flashinfer_api(trace=mla_paged_decode_trace_dispatch)
    def run(
        self,
        q_nope: Optional[torch.Tensor] = None,
        q_pe: Optional[torch.Tensor] = None,
        ckv_cache: Optional[torch.Tensor] = None,
        kpe_cache: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        o_scale: Optional[float] = None,
        *,
        query: object = None,
        kv_cache: object = None,
        ckv_scale: Optional[float] = None,
        ckv_scale_arr: Optional[torch.Tensor] = None,
        kpe_scale: Optional[float] = None,
        q_scale: Optional[Union[float, torch.Tensor]] = None,
        sinks: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        bmm1_scale: Optional[MLABmmScale] = None,
        bmm2_scale: Optional[MLABmmScale] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Run one planned MLA attention request.

        **Preferred structural input form**

        Pass ``query=`` and ``kv_cache=``. Each may be a packed tensor whose
        final dimension joins its no-PE and PE features, or a split pair of
        tensors. The representation must satisfy the layouts declared by
        :meth:`plan`. Adjacent split views can be reinterpreted as packed
        tensors without a copy; FA2 and FA3 also accept independent split
        inputs natively. Packed-native CUTLASS plans reject independent split
        KV caches instead of silently copying them.

        **Output forms**

        With ``return_lse=False`` (the default), the method returns the output
        tensor. With ``return_lse=True``, it returns ``(output, lse)`` when the
        canonical plan was created with a matching LSE mode.
        ``return_lse_base_on_e`` selects natural-log rather than base-2 LSE
        output. Deprecated flat CSR FA2/FA3 plans temporarily retain dynamic
        LSE behavior and emit a warning. Caller-provided ``out`` and ``lse``
        buffers are used directly and returned by identity.

        **Legacy separate-parameter form**

        The separate ``q_nope`` / ``q_pe`` and ``ckv_cache`` / ``kpe_cache``
        parameters remain a deprecated compatibility form. Pass the same split
        tensors through ``query=(q_nope, q_pe)`` and
        ``kv_cache=(ckv_cache, kpe_cache)`` instead. Structural split values
        are not deprecated. Positional arguments are deprecated independently;
        each warning is emitted once per wrapper instance.

        Parameters
        ----------
        query : object
            Preferred packed or split structural query value.
        kv_cache : object
            Preferred packed or split structural KV-cache value.
        q_nope, q_pe : Optional[torch.Tensor]
            Legacy split query tensors. Supply both together.
        ckv_cache, kpe_cache : Optional[torch.Tensor]
            Legacy split compressed-KV and PE cache tensors. Supply both
            together.
        out : Optional[torch.Tensor]
            Caller-owned output buffer. When ``o_scale`` is provided, it must
            be an FP8 tensor for CUTLASS output.
        lse : Optional[torch.Tensor]
            Caller-owned log-sum-exp output buffer for an LSE-enabled plan.
        return_lse : bool
            Return the LSE tensor in addition to the output.
        profiler_buffer : Optional[torch.Tensor]
            Backend profiler output buffer.
        kv_len, page_table : Optional[torch.Tensor]
            CUTLASS/cuTile metadata aliases. A planned request may omit them;
            the deprecated unplanned CUTLASS path requires both. Runtime
            metadata is a trusted hot-path input: every length must be
            nonnegative and fit within its page-table row, every live page ID
            must index ``kv_cache``, and callers must not mutate either tensor
            while a launch is in flight. These values are not synchronized to
            the host for validation so that CUDA-graph capture remains valid.
        return_lse_base_on_e : bool
            Return natural-log rather than base-2 LSE values.
        o_scale : Optional[float]
            Per-tensor FP8 output scale supported by CUTLASS.
        ckv_scale, ckv_scale_arr, kpe_scale : optional
            Per-tensor or per-token FP8 KV-cache scales required by plans that
            selected ``scale_mode="kv-per-tensor"``.
        q_scale : float or torch.Tensor, optional
            Per-tensor query descale (default 1) for E4M3 queries on the SM90
            FP8-query route. A non-None value is rejected off that route.
            Specialization requires a finite positive value. For graph capture,
            pass a Python float or a one-element CPU tensor: the value is baked
            into the graph. Reading a CUDA scalar is supported only eagerly.
        sinks : Optional[torch.Tensor]
            Per-head sink values. This must be present exactly when the plan
            used ``use_sinks=True``.
        skip_softmax_threshold_scale_factor : Optional[float]
            Skip-softmax threshold scale. This must be present exactly when the
            plan used ``skip_softmax=True``.
        bmm1_scale, bmm2_scale : Optional[float or torch.Tensor]
            Backend-specific BMM scale pair. Both values must be provided
            together, use the same scalar/tensor family, and match the planned
            ``scale_mode``. TRTLLM-GEN tensor scales must each contain one
            float32 value on the query device. Their values may change between
            runs and CUDA graph replays; graph replay reads the captured tensors.

        Notes
        -----
        Positional arguments are deprecated; use keyword arguments for
        ``plan()`` and ``run()``. The separate ``q_nope`` / ``q_pe`` and
        ``ckv_cache`` / ``kpe_cache`` parameters are also deprecated; pass
        structural ``query=`` and ``kv_cache=`` values instead. An explicitly
        requested CUTLASS backend may still run without :meth:`plan` when both
        ``kv_len`` and ``page_table`` are supplied, but that compatibility path
        is also deprecated.
        """
        # ---------------------------------------------------------------------------
        # Normalize structural and legacy inputs
        # ---------------------------------------------------------------------------
        uses_legacy_query = query is None
        if query is None:
            if (q_nope is None) != (q_pe is None):
                raise ValueError("q_nope and q_pe must both be provided.")
            if q_nope is None:
                raise TypeError("run() requires query= or q_nope and q_pe.")
            query = (q_nope, q_pe)
        elif q_nope is not None or q_pe is not None:
            raise TypeError("pass either query= or q_nope/q_pe, not both.")
        uses_legacy_kv_cache = kv_cache is None
        if kv_cache is None:
            if (ckv_cache is None) != (kpe_cache is None):
                raise ValueError("ckv_cache and kpe_cache must both be provided.")
            if ckv_cache is None:
                raise TypeError("run() requires kv_cache= or ckv_cache and kpe_cache.")
            kv_cache = (ckv_cache, kpe_cache)
        elif ckv_cache is not None or kpe_cache is not None:
            raise TypeError("pass either kv_cache= or ckv_cache/kpe_cache, not both.")
        if uses_legacy_query or uses_legacy_kv_cache:
            self._warn_deprecated_legacy_tensor_arguments()

        # ---------------------------------------------------------------------------
        # Resolve plan state and handle legacy unplanned CUTLASS
        # ---------------------------------------------------------------------------
        planned_backend = getattr(self, "_planned_backend", None)
        is_unplanned_cutlass = planned_backend is None and self._backend == "cutlass"
        if planned_backend is None and not is_unplanned_cutlass:
            raise RuntimeError(
                "BatchMLAPagedAttentionWrapper.run() called before plan()."
            )

        # ---------------------------------------------------------------------------
        # Validate the declared run contract (planned wrappers)
        # ---------------------------------------------------------------------------
        # This runs before any specialized dispatch so that options the plan
        # does not support (o_scale, BMM scales, a missing kpe_scale, ...)
        # are rejected on every path instead of being silently ignored by a
        # fast-path return.
        contract: Optional[MLAInputContract] = None
        if not is_unplanned_cutlass:
            contract = self._input_contract
            assert contract is not None
            if (
                getattr(self, "_legacy_flat_csr_plan", False)
                and self._planned_query_layout == "split"
                and self._planned_kv_cache_layout == "split"
                and contract.lse_mode == "none"
                and (return_lse or lse is not None or return_lse_base_on_e)
            ):
                self._warn_legacy_dynamic_lse_once()
                contract = replace(
                    contract,
                    lse_mode="basee" if return_lse_base_on_e else "base2",
                )
            contract.validate_run_options(
                out=out,
                lse=lse,
                return_lse=return_lse,
                return_lse_base_on_e=return_lse_base_on_e,
                o_scale=o_scale,
                ckv_scale=ckv_scale,
                ckv_scale_arr=ckv_scale_arr,
                kpe_scale=kpe_scale,
                sinks=sinks,
                skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
            )

        # mla_decode_fp8_paged_sm90: fp8 Q on the SM90 MLA route — the
        # specialized all-fp8 kernel at the supported contract, exact
        # dequantisation into the stock plan otherwise (including under
        # FLASHINFER_DISABLE_MLA_DECODE_FP8_PAGED_SM90). `q_scale` is the
        # scalar fp8-q descale; on the fallback it is applied during
        # dequantisation and consumed.
        # Route on the first tensor LEAF of the structural form, so the
        # reversed dual form ((nope, pe), packed) reaches the fp8-Q dispatch
        # (whose shared structural parser decides the form) instead of the
        # stock lowering's dtype check.
        _fp8q_first = query[0] if isinstance(query, (tuple, list)) else query
        if isinstance(_fp8q_first, (tuple, list)) and len(_fp8q_first) > 0:
            _fp8q_first = _fp8q_first[0]
        _fp8q_route = getattr(self, "_mla_dec_fp8q_sm90_requested", False) and (
            isinstance(_fp8q_first, torch.Tensor)
            and _fp8q_first.dtype == torch.float8_e4m3fn
        )
        if q_scale is not None and not _fp8q_route:
            # Only the fp8-Q route consumes q_scale (kernel descale, or
            # applied during the dequant fallback). Any other plan/query
            # combination would drop it silently, so reject it here.
            raise ValueError(
                "q_scale is only supported for fp8 e4m3 queries on a plan "
                "that requested the SM90 fp8-query MLA decode route; this "
                "plan or query would silently ignore it."
            )
        if _fp8q_route:
            _fp8q_res, query = _mla_dec_fp8q_sm90_dispatch(
                self,
                query,
                kv_cache,
                out,
                lse,
                return_lse,
                q_scale,
                ckv_scale,
                ckv_scale_arr,
                kpe_scale,
                sinks,
                skip_softmax_threshold_scale_factor,
            )
            if _fp8q_res is not None:
                return _fp8q_res

        if is_unplanned_cutlass:
            widths = (512, 64)
            _, query_dtype, query_shape = _structural_mla_input_facts(
                query, widths=widths, name="query"
            )
            _, kv_dtype, kv_shape = _structural_mla_input_facts(
                kv_cache, widths=widths, name="KV cache"
            )
            if return_lse:
                raise ValueError("return_lse is not supported with cutlass backend.")
            if lse is not None:
                raise ValueError("lse is not supported with cutlass backend.")
            if return_lse_base_on_e:
                raise ValueError(
                    "return_lse_base_on_e is not supported with cutlass backend."
                )
            if kv_len is None or page_table is None:
                raise ValueError(
                    "unplanned CUTLASS requires both kv_len and page_table metadata "
                    "when its dynamic batch or page size changes."
                )
            if o_scale is not None:
                if out is None:
                    raise ValueError(
                        "out tensor must be provided when o_scale is used for FP8 output."
                    )
                if out.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                    raise ValueError(
                        "out must be an FP8 tensor when o_scale is provided, "
                        f"got {out.dtype}"
                    )
                output_scale = float(o_scale)
                if not math.isfinite(output_scale) or output_scale <= 0.0:
                    raise ValueError(
                        f"o_scale must be a finite positive value, got {o_scale}"
                    )
            _warn_from_external_caller(
                "Running an explicitly requested CUTLASS backend without first "
                "calling plan() is deprecated; call plan() with canonical dense "
                "metadata instead.",
                DeprecationWarning,
            )
            assert kv_len is not None and page_table is not None
            try:
                query_for_cutlass = _resolve_structural_mla_input(
                    query, desired="packed", widths=widths, name="query"
                )
            except ValueError:
                if isinstance(query, tuple) and len(query) == 2:
                    query_for_cutlass = torch.cat(query, dim=-1)
                else:
                    raise
            try:
                kv_for_cutlass = _resolve_structural_mla_input(
                    kv_cache, desired="packed", widths=widths, name="KV cache"
                )
            except ValueError:
                if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
                    kv_for_cutlass = torch.cat(kv_cache, dim=-1)
                else:
                    raise
            return _BatchMLAPagedAttentionCutlassBackend.run_planless(
                float_workspace_buffer=self._float_workspace_buffer,
                query=query_for_cutlass,
                kv_cache=kv_for_cutlass,
                out=out,
                profiler_buffer=profiler_buffer,
                kv_len=kv_len,
                page_table=page_table,
                o_scale=o_scale,
                q_data_type=query_dtype,
                kv_data_type=kv_dtype,
                num_heads=query_shape[-2],
                page_size=kv_shape[-2],
            )

        # ---------------------------------------------------------------------------
        # Lower structural inputs to backend layouts
        # ---------------------------------------------------------------------------
        assert contract is not None
        widths = (contract.head_dim_ckv, contract.head_dim_kpe)
        assert widths[0] is not None and widths[1] is not None
        typed_widths = (widths[0], widths[1])
        backend_query_layout = self._planned_query_layout
        backend_kv_cache_layout = self._planned_kv_cache_layout
        assert backend_query_layout is not None
        assert backend_kv_cache_layout is not None
        query_for_backend = _resolve_structural_mla_input(
            query,
            desired=backend_query_layout,
            widths=typed_widths,
            name="query",
            accepted=contract.query_layout,
            expected_dtype=self._q_data_type,
            planned_dtype_name="q_data_type",
            split_leaf_names=("q_nope", "q_pe"),
        )
        kv_for_backend = _resolve_structural_mla_input(
            kv_cache,
            desired=backend_kv_cache_layout,
            widths=typed_widths,
            name="KV cache",
            accepted=contract.kv_cache_layout,
            expected_dtype=self._kv_data_type,
            planned_dtype_name="kv_data_type",
            split_leaf_names=("ckv_cache", "kpe_cache"),
        )

        # ---------------------------------------------------------------------------
        # Dispatch to the planned backend
        # ---------------------------------------------------------------------------
        planned_backend = self._planned_backend
        assert planned_backend is not None
        if _fp8q_route:
            # Dequantisation replaced Q only. Check the KV leaves selected by
            # layout lowering, and the actual store destination, on every exit
            # to stock (including a kill switch set after planning).
            kv_leaves = (
                (kv_for_backend,)
                if isinstance(kv_for_backend, torch.Tensor)
                else kv_for_backend
            )
            if any(t.data_ptr() % 16 for t in kv_leaves):
                raise ValueError(
                    "fp8-Q stock fallback requires 16-byte aligned KV cache"
                )
            if out is not None and out.data_ptr() % 16:
                raise ValueError("fp8-Q stock fallback requires 16-byte aligned out")
        return planned_backend.run_from_wrapper(
            query=query_for_backend,
            kv_cache=kv_for_backend,
            out=out,
            lse=lse,
            return_lse=return_lse,
            profiler_buffer=profiler_buffer,
            kv_len=kv_len,
            page_table=page_table,
            return_lse_base_on_e=return_lse_base_on_e,
            o_scale=o_scale,
            ckv_scale=ckv_scale,
            ckv_scale_arr=ckv_scale_arr,
            kpe_scale=kpe_scale,
            sinks=sinks,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
        )


__all__ = ["BatchMLAPagedAttentionWrapper", "MLAInputContract", "MLAPlanMetadata"]
